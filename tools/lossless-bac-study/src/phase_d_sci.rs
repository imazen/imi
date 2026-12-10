// Phase D (Track 2): Scientific, Parquet (Uncompressed & BYTE_STREAM_SPLIT),
// and Numeric Stats Corpus across ALL 13 MinLZ levels + comparators
// (`#![forbid(unsafe_code)]`, ZERO prose/text).

use crate::safe_minlz;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub type BoxErr = Box<dyn Error + Send + Sync>;

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:032x}", zenhash::xxh3_128(bytes))
}

struct BenchJob {
    label: String,
    elements: u64,
    rounds: usize,
    target_ms: u64,
    warmup_ms: u64,
    max_wall_s: u64,
    f: Box<dyn FnMut() -> u64 + Send + 'static>,
}

fn run_bench_batch(jobs: Vec<BenchJob>) -> HashMap<String, f64> {
    let report = zenbench::run(|suite| {
        for job in jobs {
            let mut f = job.f;
            suite.group(&job.label, move |group| {
                group
                    .config()
                    .min_rounds(job.rounds)
                    .max_rounds(job.rounds)
                    .auto_rounds(false)
                    .sample_target_ns(job.target_ms * 1_000_000)
                    .min_sample_ns(job.target_ms * 1_000_000)
                    .warmup_time(Duration::from_millis(job.warmup_ms))
                    .max_wall_time(Duration::from_secs(job.max_wall_s));
                group.throughput(zenbench::Throughput::Elements(job.elements));
                group.bench("run", move |b| {
                    b.iter(|| black_box(f()));
                });
            });
        }
    });
    let mut out = HashMap::with_capacity(report.comparisons.len());
    for g in &report.comparisons {
        let mut ts: Vec<f64> = g
            .samples
            .iter()
            .filter(|s| s.iterations > 0)
            .map(|s| s.compensated_ns[0] as f64 / s.iterations as f64)
            .collect();
        ts.sort_by(|a, b| a.total_cmp(b));
        let ms = if ts.is_empty() {
            g.benchmarks
                .first()
                .map(|b| b.summary.mean / 1e6)
                .unwrap_or(0.0)
        } else {
            ts[ts.len() / 2] / 1e6
        };
        out.insert(g.group_name.clone(), ms);
    }
    out
}

fn ref_stream_format(mode: reference_codec::CompressionMode) -> reference_codec::StreamFormat {
    match mode {
        reference_codec::CompressionMode::LightFast
        | reference_codec::CompressionMode::LightSwift
        | reference_codec::CompressionMode::LightBalanced
        | reference_codec::CompressionMode::LightKeen
        | reference_codec::CompressionMode::LightOptimal => reference_codec::StreamFormat::Light,
        reference_codec::CompressionMode::Heavy
        | reference_codec::CompressionMode::HeavyOptimal => reference_codec::StreamFormat::Heavy,
        _ => reference_codec::StreamFormat::Entropy,
    }
}

#[derive(Clone, Copy, Debug)]
enum SciCodec {
    Minlz(minlz::Level),
    Ref(reference_codec::CompressionMode),
    ZenZstd(i32),
    ZenFlate(u32),
    Lz4Flex,
}

impl SciCodec {
    fn family(self) -> &'static str {
        match self {
            SciCodec::Minlz(lvl) => {
                if !lvl.is_simd() {
                    "minlz-classic"
                } else if matches!(
                    lvl,
                    minlz::Level::SuperFastSimdDelta
                        | minlz::Level::FastestSimdDelta
                        | minlz::Level::BalancedSimdDelta
                ) {
                    "minlz-simd-delta"
                } else {
                    "minlz-simd"
                }
            }
            SciCodec::Ref(m) => match ref_stream_format(m) {
                reference_codec::StreamFormat::Light => "ref-light",
                reference_codec::StreamFormat::Heavy => "ref-heavy",
                _ => "ref-entropy",
            },
            SciCodec::ZenZstd(_) => "zenzstd",
            SciCodec::ZenFlate(_) => "zenflate",
            SciCodec::Lz4Flex => "lz4-flex",
        }
    }

    fn is_slow_enc(self) -> bool {
        matches!(
            self,
            SciCodec::Minlz(minlz::Level::Ultra | minlz::Level::UltraSimd)
                | SciCodec::Ref(
                    reference_codec::CompressionMode::LightOptimal
                        | reference_codec::CompressionMode::HeavyOptimal
                        | reference_codec::CompressionMode::EntropyOptimal
                )
                | SciCodec::ZenZstd(6..=22)
                | SciCodec::ZenFlate(10..=30)
        )
    }

    fn is_minlz(self) -> bool {
        matches!(self, SciCodec::Minlz(_))
    }
}

struct EncState {
    codec: SciCodec,
    ref_comp: Option<reference_codec::Compressor>,
    zstd_comp: Option<zenzstd::Compressor>,
    flate_comp: Option<zenflate::Compressor>,
    buf: Vec<u8>,
}

impl EncState {
    fn new(codec: SciCodec, max_src: usize) -> Self {
        let ref_comp = match codec {
            SciCodec::Ref(mode) => Some(reference_codec::Compressor::new().with_mode(mode)),
            _ => None,
        };
        let zstd_comp = match codec {
            SciCodec::ZenZstd(lvl) => Some(zenzstd::Compressor::new(
                zenzstd::CompressionLevel::Level(lvl),
            )),
            _ => None,
        };
        let flate_comp = match codec {
            SciCodec::ZenFlate(lvl) => Some(zenflate::Compressor::new(
                zenflate::CompressionLevel::libdeflate(lvl),
            )),
            _ => None,
        };
        Self {
            codec,
            ref_comp,
            zstd_comp,
            flate_comp,
            buf: vec![0u8; max_src + max_src / 4 + 65536],
        }
    }

    fn encode_slice(&mut self, src: &[u8]) -> Result<&[u8], BoxErr> {
        match self.codec {
            SciCodec::Minlz(lvl) => {
                self.buf.clear();
                minlz::encode(&mut self.buf, src, lvl)
                    .map_err(|e| format!("minlz enc {lvl:?}: {e}"))?;
                Ok(&self.buf)
            }
            SciCodec::Ref(mode) => {
                let bound = reference_codec::compress_bound(src.len(), ref_stream_format(mode));
                if self.buf.len() < bound {
                    self.buf.resize(bound, 0);
                }
                let n = self.ref_comp.as_mut().unwrap().compress(
                    src,
                    &mut self.buf,
                    reference_codec::Unstoppable,
                )?;
                Ok(&self.buf[..n])
            }
            SciCodec::ZenZstd(_) => {
                self.buf.clear();
                let n = self
                    .zstd_comp
                    .as_mut()
                    .unwrap()
                    .compress_into(src, &mut self.buf, zenzstd::Unstoppable)
                    .map_err(|e| format!("zenzstd enc: {e:?}"))?;
                Ok(&self.buf[..n])
            }
            SciCodec::ZenFlate(_) => {
                let bound = zenflate::Compressor::deflate_compress_bound(src.len());
                if self.buf.len() < bound {
                    self.buf.resize(bound, 0);
                }
                let n = self
                    .flate_comp
                    .as_mut()
                    .unwrap()
                    .deflate_compress(src, &mut self.buf, zenflate::Unstoppable)
                    .map_err(|e| format!("zenflate enc: {e:?}"))?;
                Ok(&self.buf[..n])
            }
            SciCodec::Lz4Flex => {
                let bound = lz4_flex::block::get_maximum_output_size(src.len());
                if self.buf.len() < bound {
                    self.buf.resize(bound, 0);
                }
                let n = lz4_flex::block::compress_into(src, &mut self.buf)
                    .map_err(|e| format!("lz4_flex enc: {e}"))?;
                Ok(&self.buf[..n])
            }
        }
    }
}

struct DecState {
    safe_minlz_dec: safe_minlz::Decoder,
    ref_dec: reference_codec::Decompressor,
    zstd_dec: zenzstd::Decompressor,
    flate_dec: zenflate::Decompressor,
    out_buf: Vec<u8>,
}

impl DecState {
    fn new(max_raw: usize) -> Self {
        Self {
            safe_minlz_dec: safe_minlz::Decoder::new(),
            ref_dec: reference_codec::Decompressor::new(),
            zstd_dec: zenzstd::Decompressor::new(),
            flate_dec: zenflate::Decompressor::new(),
            out_buf: vec![0u8; max_raw],
        }
    }

    fn decode_slice(
        &mut self,
        codec: SciCodec,
        wire: &[u8],
        expected_len: usize,
        minlz_unsafe: bool,
    ) -> Result<&[u8], BoxErr> {
        if self.out_buf.len() < expected_len {
            self.out_buf.resize(expected_len, 0);
        }
        match codec {
            SciCodec::Minlz(_) => {
                if minlz_unsafe {
                    self.out_buf.clear();
                    minlz::decode(&mut self.out_buf, wire)
                        .map_err(|e| format!("minlz unsafe dec: {e}"))?;
                    assert_eq!(self.out_buf.len(), expected_len);
                    Ok(&self.out_buf[..expected_len])
                } else {
                    let n = self
                        .safe_minlz_dec
                        .decode_into(&mut self.out_buf[..expected_len], wire)
                        .map_err(|e| format!("safe_minlz dec: {e:?}"))?;
                    assert_eq!(n, expected_len);
                    Ok(&self.out_buf[..expected_len])
                }
            }
            SciCodec::Ref(_) => {
                let o = self.ref_dec.decompress(
                    wire,
                    &mut self.out_buf[..expected_len],
                    reference_codec::Unstoppable,
                )?;
                assert_eq!(o.output_written, expected_len);
                Ok(&self.out_buf[..expected_len])
            }
            SciCodec::ZenZstd(_) => {
                let o = self
                    .zstd_dec
                    .decompress(
                        wire,
                        &mut self.out_buf[..expected_len],
                        zenzstd::Unstoppable,
                    )
                    .map_err(|e| format!("zenzstd dec: {e:?}"))?;
                assert_eq!(o.output_written(), expected_len);
                Ok(&self.out_buf[..expected_len])
            }
            SciCodec::ZenFlate(_) => {
                let o = self
                    .flate_dec
                    .deflate_decompress(
                        wire,
                        &mut self.out_buf[..expected_len],
                        zenflate::Unstoppable,
                    )
                    .map_err(|e| format!("zenflate dec: {e:?}"))?;
                assert_eq!(o.output_written, expected_len);
                Ok(&self.out_buf[..expected_len])
            }
            SciCodec::Lz4Flex => {
                let n = lz4_flex::block::decompress_into(wire, &mut self.out_buf[..expected_len])
                    .map_err(|e| format!("lz4_flex dec: {e}"))?;
                assert_eq!(n, expected_len);
                Ok(&self.out_buf[..expected_len])
            }
        }
    }
}

#[derive(Deserialize)]
struct SciManifestEntry {
    id: String,
    group: String,
    file: String,
    bytes: usize,
}

#[derive(Serialize)]
pub struct SciFileSize {
    pub id: String,
    pub group: String,
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub ratio_pct: f64,
}

#[derive(Serialize)]
pub struct SciGroupMetrics {
    pub group: String,
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub ratio_pct: f64,
    pub encode_gb_s: f64,
    pub decode_safe_gb_s: f64,
    pub decode_unsafe_gb_s: Option<f64>,
}

#[derive(Serialize)]
pub struct SciArmSummary {
    pub arm: String,
    pub family: String,
    pub safety: String,
    pub total_raw_bytes: usize,
    pub total_compressed_bytes: usize,
    pub ratio_pct: f64,
    pub encode_gb_s: f64,
    pub decode_safe_gb_s: f64,
    pub decode_unsafe_gb_s: Option<f64>,
    pub groups: Vec<SciGroupMetrics>,
    pub files: Vec<SciFileSize>,
}

#[derive(Serialize)]
pub struct PageSizeRow {
    pub page_bytes: usize,
    pub arm: String,
    pub family: String,
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub ratio_pct: f64,
    pub encode_gb_s: f64,
    pub decode_safe_gb_s: f64,
    pub decode_unsafe_gb_s: Option<f64>,
}

#[derive(Serialize)]
pub struct PhaseDSciReport {
    pub safe_minlz_tier: String,
    pub file_digests: Vec<(String, usize, String)>,
    pub arms: Vec<SciArmSummary>,
    pub page_sweep: Vec<PageSizeRow>,
}

fn sci_arms_list() -> Vec<(&'static str, SciCodec)> {
    vec![
        // All 5 MinLZ SIMD levels
        (
            "minlz-simd-xfast",
            SciCodec::Minlz(minlz::Level::SuperFastSimd),
        ),
        ("minlz-simd-1", SciCodec::Minlz(minlz::Level::FastestSimd)),
        ("minlz-simd-2", SciCodec::Minlz(minlz::Level::BalancedSimd)),
        ("minlz-simd-3", SciCodec::Minlz(minlz::Level::SmallestSimd)),
        ("minlz-simd-ultra", SciCodec::Minlz(minlz::Level::UltraSimd)),
        // All 3 explicit SIMD+Delta levels
        (
            "minlz-simd-xfast-d",
            SciCodec::Minlz(minlz::Level::SuperFastSimdDelta),
        ),
        (
            "minlz-simd-1-d",
            SciCodec::Minlz(minlz::Level::FastestSimdDelta),
        ),
        (
            "minlz-simd-2-d",
            SciCodec::Minlz(minlz::Level::BalancedSimdDelta),
        ),
        // All 5 Classic levels
        ("minlz-c-xfast", SciCodec::Minlz(minlz::Level::SuperFast)),
        ("minlz-c-1", SciCodec::Minlz(minlz::Level::Fastest)),
        ("minlz-c-2", SciCodec::Minlz(minlz::Level::Balanced)),
        ("minlz-c-3", SciCodec::Minlz(minlz::Level::Smallest)),
        ("minlz-c-ultra", SciCodec::Minlz(minlz::Level::Ultra)),
        // reference_codec (Light, Heavy, Entropy)
        (
            "ref-L1",
            SciCodec::Ref(reference_codec::CompressionMode::LightFast),
        ),
        (
            "ref-L3",
            SciCodec::Ref(reference_codec::CompressionMode::LightBalanced),
        ),
        (
            "ref-L5",
            SciCodec::Ref(reference_codec::CompressionMode::LightOptimal),
        ),
        (
            "ref-L6",
            SciCodec::Ref(reference_codec::CompressionMode::HeavyOptimal),
        ),
        (
            "ref-L11",
            SciCodec::Ref(reference_codec::CompressionMode::EntropyFast),
        ),
        (
            "ref-L12",
            SciCodec::Ref(reference_codec::CompressionMode::EntropyBalanced),
        ),
        (
            "ref-L13",
            SciCodec::Ref(reference_codec::CompressionMode::EntropyOptimal),
        ),
        // zenzstd 0.2.1 (negative fast levels fixed!)
        ("zenzstd-m5", SciCodec::ZenZstd(-5)),
        ("zenzstd-m3", SciCodec::ZenZstd(-3)),
        ("zenzstd-m1", SciCodec::ZenZstd(-1)),
        ("zenzstd-1", SciCodec::ZenZstd(1)),
        ("zenzstd-3", SciCodec::ZenZstd(3)),
        ("zenzstd-6", SciCodec::ZenZstd(6)),
        ("zenzstd-9", SciCodec::ZenZstd(9)),
        // zenflate
        ("zenflate-1", SciCodec::ZenFlate(1)),
        ("zenflate-6", SciCodec::ZenFlate(6)),
        ("zenflate-12", SciCodec::ZenFlate(12)),
        // lz4_flex
        ("lz4-flex", SciCodec::Lz4Flex),
    ]
}

pub fn run_phase_d_sci(corpus_root: &Path, out_json: &Path) -> Result<(), BoxErr> {
    let manifest: Vec<SciManifestEntry> =
        serde_json::from_str(&fs::read_to_string(corpus_root.join("sci_manifest.json"))?)?;
    let data_dir = corpus_root.join("sci_data");

    let mut files: Vec<(String, String, Arc<Vec<u8>>)> = Vec::with_capacity(manifest.len());
    let mut file_digests = Vec::with_capacity(manifest.len());
    let mut max_file = 0usize;
    for e in &manifest {
        let raw = fs::read(data_dir.join(&e.file))?;
        assert_eq!(raw.len(), e.bytes, "size mismatch for {}", e.id);
        max_file = max_file.max(raw.len());
        file_digests.push((e.id.clone(), raw.len(), xxh3_hex(&raw)));
        files.push((e.id.clone(), e.group.clone(), Arc::new(raw)));
    }

    let group_order = [
        "sci-float",
        "sci-float-bss",
        "sci-medical",
        "sci-astro",
        "parquet-plain",
        "parquet-bss",
        "stats-binary",
        "stats-table",
    ];
    let total_raw: usize = files.iter().map(|f| f.2.len()).sum();
    let tier_str = safe_minlz::Decoder::new().active_tier();
    eprintln!(
        "Phase D Scientific/Parquet/Stats: loaded {} files ({:.2} MB), safe_minlz tier = {}",
        files.len(),
        total_raw as f64 / 1e6,
        tier_str
    );

    let mut arms_out = Vec::new();
    for (arm_name, codec) in sci_arms_list() {
        let mut enc = EncState::new(codec, max_file);
        let mut dec = DecState::new(max_file);

        let mut wires: Vec<Arc<Vec<u8>>> = Vec::with_capacity(files.len());
        let mut file_sizes = Vec::with_capacity(files.len());
        for (id, grp, raw) in &files {
            let wire = enc.encode_slice(raw)?.to_vec();
            let cbytes = wire.len();
            let d_s = dec.decode_slice(codec, &wire, raw.len(), false)?;
            assert_eq!(d_s, raw.as_slice(), "safe mismatch: {arm_name} on {id}");
            if codec.is_minlz() {
                let d_u = dec.decode_slice(codec, &wire, raw.len(), true)?;
                assert_eq!(d_u, raw.as_slice(), "unsafe mismatch: {arm_name} on {id}");
            }
            file_sizes.push(SciFileSize {
                id: id.clone(),
                group: grp.clone(),
                raw_bytes: raw.len(),
                compressed_bytes: cbytes,
                ratio_pct: (cbytes as f64 / raw.len() as f64) * 100.0,
            });
            wires.push(Arc::new(wire));
        }

        // Batch all 8 groups' enc + dec-safe + dec-unsafe into ONE zenbench::run call per arm!
        let mut jobs: Vec<BenchJob> = Vec::with_capacity(group_order.len() * 3);
        let mut grp_meta = Vec::new();

        for &grp in &group_order {
            let g_raws: Vec<Arc<Vec<u8>>> = files
                .iter()
                .filter(|f| f.1 == grp)
                .map(|f| Arc::clone(&f.2))
                .collect();
            let g_wires: Vec<(Arc<Vec<u8>>, usize)> = files
                .iter()
                .zip(wires.iter())
                .filter(|(f, _)| f.1 == grp)
                .map(|(f, w)| (Arc::clone(w), f.2.len()))
                .collect();
            let g_raw_bytes: usize = g_raws.iter().map(|v| v.len()).sum();
            let g_comp_bytes: usize = g_wires.iter().map(|(w, _)| w.len()).sum();
            let g_max = g_raws.iter().map(|v| v.len()).max().unwrap_or(0);

            let lbl_e = format!("d-sci/enc/{arm_name}/{grp}");
            let lbl_s = format!("d-sci/dec-s/{arm_name}/{grp}");
            let lbl_u = if codec.is_minlz() {
                Some(format!("d-sci/dec-u/{arm_name}/{grp}"))
            } else {
                None
            };
            grp_meta.push((
                grp,
                g_raw_bytes,
                g_comp_bytes,
                lbl_e.clone(),
                lbl_s.clone(),
                lbl_u.clone(),
            ));

            let (enc_rounds, enc_warm, enc_wall) = if codec.is_slow_enc() {
                (2, 1, 90)
            } else {
                (5, 5, 20)
            };
            let r_enc = g_raws;
            let mut es = EncState::new(codec, g_max);
            jobs.push(BenchJob {
                label: lbl_e,
                elements: g_raw_bytes as u64,
                rounds: enc_rounds,
                target_ms: 2,
                warmup_ms: enc_warm,
                max_wall_s: enc_wall,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for r in &r_enc {
                        let w = es.encode_slice(r).unwrap();
                        acc ^= w.len() as u64 ^ u64::from(w[0]);
                    }
                    acc
                }),
            });

            let w_s = g_wires.clone();
            let mut ds = DecState::new(g_max);
            jobs.push(BenchJob {
                label: lbl_s,
                elements: g_raw_bytes as u64,
                rounds: 7,
                target_ms: 2,
                warmup_ms: 5,
                max_wall_s: 15,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for (w, n) in &w_s {
                        let o = ds.decode_slice(codec, w, *n, false).unwrap();
                        acc ^= u64::from(o[0]) ^ u64::from(o[*n - 1]);
                    }
                    acc
                }),
            });

            if let Some(lu) = lbl_u {
                let w_u = g_wires;
                let mut du = DecState::new(g_max);
                jobs.push(BenchJob {
                    label: lu,
                    elements: g_raw_bytes as u64,
                    rounds: 7,
                    target_ms: 2,
                    warmup_ms: 5,
                    max_wall_s: 15,
                    f: Box::new(move || {
                        let mut acc = 0u64;
                        for (w, n) in &w_u {
                            let o = du.decode_slice(codec, w, *n, true).unwrap();
                            acc ^= u64::from(o[0]) ^ u64::from(o[*n - 1]);
                        }
                        acc
                    }),
                });
            }
        }

        let timings = run_bench_batch(jobs);
        let mut group_metrics = Vec::with_capacity(grp_meta.len());
        let mut sum_enc_ms = 0.0f64;
        let mut sum_dec_s_ms = 0.0f64;
        let mut sum_dec_u_ms = 0.0f64;

        for (grp, g_raw_bytes, g_comp_bytes, lbl_e, lbl_s, lbl_u) in grp_meta {
            let enc_ms = timings[&lbl_e].max(1e-6);
            let dec_s_ms = timings[&lbl_s].max(1e-6);
            let dec_u_gb_s = lbl_u.map(|lu| {
                let ms_u = timings[&lu].max(1e-6);
                sum_dec_u_ms += ms_u;
                g_raw_bytes as f64 / (ms_u * 1e6)
            });
            sum_enc_ms += enc_ms;
            sum_dec_s_ms += dec_s_ms;
            group_metrics.push(SciGroupMetrics {
                group: grp.into(),
                raw_bytes: g_raw_bytes,
                compressed_bytes: g_comp_bytes,
                ratio_pct: (g_comp_bytes as f64 / g_raw_bytes as f64) * 100.0,
                encode_gb_s: g_raw_bytes as f64 / (enc_ms * 1e6),
                decode_safe_gb_s: g_raw_bytes as f64 / (dec_s_ms * 1e6),
                decode_unsafe_gb_s: dec_u_gb_s,
            });
        }

        let total_comp: usize = file_sizes.iter().map(|f| f.compressed_bytes).sum();
        let ratio_pct = (total_comp as f64 / total_raw as f64) * 100.0;
        let encode_gb_s = total_raw as f64 / (sum_enc_ms * 1e6);
        let decode_safe_gb_s = total_raw as f64 / (sum_dec_s_ms * 1e6);
        let decode_unsafe_gb_s = if codec.is_minlz() {
            Some(total_raw as f64 / (sum_dec_u_ms * 1e6))
        } else {
            None
        };

        eprintln!(
            "  [sci] {:18} | {:5.2}% | enc {:5.2} GB/s | dec-s {:5.2} GB/s{}",
            arm_name,
            ratio_pct,
            encode_gb_s,
            decode_safe_gb_s,
            decode_unsafe_gb_s
                .map(|u| format!(" (unsafe {u:5.2})"))
                .unwrap_or_default()
        );

        arms_out.push(SciArmSummary {
            arm: arm_name.into(),
            family: codec.family().into(),
            safety: if matches!(codec, SciCodec::Lz4Flex) {
                "safe".into()
            } else {
                "forbid-unsafe".into()
            },
            total_raw_bytes: total_raw,
            total_compressed_bytes: total_comp,
            ratio_pct,
            encode_gb_s,
            decode_safe_gb_s,
            decode_unsafe_gb_s,
            groups: group_metrics,
            files: file_sizes,
        });
    }

    // Parquet-page / scientific chunk-size sweep: 64 KiB, 256 KiB, 1 MiB, 2 MiB
    let sweep_ids = ["sci-f32-bss", "sci-mri-16b", "pq-f32-bss", "pq-meta-uncomp"];
    let sweep_sources: Vec<Arc<Vec<u8>>> = files
        .iter()
        .filter(|f| sweep_ids.contains(&f.0.as_str()))
        .map(|f| Arc::clone(&f.2))
        .collect();
    let sweep_codecs: [(&str, SciCodec); 13] = [
        ("minlz-c-1", SciCodec::Minlz(minlz::Level::Fastest)),
        ("minlz-c-3", SciCodec::Minlz(minlz::Level::Smallest)),
        (
            "minlz-simd-xfast",
            SciCodec::Minlz(minlz::Level::SuperFastSimd),
        ),
        ("minlz-simd-1", SciCodec::Minlz(minlz::Level::FastestSimd)),
        ("minlz-simd-2", SciCodec::Minlz(minlz::Level::BalancedSimd)),
        ("minlz-simd-3", SciCodec::Minlz(minlz::Level::SmallestSimd)),
        ("minlz-simd-ultra", SciCodec::Minlz(minlz::Level::UltraSimd)),
        (
            "ref-L5",
            SciCodec::Ref(reference_codec::CompressionMode::LightOptimal),
        ),
        (
            "ref-L6",
            SciCodec::Ref(reference_codec::CompressionMode::HeavyOptimal),
        ),
        (
            "ref-L13",
            SciCodec::Ref(reference_codec::CompressionMode::EntropyOptimal),
        ),
        ("zenzstd-m3", SciCodec::ZenZstd(-3)),
        ("zenzstd-3", SciCodec::ZenZstd(3)),
        ("lz4-flex", SciCodec::Lz4Flex),
    ];

    eprintln!("=== Parquet/Scientific Page-Size Sweep (64K / 256K / 1M / 2M) ===");
    let mut page_sweep = Vec::new();
    for &pg in &[64 * 1024usize, 256 * 1024, 1024 * 1024, 2 * 1024 * 1024] {
        let chunks: Vec<Arc<Vec<u8>>> = sweep_sources
            .iter()
            .flat_map(|s| s.chunks(pg).map(|c| Arc::new(c.to_vec())))
            .collect();
        let raw_total: usize = chunks.iter().map(|c| c.len()).sum();

        let mut jobs: Vec<BenchJob> = Vec::new();
        let mut meta = Vec::new();

        for &(arm_name, codec) in &sweep_codecs {
            let mut es = EncState::new(codec, pg);
            let mut ds = DecState::new(pg);
            let mut wires = Vec::with_capacity(chunks.len());
            let mut comp_total = 0usize;
            for c in &chunks {
                let w = es.encode_slice(c)?.to_vec();
                comp_total += w.len();
                let d = ds.decode_slice(codec, &w, c.len(), false)?;
                assert_eq!(d, c.as_slice(), "page sweep mismatch {arm_name} pg={pg}");
                wires.push((Arc::new(w), c.len()));
            }

            let lbl_e = format!("d-pg/enc/{pg}/{arm_name}");
            let lbl_s = format!("d-pg/dec-s/{pg}/{arm_name}");
            let lbl_u = if codec.is_minlz() {
                Some(format!("d-pg/dec-u/{pg}/{arm_name}"))
            } else {
                None
            };
            meta.push((
                arm_name,
                codec,
                comp_total,
                lbl_e.clone(),
                lbl_s.clone(),
                lbl_u.clone(),
            ));

            let c_enc = chunks.clone();
            let mut es_b = EncState::new(codec, pg);
            let (r_e, w_e, wall_e) = if codec.is_slow_enc() {
                (2, 1, 90)
            } else {
                (5, 4, 20)
            };
            jobs.push(BenchJob {
                label: lbl_e,
                elements: raw_total as u64,
                rounds: r_e,
                target_ms: 2,
                warmup_ms: w_e,
                max_wall_s: wall_e,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for c in &c_enc {
                        let w = es_b.encode_slice(c).unwrap();
                        acc ^= w.len() as u64;
                    }
                    acc
                }),
            });

            let w_s = wires.clone();
            let mut ds_b = DecState::new(pg);
            jobs.push(BenchJob {
                label: lbl_s,
                elements: raw_total as u64,
                rounds: 5,
                target_ms: 2,
                warmup_ms: 4,
                max_wall_s: 15,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for (w, n) in &w_s {
                        let o = ds_b.decode_slice(codec, w, *n, false).unwrap();
                        acc ^= u64::from(o[0]) ^ u64::from(o[*n - 1]);
                    }
                    acc
                }),
            });

            if let Some(lu) = lbl_u {
                let w_u = wires;
                let mut du_b = DecState::new(pg);
                jobs.push(BenchJob {
                    label: lu,
                    elements: raw_total as u64,
                    rounds: 5,
                    target_ms: 2,
                    warmup_ms: 4,
                    max_wall_s: 15,
                    f: Box::new(move || {
                        let mut acc = 0u64;
                        for (w, n) in &w_u {
                            let o = du_b.decode_slice(codec, w, *n, true).unwrap();
                            acc ^= u64::from(o[0]) ^ u64::from(o[*n - 1]);
                        }
                        acc
                    }),
                });
            }
        }

        let timings = run_bench_batch(jobs);
        for (arm_name, codec, comp_total, lbl_e, lbl_s, lbl_u) in meta {
            let enc_ms = timings[&lbl_e].max(1e-6);
            let dec_s_ms = timings[&lbl_s].max(1e-6);
            let dec_u_gb_s = lbl_u.map(|lu| raw_total as f64 / (timings[&lu].max(1e-6) * 1e6));
            let row = PageSizeRow {
                page_bytes: pg,
                arm: arm_name.into(),
                family: codec.family().into(),
                raw_bytes: raw_total,
                compressed_bytes: comp_total,
                ratio_pct: (comp_total as f64 / raw_total as f64) * 100.0,
                encode_gb_s: raw_total as f64 / (enc_ms * 1e6),
                decode_safe_gb_s: raw_total as f64 / (dec_s_ms * 1e6),
                decode_unsafe_gb_s: dec_u_gb_s,
            };
            eprintln!(
                "  pg={:4}K {:18} | {:5.2}% | enc {:5.2} | dec-s {:5.2}{}",
                pg / 1024,
                arm_name,
                row.ratio_pct,
                row.encode_gb_s,
                row.decode_safe_gb_s,
                row.decode_unsafe_gb_s
                    .map(|u| format!(" (u {u:5.2})"))
                    .unwrap_or_default()
            );
            page_sweep.push(row);
        }
    }

    let report = PhaseDSciReport {
        safe_minlz_tier: tier_str.into(),
        file_digests,
        arms: arms_out,
        page_sweep,
    };
    if let Some(p) = out_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_json, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "Wrote Phase D Sci/Parquet/Stats report to {}",
        out_json.display()
    );
    Ok(())
}
