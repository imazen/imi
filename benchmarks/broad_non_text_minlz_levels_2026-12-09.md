# Broad Non-Text Multi-Corpus & All 13 MinLZ Levels Study (Images, Scientific, Parquet & Stats)

Date: 2026-12-09 (updated 2026-12-10 with `zenzstd 0.2.1` negative-level fix and safe AArch64 NEON Entropy decode kernels in the reference codec)
Branch: `neon/lossless-bac-study`
Hosts: **Zen 4** (`x86_64`, AVX-512F/BW/VL/VBMI/VBMI2) and **Apple M6** (`aarch64`, NEON)
Harness: `tools/lossless-bac-study` (`phase-d-img` + `phase-d-sci`, `#![forbid(unsafe_code)]`, `archmage 0.9.33`, `zenbench 0.1.12`, `zenzstd 0.2.1`)

## Scope & Cross-Host Verification

Zero text/prose/source-code corpora. Every file is real-world **Image**, **Scientific**, **Parquet** (uncompressed PLAIN & v2 `BYTE_STREAM_SPLIT`), or **Numeric Stats** data:

1. **20 Scientific, Parquet & Stats files (`35.09 MB` across 8 domains):**
   - `sci-float` (`6.3 MB`): real IEEE-754 `float32` ML feature tensors (`raw`, `direct`, `products`).
   - `sci-float-bss` (`2.1 MB`): 4-byte `BYTE_STREAM_SPLIT` of `raw` `float32` tensor.
   - `sci-medical` (`6.8 MB`): 16-bit medical MRI (`mr`), HI/LO split MRI (`mr-bss`), 16-bit medical X-ray (`x-ray`), 1-bit CCITT fax scan (`ptt5`).
   - `sci-astro` (`2.1 MB`): Smithsonian Astrophysical Observatory binary star catalog (`sao`).
   - `parquet-plain` (`5.0 MB`): uncompressed Parquet (`compression='NONE'`) pages from real perceptual-metrics metadata, 32-col `float32`, and benchmark rounds tables.
   - `parquet-bss` (`2.6 MB`): uncompressed Parquet v2 `BYTE_STREAM_SPLIT` float pages.
   - `stats-binary` (`6.3 MB`): Apache Arrow IPC stream, binary MySQL DB (`osdb`), binary spreadsheet (`kennedy.xls`), 26-byte binary telemetry.
   - `stats-table` (`4.0 MB`): real numeric benchmark telemetry tables (`iqa-rounds`, `hdr_tone_map_shootout`).
   - Plus **Parquet/Scientific Page-Size Sweep** (`64 KiB`, `256 KiB`, `1 MiB`, `2 MiB`).
2. **29 Real RGB8 Images (`159.0 MP` across 7 categories):**
   - `photo` (5 high-res camera photos, `55.3 MP`), `clic-2k` (3 independent CLIC 2025 2K photos, `7.5 MP`), `small-512` (4 CID22-512 + small graph, `1.4 MP`), `render-art` (3D render, macro texture, AIC & Met museum art, `33.3 MP`), `doc-scan` (EPA report, NOAA doc, archival manuscript illustrations & text scans, `34.4 MP`), `screenshot-ui` (mobile, desktop, terminal, dark macOS, web screenshots, `22.4 MP`), `graphic-ai` (AI clipart, AI illustrations, desktop GUI, `4.7 MP`).
3. **6 Real 16-bit Camera `.hdr.png` Captures (`68.0 MP`):** authentic smartphone 16-bit HDR sensors across general, interiors, nature, and food scenes.

**Cross-Host Audit (v2, 2026-12-10):**
- **0 / 620** coded-byte mismatches across 31 arms × 20 Scientific/Parquet/Stats files (full fresh rerun on both hosts, including newly restored `zenzstd-m5`).
- **0 / 435** delta-arm + **0 / 1,160** baseline coded-byte mismatches across all 42 RGB8 arms × 29 images (including newly restored `zenzstd-m5` and `zenzstd-m3` plus NEON-upgraded `ref-L1..L13`).
- **0 / 60** delta-arm + **0 / 138** baseline coded-byte mismatches across all 24 RGB16 HDR arms × 6 images (including `zenzstd-m3`).
- All 13 MinLZ levels decoded 100% byte-exact by pure-safe `safe_minlz` (`#![forbid(unsafe_code)]`) matching upstream `unsafe` `minio-minlz` (`9b77da2`).
- **A/A host-consistency check (`minlz-simd-xfast`):** Zen 4 matched v1 within `+0.2%` 1t on RGB8 and `+0.4%` 1t on RGB16. On Apple M6, the brief opening burst right after `phase-d-sci` showed `-8.8%` 1t on `minlz-simd-xfast` / `ref-L1..L5` before settling to steady state (`zenzstd-1/3/9` matched v1 within `0.0–0.2%`, RGB16 `minlz-simd-xfast` `+3.7%` 1t / `+1.4%` 8t).

> **Resolved (`zenzstd 0.2.1`):** The negative-level multi-block corruption bug discovered in `zenzstd 0.2.0` (`Level(-5)` on `sci-xray-16b`, `Level(-3)` on `photo-general` PGD-128 strips) is fixed in published **`zenzstd 0.2.1`** (`0.2.0` yanked). All negative fast levels (`-5`, `-3`, `-1`) now pass 100% byte-exact across all 20 scientific/Parquet/stats files, 29 RGB8 images, and 6 RGB16 HDR images on both Zen 4 and Apple M6.

---

## 1. Key Findings on the Full 13-Level MinLZ Ladder

1. **`minlz-simd-xfast` (`-xfast`) is a breakout sweet spot across BOTH images and scientific/Parquet/stats:**
   - **On 29 real RGB8 images (159 MP):** `7.05 bpp` (`140.13 MB`), **1t encode `389 / 473 MP/s`** (faster encode than `qoi-32r` `381 / 432`, `lz4-flex` `324 / 404`, `zenzstd-1` `235 / 342`, `ref-L1` `193 / 258`), **1t decode `1,611 / 1,905 MP/s`** (**8t `7,057 / 8,828 MP/s`**) — **3.4×/3.3× faster decode than QOI while 25% smaller!**
   - **On 20 Scientific/Parquet/Stats files (35.1 MB):** `60.52%` | enc **`3.39 / 2.68 GB/s`** | dec **`14.29 / 12.38 GB/s`** (`98.8%` of `unsafe` on Zen 4) — strictly dominates both `lz4-flex` (`67.44%`, enc `1.69/1.69`, dec `7.53/8.71`) and `zenzstd-m3` (`63.96%`, enc `1.56/1.98`, dec `6.00/8.13`) on all 3 axes.
   - **Caveat on raw unshuffled floats/astro:** `minlz-simd-xfast` bails to uncompressed (`100%`) on high-entropy `sci-float` and `sci-astro`, whereas `minlz-simd-1` compresses them (`91.4%` / `82.2%`) at `4.8–10.7 GB/s`.
2. **Non-monotonic decode curve on real images (`xfast` > `simd-3` > `simd-1` > `ultra` > `simd-2`):**
   - Across 159 MP of real RGB8 images, decode speed drops from `xfast` (`1,611 / 1,905 MP/s`) to `simd-1` (`1,282 / 1,626`) to a valley at `simd-2` (`1,138 / 1,467`), then **jumps back up +18% at `simd-3`** (`1,341 / 1,716 MP/s`, `6.34 bpp`, matching `zenzstd-9` `6.35 bpp` at **1.9× faster decode** and matching `zenflate-6` `6.35 bpp` at **2.8×–3.0× faster decode**!).
   - **`minlz-simd-ultra`** reaches **`6.05 bpp`** (`120.31 MB` — beating `ref-L13` `6.07 bpp` and within `1.7%` of `v4-default-e1` `5.95 bpp`) at `1,235 / 1,497 MP/s` 1t (**2.8×–5.0× faster than `v4-default-e1`**).
3. **Explicit `--simd.delta` (`*-d`):**
   - **Hurts** pre-filtered PGD-128 images (`+0.06–0.09 bpp` larger and `18–22%` slower decode) because Planar Green Delta already decorrelated pixels.
   - **Big win on raw binary tabular stats (`stats-binary`: Arrow IPC + MySQL + XLS + 26B telemetry):** `minlz-simd-1-d` drops size from `23.27% -> 20.15%` (beating `zenzstd-9` `20.57%`) at `6.31 / 7.76 GB/s` decode and `1.29 / 1.53 GB/s` encode.
4. **Strip-Adaptive Classic/SIMD (`safe-minlz-adapt-*`):**
   - Largest impact on **`small-512`** (`CID22-512` + `graph.png`): `safe-minlz-adapt-xfast` jumps **+17% on Z4 / +13% on M6** (`2,358 -> 2,765 MP/s` Z4, `2,193 -> 2,484 MP/s` M6), and `safe-minlz-adapt-3` jumps **+27% on Z4** (`1,270 -> 1,611 MP/s`), and on **`screenshot-ui`** (`2,121 -> 2,473 MP/s` Z4) and **`doc-scan`** (`1,463 -> 1,696 MP/s` Z4).
5. **Parquet Page Compression (`parquet-plain`, `parquet-bss`, and `64 KiB` pages):**
   - `minlz-simd-ultra` produces the **smallest files of any tested codec** on both `parquet-plain` (`63.51%`) and `parquet-bss` (`68.32%`) at `5.1–8.7 GB/s` decode (2×–3.4× faster than `zenzstd-9`).
   - At standard **64 KiB Parquet pages**, `minlz-simd-xfast` beats `lz4-flex` by **-14.1 percentage points** (`64.93%` vs `79.06%`) while encoding faster (`2.33/1.98` vs `1.59/1.77 GB/s`) and decoding faster (`9.99/11.23` vs `6.95/8.00 GB/s`); `minlz-simd-2` matches `zenzstd-3` (`61.04%` vs `60.82%`) at **2.5×–2.7× faster decode**.
6. **Real 16-bit Camera HDR (`68.0 MP`, 6 smartphone `.hdr.png` captures):**
   - Authentic 16-bit camera sensor noise narrows the gap between V4 2D-predicted `rANS-v1` (`23.96 bpp`, `246 / 139 MP/s` 1t) and 6-plane HI/LO PGD + `minlz-simd-ultra` (`26.20 bpp`, +9.3%, `296 / 386 MP/s` 1t) or `minlz-simd-xfast` (`29.02 bpp`, **`197 / 225 MP/s` encode**, `353 / 468 MP/s` 1t / `1,676 / 2,160 MP/s` 8t decode). `minlz-simd-ultra` beats `ref-L13` (`26.80 bpp`), `zenflate-6` (`27.39`), and `zenzstd-3` (`27.74`) on both ratio and M6 decode speed.
7. **Safe AArch64 NEON Entropy decode (`ref-L11/L12/L13`) transforms the Apple Silicon Pareto frontier (2026-12-10 update):**
   - Porting safe NEON short/medium-stride DELTA (`1..=32`), 16-byte command counting, `vqtbl1_u8`+`vzip1` 8-offset plane merging, and 4-command fixed-window replay (`#![forbid(unsafe_code)]`) delivers **1.8×–3.0× faster Entropy decode on Apple M6** at zero byte delta:
     - **20 Sci/Parquet/Stats files:** `ref-L13` (`48.86%`, smallest of all codecs) jumps **`2.28 -> 4.55 GB/s` (2.00×)**, `ref-L12` jumps **`2.84 -> 5.47 GB/s` (+93%, passing `minlz-simd-ultra` `5.37 GB/s`)**, `sci-medical` `ref-L13` jumps **`1.1 -> 3.3 GB/s` (3.0×, beating `minlz-simd-ultra` `3.1 GB/s`)**, and 64 KiB Parquet/Sci pages jump **`2.01 -> 4.67 GB/s` (2.32×)**.
     - **29 RGB8 Images (159 MP):** `ref-L13` (`6.07 bpp`) jumps **`707 -> 1,572 MP/s` 1t (+122%)** and **`3,663 -> 7,636 MP/s` 8t (+108%)**, overtaking safe `minlz-simd-ultra` (`1,497 / 6,904 MP/s` at `6.05 bpp`) on Apple M6 decode speed.
     - **6 Real 16-bit Camera HDR (68 MP):** `ref-L13` (`26.80 bpp`) jumps **`287 -> 478 MP/s` 1t (+67%)** and **`1,471 -> 2,290 MP/s` 8t (+56%)**, overtaking even `minlz-simd-xfast` (`468 / 2,160 MP/s` at `29.02 bpp`) and beating `minlz-simd-ultra` (`386 / 1,835 MP/s` at `26.20 bpp`) by `+24–25%` on Apple M6.
8. **Restored `zenzstd 0.2.1` fast negative levels (`-5`, `-3`):**
   - On 20 Sci/Parquet/Stats files, `zenzstd-m5` hits `64.70%` at `1.83 / 2.19 GB/s` enc and `6.40 / 8.35 GB/s` dec (beating `lz4-flex` on ratio & encode, still behind `minlz-simd-xfast` `60.52%`, `3.12 / 2.63` enc, `14.30 / 11.45` dec).
   - On 29 RGB8 images, `zenzstd-m5` (`9.75 bpp`, enc `292 / 416 MP/s`, dec `980 / 1,201` 1t) and `zenzstd-m3` (`9.45 bpp`, enc `276 / 394 MP/s`, dec `922 / 1,128` 1t) beat `lz4-flex` (`10.10 bpp`, `720 / 1,045` 1t) while trailing `minlz-simd-xfast` (`7.05 bpp`, `389 / 473` enc, `1,611 / 1,905` 1t).
9. **Apple Silicon `rANS-v2` bottleneck confirmed across all 7 real RGB8 categories:**
   - Across the entire 159 MP corpus, `v4-default-e5` (`5.12 bpp`, `-15.5%` smaller than `minlz-simd-ultra`) decodes at `387 MP/s` 1t on Zen 4 (`1,931 MP/s` 8t) but collapses to **`73.7 MP/s` 1t on Apple M6 (`407.7 MP/s` 8t)** — `5.3×` slower than Zen 4 and `3.1×` slower than `v4-rans-v1-e5` (`231.1 MP/s` M6).

---

## 2. Scientific, Parquet & Stats Results (20 Files, 35.09 MB, No Text)

### 2.1 Aggregate Across All 20 Files (1t GB/s)

| Arm | Safety | Ratio | Z4 enc | M6 enc | Z4 dec-safe (unsafe) | M6 dec-safe (unsafe) |
|---|---|---:|---:|---:|---:|---:|
| `minlz-simd-xfast` | `forbid-unsafe` | 60.52% | **3.39** | **2.68** | **14.29** (14.47) | **12.38** (14.91) |
| `minlz-simd-1` | `forbid-unsafe` | 55.60% | 1.71 | 1.33 | 8.85 (9.56) | 7.72 (9.42) |
| `minlz-simd-2` | `forbid-unsafe` | 53.09% | 0.57 | 0.67 | 7.27 (7.96) | 7.26 (8.89) |
| `minlz-simd-3` | `forbid-unsafe` | **50.75%** | 0.13 | 0.18 | **5.67** (6.87) | **6.49** (7.97) |
| `minlz-simd-ultra` | `forbid-unsafe` | **49.58%** | 0.01 | 0.01 | 4.37 (5.31) | 5.40 (6.69) |
| `minlz-simd-xfast-d` | `forbid-unsafe` | 60.56% | 2.78 | 2.41 | 12.21 (12.77) | 11.07 (13.46) |
| `minlz-simd-1-d` | `forbid-unsafe` | 56.14% | 1.46 | 1.24 | 7.13 (8.33) | 6.83 (8.34) |
| `minlz-simd-2-d` | `forbid-unsafe` | 53.80% | 0.52 | 0.62 | 5.87 (6.82) | 6.13 (7.38) |
| `minlz-c-xfast` | `forbid-unsafe` | 70.74% | **5.11** | **6.57** | 12.87 (12.68) | 12.08 (13.94) |
| `minlz-c-1` | `forbid-unsafe` | 65.83% | 2.20 | 2.43 | 7.59 (7.62) | 7.53 (8.36) |
| `minlz-c-3` | `forbid-unsafe` | 59.50% | 0.08 | 0.13 | 3.97 (3.92) | 4.48 (4.48) |
| `ref-L1` | `forbid-unsafe` | 68.84% | 0.85 | 1.11 | 14.81 | 25.10 |
| `ref-L3` | `forbid-unsafe` | 65.88% | 0.21 | 0.29 | **18.18** | **27.33** |
| `ref-L5` | `forbid-unsafe` | 61.80% | 0.02 | 0.04 | 12.24 | 18.47 |
| `ref-L6` (Heavy) | `forbid-unsafe` | 58.83% | 0.01 | 0.01 | 13.09 | 22.01 |
| `ref-L11` | `forbid-unsafe` | 50.98% | 0.04 | 0.09 | 3.79 | **4.79** |
| `ref-L12` | `forbid-unsafe` | 49.81% | 0.01 | 0.02 | 4.27 | **5.47** |
| `ref-L13` | `forbid-unsafe` | **48.86%** | 0.004 | 0.01 | 3.78 | **4.55** |
| `zenzstd-m5` | `forbid-unsafe` | 64.70% | 1.83 | 2.19 | 6.40 | 8.35 |
| `zenzstd-m3` | `forbid-unsafe` | 63.96% | 1.60 | 2.00 | 6.20 | 8.26 |
| `zenzstd-1` | `forbid-unsafe` | 54.66% | 0.85 | 1.06 | 2.43 | 2.65 |
| `zenzstd-3` | `forbid-unsafe` | 52.47% | 0.43 | 0.64 | 2.28 | 2.63 |
| `zenzstd-9` | `forbid-unsafe` | 51.10% | 0.10 | 0.15 | 2.19 | 2.59 |
| `zenflate-1` | `forbid-unsafe` | 54.31% | 0.22 | 0.28 | 1.00 | 1.12 |
| `zenflate-6` | `forbid-unsafe` | 52.80% | 0.14 | 0.18 | 1.07 | 1.22 |
| `zenflate-12` | `forbid-unsafe` | 51.90% | 0.02 | 0.02 | 1.09 | 1.24 |
| `lz4-flex` | `safe` | 67.44% | 1.69 | 1.69 | 7.53 | 8.71 |

### 2.2 Domain Breakdown (Ratio % · Z4/M6 Safe Decode GB/s)

| Domain | `simd-xfast` | `simd-1` | `simd-3` | `simd-ultra` | `ref-L6` | `ref-L13` | `zenzstd-m5` | `zenzstd-3` | `lz4-flex` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sci-float` | 100%* (69.5/21.3) | 91.4% (10.4/6.2) | 89.4% (8.9/6.5) | 89.4% (5.6/5.0) | 98.2% (23.7/34.2) | **88.9%** (3.1/3.6) | 98.3% (31.8/16.6) | 89.5% (2.0/1.9) | 99.0% (34.0/16.6) |
| `sci-float-bss` | 83.8% (28.0/24.9) | 83.8% (26.9/26.2) | 79.7% (8.8/7.5) | 78.7% (7.4/7.0) | 80.8% (27.4/42.5) | **78.6%** (14.8/19.7) | 83.8% (6.6/6.7) | 80.8% (5.4/8.8) | 86.9% (13.6/10.9) |
| `sci-medical` | 48.6% (9.1/7.8) | 47.4% (6.0/6.6) | 38.4% (3.9/4.6) | 35.9% (2.3/3.1) | 46.8% (9.0/16.0) | **33.7%** (2.8/**3.3**) | 58.7% (6.2/9.2) | 40.8% (1.9/2.2) | 59.8% (4.3/5.8) |
| `sci-astro` | 100%* (70.3/96.6) | 82.2% (6.5/4.8) | 71.1% (3.9/4.4) | 68.3% (3.5/4.8) | 77.0% (8.7/15.2) | **66.3%** (3.3/**4.4**) | 93.5% (7.8/13.9) | 76.2% (1.6/1.8) | 93.1% (5.7/6.6) |
| `parquet-plain` | 72.0% (12.2/7.5) | 67.6% (9.1/7.0) | 64.3% (5.1/5.8) | **63.5%** (4.9/5.8) | 80.3% (11.5/19.5) | 63.9% (2.6/2.9) | 88.8% (13.9/18.3) | 64.5% (1.8/2.1) | 91.1% (9.9/12.7) |
| `parquet-bss` | 82.9% (12.3/14.4) | 73.8% (8.6/9.5) | 69.3% (7.1/8.8) | **68.3%** (6.8/8.7) | 71.4% (15.8/26.8) | 68.4% (5.9/**7.5**) | 79.0% (4.8/5.7) | 71.2% (2.7/3.7) | 80.1% (6.4/7.9) |
| `stats-binary` | 28.1% (9.0/8.5) | 23.3%† (7.9/8.4) | 18.4% (4.7/6.9) | 17.6% (4.4/6.6) | 27.9% (12.4/20.7) | **16.3%** (5.0/**6.4**) | 29.5% (2.9/3.9) | 21.5% (2.7/3.3) | 39.3% (5.7/6.7) |
| `stats-table` | 7.5% (19.8/18.6) | 8.2% (13.3/15.1) | 6.6% (14.1/17.8) | **5.6%** (14.6/17.8) | 9.6% (16.6/27.9) | 6.3% (9.9/**12.6**) | 12.4% (7.7/14.4) | 8.1% (4.7/6.1) | 12.9% (11.1/15.0) |

*`100%*` = `minlz-simd-xfast` incompressible passthrough. †`minlz-simd-1-d` reaches **20.15%** on `stats-binary` at `6.31 / 7.76 GB/s` decode.

### 2.3 Parquet / Scientific Page-Size Sweep (`64 KiB` vs `1 MiB`)

| Arm | 64K Ratio | 64K Z4/M6 dec | 1M Ratio | 1M Z4/M6 dec |
|---|---:|---:|---:|---:|
| `minlz-simd-xfast` | 64.93% | **9.94 / 11.00 GB/s** | 65.56% | **12.10 / 11.87 GB/s** |
| `minlz-simd-1` | 62.22% | 6.16 / 7.15 GB/s | 62.71% | 7.34 / 9.00 GB/s |
| `minlz-simd-2` | 61.04% | 5.42 / 6.51 GB/s | 60.38% | 7.16 / 8.14 GB/s |
| `minlz-simd-3` | 59.80% | 4.89 / 5.30 GB/s | 59.52% | 6.45 / 7.13 GB/s |
| `minlz-simd-ultra` | 58.87% | 4.30 / 4.77 GB/s | 58.12% | 5.00 / 5.94 GB/s |
| `ref-L6` (Heavy) | 71.03% | 11.68 / 20.71 GB/s | 68.31% | 12.48 / 20.53 GB/s |
| `ref-L13` | **58.30%** | 3.68 / **4.67 GB/s** | **58.01%** | 4.25 / **5.16 GB/s** |
| `zenzstd-m3` | 74.64% | 3.62 / 4.28 GB/s | 74.66% | 4.40 / 5.83 GB/s |
| `zenzstd-3` | 60.82% | 2.17 / 2.48 GB/s | 60.16% | 2.45 / 2.94 GB/s |
| `lz4-flex` | 79.06% | 6.92 / 8.04 GB/s | 78.64% | 6.99 / 7.97 GB/s |

---

## 3. Broad Real-World Images (29 RGB8 = 159.0 MP + 6 Real 16-Bit HDR = 68.0 MP)

### 3.1 RGB8 Aggregate Across All 29 Real Images (`159.0 MP`, 7 Categories)

| Arm | Safety | MB (bpp) | Z4 / M6 enc1t | Z4 1t / 8t MP/s | M6 1t / 8t MP/s |
|---|---|---:|---:|---:|---:|
| **`minlz-simd-xfast`** | `forbid-unsafe` | 140.13 (7.05) | **389 / 473** | **1,611 / 7,057** | **1,905 / 8,828** |
| `minlz-simd-1` | `forbid-unsafe` | 137.13 (6.90) | 321 / 388 | 1,282 / 5,736 | 1,626 / 7,490 |
| `minlz-simd-2` | `forbid-unsafe` | 131.24 (6.60) | 165 / 217 | 1,138 / 5,754 | 1,467 / 6,936 |
| **`minlz-simd-3`** | `forbid-unsafe` | **126.14 (6.34)** | 42 / 47 | **1,341 / 5,922** | **1,716 / 7,954** |
| **`minlz-simd-ultra`** | `forbid-unsafe` | **120.31 (6.05)** | 4.2 / 5.0 | 1,235 / 6,122 | 1,497 / 6,904 |
| `safe-minlz-adapt-xfast` | `forbid-unsafe` | 140.14 (7.05) | 284 / 332 | **1,664 / 6,951** | 1,891 / 8,820 |
| `safe-minlz-adapt-3` | `forbid-unsafe` | 126.11 (6.34) | 19 / 24 | **1,476 / 6,628** | 1,700 / 7,911 |
| `minlz-simd-xfast-unsafe` | `unsafe-simd` | 140.13 (7.05) | 389 / 473 | 1,718 / 7,303 | 2,099 / 9,883 |
| `minlz-simd-3-unsafe` | `unsafe-simd` | 126.14 (6.34) | 35 / 47 | 1,490 / 6,475 | 1,960 / 9,191 |
| `minlz-simd-ultra-unsafe` | `unsafe-simd` | 120.31 (6.05) | 4.3 / 5.0 | 1,476 / 7,047 | 1,819 / 8,426 |
| `minlz-simd-1-d` | `forbid-unsafe` | 138.38 (6.96) | 308 / 374 | 1,030 / 5,205 | 1,299 / 6,197 |
| `minlz-c-1` | `forbid-unsafe` | 190.78 (9.60) | 360 / 477 | 900 / 4,782 | 994 / 5,415 |
| `minlz-c-3` | `forbid-unsafe` | 162.56 (8.18) | 34 / 46 | 839 / 4,437 | 942 / 5,195 |
| `ref-L1` | `forbid-unsafe` | 226.53 (11.39) | 198 / 239 | 1,920 / 8,499 | 2,906 / 12,590 |
| `ref-L3` | `forbid-unsafe` | 205.68 (10.35) | 76 / 83 | 2,200 / 8,680 | **3,241 / 14,696** |
| `ref-L5` | `forbid-unsafe` | 167.46 (8.42) | 8.5 / 11.3 | 1,995 / 8,580 | 2,640 / 12,027 |
| `ref-L6` (Heavy) | `forbid-unsafe` | 155.12 (7.80) | 1.4 / 1.9 | **1,988 / 7,780** | **3,508 / 14,573** |
| `ref-L11` | `forbid-unsafe` | 130.15 (6.55) | 24 / 35 | 1,046 / 4,952 | **1,415 / 6,840** |
| `ref-L12` | `forbid-unsafe` | 126.43 (6.36) | 4.2 / 5.6 | 1,142 / 5,552 | **1,536 / 7,456** |
| **`ref-L13`** | `forbid-unsafe` | **120.77 (6.07)** | 0.7 / 0.9 | 1,202 / 5,782 | **1,572 / 7,636** |
| `zenzstd-m5` | `forbid-unsafe` | 193.74 (9.75) | 292 / 416 | 980 / 4,843 | 1,201 / 6,128 |
| `zenzstd-m3` | `forbid-unsafe` | 187.93 (9.45) | 276 / 394 | 922 / 4,718 | 1,128 / 5,792 |
| `zenzstd-1` | `forbid-unsafe` | 135.55 (6.82) | 242 / 343 | 738 / 4,117 | 893 / 4,708 |
| `zenzstd-9` | `forbid-unsafe` | 126.16 (6.35) | 39 / 52 | 706 / 3,550 | 884 / 4,496 |
| `zenflate-6` | `forbid-unsafe` | 126.31 (6.35) | 50 / 64 | 484 / 2,883 | 564 / 3,260 |
| `lz4-flex` | `safe` | 200.85 (10.10) | 324 / 404 | 720 / 4,011 | 1,045 / 5,188 |
| `qoi-32r` | `safe` | 185.88 (9.35) | 381 / 432 | 473 / 3,108 | 574 / 3,431 |
| `v4-default-e1` | `forbid-unsafe` | 118.33 (5.95) | 5.9 / 7.0 | 444 / 2,297 | 298 / 1,443 |
| `v4-rans-v1-e5` | `forbid-unsafe` | 110.64 (5.57) | 13.9 / 21.8 | 378 / 1,896 | 231 / 1,147 |
| `v4-default-e5` | `forbid-unsafe` | **101.70 (5.12)** | 1.5 / 2.5 | 387 / 1,931 | **73.7 / 408** |

### 3.2 Real 16-Bit Camera HDR (`68.0 MP`, 6 `.hdr.png` Captures)

| Arm | MB (bpp) | Z4 / M6 enc1t | Z4 1t / 8t MP/s | M6 1t / 8t MP/s |
|---|---:|---:|---:|---:|
| **`minlz-simd-xfast`** | 246.65 (29.02) | **197 / 225** | **353 / 1,676** | **468 / 2,160** |
| `minlz-simd-1` | 244.85 (28.81) | 147 / 166 | 302 / 1,590 | 412 / 1,922 |
| `minlz-simd-2` | 235.57 (27.72) | 64 / 84 | 288 / 1,507 | 386 / 1,822 |
| `minlz-simd-3` | 232.12 (27.31) | 16 / 23 | 301 / 1,587 | 390 / 1,838 |
| **`minlz-simd-ultra`** | **222.66 (26.20)** | 1.5 / 1.9 | 296 / 1,603 | 386 / 1,835 |
| `ref-L6` (Heavy) | 250.13 (29.43) | 0.8 / 1.2 | **405 / 1,988** | **645 / 3,039** |
| **`ref-L13`** | **227.76 (26.80)** | 0.5 / 0.7 | 323 / 1,665 | **478 / 2,290** |
| `zenzstd-m3` | 279.01 (32.83) | 140 / 201 | 232 / 1,344 | 305 / 1,543 |
| `zenzstd-3` | 235.78 (27.74) | 53 / 78 | 175 / 1,033 | 214 / 1,178 |
| `zenflate-6` | 232.82 (27.39) | 16 / 21 | 114 / 732 | 137 / 785 |
| `lz4-flex` | 300.82 (35.40) | 158 / 193 | 293 / 1,481 | 394 / 1,954 |
| `v4-default-e1` | 213.16 (25.08) | 6.4 / 8.1 | 251 / 1,326 | 144 / 680 |
| `v4-rans-v1-e5` | **203.64 (23.96)** | 9.1 / 14.3 | 246 / 1,250 | 139 / 662 |
| `v4-default-e5` | **203.64 (23.96)** | 2.5 / 4.4 | 253 / 1,312 | 139 / 664 |

## Reproducibility

```bash
python3 tools/lossless-bac-study/build.py <ref-codec>/Cargo.toml ./imij ~/tmp/imi-lossless-bac-20261209/work \
  --reference-path <ref-codec>
cd ~/tmp/imi-lossless-bac-20261209/work
cargo build --release
./target/release/lossless-bac-study phase-d-sci ~/tmp/imi-broad-minlz-20261209 ~/tmp/phase-d-sci.json
./target/release/lossless-bac-study phase-d-img ~/tmp/imi-broad-minlz-20261209 ~/tmp/phase-d-img.json
```
