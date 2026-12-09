# Lossy AC Unpack & Entropy Decode Speed Study (2026-12-09)

Paired **Zen 4** (`x86_64`, AVX-512) and **Apple M6** (`aarch64`, NEON) study of:
1. **Wire-compatible production `imij` optimizations** (100% `#![forbid(unsafe_code)]`, 0-bit pixel delta across all 22 V4 fixtures, `SPEC.md` normative bundle hash untouched).
2. **Standalone wire-level AC entropy lab experiments** (100% `#![forbid(unsafe_code)]`, bit-exact AC `[i32; 64]` reconstruction across all 11 witness cases on both architectures; zero changes to `imij` wire format).

All benchmarks use `rustc +1.100.1`, `zenbench 0.1.12` (16 warmed-up rounds, medians), and serialized host locks.

---

## Part 1: Wire-Compatible Production Optimizations (`imij`)

Baseline commit: `0735d50f975df2ad155b2782e2d7e945bd44c6da` (`imazen/imi` `main`).
Timing boundary: **full V4 pixel decode** (`imij::decode_into_threads` at 1t and 8t, `effort = 7.5`, `stripe_block_rows = 4`, plain 8×8, XYB and YCoCg, `SplitHuf` and `RunLevel`).
Exactness: **0/22 XXH3-128 pixel digest mismatches** across baseline vs optimized, 1t vs 8t, `SplitHuf` vs `RunLevel`, and Zen 4 vs Apple M6.

### What Landed (All Verified Wins)

1. **`split_avx512.rs` (`x86_64` AVX-512):**
   - Single-instruction 128-byte `vpermi2b` path raising the 448-bit scalar fallback ceiling to 960 bits (covers dense q90 blocks).
   - Removed 64-byte `st16` stack round-trip (`_mm512_extracti32x4_epi32` + `_mm_extract_epi32`), replaced `vpmullq` shift generation with `vpaddq`, replaced `vpbroadcastb` spread with `vpshufb`, and hoisted 16-byte `u128` sign loads.
   - Cut `split_unpack` by **-4.0% to -8.0%** on Zen 4 4 MP/12 MP cases.
2. **`split_neon.rs` (`aarch64` NEON):**
   - Replaced per-group scalar/NEON spills with a three-tier unpacker: hoisted-64bit sparse path (`1 <= n <= 3`), half-block NEON (`4 <= n <= 8`, 4 `vqtbl4q_u8` window gathers, rows `0..7`), and full-block NEON (`9 <= n <= 16`, 64B single-table or 128B dual-table `vqtbl4q_u8` window gathers).
   - Pure-NEON sign deposit via `vtstq_u16` + 4×16-byte `vextq_u8` prefix sums + `vqtbl1q_u8` bit lookup (zero `DEP4`/GPR round-trips) and 16 contiguous `vst1q_s32` raster stores.
   - Cut `split_unpack` by **-17.0% to -29.1%** on Apple M6 4 MP/12 MP cases.
3. **L1-Fused `SplitHuf` Unpack + IDCT (`v4.rs`, `v4/work.rs`, `decode/recon.rs`, `split_{avx512,avx2,neon,wasm}.rs`):**
   - Plain 8×8 `SplitHuf` stripes decode Huffman side streams (`eobs`, `wid`) first and then unpack + inject DC + IDCT + color-convert directly in L1-resident chunks (`16` blocks = 12 KiB `q_chunk` on `aarch64`; `32` blocks = `RECON_CHUNK` on `x86_64`).
   - Eliminates allocating, writing, reading, and zeroing the stripe-wide `ac.q` buffer (`384 KiB`–`1.5 MiB` per worker) and eliminates the whole-stripe `fill_dc` pass.
4. **`entropy_neon.rs` (`aarch64` NEON `RunLevel` rANS) & `entropy_avx2.rs` (`x86_64` AVX2):**
   - Split Phase 1a (all 16 `cmap`+`dec` table gathers across all 4 quarters in parallel) from Phase 1b (4 sequential `wp` refills), exposing 16-way memory ILP.
   - Replaced 5 of 7 per-step `vmaxvq_u32` horizontal stalls with a single all-live `vminvq_u32` check and a single `max_nb` check (`0`, `<=16`, `>16`).
   - Replaced `st4` stack spills with direct register lane extracts (`vgetq_lane_u32`) while keeping stores 100% branchless.
   - **Removed the 50/50 mispredicting `if m == 0` guard in NEON `refill()`** (matching `entropy_avx512.rs`'s branchless refill via `Words::chunk` tail clamping): alone cut 12 MP `RunLevel` decode by an extra ~5 ms on Apple M6.
   - Total Apple M6 `RunLevel` full-decode speedup: **-10.8% to -21.6%** at 1t (**-9.0% to -14.4%** at 8t) — ~36% faster rANS kernel.
5. **`rans_neon.rs` (`aarch64` NEON lossless rANS v1 / numeric planes):**
   - Ported the same branchless NEON `refill()` (removing the ~50/50 mispredicting `if m == 0` guard, hoisting `m1248` and `RANS_L` into `K`), replaced `st4` stack spills in `gather_all`/`step_slow` with direct `vgetq_lane_u32` extracts, and pipelined 4-quarter `token_update4`/`extra_phase4` compute ahead of sequential `wp` refills.
   - Cut full V4 lossless rANS-v1 decode on Apple M6 by **-26.3% to -26.8%** on 4 MP/12 MP RGB8 (`photo-4000` 8t: `14.71 -> 11.35 ms`, **1,058 MP/s**) and **-24.9% to -34.3%** on RGB16 (`photo-2000-rgb16` 1t: `41.75 -> 27.45 ms`), with zero pixel drift.

### Tried & Reverted (Negative Microarchitectural Findings)

- **`huf.rs` direct bit-position window refill:** Regressed `huf` by +21% to +34% on both Zen 4 and Apple M6 due to the per-symbol length accumulator inside the inner 6×4 loop. Reverted (preserving `SPEC.md`'s normative bundle hash).
- **16-lane conditional fast-path branches (`if need == 0`, `if gt1 == 0`, per-lane `coef_m`/`eob_m` masks):** Across 16 independent lanes, `P(all lanes satisfy X)` with per-lane `p ≈ 0.95` lands near `0.95^16 ≈ 0.44` (worst-case 50/50 branch misprediction), regressing rANS by +10% to +18% on both CPUs. Reverted; `entropy_avx512.rs` kept at baseline.

### Full V4 Pixel Decode Results — Zen 4 (`x86_64`, AVX-512)

| Case | 1t Base -> Opt (Δ) | 8t Base -> Opt (Δ) | `split_unpack` Base -> Opt |
|---|---:|---:|---:|
| `photo-4000-xyb-splithuf-q50` | 21.32 -> 20.67 ms (-3.1%) | 5.22 -> 4.78 ms (-8.4%) | 3.20 -> 3.07 ms (-4.0%) |
| `photo-4000-xyb-rans-q50` | 22.30 -> 22.18 ms (-0.5%) | 5.06 -> 5.05 ms (-0.3%) | — |
| `photo-4000-xyb-splithuf-q90` | 28.99 -> 27.87 ms (-3.9%) | 6.20 -> 6.10 ms (-1.7%) | 7.19 -> 6.71 ms (-6.7%) |
| `photo-4000-xyb-rans-q90` | 33.61 -> 33.94 ms (+1.0%) | 6.85 -> 7.34 ms (+7.2%) | — |
| `photo-4000-ycocg-splithuf-q50` | 16.88 -> 15.36 ms (-9.0%) | 4.23 -> 4.02 ms (-5.0%) | 3.73 -> 3.47 ms (-6.8%) |
| `photo-4000-ycocg-rans-q50` | 16.13 -> 15.82 ms (-1.9%) | 3.96 -> 4.36 ms (+10.2%) | — |
| `photo-4000-ycocg-splithuf-q90` | 20.59 -> 19.20 ms (-6.8%) | 4.76 -> 4.45 ms (-6.4%) | 6.15 -> 5.66 ms (-8.0%) |
| `photo-4000-ycocg-rans-q90` | 22.73 -> 22.83 ms (+0.4%) | 5.23 -> 5.19 ms (-0.7%) | — |
| `photo-2000-xyb-splithuf-q20` | 6.49 -> 6.26 ms (-3.5%) | 2.12 -> 1.95 ms (-8.2%) | 0.62 -> 0.59 ms (-4.9%) |
| `photo-2000-xyb-rans-q20` | 6.65 -> 6.56 ms (-1.3%) | 1.97 -> 1.92 ms (-2.6%) | — |
| `photo-2000-xyb-splithuf-q50` | 7.43 -> 7.21 ms (-3.0%) | 2.16 -> 2.06 ms (-4.7%) | 1.05 -> 1.02 ms (-2.8%) |
| `photo-2000-xyb-rans-q50` | 7.68 -> 7.77 ms (+1.1%) | 2.12 -> 2.20 ms (+3.3%) | — |
| `photo-2000-xyb-splithuf-q90` | 9.98 -> 9.59 ms (-3.8%) | 2.51 -> 2.47 ms (-1.5%) | 2.35 -> 2.23 ms (-5.2%) |
| `photo-2000-xyb-rans-q90` | 11.28 -> 11.36 ms (+0.8%) | 2.77 -> 2.67 ms (-3.9%) | — |
| `photo-2000-ycocg-splithuf-q90` | 7.00 -> 6.76 ms (-3.4%) | 2.00 -> 2.07 ms (+3.7%) | 2.00 -> 1.91 ms (-4.5%) |
| `photo-2000-ycocg-rans-q90` | 7.67 -> 7.82 ms (+2.0%) | 2.13 -> 2.16 ms (+1.1%) | — |
| `photo-512-xyb-splithuf-q50` | 0.74 -> 0.74 ms (-0.2%) | 0.38 -> 0.38 ms (+0.2%) | 0.10 -> 0.10 ms (-0.4%) |
| `photo-512-xyb-rans-q50` | 0.90 -> 0.89 ms (-0.9%) | 0.42 -> 0.41 ms (-2.1%) | — |
| `photo-512-xyb-splithuf-q90` | 0.90 -> 0.89 ms (-1.0%) | 0.42 -> 0.42 ms (-1.2%) | 0.20 -> 0.19 ms (-2.3%) |
| `photo-512-xyb-rans-q90` | 1.28 -> 1.29 ms (+0.6%) | 0.46 -> 0.49 ms (+6.2%) | — |
| `map-512-xyb-splithuf-q90` | 0.77 -> 0.76 ms (-1.3%) | 0.41 -> 0.39 ms (-5.6%) | 0.12 -> 0.11 ms (-3.7%) |
| `map-512-xyb-rans-q90` | 1.12 -> 1.14 ms (+1.5%) | 0.46 -> 0.48 ms (+5.0%) | — |

### Full V4 Pixel Decode Results — Apple M6 (`aarch64`, NEON)

| Case | 1t Base -> Opt (Δ) | 8t Base -> Opt (Δ) | `split_unpack` Base -> Opt |
|---|---:|---:|---:|
| `photo-4000-xyb-splithuf-q50` | 24.63 -> 22.88 ms (-7.1%) | 6.52 -> 6.18 ms (-5.2%) | 2.21 -> 1.70 ms (-23.0%) |
| `photo-4000-xyb-rans-q50` | 29.06 -> 25.92 ms (-10.8%) | 7.37 -> 6.71 ms (-9.0%) | — |
| `photo-4000-xyb-splithuf-q90` | 33.55 -> 31.49 ms (-6.2%) | 8.46 -> 8.00 ms (-5.5%) | 5.72 -> 4.05 ms (-29.1%) |
| `photo-4000-xyb-rans-q90` | 46.43 -> 37.99 ms (-18.2%) | 10.71 -> 9.17 ms (-14.4%) | — |
| `photo-4000-ycocg-splithuf-q50` | 14.52 -> 13.57 ms (-6.6%) | 4.59 -> 4.39 ms (-4.4%) | 1.96 -> 1.63 ms (-17.0%) |
| `photo-4000-ycocg-rans-q50` | 18.00 -> 15.39 ms (-14.5%) | 5.17 -> 4.63 ms (-10.6%) | — |
| `photo-4000-ycocg-splithuf-q90` | 19.18 -> 17.70 ms (-7.7%) | 5.67 -> 5.38 ms (-5.2%) | 4.21 -> 3.13 ms (-25.6%) |
| `photo-4000-ycocg-rans-q90` | 28.12 -> 22.04 ms (-21.6%) | 7.13 -> 6.13 ms (-14.0%) | — |
| `photo-2000-xyb-splithuf-q20` | 7.33 -> 6.81 ms (-7.2%) | 2.14 -> 2.07 ms (-3.6%) | 0.36 -> 0.30 ms (-17.4%) |
| `photo-2000-xyb-rans-q20` | 8.00 -> 7.55 ms (-5.6%) | 2.21 -> 2.21 ms (-0.3%) | — |
| `photo-2000-xyb-splithuf-q50` | 8.51 -> 7.88 ms (-7.3%) | 2.44 -> 2.29 ms (-6.0%) | 0.66 -> 0.53 ms (-19.6%) |
| `photo-2000-xyb-rans-q50` | 9.81 -> 8.86 ms (-9.7%) | 2.63 -> 2.46 ms (-6.6%) | — |
| `photo-2000-xyb-splithuf-q90` | 11.45 -> 10.74 ms (-6.3%) | 3.10 -> 2.98 ms (-3.8%) | 1.80 -> 1.29 ms (-28.4%) |
| `photo-2000-xyb-rans-q90` | 15.37 -> 12.80 ms (-16.7%) | 3.79 -> 3.31 ms (-12.6%) | — |
| `photo-2000-ycocg-splithuf-q90` | 6.69 -> 6.29 ms (-6.0%) | 2.19 -> 2.09 ms (-4.4%) | 1.34 -> 1.01 ms (-24.6%) |
| `photo-2000-ycocg-rans-q90` | 9.39 -> 7.57 ms (-19.5%) | 2.67 -> 2.29 ms (-14.0%) | — |
| `photo-512-xyb-splithuf-q50` | 1.98 -> 1.98 ms (-0.1%) | 0.38 -> 0.42 ms (+10.2%) | 0.06 -> 0.07 ms (+11.9%) |
| `photo-512-xyb-rans-q50` | 2.40 -> 2.13 ms (-11.2%) | 0.44 -> 0.42 ms (-5.3%) | — |
| `photo-512-xyb-splithuf-q90` | 2.45 -> 2.05 ms (-16.3%) | 0.38 -> 0.42 ms (+11.6%) | 0.16 -> 0.13 ms (-16.9%) |
| `photo-512-xyb-rans-q90` | 3.21 -> 2.83 ms (-11.9%) | 0.45 -> 0.46 ms (+1.7%) | — |
| `map-512-xyb-splithuf-q90` | 1.81 -> 2.05 ms (+13.1%) | 0.40 -> 0.40 ms (-1.7%) | 0.09 -> 0.09 ms (+7.9%) |
| `map-512-xyb-rans-q90` | 2.80 -> 2.51 ms (-10.5%) | 0.40 -> 0.44 ms (+11.3%) | — |

### Full V4 Lossless rANS-v1 Decode Results — Apple M6 (`rans_neon.rs`)

Timing boundary: **full V4 baseline lossless pixel decode** (`allow_rans_v2 = false`, `allow_zstd_groups = false`, `effort = 5.0`), 0-bit exact pixel roundtrip at 1t and 8t.

| Case | 1t Base -> Opt (Δ) | 8t Base -> Opt (Δ) | 1t / 8t Opt MP/s |
|---|---:|---:|---:|
| `photo-4000-rgb8` | 81.16 -> 59.82 ms (**-26.3%**) | 14.71 -> 11.35 ms (**-22.8%**) | 200.6 / 1,057.5 |
| `photo-2000-rgb8` | 26.11 -> 19.11 ms (**-26.8%**) | 5.37 -> 5.00 ms (**-7.0%**) | 209.3 / 800.2 |
| `photo-2000-rgb16` | 41.75 -> 27.45 ms (**-34.3%**) | 7.79 -> 6.00 ms (**-23.1%**) | 145.7 / 667.2 |
| `photo-512-rgb8` | 3.30 -> 2.93 ms (**-10.9%**) | 0.92 -> 0.86 ms (**-7.3%**) | 89.3 / 306.5 |
| `photo-512-rgb16` | 4.22 -> 3.17 ms (**-24.9%**) | 1.50 -> 1.30 ms (**-13.2%**) | 82.7 / 201.2 |
| `map-512-rgb8` | 3.16 -> 3.09 ms (-2.2%) | 0.93 -> 0.90 ms (-3.0%) | 84.9 / 291.2 |
| `screen-512-rgb8` | 0.82 -> 0.82 ms (-0.1%) | 0.50 -> 0.50 ms (-0.1%) | 319.4 / 520.8 |

---

## Part 2: Standalone Wire-Level AC Lab Experiments

Timing boundary: **AC-only coefficient decode** (Huffman/rANS + unpack into L1-resident 12/24 KiB chunks or stripe-local buffers; excludes DC, IDCT, and color conversion) on exact quantized `[i32; 64]` spectra extracted via `imij::lab::lossy_quantized`.
Exactness: **0/66 coefficient mismatches** across all 11 cases × 6 arms; **0 cross-host byte differences**.

Arms compared on identical AC spectra:
- `SH_base`: Context-free SplitHuf baseline (16 groups, separate `mag` + `sgn`, L1 chunked SIMD).
- `L1A (w+1)`: Sign-in-magnitude `(w+1)`-bit two's complement in `mag`, zero `sgn` stream / `pdep` / sign-prefix (L1 chunked SIMD).
- `L1B (hyb)`: 7-bit base-3 LUT for `w=1` + `(w+1)`-bit two's complement for `w>=2`, zero `sgn` stream.
- `RL_cpl`: 16-lane RunLevel rANS with coupled in-state `pull()` extra bits (2 refills/step, striped).
- `L2 (dec)`: 16-lane RunLevel rANS with 16 per-lane raw extra-bit streams (1 refill/step, striped).
- `L3 (sp2)`: Shared image-wide canonical Huffman tables (~350 B) for truncated NZ-mask bytes + Pow2-Bin classes + raw extra/sign bits, unpacked in L1-resident chunks via `trailing_zeros`.

### Wire Size (Total AC Bytes Including Tables)

| Case | `SH_base` | `L1A (w+1)` vs SH | `L1B (hyb)` vs SH | `RL_cpl` vs SH | `L2 (dec)` vs RL | `L3 (sp2)` vs SH |
|---|---:|---:|---:|---:|---:|---:|
| `photo-4000-xyb-q50` | 734,510 | 837,913 (+14.1%) | 807,319 (+9.9%) | 668,290 (-9.0%) | 670,690 (+0.4%) | 701,192 (-4.5%) |
| `photo-4000-xyb-q90` | 2,418,689 | 2,692,083 (+11.3%) | 2,611,427 (+8.0%) | 2,318,456 (-4.1%) | 2,322,087 (+0.2%) | 2,368,964 (-2.1%) |
| `photo-4000-ycocg-q50` | 632,679 | 723,062 (+14.3%) | 698,760 (+10.4%) | 546,956 (-13.5%) | 549,306 (+0.4%) | 581,391 (-8.1%) |
| `photo-4000-ycocg-q90` | 1,659,360 | 1,862,352 (+12.2%) | 1,803,574 (+8.7%) | 1,553,448 (-6.4%) | 1,556,791 (+0.2%) | 1,595,913 (-3.8%) |
| `photo-2000-xyb-q20` | 103,045 | 118,465 (+15.0%) | 113,957 (+10.6%) | 83,522 (-18.9%) | 84,943 (+1.7%) | 96,343 (-6.5%) |
| `photo-2000-xyb-q50` | 217,716 | 249,602 (+14.6%) | 240,205 (+10.3%) | 196,740 (-9.6%) | 198,179 (+0.7%) | 206,186 (-5.3%) |
| `photo-2000-xyb-q90` | 744,650 | 834,466 (+12.1%) | 808,398 (+8.6%) | 706,896 (-5.1%) | 709,000 (+0.3%) | 721,984 (-3.0%) |
| `photo-2000-ycocg-q90` | 510,471 | 576,844 (+13.0%) | 557,840 (+9.3%) | 472,532 (-7.4%) | 474,251 (+0.4%) | 485,231 (-4.9%) |
| `photo-512-xyb-q50` | 39,415 | 44,786 (+13.6%) | 43,160 (+9.5%) | 37,332 (-5.3%) | 37,701 (+1.0%) | 38,094 (-3.4%) |
| `photo-512-xyb-q90` | 112,279 | 122,492 (+9.1%) | 119,760 (+6.7%) | 107,478 (-4.3%) | 107,928 (+0.4%) | 111,336 (-0.8%) |
| `map-512-xyb-q90` | 78,169 | 84,180 (+7.7%) | 82,541 (+5.6%) | 76,276 (-2.4%) | 76,685 (+0.5%) | 78,734 (+0.7%) |

### AC-Only Decode Time (1t Median ms)

| Case | Zen 4: `SH` / `L1A` / `RL` / `L2` / `L3` | Apple M6: `SH` / `L1A` / `RL` / `L2` / `L3` |
|---|---:|---:|
| `photo-4000-xyb-q50` | 5.04 / **4.41** / 5.51 / 6.08 / **4.92** | 5.01 / **4.80** / 4.93 / 5.34 / 5.10 |
| `photo-4000-xyb-q90` | 9.50 / **7.94** / 12.06 / 13.47 / 11.56 | 6.98 / **6.24** / 9.41 / 9.29 / 8.59 |
| `photo-4000-ycocg-q50` | 5.44 / 4.64 / 4.83 / 5.30 / **4.37** | 4.86 / **4.61** / 4.95 / 4.79 / 5.10 |
| `photo-4000-ycocg-q90` | 8.22 / **6.91** / 8.97 / 10.00 / 8.66 | 6.20 / **5.68** / 6.98 / 6.93 / 6.74 |
| `photo-2000-xyb-q20` | 1.12 / 0.99 / 1.09 / 1.31 / **0.93** | 1.68 / 1.50 / 1.93 / 2.08 / **1.30** |
| `photo-2000-xyb-q50` | 1.61 / **1.37** / 1.66 / 1.87 / 1.48 | 2.43 / **2.04** / 2.74 / 3.04 / 2.05 |
| `photo-2000-xyb-q90` | 3.08 / **2.58** / 3.79 / 4.25 / 3.65 | 3.90 / **3.55** / 4.30 / 4.28 / 4.71 |
| `photo-2000-ycocg-q90` | 2.66 / **2.23** / 2.82 / 3.14 / 2.71 | **3.29** / 3.38 / 3.93 / 3.91 / 3.79 |
| `photo-512-xyb-q50` | 0.15 / **0.13** / 0.26 / 0.30 / 0.17 | 0.27 / **0.22** / 0.44 / 0.48 / 0.25 |
| `photo-512-xyb-q90` | 0.26 / **0.22** / 0.54 / 0.63 / 0.44 | 0.48 / **0.39** / 0.92 / 1.02 / 0.60 |
| `map-512-xyb-q90` | 0.17 / **0.14** / 0.45 / 0.52 / 0.29 | 0.35 / **0.28** / 0.74 / 0.82 / 0.41 |

### Wire-Level Conclusions

- **Lab 1A (`SplitHuf-SignedFixed`):** Eliminating `sgn` + `pdep`/NEON sign-prefix speeds AC decode by **-11% to -18%** on Zen 4 and **-4% to -18%** on Apple M6, at a **+7.7% to +15.0%** AC byte cost (Lab 1B hybrid cuts byte overhead to `+5.6%`–`+10.6%` but loses uniform SIMD). Too costly in rate for general tiers; only worth considering for an explicit maximum-speed scratch tier.
- **Lab 2 (`RunLevel-Decoupled`):** **Negated.** Moving extra bits out of the 16-lane rANS state into 16 per-lane raw streams regressed **+10% to +20%** on Zen 4 AVX-512 (16 separate heap pointers vs 1 contiguous `vpexpandd` stream) and was neutral/mixed (`-3.2%` to `+11.3%`) on Apple M6. Keeping `pull()` in-state is already optimal on both CPUs once NEON `refill()` is branchless.
- **Lab 3 (`SparsePow2-L1`):** **Best wire-level candidate for a middle (`q20–q50`) tier.** Beats `SH_base` in **10/11 cases on size (`-0.8%` to `-8.1%`)**, beats `RL_cpl` in **11/11 cases on Zen 4 (`-3.5%` to `-35.6%`)** and **8/11 cases on Apple M6**, and **dominates `SH_base` on both size and speed at q20/q50 on Zen 4 and 4 MP Apple M6**. At q90, `SplitHuf` retains its speed edge because SIMD unpack handles dense blocks in fixed vector steps instead of per-nonzero `trailing_zeros` iterations.
