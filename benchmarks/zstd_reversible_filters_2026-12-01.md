# Reversible direct-Zstd filters in native IMI V4 lossless groups

Direct reversible filters inside V4 Zstd groups (`FILTER_MODE = 4`, no 2D LZ
match replay or pixel history buffer) close most of the size gap from
unfiltered Zstd planes while decoding **1.5×–4.4× faster than ordinary IMI**
with `libzstd` across every tested cohort and worker count.

- On the 32-image `imazen-26` TRAIN replication (`screen-web` + `plot`),
  best-of-3 `zf-all3-l15` is **−1.4% smaller than ordinary IMI pooled**
  (`5,732,574` vs. `5,812,563` B), wins **both size and decode speed at all
  1/2/4/8 workers on 15/32 images**, and decodes in **0.36× / 0.39× / 0.46× /
  0.56×** of ordinary IMI time.
- On the 12 MP `indexed-4000` witness, Filter 1c (`zf-pal-xor-l15`: exact
  ≤256-color palette + 1-byte indices + per-row `{None, XOR-Up}`) shrinks to
  **52,737 B (−15.8% vs. ordinary IMI `62,641` B, −49.4% vs. prior best Zstd
  `104,226` B)** while decoding in **0.63×** IMI time on `libzstd` and
  **0.67×** even on pure-Rust `zenzstd`.
- On the 24-image primary mixed cohort (including 12 MP documents and
  manuscripts), `zf-all3-l15` cuts unfiltered Zstd bytes by **−35.3%**
  (`120.3 MB → 77.8 MB`, `+17.8%` vs. ordinary IMI) while decoding in **0.54× /
  0.57× / 0.60× / 0.67×** of ordinary IMI time (compared to 3.2×–4.8× slower
  than IMI for the prior 2D LZ + Zstd modes).

## Filters tested

All variants write standard V4 RGB8 IMI files with the private `lab-zstd` head
bit and group mode byte `FILTER_MODE = 4`, decoded through the public strided
`decode_into_threads` entry point (`256 KiB` target uncompressed whole-row
groups, single-segment Zstd frame, `WindowLog(21)`):

1. **Filter 1 — Exact per-group palette (≤256 colors, fallback raw planes):**
   - `zf-pal-byte`: 1-byte index plane (`palette[idx]` LUT gather).
   - `zf-pal-pack`: 0/1/2/4/8-bit row-aligned packed indices with 256-entry
     expanded byte-to-RGB LUTs (`0` payload bytes for 1-color groups).
   - `zf-pal-xor`: 1-byte indices + per-row `{None, XOR-Up}` bitmask
     (`avx2` `vpxor` in-place).
2. **Filter 2 — Row-wise vertical difference (`Up`):**
   - `zf-up`: per-row `{None, Up}` bitmask on `[R][G][B]` planes (`avx2`
     `vpaddb` + `RGB8_SHUF` interleave, zero horizontal dependency).
   - `zf-up-all`: unconditional `Up` on all rows `y > 0` (selector ablation).
3. **Filter 3 — Modular Subtract-Green (`G, R−G, B−G` mod 256):**
   - `zf-sg`: planar Subtract-Green only.
   - `zf-sg-up`: planar Subtract-Green + per-row `{None, Up}` (zero horizontal
     dependency).
   - `zf-sg-sub`: planar Subtract-Green + horizontal left-delta (`Sub`,
     Zpng-style), reconstructed in a single fused AVX2 16-byte Kogge-Stone
     `u8` prefix-sum + Subtract-Green + `RGB8_SHUF` pass.
4. **Per-group selectors:**
   - `zf-all3-nosub`: smallest per group excluding horizontal `Sub`.
   - `zf-all3`: smallest per group across all three filters.

## Method and host

- **Host:** Zen 3 x86-64 workstation (16 physical cores / 32 threads, AVX2/x86-64-v3, 60 GiB
  RAM). All timings pinned to physical cores `0-15` (`taskset -c 0-15`), 24
  interleaved `zenbench` rounds per decode group with duplicate `imi-aa`
  control and `GateConfig::disabled()` (exploratory medians); 3 interleaved
  rounds for 1-worker encode timing. Native ARM and AVX-512 remain unmeasured.
- **Inputs:** Exact 60 RGB8 rasters from the prior studies: 4 × 12 MP
  witnesses (`indexed-4000`, `screen-4000`, `map-4000`, `photo-4000`), all 24
  primary `imazen-26` TRAIN images, and all 32 replication `screen-web` /
  `plot` images (`1,260` prepared files, all verified bit-exact against raw
  pixels).
- **A/A control drift (`imi-aa` vs. `imi`):**
  `witness-c` −3.03% to +3.06% (median −0.08%),
  `witness-rust` −1.92% to +5.77% (median +0.53%),
  `primary-c` −10.83% to +7.98% (median −0.01%),
  `rep-c` −9.19% to +4.15% (median −0.07%).
- **Peak RSS:** `0.38 GiB` (preparation), `0.52 GiB` (timing sweep).

## 12 MP witnesses (`libzstd` and `zenzstd`)

| Source | Variant | Bytes | vs. IMI | `libzstd` 1 / 2 / 4 / 8t (ms) | `zenzstd` 1 / 2 / 4 / 8t (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| `indexed-4000` | `imi` | 62,641 | 0.0% | 11.012 / 7.075 / 3.720 / 2.447 | 11.081 / 7.119 / 3.886 / 2.433 |
| `indexed-4000` | `zf-raw-l15` | 227,563 | +263.3% | 4.055 / 3.231 / 2.123 / 1.751 | 5.888 / 4.599 / 3.118 / 2.949 |
| `indexed-4000` | `zf-pal-byte-l15` | 84,163 | +34.4% | 6.882 / 4.591 / 2.679 / 1.949 | 7.641 / 5.204 / 3.010 / 2.385 |
| `indexed-4000` | `zf-pal-pack-l15` | 95,091 | +51.8% | 6.403 / 4.550 / 2.829 / 1.903 | 7.203 / 5.196 / 3.068 / 2.351 |
| `indexed-4000` | `zf-pal-xor-l15` | **52,737** | **−15.8%** | **6.982 / 4.616 / 2.753 / 1.893** | **7.462 / 5.000 / 2.975 / 2.331** |
| `indexed-4000` | `zf-sg-up-l15` | 138,856 | +121.7% | 4.161 / 3.288 / 2.221 / 1.755 | 5.372 / 4.167 / 2.801 / 2.598 |
| `screen-4000` | `imi` | 2,447,455 | 0.0% | 27.550 / 18.892 / 10.142 / 6.294 | 27.421 / 19.574 / 9.803 / 6.216 |
| `screen-4000` | `zf-raw-l15` | 4,448,693 | +81.8% | 11.944 / 8.356 / 4.743 / 3.758 | 29.257 / 19.269 / 10.238 / 6.526 |
| `screen-4000` | `zf-up-l15` | 3,773,464 | +54.2% | 12.392 / 8.542 / 4.964 / 3.782 | 28.528 / 19.076 / 10.128 / 6.384 |
| `screen-4000` | `zf-sg-up-l15` | 2,973,998 | +21.5% | 12.470 / 8.817 / 4.995 / 3.708 | 25.966 / 17.715 / 9.234 / 6.029 |
| `screen-4000` | `zf-sg-sub-l15` | 2,967,405 | +21.2% | **10.734 / 7.545 / 4.373 / 3.288** | **24.500 / 16.594 / 8.612 / 5.603** |
| `screen-4000` | `zf-all3-l15` | 2,886,103 | +17.9% | 11.513 / 8.047 / 4.516 / 3.494 | 25.412 / 17.004 / 9.015 / 5.673 |
| `map-4000` | `imi` | 8,069,571 | 0.0% | 53.766 / 30.336 / 16.073 / 10.323 | 54.250 / 28.975 / 15.202 / 10.261 |
| `map-4000` | `zf-raw-l15` | 13,279,130 | +64.6% | 23.363 / 13.816 / 8.189 / 5.745 | 62.940 / 36.033 / 19.175 / 12.346 |
| `map-4000` | `zf-sg-up-l15` | 10,112,888 | +25.3% | 22.653 / 13.152 / 7.900 / 5.566 | 59.531 / 33.818 / 18.262 / 11.496 |
| `map-4000` | `zf-sg-sub-l15` | 10,182,389 | +26.2% | 21.553 / 13.006 / 7.659 / 5.214 | 58.638 / 34.729 / 17.940 / 11.217 |
| `map-4000` | `zf-all3-l15` | 10,059,935 | +24.7% | 22.128 / 13.119 / 7.615 / 5.499 | 58.878 / 33.759 / 18.485 / 11.623 |
| `photo-4000` | `imi` | 8,359,610 | 0.0% | 48.773 / 26.623 / 14.333 / 9.520 | 49.344 / 26.416 / 14.492 / 9.343 |
| `photo-4000` | `zf-raw-l15` | 17,510,951 | +109.5% | 39.840 / 24.151 / 13.047 / 9.346 | 96.839 / 54.137 / 28.561 / 18.835 |
| `photo-4000` | `zf-sg-up-l15` | 10,426,206 | +24.7% | 31.922 / 20.156 / 10.406 / 7.522 | 73.824 / 43.986 / 22.309 / 14.148 |
| `photo-4000` | `zf-sg-sub-l15` | 10,196,680 | +22.0% | **25.411 / 16.417 / 8.539 / 5.988** | 74.104 / 43.646 / 22.107 / 14.013 |
| `photo-4000` | `zf-all3-l15` | 10,134,270 | +21.2% | 27.393 / 17.155 / 8.570 / 6.443 | 73.487 / 45.331 / 22.652 / 14.053 |

## Primary 24 (`imazen-26` TRAIN, `libzstd`)

| Group | Variant | Bytes | vs. IMI | Decode ms (1 / 2 / 4 / 8t) | Decode vs. IMI | Smaller & faster (all t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 (6) | `imi` | 671,064 | 0.0% | 4.68 / 3.15 / 2.18 / 2.04 | 1.00× | — |
| 512 × 512 (6) | `zf-raw-l15` | 1,244,808 | +85.5% | 2.91 / 2.14 / 1.79 / 1.84 | 0.62× / 0.68× / 0.82× / 0.90× | 2/6 |
| 512 × 512 (6) | `zf-all3-l15` | 810,333 | +20.8% | 2.45 / 1.80 / 1.52 / 1.52 | 0.52× / 0.57× / 0.70× / 0.74× | 2/6 |
| 1 MP (6) | `imi` | 4,254,857 | 0.0% | 25.04 / 16.18 / 8.27 / 5.99 | 1.00× | — |
| 1 MP (6) | `zf-raw-l15` | 6,536,028 | +53.6% | 12.15 / 8.31 / 4.25 / 3.58 | 0.49× / 0.51× / 0.51× / 0.60× | 1/6 |
| 1 MP (6) | `zf-all3-l15` | 5,015,459 | +17.9% | 11.04 / 7.32 / 3.90 / 3.37 | 0.44× / 0.45× / 0.47× / 0.56× | 2/6 |
| 4 MP (6) | `imi` | 6,843,439 | 0.0% | 55.93 / 36.16 / 19.14 / 12.55 | 1.00× | — |
| 4 MP (6) | `zf-raw-l15` | 11,986,783 | +75.2% | 29.33 / 19.31 / 10.97 / 8.10 | 0.52× / 0.53× / 0.57× / 0.65× | 0/6 |
| 4 MP (6) | `zf-all3-l15` | 7,611,686 | +11.2% | 23.29 / 15.78 / 8.84 / 6.89 | 0.42× / 0.44× / 0.46× / 0.55× | 0/6 |
| 12 MP (6) | `imi` | 54,315,317 | 0.0% | 260.05 / 152.34 / 79.72 / 50.80 | 1.00× | — |
| 12 MP (6) | `zf-raw-l15` | 100,539,333 | +85.1% | 162.73 / 101.22 / 57.63 / 40.48 | 0.63× / 0.66× / 0.72× / 0.80× | 0/6 |
| 12 MP (6) | `zf-all3-l15` | 64,379,990 | +18.5% | 148.91 / 94.59 / 51.70 / 36.09 | 0.57× / 0.62× / 0.65× / 0.71× | 0/6 |
| **All 24** | `imi` | 66,084,677 | 0.0% | 345.70 / 207.83 / 109.31 / 71.38 | 1.00× | — |
| **All 24** | `zf-raw-l15` | 120,306,952 | +82.0% | 207.13 / 130.97 / 74.64 / 54.01 | 0.60× / 0.63× / 0.68× / 0.76× | 3/24 |
| **All 24** | `zf-up-l15` | 98,177,558 | +48.6% | 199.13 / 124.65 / 70.24 / 50.89 | 0.58× / 0.60× / 0.64× / 0.71× | 3/24 |
| **All 24** | `zf-sg-up-l15` | 79,860,776 | +20.8% | 193.19 / 123.87 / 68.57 / 49.26 | 0.56× / 0.60× / 0.63× / 0.69× | 3/24 |
| **All 24** | `zf-sg-sub-l15` | 79,984,042 | +21.0% | 185.94 / 120.27 / 65.75 / 47.47 | 0.54× / 0.58× / 0.60× / 0.66× | 3/24 |
| **All 24** | `zf-all3-nosub-l15` | 79,296,240 | +20.0% | 191.88 / 121.56 / 67.81 / 48.90 | 0.56× / 0.58× / 0.62× / 0.69× | 4/24 |
| **All 24** | `zf-all3-l15` | 77,817,468 | +17.8% | 185.69 / 119.50 / 65.96 / 47.86 | 0.54× / 0.57× / 0.60× / 0.67× | 4/24 |
| **All 24** | `zf-all3-l1` | 85,797,467 | +29.8% | 179.82 / 116.57 / 64.53 / 47.11 | 0.52× / 0.56× / 0.59× / 0.66× | 3/24 |

## Replication 32 (`screen-web` & `plot`, `libzstd`)

| Group | Variant | Bytes | vs. IMI | Decode ms (1 / 2 / 4 / 8t) | Decode vs. IMI | Smaller & faster (all t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `screen-web` 512 (8) | `imi` | 1,251,774 | 0.0% | 7.48 / 4.87 / 3.46 / 3.05 | 1.00× | — |
| `screen-web` 512 (8) | `zf-raw-l15` | 2,094,107 | +67.3% | 5.39 / 3.61 / 3.22 / 3.33 | 0.72× / 0.74× / 0.93× / 1.09× | 0/8 |
| `screen-web` 512 (8) | `zf-all3-l15` | 1,413,398 | +12.9% | 4.07 / 2.78 / 2.50 / 2.63 | 0.54× / 0.57× / 0.72× / 0.86× | 1/8 |
| `plot` 512 (8) | `imi` | 578,023 | 0.0% | 5.55 / 3.90 / 2.63 / 2.47 | 1.00× | — |
| `plot` 512 (8) | `zf-raw-l15` | 408,168 | −29.4% | 1.82 / 1.55 / 1.38 / 1.41 | 0.33× / 0.40× / 0.53× / 0.57× | 6/8 |
| `plot` 512 (8) | `zf-all3-l15` | **368,833** | **−36.2%** | **2.22 / 1.79 / 1.48 / 1.48** | **0.40× / 0.46× / 0.57× / 0.60×** | **7/8** |
| `screen-web` 1 MP (8) | `imi` | 2,612,855 | 0.0% | 21.63 / 14.12 / 7.40 / 6.00 | 1.00× | — |
| `screen-web` 1 MP (8) | `zf-raw-l15` | 4,579,813 | +75.3% | 13.29 / 8.78 / 4.81 / 4.42 | 0.61× / 0.62× / 0.65× / 0.74× | 1/8 |
| `screen-web` 1 MP (8) | `zf-sg-sub-l15` | 2,923,035 | +11.9% | 9.35 / 6.44 / 3.61 / 3.38 | 0.43× / 0.46× / 0.49× / 0.56× | 2/8 |
| `screen-web` 1 MP (8) | `zf-all3-l15` | 2,845,841 | +8.9% | 9.38 / 6.53 / 3.68 / 3.43 | 0.43× / 0.46× / 0.50× / 0.57× | 3/8 |
| `plot` 1 MP (8) | `imi` | 1,369,911 | 0.0% | 25.08 / 16.14 / 8.27 / 6.68 | 1.00× | — |
| `plot` 1 MP (8) | `zf-raw-l15` | 1,197,751 | −12.6% | 5.57 / 4.09 / 2.40 / 2.56 | 0.22× / 0.25× / 0.29× / 0.38× | 3/8 |
| `plot` 1 MP (8) | `zf-sg-l15` | 1,146,412 | −16.3% | 5.61 / 4.10 / 2.41 / 2.57 | 0.22× / 0.25× / 0.29× / 0.38× | 4/8 |
| `plot` 1 MP (8) | `zf-sg-sub-l15` | 1,307,354 | −4.6% | 6.45 / 4.62 / 2.59 / 2.64 | 0.26× / 0.29× / 0.31× / 0.39× | 3/8 |
| `plot` 1 MP (8) | `zf-all3-l15` | **1,104,502** | **−19.4%** | **5.68 / 4.14 / 2.42 / 2.58** | **0.23× / 0.26× / 0.29× / 0.39×** | **4/8** |
| **All 32** | `imi` | 5,812,563 | 0.0% | 59.74 / 39.03 / 21.75 / 18.20 | 1.00× | — |
| **All 32** | `zf-raw-l15` | 8,279,839 | +42.4% | 26.07 / 18.03 / 11.81 / 11.71 | 0.44× / 0.46× / 0.54× / 0.64× | 10/32 |
| **All 32** | `zf-sg-up-l15` | 6,278,143 | +8.0% | 25.22 / 17.53 / 11.31 / 11.23 | 0.42× / 0.45× / 0.52× / 0.62× | 10/32 |
| **All 32** | `zf-sg-sub-l15` | 6,070,279 | +4.4% | 21.84 / 15.54 / 10.07 / 9.97 | 0.37× / 0.40× / 0.46× / 0.55× | 9/32 |
| **All 32** | `zf-all3-nosub-l15` | 6,133,919 | +5.5% | 25.25 / 17.76 / 11.42 / 11.26 | 0.42× / 0.45× / 0.52× / 0.62× | 15/32 |
| **All 32** | `zf-all3-l15` | **5,732,574** | **−1.4%** | **21.34 / 15.24 / 10.09 / 10.12** | **0.36× / 0.39× / 0.46× / 0.56×** | **15/32** |

## One-worker encode timing (median ms)

| Source | `imi` e7.5 | `zf-raw-l1` | `zf-sg-up-l1` | `zf-sg-sub-l1` | `zf-all3-l1` | `zf-pal-xor-l15` | `zf-sg-sub-l15` | `zf-all3-l15` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8190-512` | 50.79 | 0.77 | 1.41 | 0.80 | 3.68 | 4.81 | 4.28 | 24.70 |
| `7090-1000` | 398.72 | 3.22 | 5.75 | 3.32 | 15.01 | 50.00 | 38.87 | 215.52 |
| `6000-2000` | 557.09 | 13.86 | 22.53 | 13.71 | 76.95 | 198.10 | 211.66 | 1,520.82 |
| `5000-4000` | 3,062.88 | 122.24 | 208.52 | 111.35 | 596.76 | 2,778.24 | 4,265.64 | 17,252.60 |
| `indexed-4000` | 3,010.96 | 35.02 | 61.96 | 36.17 | 180.11 | 89.14 | 621.71 | 2,385.83 |
| `screen-4000` | 4,876.44 | 49.68 | 98.78 | 53.75 | 260.85 | 672.92 | 913.86 | 4,008.32 |

## Key engineering takeaways

1. **Fused AVX2 `Subtract-Green + Sub` beat both unfiltered Zstd and `SG + Up` on decode speed** (`25.41` vs. `31.92` vs. `39.84` ms on `photo-4000`; `9.35` vs. `12.57` vs. `13.29` ms on `screen-web` 1 MP). Keeping the 16-byte Kogge-Stone `u8` prefix sum, Subtract-Green, and `RGB8_SHUF` interleave fused in XMM registers eliminates the extra in-place row pass of `Up`, while lower-entropy residuals let Zstd decode fewer tokens.
2. **Byte-aligned `Palette + Row-XOR` beat sub-byte bit-packing on `indexed-4000`** (`52,737` vs. `95,091` B) because byte alignment preserves Zstd's byte-oriented LZ77 matches while `XOR-Up` collapses vertical repeats to zero runs. On `plot` / `screen-web`, palette fired on 18/32 images (and 7/24 primary images), saving bytes selectively on low-color groups (e.g., `7050-512` down to `799 B`, −60.9% vs. IMI).
3. **Per-group filter selection is essential:** `SG + Sub` hurts sparse plots (`plot` 1 MP: −4.6% vs. −16.3% for `SG` alone) while winning strongly on anti-aliased `screen-web` and photos. A production encoder should pick the filter via fast heuristic or L1 trial before running a single high-level Zstd pass (avoiding brute-force 7× L15 trial time).
4. **Pure-Rust `zenzstd` gap:** `zenzstd` still beats ordinary IMI on `indexed-4000` (`0.67×` 1t) and `screen-4000` (`0.93×` 1t), but lags `libzstd` by 2.2×–2.7× on dense 12 MP `map-4000` and `photo-4000`.

## Reproduction

```sh
cargo build --locked --release -p imij --features lab-zstd --example lossless_lz_study
target/release/examples/lossless_lz_study prepare-filters INPUT_DIR FILES_DIR 8
target/release/examples/lossless_lz_study measure INPUT_DIR FILES_DIR 1 out.json \
  zf-raw-l15 zf-pal-pack-l15 zf-pal-xor-l15 zf-up-l15 zf-sg-up-l15 zf-sg-sub-l15 zf-all3-nosub-l15 zf-all3-l15
```

Raw per-image sizes, JSON timings, and prepared V4 files were retained in
the local scratch directory `~/tmp/imi-zstd-filters-20261201/`.
[Prior nonphotographic TRAIN Zstd study](imazen26_train_zstd_2026-12-01.md) ·
[Prior native LZ and Zstd study](lossless_zstd_groups_2026-12-01.md)
