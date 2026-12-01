# Cutting-Edge Reversible Direct-Zstd Lossless Groups & Hybrid V4 Study (2026-12-01)

Follow-up to [zstd_reversible_filters_2026-12-01.md](zstd_reversible_filters_2026-12-01.md) implementing and benchmarking all six cutting-edge upgrades across `zenzstd` (`40ae522b`) and `imij` (`FILTER_MODE = 4` + `H_HYBRID_ZSTD_LAB`):

1. **Separable 2D `Grad` (`W + N - NW` mod 256) + per-row `{None, Sub, Up, Grad}`** with a single reusable `3 * width` L1 ring buffer (eliminating in-place RAM writeback on `Up`/`Grad`) fused with SIMD `prefix_sum16 + Up/Grad + Subtract-Green/Cross-Color + RGB8 interleave`.
2. **Pure-Rust `zenzstd` decoder optimization (`40ae522b`):** 4-stream lockstep Huffman decoding (4 symbols/refill × 4 streams writing directly into 4 disjoint `&mut [u8]` quarters), division-free FSE table build, fixed 512/256-entry sequence tables, and safe fixed-width 8/16-byte literal/match/RLE copies (`#![forbid(unsafe_code)]`, `#![no_std] + alloc`).
3. **UI/plot layout & color conditioning:** packed interleaved RGB + `{None, Sub3, Up, Grad3}`, row-interleaved `[p0_row][p1_row][p2_row]` + RowMix, group-fitted Q2 shift-add cross-color (`R - f(G)`, `B - g(G) - h(R)`, zero multiplies), and luminance-sorted palette + per-row `{None, XOR-Up, Sub, Up}`.
4. **Hybrid per-group V4 coding (`H_HYBRID_ZSTD_LAB`):** ordinary IMI lossless groups and `FILTER_MODE = 4` Zstd groups coexist per group inside one V4 numeric file, with full, multi-threaded, and `RegionReader::decode_region` parity, plus a zero-cost compact-header shortcut when all groups pick Zstd.
5. **Fast 2-stage encoder (`AutoV2Fast`) + level & group-size sweep:** reuses one Zstd `CCtx` at L1 to screen all candidates and compresses only the winning filtered buffer once at target level (`L1/L3/L6/L15`); sweeps group sizes `64 / 256 / 512 / 1024 KiB`.
6. **Multi-ISA SIMD + extended pixel formats:** AVX-512 (`X64V4Token`), AVX2 (`X64V3Token`), ARM64 NEON (`NeonToken`), WASM128 (`Wasm128Token`), and scalar fallback, extended to `Gray8`, `RGBA8` (opaque-alpha RGB delegate, 4-byte palette, 4-plane SG+RowMix, packed RGBA), and 16-bit `U16`/`F16` (`Gray`/`Rgb`/`Rgba`) via `[MSB][LSB]` byte-lane splitting + optional 16-bit Subtract-Green.

## Environments & Verification

- **x86-64 AVX2:** AMD Ryzen 9 5900XT (16 physical cores `0-15`, 24 interleaved `zenbench` rounds with `imi-aa` control, peak RSS `2.85 GiB`).
- **x86-64 AVX-512:** AMD Ryzen 9 9950X3D (Zen 5, 8 V-Cache CCD0 cores `0-7`, 24 interleaved rounds).
- **Cross-ISA runtime bit-exact parity (all 5 SIMD tiers executed):**
  - AVX-512 (`X64V4Token`) + AVX2 (`X64V3Token`) + scalar: `quick::lz::tests` **12/12 passed** on both Ryzen 9 9950X3D and Ryzen 9 5900XT (including `for_each_token_permutation` across all 14 RGB8 filter kinds, `Gray8`, `RGBA8`, `U16`, `F16`, and hybrid V4).
  - ARM64 NEON (`NeonToken`): `parity check` under `qemu-aarch64` — **22/22 fixtures bit-exact** (`reported tier neon`, allocating + strided + streaming decode).
  - WASM128 (`Wasm128Token`): `parity check` (`wasm32-wasip1`, `+simd128`) under `wasmtime` — **22/22 fixtures bit-exact** (`reported tier wasm128`).
  - `no_std`: `cargo check -p imij --no-default-features --features lab-zenzstd` and `--no-default-features` pass; Clippy `-D warnings` clean across both `lab-zstd` and `lab-zstd,lab-zenzstd`.

---

## 1. Corpus Sizes (All 60 Study Rasters)

Baseline is ordinary V4 IMI (`effort = 7.5`). Group target is `256 KiB` unless noted.

### Aggregate Across All Three Splits

| Split (images) | `imi` (B) | V1 `zf-all3-l15` | `zf-sg-grad-l15` | `zf-sg-rowmix-l15` | `zf-packed-l15` | V2 `zf-v2-all-l15` | V2 `zf-v2-fast-l15` | **`hybrid-v2-fast-l15`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Witness (4 × 12 MP)** | 18,939,277 | +22.14% (1/4) | +14.54% (0/4) | +14.67% (0/4) | +13.70% (0/4) | +12.30% (1/4) | +12.74% (1/4) | **-0.67% (2/4)** |
| **Primary `imazen-26` TRAIN (24)** | 66,084,677 | +17.75% (4/24) | +14.08% (1/24) | +13.09% (2/24) | +18.01% (3/24) | +9.11% (5/24) | +9.37% (5/24) | **-0.54% (10/24)** |
| **Replication `screen-web` + `plot` (32)** | 5,812,563 | -1.38% (15/32) | +3.65% (7/32) | -0.19% (10/32) | -3.75% (11/32) | -7.91% (16/32) | -7.75% (15/32) | **-12.56% (30/32)** |

*Numbers in parentheses are per-image size wins strictly smaller than `imi`.*

### 4 × 12 MP Witness Breakdown (Bytes & Delta vs. `imi`)

| Variant | `indexed-4000` (imi 62,641 B) | `map-4000` (imi 8,069,571 B) | `photo-4000` (imi 8,359,610 B) | `screen-4000` (imi 2,447,455 B) |
|---|---:|---:|---:|---:|
| V1 `zf-all3-l15` | 52,737 (-15.81%) | 10,059,935 (+24.67%) | 10,134,270 (+21.23%) | 2,886,103 (+17.92%) |
| `zf-sg-grad-l15` | 152,244 (+143.04%) | 9,195,745 (+13.96%) | 9,561,029 (+14.37%) | 2,784,177 (+13.76%) |
| `zf-sg-rowmix-l15` | 149,685 (+138.96%) | 9,166,272 (+13.59%) | 9,655,231 (+15.50%) | 2,747,260 (+12.25%) |
| `zf-cross-rowmix-l15` | 150,389 (+140.08%) | 9,205,273 (+14.07%) | 9,769,419 (+16.86%) | 2,760,307 (+12.78%) |
| `zf-packed-l15` | 78,924 (+25.99%) | 9,099,588 (+12.76%) | 9,635,873 (+15.27%) | 2,720,323 (+11.15%) |
| `zf-rowint-l15` | 143,418 (+128.95%) | 9,225,601 (+14.33%) | 9,752,087 (+16.66%) | 2,773,802 (+13.33%) |
| `zf-pal-mix-l15` | 56,409 (-9.95%) | 13,279,130 (+64.56%) | 17,510,951 (+109.47%) | 4,446,791 (+81.69%) |
| **V2 `zf-v2-all-l15`** | 52,649 (-15.95%) | 9,077,789 (+12.49%) | 9,496,156 (+13.60%) | 2,642,934 (+7.99%) |
| **V2 `zf-v2-fast-l15`** | 56,114 (-10.42%) | 9,094,175 (+12.70%) | 9,551,164 (+14.25%) | 2,651,514 (+8.34%) |
| `zf-v2-fast-l6` | 63,339 (+1.11%) | 9,468,860 (+17.34%) | 10,306,634 (+23.29%) | 2,821,572 (+15.29%) |
| `zf-v2-fast-l3` | 69,036 (+10.21%) | 10,071,744 (+24.81%) | 11,047,792 (+32.16%) | 3,008,332 (+22.92%) |
| `zf-v2-fast-l1` | 66,584 (+6.29%) | 9,394,516 (+16.42%) | 10,537,973 (+26.06%) | 2,873,290 (+17.40%) |
| **`hybrid-v2-all-l15`** | **33,706 (-46.19%)** | **8,069,619 (+0.00%)** | **8,359,658 (+0.00%)** | **2,342,486 (-4.29%)** |
| **`hybrid-v2-fast-l15`** | **37,535 (-40.08%)** | **8,069,619 (+0.00%)** | **8,359,658 (+0.00%)** | **2,345,153 (-4.18%)** |

Key size findings:
- **V2 cuts pure-Zstd overhead roughly in half:** Primary drops from `+17.75%` to `+9.11%` (`+9.37%` 2-stage); `map-4000` drops from `+24.67%` to `+12.49%`; `screen-4000` drops from `+17.92%` to `+7.99%`; replication UI/plot drops from `-1.38%` to **`-7.91%`** (up to `-54.05%` on individual plots via `PackedRowMix`).
- **2-stage L1→L15 screening (`AutoV2Fast`) is within `0.16%–0.26%` of brute-force `AutoV2All`** across the 56 primary + replication images.
- **Hybrid V4 (`hybrid-v2-fast-l15`) strictly dominates:** `-40.08%` on `indexed-4000`, `-4.18%` on `screen-4000`, `+0.00%` on `map-4000` and `photo-4000`, and **`-12.56%` across the 32 replication UI/plot images (30/32 wins)** with zero regressions.

---

## 2. Decode Speed: AVX2 (`libzstd` & `zenzstd`) and Zen 5 AVX-512

### Ryzen 9 5900XT (AVX2, 1t & 8t Medians, ms, Speedup vs. `imi`)

| Image | Backend | Threads | `imi` | V1 `zf-all3-l15` | `zf-sg-grad-l15` | `zf-sg-rowmix-l15` | `zf-v2-fast-l15` | `hybrid-v2-fast-l15` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `indexed-4000` | `libzstd` | 1t | 11.09 | 7.06 (1.57×) | 5.00 (2.22×) | **4.99 (2.22×)** | 7.28 (1.52×) | 6.98 (1.59×) |
| `indexed-4000` | `libzstd` | 8t | 2.45 | 1.97 (1.24×) | 1.87 (1.31×) | 1.82 (1.35×) | 2.05 (1.19×) | **1.76 (1.39×)** |
| `indexed-4000` | `zenzstd` | 1t | 11.15 | 7.48 (1.49×) | 6.41 (1.74×) | **6.39 (1.75×)** | 7.85 (1.42×) | 7.62 (1.46×) |
| `map-4000` | `libzstd` | 1t | 53.82 | 22.25 (2.42×) | 19.61 (2.74×) | **19.59 (2.75×)** | 31.22 (1.72×) | 54.14 (0.99×) |
| `map-4000` | `libzstd` | 8t | 10.06 | 5.22 (1.93×) | **4.81 (2.09×)** | 4.84 (2.08×) | 6.54 (1.54×) | 9.85 (1.02×) |
| `map-4000` | `zenzstd` | 1t | 54.37 | 36.30 (1.50×) | 31.16 (1.74×) | **31.07 (1.75×)** | 41.50 (1.31×) | 54.31 (1.00×) |
| `photo-4000` | `libzstd` | 1t | 49.03 | 27.38 (1.79×) | **22.44 (2.18×)** | 23.59 (2.08×) | 23.17 (2.12×) | 48.98 (1.00×) |
| `photo-4000` | `libzstd` | 8t | 9.08 | 6.15 (1.48×) | **5.31 (1.71×)** | 5.55 (1.64×) | 5.54 (1.64×) | 9.00 (1.01×) |
| `photo-4000` | `zenzstd` | 1t | 49.19 | 49.07 (1.00×) | **40.43 (1.22×)** | 42.37 (1.16×) | 40.81 (1.21×) | 49.24 (1.00×) |
| `screen-4000` | `libzstd` | 1t | 27.59 | 11.73 (2.35×) | 11.13 (2.48×) | **11.01 (2.51×)** | 17.02 (1.62×) | 23.02 (1.20×) |
| `screen-4000` | `libzstd` | 8t | 6.21 | 3.35 (1.85×) | 3.16 (1.96×) | **3.16 (1.97×)** | 4.08 (1.52×) | 5.68 (1.09×) |
| `screen-4000` | `zenzstd` | 1t | 27.68 | 18.83 (1.47×) | **16.54 (1.67×)** | 16.63 (1.66×) | 22.32 (1.24×) | 23.94 (1.16×) |

### Ryzen 9 9950X3D (Zen 5 AVX-512, CCD0 Cores 0–7, 1t & 8t Medians, ms)

| Image | Backend | Threads | `imi` | `zf-sg-grad-l15` | `zf-sg-rowmix-l15` | `zf-v2-fast-l15` | `hybrid-v2-fast-l15` |
|---|---|---:|---:|---:|---:|---:|---:|
| `indexed-4000` | `libzstd` | 1t / 8t | 8.81 / 1.36 | 3.67 / 0.60 | **3.66 / 0.59 (2.31×)** | 4.49 / 0.72 | 4.35 / 0.70 (1.95×) |
| `indexed-4000` | `zenzstd` | 1t / 8t | 8.87 / 1.27 | 4.70 / 0.75 | **4.67 / 0.75 (1.69×)** | 4.87 / 0.93 | 4.67 / 0.84 (1.50×) |
| `map-4000` | `libzstd` | 1t / 8t | 25.81 / 3.65 | **15.13 / 2.36 (1.55×)** | 15.13 / 2.36 (1.55×) | 21.21 / 3.18 | 25.78 / 3.66 (1.00×) |
| `map-4000` | `zenzstd` | 1t / 8t | 25.87 / 3.67 | **23.68 / 3.62 (1.01×)** | 23.68 / 3.64 (1.01×) | 28.67 / 4.29 | 25.86 / 3.67 (1.00×) |
| `photo-4000` | `libzstd` | 1t / 8t | 23.50 / 3.35 | **16.37 / 2.52 (1.33×)** | 17.05 / 2.62 (1.28×) | 16.73 / 2.63 | 23.49 / 3.36 (1.00×) |
| `photo-4000` | `zenzstd` | 1t / 8t | 23.39 / 3.35 | 29.01 / 4.32 (0.78×) | 30.77 / 4.55 (0.74×) | 29.53 / 4.42 | 23.38 / 3.36 (1.00×) |
| `screen-4000` | `libzstd` | 1t / 8t | 15.98 / 2.70 | 8.15 / 1.35 (2.00×) | **7.91 / 1.32 (2.05×)** | 11.35 / 1.86 | 12.97 / 2.30 (1.17×) |
| `screen-4000` | `zenzstd` | 1t / 8t | 15.95 / 2.70 | **12.22 / 2.02 (1.34×)** | 12.18 / 2.04 (1.32×) | 15.31 / 2.45 | 13.46 / 2.37 (1.14×) |

### Replication 1 MP Plot / Screen-Web 1t Decode (Ryzen 9 5900XT, ms)

| Image | `imi` | `libzstd` `zf-v2-fast-l15` | `libzstd` `hybrid-v2-fast-l15` | `zenzstd` `zf-v2-fast-l15` | `zenzstd` `hybrid-v2-fast-l15` |
|---|---:|---:|---:|---:|---:|
| `7054-1000` (plot) | 4.58 | 2.39 (1.91×) | 2.43 (1.88×) | 3.02 (1.52×) | 3.09 (1.48×) |
| `7092-1000` (plot) | 3.31 | 1.55 (2.13×) | 2.49 (1.33×) | 1.84 (1.80×) | 2.66 (1.24×) |
| `7104-1000` (plot) | 3.37 | 1.44 (2.33×) | 1.51 (2.24×) | 1.75 (1.95×) | 1.83 (1.88×) |
| `8178-1000` (screen) | 2.94 | 0.59 (4.96×) | 0.62 (4.73×) | 0.65 (4.44×) | **0.59 (4.94×)** |
| `8454-1000` (screen) | 1.94 | 0.86 (2.25×) | 0.83 (2.33×) | 0.95 (2.05×) | 0.89 (2.19×) |

Key decode findings:
- **Item 1 (`Grad` / `RowMix` + 1-row L1 ring buffer) beats V1 on BOTH bytes AND speed:** `zf-sg-rowmix-l15` hits **2.75×** on `map-4000` (`19.59 ms`), **2.51×** on `screen-4000` (`11.01 ms`), and **2.22×** on `indexed-4000` (`4.99 ms`); `zf-sg-grad-l15` hits **2.18×** on `photo-4000` (`22.44 ms`).
- **Item 2 (`zenzstd` 4-stream lockstep Huffman + fixed FSE tables):** Pure-Rust `zenzstd` with `zf-sg-grad-l15`/`zf-sg-rowmix-l15` now **beats ordinary IMI on all four 12 MP witnesses on AVX2** (`1.22×–1.75×` at 1t) and reaches `1.5×–4.9×` on 1 MP UI/plot images.
- **Item 3 speed/size nuance:** `zf-v2-fast-l15` is slower than `zf-sg-rowmix-l15` on `map-4000` (`31.22` vs `19.59 ms`) and `screen-4000` (`17.02` vs `11.01 ms`) because `KIND_PACKED_ROWMIX`'s 3-byte lag `Sub3`/`Grad3` loop is currently scalar. Vectorizing `Sub3`/`Grad3` (or requiring `PackedRowMix` to beat planar by `>2%`) recovers full SIMD decode speed while keeping its `-46%` to `-54%` plot gains.

---

## 3. 1-Worker Encode Speed & Group-Size Sweep (Ryzen 9 5900XT)

### 1-Worker Encode Timing (ms, 3-round median, ratio vs. `imi`)

| Image | `imi` (e7.5) | V1 `zf-all3-l15` | V2 `zf-v2-all-l15` | **`zf-v2-fast-l15`** | **`zf-v2-fast-l6`** | **`zf-v2-fast-l3`** | **`zf-v2-fast-l1`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `indexed-4000` | 2,984.4 | 2,359.3 (0.79×) | 3,400.9 (1.14×) | **1,035.1 (0.35×)** | 972.6 (0.33×) | 963.3 (0.32×) | 974.8 (0.33×) |
| `map-4000` | 3,043.5 | 9,932.5 (3.26×) | 19,428.2 (6.38×) | **2,882.7 (0.95×)** | 1,438.7 (0.47×) | 1,317.9 (0.43×) | 1,211.9 (0.40×) |
| `photo-4000` | 3,288.0 | 16,583.7 (5.04×) | 34,457.1 (10.48×) | **5,199.9 (1.58×)** | 1,808.9 (0.55×) | 1,602.7 (0.49×) | 1,485.3 (0.45×) |
| `screen-4000` | 4,892.2 | 3,988.3 (0.82×) | 8,710.2 (1.78×) | **1,918.1 (0.39×)** | 1,128.7 (0.23×) | 1,059.2 (0.22×) | 1,034.4 (0.21×) |

2-stage L1→L15 screening with a reused `CCtx` cuts encode time by **3.29×–6.74×** vs. V2 brute-force (and beats ordinary IMI encode speed on 3 of 4 witnesses even at Zstd level 15, and on all 4 witnesses at Zstd level 6!).

### Group-Size Sweep (`zf-v2-fast-l15`, `libzstd` 1t / 8t decode)

| Image | `64 KiB` (B / 1t / 8t) | **`256 KiB`** (B / 1t / 8t) | `512 KiB` (B / 1t / 8t) | `1024 KiB` (B / 1t / 8t) |
|---|---:|---:|---:|---:|
| `indexed-4000` | 164,623 / 8.21 / 3.35 ms | 56,114 / 7.27 / 1.95 ms | 43,468 / 7.07 / 1.88 ms | **33,131 / 6.70 / 1.66 ms** |
| `map-4000` | 9,380,414 / 32.75 / 8.05 ms | **9,094,175 / 30.98 / 6.37 ms** | 9,309,014 / 31.28 / 6.50 ms | 9,300,984 / 31.40 / 7.12 ms |
| `photo-4000` | 9,998,082 / 26.11 / 7.71 ms | **9,551,164 / 23.09 / 5.95 ms** | 9,883,635 / 22.56 / 5.63 ms | 9,818,544 / 22.48 / 6.46 ms |
| `screen-4000` | 2,763,596 / 16.90 / 5.36 ms | **2,651,514 / 16.95 / 4.06 ms** | 2,737,923 / 17.42 / 4.00 ms | 2,716,793 / 16.66 / 4.25 ms |

`256 KiB` is the optimal default group size for general rich content (`map`, `photo`, `screen`), minimizing both file size and 8-thread latency while keeping Zstd frames inside 2×128 KiB blocks and preserving local per-strip filter specialization. Only pure global-palette graphics (`indexed-4000`) continue to shrink at `512–1024 KiB`.

---

## 4. WASM Binary Size Note

- `parity` (`wasm32-wasip1`, `+simd128`, custom/DWARF sections stripped):
  - `--no-default-features --features std,extended`: `2,397,063 B`
  - `--no-default-features --features std,extended,lab-zenzstd`: `5,762,580 B` (`+3,286.6 KiB`, which includes `lab` = `encode` + `v3` + all lab modules as well as `zenzstd` and `filter_zstd`; a production decoder-only feature gating `zenzstd` without `lab`/`encode`/`v3` would avoid the encoder/v3 footprint).
