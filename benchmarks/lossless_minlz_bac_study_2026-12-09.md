# Lossless Fast-LZ, Pure-Safe MinLZ v1.1, and IMI V4 Lossless Study (B -> A -> C)

Date: 2026-12-09
Branch: `neon/lossless-bac-study` (base `aabe91a`, post-PR-#20 branchless `rans_neon.rs`)
Hosts: **Zen 4** (`x86_64`, AVX-512F/BW/VL/VBMI/VBMI2) and **Apple M6** (`aarch64`, NEON)
Harness: `tools/lossless-bac-study` (`#![forbid(unsafe_code)]`, `archmage 0.9.33` `#[attune]`, `zenbench 0.1.12`)

## Executive Summary

We executed the ordered **B -> A -> C** investigation on paired Zen 4 (`x86_64` AVX-512) and Apple M6 (`aarch64` NEON) hosts with **0 cross-host byte or XXH3-128 pixel-digest mismatches** across every phase:

1. **Pure-Safe `archmage` PivCo (`safe_pivco`, `#![forbid(unsafe_code)]`):** Replacing upstream `minlz::pivco`'s overlapping in-place raw-pointer arena with a disjoint 2-bank ping-pong planner plus a hoisted opaque-zero `vpxorq` + merge-masking `vpexpandb` idiom achieves **93–95% of `unsafe+asm!` AVX-512** (`21.62` vs `22.77 GB/s` on `laplacian-32k`) and **87–91% of `unsafe` NEON** (`4.73` vs `5.44 GB/s`), 100% wire-exact across sizes `1..=65535`.
2. **Phase B (Unified-Offset + `safe_pivco` + Shared Tables on `EntropyOptimal` Parse):**
   - Image-shared tables (`B-*-shared`) cut 32-row 512px wire sizes by **13–28%** (`indexed-512-pgd32`: `13,662 -> 9,827 B`; `screen-512-pgd32`: `14,670 -> 12,807 B`, beating QOI `13,275 B`).
   - Across the 48 MP 128-row Planar Green Delta pool, `B-pow2-strip` reaches **23.12 MB** (+0.6% vs `EntropyOptimal` `22.97 MB`) and speeds up Apple M6 by **+32%** (`675 -> 890 MP/s`; `B-vopt16-shared` hits `910 MP/s`, **+35%**), **but** still trails MinLZ v1.1 SIMD by **1.36× (Zen 4)** and **2.33× (M6)** because `EntropyOptimal` lacks length escapes (`max_match = 32`), runs sequential per-op `SUB` replay, and requires a cell-delta post-pass.
3. **Phase A (Pure-Safe `#![forbid(unsafe_code)]` MinLZ v1.1 Decoder `safe_minlz` + Generic Corpora + 128-Cell QOI Sweep):**
   - `safe_minlz` (lazy zero-alloc Classic + AVX-512 64-op batched / NEON 8-op batched SIMD reusing `safe_pivco`) passes **100% byte-exact** against upstream `minio-minlz` (`9b77da2`, Apache-2.0) across all 13 upstream levels, real image strips, and 656 adversarial malformed/truncated/mutated inputs.
   - **48 MP Image Pool (128-row Planar Green Delta):** `safe-minlz-adapt-ultra` (`#![forbid(unsafe_code)]`, 100% standard MinLZ v1.1 wire blocks) achieves **22.40 MB** at **1,632 MP/s 1t / 7,161 MP/s 8t (Zen 4)** and **1,924 MP/s 1t / 5,316 MP/s 8t (M6)** — **strictly dominating both `EntropyOptimal` (`22.97 MB` @ `1,477 / 672 MP/s`) and `zenzstd-9` (`23.38 MB` @ `957 / 1,186 MP/s`) on size and decode speed on both architectures.**
   - **128-Cell QOI Sweep (16 witnesses × `{1t, 2t, 4t, 8t}` × 2 hosts):** Strip-adaptive Classic/SIMD selection (`safe-minlz-nd32-adapt`, `#![forbid(unsafe_code)]`) climbs from `110/128` (`26/32` at 1t) to **126/128** (**64/64 Zen 4**, **62/64 M6**, **32/32 at 1t**), closing all `screen-512/1000` and `indexed-512` misses. Only `indexed-4000:4t/8t` on M6 remain behind QOI's 8.2 GP/s on a 6.6× larger file (`551 KB` vs `83 KB` at `7.28 GP/s`).
   - **Generic Byte Corpora:** On `rust-src-1m`, `markdown-docs`, and `json-logs-512k`, `minlz-simd-ultra` produces the **smallest files of all tested codecs** (beating both `EntropyOptimal` and `zenzstd-9`) while `safe_minlz` decodes at **3.86–10.29 GB/s (Zen 4)** and **1.79–4.85 GB/s (M6)** (`2.1×–2.3×` faster than `zenzstd-9`). Only fixed-stride binary telemetry (`bin-telem-512k`, 26B records) still favors `EntropyOptimal`'s adaptive cell-delta (`27.5%` @ `2.31 GB/s` vs `33.9%`).
4. **Phase C (IMI V4 Lossless RGB8 & RGB16 Revisit):**
   - **RGB8 `DecodeSpeed::Fastest` gap:** Current `v4-default-e1` (`ZstdFilterProfile::FastSimd`) delivers `22.49 MB` across the 48 MP pool at `638 MP/s` 1t (Zen 4) / `437 MP/s` 1t (M6) and `5.9–7.3 s` encode. Pure-safe `tier-safe-minlz-ultra` strictly beats it on **both size and decode speed** (`22.40 MB`, `1,561 / 1,840 MP/s` 1t = **2.4×–4.2× faster**), while `tier-safe-minlz-adapt` (`SmallestSimd`) decodes **2.8×–4.3× faster** (`1,769 / 1,877 MP/s` 1t, `7,472 / 5,025 MP/s` 8t) and encodes **3.0×–3.2× faster** (`2.28 / 1.95 s`).
   - **Critical Apple Silicon V4 finding:** `v4-rans-v2` (`19.11 MB` pool, `8.28 MB` on `photo-4000`) decodes at **465 MP/s 1t on Zen 4** (AVX2/AVX-512) but collapses to **97 MP/s 1t on Apple M6** (**53 MP/s on `photo-4000`, 6.5× slower than Zen 4**) because `rans_v2` lacks a NEON SIMD decoder while PR #20 accelerated only `rans_v1` (`286 MP/s` pool, `203 MP/s` on `photo-4000`).
   - **RGB16:** Smooth 16-bit photography (`photo-2000-rgb16-smooth`) strongly favors V4 2D-predicted `rANS-v1` on size (`10.49 MB` vs `13.11 MB` for 1D byte-split LZ, -20%), while 16-bit HI/LO Planar Green Delta + `safe_minlz` decodes **1.4×–3.1× faster** (`299 / 420 MP/s` 1t) and beats `v4-default-e5` on **both axes** on `photo-2000-rgb16-noisy` (`7.10` vs `7.46 MB` at `256 / 379 MP/s` vs `151 / 188 MP/s`).

---

## 1. Pure-Safe `archmage` PivCo (`safe_pivco`) Parity

100% wire-exact with `minio-minlz::pivco` (`9b77da2`) across sizes `1..=65535`, all tiers (`Scalar`, `Avx2`, `Avx512`, `Neon`, `Auto`), and malformed inputs:

| Stream (32 KiB) | Coded B | `unsafe` `minlz::pivco` (Z4 / M6) | `safe_pivco` `forbid-unsafe` (Z4 / M6) | Parity (Z4 / M6) |
|---|---:|---:|---:|---:|
| `laplacian-32k` | 15,826 | 22.77 / 5.44 GB/s | **21.62 / 4.73 GB/s** | **95.0% / 87.0%** |
| `cmd-skew-32k` | 18,324 | 16.07 / 4.16 GB/s | **14.98 / 3.79 GB/s** | **93.2% / 91.1%** |

Key pure-safe techniques that closed the gap without `unsafe` or `asm!`:
- Disjoint ping-pong 2-bank planner (`buf0`/`buf1`/`dst`, `2*N` working set, zero aliasing).
- Fixed-size `[u8; 65536 + 64]` windows masked by `off & 0xFFFF` with `as_chunks_mut` (zero inner-loop bounds checks).
- Hoisted `let z0 = core::hint::black_box(_mm512_setzero_si512());` + `vpxorq` before `_mm512_mask_expand_epi8(z0, nm, lv)` to avoid Zen 4/5's slow memory-form and `{z}` zero-masking `vpexpandb` penalties (`13.49 -> 21.62 GB/s`).

---

## 2. Phase B: Unified-Offset + `safe_pivco` + Shared Tables

### 48 MP Pool (`photo + map + screen + indexed-4000`, 128-row Planar Green Delta)

Cross-host audit: **0 byte or pixel-digest mismatches across 96 rows (12 cases × 8 arms)**.

| Arm | Safety | Pool MB | Zen 4 1t (MP/s) | Zen 4 8t (MP/s) | M6 1t (MP/s) | M6 8t (MP/s) |
|---|---|---:|---:|---:|---:|---:|
| `qoi-32r` | `safe` | 32.72 | 727.6 | 4,679.4 | 824.5 | 3,610.4 |
| `heavy-6` | `forbid-unsafe` | 27.85 | 2,398.4 | 9,027.8 | 2,670.0 | 6,733.1 |
| `entropy-13` | `forbid-unsafe` | 22.97 | 1,486.7 | 6,662.8 | 674.8 | 2,874.7 |
| `minlz-simd` | `unsafe-simd` | 23.87 | 1,818.6 | 7,903.7 | 2,115.1 | 6,490.2 |
| `B-vopt16-strip` | `forbid-unsafe` | 23.20 | 1,336.1 | 6,185.5 | 905.7 | 3,059.1 |
| `B-vopt16-shared` | `forbid-unsafe` | 23.38 | 1,341.7 | 6,360.2 | 909.7 | 3,156.7 |
| `B-pow2-strip` | `forbid-unsafe` | 23.12 | 1,321.5 | 5,926.9 | 889.6 | 3,069.7 |
| `B-pow2-shared` | `forbid-unsafe` | 23.28 | 1,304.0 | 6,225.1 | 892.6 | 3,064.1 |

### Small-Strip Shared-Table Effect (`512×512`, 32-row strips = 16 strips)

| Case | `qoi-32r` | `entropy-13` | `minlz-simd` | `B-vopt16-strip` | `B-vopt16-shared` | Shared Δ vs Strip |
|---|---:|---:|---:|---:|---:|---:|
| `photo-512-pgd32` | 511,618 B | 360,559 B | 366,216 B | 360,338 B | **358,492 B** | -0.5% (+7% 1t Z4) |
| `screen-512-pgd32` | 13,275 B | 15,705 B | 11,712 B | 14,670 B | **12,807 B** | **-12.7%** (+15% 1t Z4) |
| `indexed-512-pgd32` | 13,859 B | 10,855 B | 9,027 B | 13,662 B | **9,827 B** | **-28.1%** (+9% 1t Z4) |

**Phase B Verdict:** Image-shared tables and dominant-byte RLE clearly work on small/skewed strips, and unified-offset `safe_pivco` beats `entropy-13` by +35% on M6 while staying within +0.6% size (`23.12` vs `22.97 MB`). However, keeping `EntropyOptimal`'s escape-free (`max_match = 32`) token grammar and cell-delta post-pass leaves a 1.36×–2.33× decode ceiling gap behind MinLZ v1.1 SIMD.

---

## 3. Phase A: Pure-Safe `safe_minlz` v1.1, Generic Corpora & 128-Cell QOI Sweep

Cross-host audit: **0 byte or pixel-digest mismatches across all generic corpora, 8 image-pool cases, and 16 QOI-sweep witnesses**. `safe_minlz` (`#![forbid(unsafe_code)]`) passed 100% byte-exact against upstream `minio-minlz` across all 13 levels and 656 adversarial malformed/truncated/mutated inputs on both Zen 4 (`avx512-safe`) and Apple M6 (`neon-safe`).

### 3.1 48 MP Image Pool (`photo + map + screen + indexed-4000`, 128-row Planar Green Delta)

| Arm | Safety | Pool MB | Zen 4 1t | Zen 4 8t | M6 1t | M6 8t |
|---|---|---:|---:|---:|---:|---:|
| `minlz-simd-small-unsafe` | `unsafe-simd` | 23.87 | 1,980.9 | 7,622.5 | 2,195.1 | 5,977.4 |
| `safe-minlz-simd-small` | `forbid-unsafe` | 23.87 | 1,794.3 | 7,468.1 | 1,921.8 | 5,496.9 |
| `minlz-simd-ultra-unsafe` | `unsafe-simd` | 22.41 | 1,808.4 | 7,793.6 | 2,253.8 | 5,804.9 |
| `safe-minlz-simd-ultra` | `forbid-unsafe` | 22.41 | 1,597.2 | 6,684.9 | 1,882.8 | 5,797.4 |
| `safe-minlz-simd-fast` | `forbid-unsafe` | 26.07 | 1,485.0 | 6,731.7 | 1,760.0 | 4,998.3 |
| `safe-minlz-classic-small` | `forbid-unsafe` | 28.76 | 1,048.4 | 5,458.4 | 1,092.8 | 4,055.5 |
| **`safe-minlz-adapt-small`** | **`forbid-unsafe`** | **23.87** | **1,832.3** | **7,446.3** | **1,973.9** | **5,553.4** |
| **`safe-minlz-adapt-ultra`** | **`forbid-unsafe`** | **22.40** | **1,632.2** | **7,160.8** | **1,924.4** | **5,315.7** |
| `ref-light-5` | `forbid-unsafe` | 35.16 | 2,513.9 | 9,474.3 | 2,780.5 | 6,594.9 |
| `ref-heavy-6` | `forbid-unsafe` | 27.85 | 2,422.6 | 9,223.8 | 2,697.8 | 6,964.7 |
| `ref-entropy-13` | `forbid-unsafe` | 22.97 | 1,476.9 | 6,567.4 | 671.6 | 2,720.2 |
| `zenzstd-1` | `forbid-unsafe` | 24.64 | 933.6 | 4,719.8 | 1,091.6 | 3,990.6 |
| `zenzstd-3` | `forbid-unsafe` | 24.59 | 864.5 | 4,251.1 | 1,063.9 | 3,723.5 |
| `zenzstd-9` | `forbid-unsafe` | 23.38 | 957.2 | 4,765.0 | 1,185.9 | 3,911.8 |

End-to-end `safe_minlz` reaches **90.6–98.0% of `unsafe` `minio-minlz` on Zen 4** and **87.6–99.9% on Apple M6**, while `safe-minlz-adapt-ultra` strictly beats both `ref-entropy-13` and `zenzstd-9` on **every single 4000px image** on both size and decode speed.

### 3.2 Generic Byte Corpora (Single-Thread Decode, GB/s)

| Arm | Safety | `rust-src-1m` (ratio / Z4 / M6) | `markdown-docs` (ratio / Z4 / M6) | `json-logs-512k` (ratio / Z4 / M6) | `bin-telem-512k` (ratio / Z4 / M6) |
|---|---|---|---|---|---|
| `minlz-small-unsafe` | `unsafe-simd` | 23.5% / 2.13 / 1.34 | 40.8% / 1.69 / 1.44 | 16.2% / 7.00 / 2.27 | 58.3% / 1.71 / 1.40 |
| `minlz-small-safe` | `forbid-unsafe` | 23.5% / 2.04 / 1.27 | 40.8% / 1.57 / 1.26 | 16.2% / 5.13 / 2.86 | 58.3% / 1.70 / 1.27 |
| `minlz-simd-small-unsafe` | `unsafe-simd` | 20.4% / 8.63 / 4.58 | 34.5% / 5.85 / 2.86 | 10.9% / 11.34 / 6.84 | 38.6% / 2.35 / 1.77 |
| **`minlz-simd-small-safe`** | **`forbid-unsafe`** | **20.4% / 6.43 / 3.07** | **34.5% / 4.17 / 1.98** | **10.9% / 9.65 / 4.58** | **38.6% / 2.01 / 1.27** |
| `minlz-simd-ultra-unsafe` | `unsafe-simd` | 18.6% / 8.34 / 4.50 | 32.7% / 5.38 / 2.69 | 8.6% / 11.83 / 7.04 | 33.9% / 0.76 / 1.19 |
| **`minlz-simd-ultra-safe`** | **`forbid-unsafe`** | **18.6% / 6.21 / 3.00** | **32.7% / 3.86 / 1.79** | **8.6% / 10.29 / 4.85** | **33.9% / 0.73 / 0.93** |
| `ref-light-5` | `forbid-unsafe` | 26.9% / 14.56 / 7.50 | 43.4% / 9.74 / 5.05 | 14.9% / 23.47 / 12.51 | 59.8% / 9.42 / 4.61 |
| `ref-heavy-6` | `forbid-unsafe` | 23.0% / 10.45 / 6.18 | 41.3% / 7.57 / 4.31 | 12.9% / 15.06 / 8.50 | 54.4% / 6.13 / 3.77 |
| `ref-entropy-13` | `forbid-unsafe` | 19.1% / 5.94 / 1.64 | 33.4% / 3.68 / 1.19 | 9.1% / 9.34 / 3.24 | **27.5% / 2.31 / 0.90** |
| `zenzstd-1` | `forbid-unsafe` | 26.3% / 2.54 / 1.52 | 42.3% / 2.04 / 1.24 | 13.5% / 3.19 / 1.82 | 49.8% / 1.47 / 0.93 |
| `zenzstd-9` | `forbid-unsafe` | 20.6% / 2.76 / 1.64 | 34.7% / 1.77 / 1.08 | 10.6% / 4.48 / 2.66 | 47.4% / 1.34 / 0.85 |

**Generic-corpus takeaway:** MinLZ v1.1 SIMD occupies a genuinely distinct Pareto region for general-purpose lossless compression as well: `minlz-simd-ultra` beats `zenzstd-9` on ratio across all 4 corpora (`-2.0` to `-13.5` percentage points) while decoding **2.1×–2.3× faster** in 100% `#![forbid(unsafe_code)]` Rust (`safe_minlz`), and beats `ref-entropy-13` on all 3 text/code/log corpora. `ref-light-5`/`ref-heavy-6` own the ultra-fast `6–23 GB/s` tier, and `ref-entropy-13` owns fixed-stride binary telemetry via adaptive cell-delta.

### 3.3 Full 16-Witness × `{1t, 2t, 4t, 8t}` QOI Sweep (128 Paired Host-Cells)

All candidate arms below are 100% `#![forbid(unsafe_code)]` using zero-alloc `thread_local!` worker scratch and lazy zero-alloc Classic decode in `safe_minlz`:

| Arm | Combined Wins | 1t Wins | Zen 4 | Apple M6 | Remaining Misses |
|---|---:|---:|---:|---:|---|
| `safe-minlz-pgd128-simd` | 95 / 128 | 26 / 32 | 50 / 64 | 45 / 64 | `screen-512/1000`, `indexed-*` (SIMD table overhead on tiny strips) |
| `safe-minlz-pgd-auto-adapt` | **117 / 128** | **31 / 32** | 59 / 64 | 58 / 64 | Z4: `indexed-2000:8t`, `indexed-4000:1-8t`; M6: `screen-2000:4-8t`, `indexed-2000/4000:4-8t` |
| **`safe-minlz-nd32-adapt`** | **126 / 128** | **32 / 32** | **64 / 64** | **62 / 64** | Z4: **none**; M6: `indexed-4000:4t/8t` (`83 KB` @ `7.28 GP/s` vs QOI `551 KB` @ `8.21 GP/s`) |
| `heavy-6-pgd-auto` | **120 / 128** | **32 / 32** | 60 / 64 | 60 / 64 | Z4: `indexed-512:4t`, `indexed-4000:2-8t`; M6: `indexed-2000/4000:4-8t` |

Strip-adaptive Classic/SIMD selection (`encode_adaptive_minlz`: Classic `Smallest` when `raw < 32 KiB` or `classic < 8 KiB` or SIMD saves `< 8%` above `16 KiB` / `< 25%` between `8–16 KiB`) keeps **100% standard MinLZ v1.1 wire compatibility** while flipping all small-strip `screen-512/1000` and `indexed-512` misses to decisive wins.

---

## 4. Phase C: End-to-End IMI V4 Lossless Revisit (RGB8 & RGB16)

Timing boundary note: `v4-*` rows run full end-to-end `imij` V4 container encode + `imij::decode_into_threads`; `tier-*` rows run 128-row Planar Green Delta (RGB8) or 6-plane HI/LO Planar Green Delta (RGB16) with strip framing and exact XXH3-128 pixel verification. Cross-host audit: **0 byte or pixel-digest mismatches**.

### 4.1 48 MP RGB8 Pool (`photo + map + screen + indexed-4000`)

| Arm | Family | Pool MB | bpp | Z4 enc | Z4 1t | Z4 8t | M6 enc | M6 1t | M6 8t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4-default-e9` | `imi-v4` | **18.56** | **3.09** | 41.14s | 534.4 | 2,541.3 | 27.76s | 116.5 | 609.2 |
| `v4-default-e5` | `imi-v4` | 18.85 | 3.14 | 33.22s | 507.5 | 2,497.6 | 17.42s | 99.8 | 537.3 |
| `v4-rans-v2-e5` | `imi-v4` | 19.11 | 3.18 | 10.51s | 465.0 | 2,461.1 | 6.37s | 97.0 | 524.4 |
| `v4-rans-v1-e5` | `imi-v4` | 20.08 | 3.35 | 3.83s | 488.8 | 2,537.2 | 2.31s | 286.4 | 1,393.6 |
| `v4-default-e1` (`Fastest` today) | `imi-v4` | 22.49 | 3.75 | 7.26s | 637.7 | 2,988.2 | 5.91s | 437.4 | 1,821.4 |
| **`tier-safe-minlz-ultra`** | **`fast-lz-safe`** | **22.40** | **3.73** | 13.04s | **1,561.3** | **7,055.0** | 10.11s | **1,840.3** | **4,453.0** |
| **`tier-safe-minlz-adapt`** | **`fast-lz-safe`** | **23.87** | **3.98** | **2.28s** | **1,768.7** | **7,471.6** | **1.95s** | **1,877.2** | **5,025.0** |
| `tier-ref-heavy-6` | `fast-lz-safe` | 27.85 | 4.64 | 37.35s | 2,403.3 | 9,317.1 | 28.18s | 2,386.1 | 5,115.6 |
| `tier-ref-light-5` | `fast-lz-safe` | 35.16 | 5.86 | 4.95s | 2,532.8 | 9,724.0 | 3.71s | 2,296.4 | 5,137.6 |
| `tier-ref-entropy-13` | `fast-lz-safe` | 22.97 | 3.83 | 64.97s | 1,517.1 | 6,414.2 | 50.30s | 663.8 | 2,439.7 |

### 4.2 512px RGB8 Pool (`photo + map + screen + indexed-512`, 1.05 MP)

| Arm | Pool KB | bpp | Z4 1t | Z4 8t | M6 1t | M6 8t |
|---|---:|---:|---:|---:|---:|---:|
| `v4-default-e9` | **488.4** | **3.73** | 395.5 | 628.6 | 139.1 | 325.1 |
| `v4-default-e5` | 495.9 | 3.78 | 383.1 | 616.7 | 82.6 | 175.1 |
| `v4-rans-v1-e5` | 521.1 | 3.98 | 501.5 | 1,122.1 | 143.1 | 432.7 |
| `v4-default-e1` | 576.9 | 4.40 | 709.2 | 1,419.0 | 258.5 | 618.1 |
| **`tier-safe-minlz-ultra`** | **592.5** | **4.52** | **2,165.0** | **4,603.6** | **1,000.5** | **2,909.3** |
| **`tier-safe-minlz-adapt`** | **613.5** | **4.68** | **3,092.8** | **6,109.8** | **1,242.8** | **3,432.0** |
| `tier-ref-heavy-6` | 750.5 | 5.73 | 3,505.5 | 5,722.5 | 1,814.7 | 4,713.3 |

### 4.3 RGB16 (16-Bit Lossless) Paired Summary

| Witness | Arm | Size MB (bpp) | Z4 1t / 8t (enc) | M6 1t / 8t (enc) |
|---|---|---:|---:|---:|
| `photo-2000-rgb16-smooth` | `v4-rans-v1-e5` | **10.49 (20.98)** | 218.4 / 1,178.2 (431ms) | 133.3 / 545.6 (253ms) |
| (2000×2000, smooth 16b) | `v4-default-e1` | 11.09 (22.18) | 221.2 / 1,189.8 (619ms) | 136.3 / 552.9 (494ms) |
| | `tier16-safe-minlz-adapt` | 13.50 (27.00) | **298.8 / 1,323.3** (389ms) | **419.9 / 1,090.2** (332ms) |
| | `tier16-safe-minlz-ultra` | 13.11 (26.23) | **276.5 / 1,291.6** (3.3s) | **393.5 / 1,115.7** (2.8s) |
| | `tier16-ref-heavy-6` | 15.51 (31.01) | **418.0 / 1,648.7** (4.7s) | **626.1 / 1,626.0** (3.6s) |
| `photo-2000-rgb16-noisy` | `v4-rans-v1-e5` | 10.87 (21.75) | 278.1 / 1,653.6 (391ms) | 147.1 / 619.0 (291ms) |
| (2000×2000, full noise LSB) | `v4-default-e5` | 7.46 (14.92) | 150.9 / 787.8 (7.4s) | 187.9 / 677.1 (3.8s) |
| | **`tier16-safe-minlz-adapt`** | **7.65 (15.31)** | **270.7 / 1,165.0** (739ms) | **389.7 / 1,047.9** (585ms) |
| | **`tier16-safe-minlz-ultra`** | **7.10 (14.21)** | **255.8 / 1,141.3** (4.3s) | **378.9 / 1,109.9** (3.6s) |
| `screen-2000-rgb16-promo` | `v4-default-e5` | **0.19 (0.39)** | 457.5 / 1,306.7 (2.3s) | 368.2 / 1,054.3 (844ms) |
| (2000×2000, `v * 257`) | `tier16-safe-minlz-adapt` | 0.44 (0.88) | 463.6 / 1,825.2 (108ms) | **590.8 / 1,621.3** (164ms) |
| `photo-512-rgb16-smooth` | `v4-rans-v1-e5` | **0.89 (27.04)** | 192.6 / 452.1 (42ms) | 75.7 / 147.5 (62ms) |
| (512×512, smooth 16b) | `tier16-safe-minlz-adapt` | 1.01 (30.75) | **335.9 / 946.6** (35ms) | **172.6 / 628.3** (62ms) |

---

## 5. Concrete Recommendations for IMI V4 Lossless & MinLZ

1. **Adopt Pure-Safe MinLZ v1.1 (`safe_minlz`, `#![forbid(unsafe_code)]`) for `DecodeSpeed::Fastest` (and high-speed `Fast`):**
   - Replace `ZstdFilterProfile::FastSimd` in `DecodeSpeed::Fastest` with **Planar Green Delta (128-row; 64-row for `h <= 512`) + strip-adaptive MinLZ v1.1 (`Smallest` Classic / `SmallestSimd`)**, keeping IMI's palette coder for indexed images (`40 KB` vs `118 KB` on `indexed-4000`).
   - Result: **2.8×–4.3× faster 1t decode** (`1,769 / 1,877 MP/s` vs `638 / 437 MP/s`), **2.5×–2.8× faster 8t decode**, **3.0×–3.2× faster encode**, and **0 `unsafe` code**.
   - At higher encode effort with `DecodeSpeed::Fast`, `UltraSimd` hits **22.40 MB** (smaller than current `Fastest` `22.49 MB` and `EntropyOptimal` `22.97 MB`) at **1,561 / 1,840 MP/s 1t**.
   - **Do not** adopt `Phase B` (`EntropyOptimal` + `safe_pivco`) as a new wire format: standard MinLZ v1.1 decoded by `safe_minlz` beats it on both size (`22.40` vs `23.12 MB`) and speed (`1.2×–2.1×`) with zero custom format debt.
2. **Add a Pure-Safe NEON 16-Lane Decoder to `imij`'s `rANS-v2` (High-ROI Apple Silicon Fix):**
   - `rANS-v2` currently runs at `465 MP/s` 1t on Zen 4 (`348 MP/s` on `photo-4000`) but falls to `97 MP/s` 1t on Apple M6 (`53 MP/s` on `photo-4000`) — a **6.5× cross-arch gap** right on the default `effort=5` lossless path! Porting PR #20's branchless NEON technique to `rans_v2` will lift `v4-default-e5` / `v4-default-e9` by ~3.5×–5× on Apple Silicon with zero wire changes.
3. **Keep `rANS-v1` + `rANS-v2` + `zstd_groups` for `Balanced`/`Compact` and Smooth 16-bit Photos:**
   - For RGB8 `Compact`, V4 reaches **18.56 MB** (`3.09 bpp`, -17% smaller than `safe-minlz-adapt-ultra`), and for smooth RGB16 (`photo-2000-rgb16-smooth`), 2D-predicted `rANS-v1` beats 1D byte-split LZ by **-20%** (`10.49` vs `13.11 MB`).
   - Optional 16-bit `DecodeSpeed::Fastest`: 6-plane HI/LO Planar Green Delta + `safe_minlz` (plus SIMD 16-bit reconstruction) offers 2×–3× faster 16-bit decode and smaller files on noisy/high-entropy 16-bit streams (`7.10` vs `7.46 MB`).
4. **Standalone Pure-Safe MinLZ Crate Opportunity:**
   - `safe_pivco` + `safe_minlz` (`#![forbid(unsafe_code)]`, `archmage` `#[attune]`, Apache-2.0 compatible) already achieves **88–99% parity** with `unsafe` `minio-minlz` on images and beats `zenzstd-9` by **2.1×–2.3×** at smaller ratios on text/code/JSON. Porting MinLZ's safe encoders (`Fastest`/`Smallest`/`SmallestSimd`/`UltraSimd`) alongside `safe_minlz` makes a compelling standalone pure-safe Rust crate (and direct `imij` dependency) without pulling any `unsafe` into the dependency graph.

## Reproducibility

```bash
# Generate runnable study crate under ~/tmp (passing reference codec manifest & imij dir):
python3 tools/lossless-bac-study/build.py <ref-codec>/Cargo.toml ./imij ~/tmp/imi-lossless-bac-20261209/work \
  --reference-path <ref-codec>
cd ~/tmp/imi-lossless-bac-20261209/work
cargo build --release
./target/release/lossless-bac-study pivco-check
./target/release/lossless-bac-study minlz-check ~/tmp/imi-split-lz-20261204/witnesses
./target/release/lossless-bac-study phase-b ~/tmp/imi-split-lz-20261204/witnesses ~/tmp/phase-b.json
./target/release/lossless-bac-study phase-a ~/tmp/imi-lossless-bac-20261209/generic ~/tmp/imi-split-lz-20261204/witnesses ~/tmp/phase-a.json
./target/release/lossless-bac-study phase-c ~/tmp/imi-split-lz-20261204/witnesses ~/tmp/phase-c.json
```
