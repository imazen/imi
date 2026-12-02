# V3 Reversible Zstd Filters & Hybrid V4: WebP Lossless & PNG Parity Study (2026-12-02)

Follow-up to [`zstd_cutting_edge_2026-12-01.md`](zstd_cutting_edge_2026-12-01.md) implementing and measuring the four V3 upgrades aimed at closing the remaining size and decode-speed gaps against `cwebp 1.5.0 -lossless -z 9` and `oxipng 10.2.0 -o 6 --strip safe` across all 60 RGB8 study images (`4 × 12 MP` witnesses, `24` primary `imazen-26` TRAIN images, and `32` replication `screen-web`/`plot` images).

## 1. What V3 Adds (`#![forbid(unsafe_code)]`, `#![no_std] + alloc`)

1. **Whole-image single-group & coarse-group fallback in `encode_lossless_hybrid_zstd`:**
   - When `width × height <= FILTER_LIMIT` (`524,288` px, e.g. `512×512`), `hybrid` also evaluates a single whole-image direct-Zstd group and keeps it when smaller — eliminating per-stripe Zstd frame overhead on small plots and UI assets.
   - On larger multi-group images (`<= 4 MP` or global-palette images), `hybrid` also evaluates coarser direct-Zstd groups (up to `FILTER_LIMIT / width` rows) when Zstd wins at least 25% of groups or a global palette exists.
2. **SIMD-accelerated `PackedRowMix` + unfiltered packed RGB/SG + 7-predictor `RowMix6`:**
   - Added 12-byte (4 RGB pixels/step) AVX2, ARM64 NEON, and WASM128 kernels for `PackedRowMix` (`None`, `Sub3`, `Up`, `Grad3`, and fused packed Subtract-Green).
   - Added pure unfiltered packed RGB / packed SG (`ROW_NONE` on all rows) and pure-Up packed SG candidates inside `AutoV3Fast`/`AutoV3All` using the existing `KIND_PACKED_ROWMIX` wire format — preserving verbatim multi-pixel glyph and plot marker runs for Zstd's LZ77 matcher at pure memcpy / SIMD add decode speed.
   - Added 7-predictor 4-bit-mode `RowMix6` (`None`, `Sub`, `Up`, `Grad`, `Paeth`, `MED`, `Avg`) for both planar SG (`KIND_SG_ROWMIX6_PLANES = 18`) and packed RGB/SG (`KIND_PACKED_ROWMIX6 = 19`), delegating modes `0..=3` to the SIMD paths.
3. **Arbitrary `(x, y)` pixel-aligned `8×8` 2D Block/Glyph Copy (`KIND_BLOCK2D_ZSTD = 20`):**
   - Block-granular ops (`OP_SOLID`, `OP_COPY2D`, `OP_COPY2D_RES`, `OP_LITERAL`) with 1-pixel causal `(src_x, src_y)` lookup via 4-way exact hash + 2-way luminance-silhouette near-match table, and strict pre-output validation of all coordinates and lengths.
4. **Shared per-file V4 Zstd dictionary & global RGB palette (`H_ZSTD_DICT_LAB = 1 << 8`, `KIND_GLOBAL_PALETTE_ROW_MIX = 21`):**
   - Immutable `SharedZstdContext` stored in the V4 setup head, carrying an optional luminance-sorted whole-image `<= 256`-color RGB palette and/or a compressed formatted Zstd dictionary (`0xEC30A437` magic, `<= 64 KiB`, trained via `zstd::dict::from_samples`).
   - Interoperates bit-for-bit across both C `libzstd` and pure-Rust `zenzstd` (`Dictionary::decode_dict` + `FrameDecoder::add_dict`), while preserving independent parallel group decoding and `RegionReader::decode_region`. Only emitted when net file size shrinks.

## 2. 60-Image Size Comparison vs. `cwebp -lossless -z 9` & `oxipng -o 6`

All 60 V3 outputs were bit-for-bit verified against exact RGB8 source pixels.

| Cohort | Images | `cwebp -z 9` | `oxipng -o 6` | V2 `hybrid` | V3 `hybrid` | V3 vs WebP | V3 vs PNG | PNG wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Witness (12 MP) | 4 | 19,051,618 | 24,791,855 | 18,812,197 | **18,749,609** | **-1.59%** | **-24.37%** | **4/4** |
| Primary TRAIN | 24 | 63,801,158 | 84,766,940 | 65,727,978 | **65,178,880** | +2.16% | **-23.11%** | **24/24** |
| Rep (UI/plot) | 32 | 4,477,832 | 6,034,690 | 5,090,302 | **4,877,510** | +8.93% | **-19.18%** | **32/32** |
| **All 60 combined** | **60** | **87,330,608** | **115,593,485** | **89,630,477** | **88,805,999** | **+1.69%** | **-23.17%** | **60/60** |

Pure direct-Zstd (`zf-v3-fast-l15` vs `zf-v2-fast-l15`) also shrank across every cohort:
- Witness: `21,352,967 B` -> `20,930,612 B` (`-1.98%`, `4/4` PNG wins)
- Primary: `72,277,322 B` -> `71,091,331 B` (`-1.64%`, `21/24` PNG wins)
- Rep: `5,362,297 B` -> `5,156,555 B` (`-3.84%`, `31/32` PNG wins)
- Combined 60: `98,992,586 B` -> `97,178,498 B` (`-1.83%`, `-15.93%` vs PNG)

### Spotlight on Targeted Images (Bytes)

| Image | `cwebp -z 9` | `oxipng -o 6` | V2 `hybrid` | V3 `hybrid` | V3 vs V2 | V3 vs PNG |
|---|---:|---:|---:|---:|---:|---:|
| `indexed-4000` | 21,162 | 57,986 | 37,767 | **28,152** | **-25.5%** | -51.5% |
| `screen-4000` | 2,205,512 | 3,261,492 | 2,345,153 | **2,292,180** | **-2.3%** | -29.7% |
| `5322-2000` | 84,438 | 335,361 | 233,674 | **221,568** | **-5.2%** | -33.9% |
| `7050-512` | 456 | 1,003 | 1,714 | **528** | **-69.2%** | -47.4% |
| `7042-512` | 1,338 | 2,729 | 3,434 | **1,714** | **-50.1%** | -37.2% |
| `7124-512` | 1,116 | 2,395 | 3,375 | **1,545** | **-54.2%** | -35.5% |
| `7114-512` | 2,786 | 5,185 | 6,162 | **3,720** | **-39.6%** | -28.3% |
| `7086-512` | 42,082 | 61,506 | 70,946 | **52,772** | **-25.6%** | **-14.2%** |
| `7074-1000` | 42,436 | 50,471 | 58,351 | **46,180** | **-20.9%** | **-8.5%** |
| `8454-1000` | 15,974 | 53,566 | 32,444 | **22,598** | **-30.3%** | -57.8% |
| `7090-1000` | 42,368 | 92,276 | 71,617 | **58,041** | **-19.0%** | -37.1% |
| `7056-512` | 104,864 | 134,801 | 144,541 | **125,314** | **-13.3%** | **-7.0%** |
| `7104-1000` | 79,764 | 128,243 | 129,990 | **117,904** | **-9.3%** | **-8.1%** |

**Remaining architectural trade-off on `5322-2000` (4 MP rendered document):**
Whole-image unfiltered packed SG with `zstd -15` compresses `5322-2000` to `103,379 B` (close to single-threaded WebP lossless `84,438 B`), whereas chunking into `2 / 4 / 8 / 16` independent groups scales as `131.5 / 182.2 / 238.5 / 251.2 KB` because repeated page structure spans `> 1.5 MiB`. Shared Zstd dictionary coding reduces the `8`-group (`FILTER_LIMIT = 512 KiB` px/group) file to `221,568 B` while retaining 8-thread parallel decode, bounded per-group working memory, and random-access region decode.

## 3. Decode & Encode Speed (x86_64 AVX2, 24 Interleaved `zenbench` Rounds)

### 4 × 12 MP Witnesses — Mean Decode Time (ms)

| Image | Backend | `imi` 1t / 8t | `zf-packed` 1t / 8t | `zf-v2-fast` 1t / 8t | `zf-v3-fast` 1t / 8t | `hybrid-v3` 1t / 8t |
|---|---|---:|---:|---:|---:|---:|
| `indexed-4000` | `libzstd` | 11.57 / 2.75 | **4.89 / 2.01** | 7.12 / 2.17 | 6.92 / 2.18 | **6.76 / 1.84** |
| `indexed-4000` | `zenzstd` | 11.15 / 2.68 | **5.56 / 2.80** | 7.58 / 2.40 | 7.50 / 2.47 | **7.14 / 2.46** |
| `map-4000` | `libzstd` | 54.71 / 9.75 | **17.95 / 4.38** | 18.07 / 4.39 | 63.23 / 12.00 | 55.06 / 9.99 |
| `map-4000` | `zenzstd` | 54.27 / 9.95 | **28.38 / 6.37** | 28.23 / 6.53 | 73.51 / 13.70 | 54.47 / 9.91 |
| `photo-4000` | `libzstd` | 50.70 / 9.14 | **22.55 / 5.29** | 22.70 / 5.47 | 108.11 / 19.72 | 50.92 / 9.39 |
| `photo-4000` | `zenzstd` | 49.64 / 9.13 | **38.83 / 8.25** | 40.60 / 8.66 | 126.04 / 22.02 | 50.00 / 9.30 |
| `screen-4000` | `libzstd` | 27.92 / 6.22 | **12.22 / 3.45** | 11.52 / 3.58 | 29.59 / 7.01 | **21.51 / 5.72** |
| `screen-4000` | `zenzstd` | 27.75 / 6.26 | **16.71 / 4.12** | 17.03 / 4.26 | 34.62 / 7.71 | **22.37 / 6.38** |

### Spotlight Targets — Mean Decode Time (ms, `libzstd` / `zenzstd`)

| Image | `imi` 1t (`libzstd`) | `hybrid-v3` 1t (`libzstd`) | `hybrid-v3` 1t (`zenzstd`) | `hybrid-v3` 8t (`libzstd` / `zenzstd`) |
|---|---:|---:|---:|---:|
| `5322-2000` | 9.36 | **6.94** (`1.35×` faster) | **7.73** | 2.05 / 2.08 |
| `7086-512` | 1.17 | **0.30** (`3.90×` faster) | **0.45** | 0.38 / 0.52 |
| `7074-1000` | 4.54 | **0.63** (`7.21×` faster) | **0.83** | 0.64 / 0.98 |
| `8454-1000` | 1.94 | **0.83** (`2.34×` faster) | **0.93** | 0.85 / 0.89 |

Key speed observations:
- **SIMD `PackedRowMix`** (`zf-packed-l15`) now decodes `12 MP` in `4.89–22.55 ms` 1t (`libzstd`) — **2.25×–3.05× faster than IMI** across all four witnesses.
- **Pure-Zstd `RowMix6` speed/size trade-off:** On dense photographic/map groups, `zf-v3-fast-l15` selects scalar Paeth/MED `RowMix6` (`-5.8%` smaller pure Zstd vs V2, `63–108 ms` 1t decode). For decode-speed-first pure Zstd, `AutoV2Fast` (`11.5–22.7 ms` 1t) remains SIMD-only; for best overall size + speed, `hybrid-v3-fast-l15` routes dense photos/maps to IMI (`50.9–55.1 ms` 1t) and keeps fast SIMD/palette paths on UI and plots (`0.30–21.51 ms` 1t).

### 1-Worker Encode Time on 4 × 12 MP Witnesses (ms)

| Image | `imi` (effort 7.5) | `zf-v2-fast-l15` | `zf-v3-fast-l6` | `zf-v3-fast-l15` | `hybrid-v3-fast-l6` | `hybrid-v3-fast-l15` |
|---|---:|---:|---:|---:|---:|---:|
| `indexed-4000` | 3,223 | 1,146 | 2,104 | 2,521 | 7,070 | 7,824 |
| `map-4000` | 3,277 | 3,010 | 3,171 | 6,256 | 6,514 | 8,840 |
| `photo-4000` | 3,519 | 5,336 | 4,018 | 10,780 | 7,539 | 12,960 |
| `screen-4000` | 5,224 | 2,008 | 2,372 | 4,140 | 9,684 | 11,838 |

## 4. Cross-ISA Verification & WASM128 Codegen Size

All V3 decoders (SIMD `PackedRowMix`, `RowMix6`, `Block2D`, global palette, and shared Zstd dictionary) are `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, and verified bit-for-bit across all four SIMD tiers plus scalar:
- **x86_64 AVX2 & scalar:** 13/13 `quick::lz::tests` pass under both `lab-zstd` and `lab-zstd,lab-zenzstd` (including `for_each_token_permutation`).
- **x86_64 AVX-512 (Zen 5):** 13/13 `quick::lz::tests` pass under `lab-zstd,lab-zenzstd` (`for_each_token_permutation`).
- **ARM64 NEON (`aarch64-unknown-linux-gnu` via `qemu-aarch64`):** 17/17 real-image V3 fixtures pass (`reported tier neon`).
- **WASM128 (`wasm32-wasip1 +simd128` via `wasmtime`):** 17/17 real-image V3 fixtures pass (`reported tier wasm128`).
- **Stripped `parity.wasm` size (`wasm-tools strip`):** `2,571,632 B` (base) -> `6,184,425 B` (`+lab-zenzstd` V3, `+91.9 KiB` over V2 `6,092,507 B`).
