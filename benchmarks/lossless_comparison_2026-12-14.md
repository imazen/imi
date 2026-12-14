# Lossless Image Codec Comparison — IMI V4 vs Official PNG, WebP, AVIF-Lossless & JPEG XL

**Date:** 2026-12-14  
**Host:** `dev` — AMD Ryzen 9 9950X3D (16 physical cores / 32 threads, Zen 5, AVX-512)  
**OS / Kernel:** Ubuntu 26.04 (Linux `7.0.0-44-generic` x86_64)  
**Compilers:** `rustc 1.100.1 (20ddd0171 2026-11-25)` · `gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0`  
**Bit-Exact Verification:** Every single encoded file across all 73 images and all 13 codec modes (`949` files) was decoded back into a fresh pre-allocated buffer and verified byte-for-byte with `memcmp == 0` against the original canonical RGB8/RGBA8 input before recording bytes or decode time.

## 1. Exact Codec Versions, Commits & Flags (Official Upstream Comparators Only)

All comparator codecs are **official upstream implementations** (no Imazen/Zen comparator crates were used for PNG, WebP, AVIF, or JXL).

| Codec | Upstream Project | Exact Version / Package / Commit SHA | Encode Command / API | Decode API (1t & 16t) |
|---|---|---|---|---|
| **IMI V4** | `imazen/imi` (`imij`, `#![forbid(unsafe_code)]`) | `main` (`f1b99a3` / `baa7715`, `misa77 0.1.3`, `zenzstd 0.2.4`, `archmage 0.9.33`) | `ImiEncoderConfig::lossless()` / `::quick()` (`Compact e10`, `Balanced e7.5`, `Fast`, `Fast MinLZ`, `Fastest`, `Quick`) | `DecodeSession::decode_into_threads` (1t & 16t, warm retained `V4Scratch`, `reset_usage()`) |
| **JPEG XL** | `libjxl/libjxl` (official) | `libjxl 0.11.1` (`libjxl0.11` `0.11.1-6ubuntu4.3`, AVX-512/AVX2) | `cjxl --quiet IN OUT -d 0 -e {7,9} --num_threads=16` | `JxlDecoder` + `JxlResizableParallelRunner` (1t & 16t, `JXL_TYPE_UINT8`) |
| **WebP Lossless** | Google `libwebp` (official) | `libwebp 1.5.0` (`libwebp7` `1.5.0-0.1build1`) | `cwebp -quiet -lossless -m {4 -q 75, 6 -q 100} IN -o OUT` | `WebPDecodeRGBInto` / `WebPDecodeRGBAInto` (1t; single-threaded per image) |
| **AVIF Lossless** | `AOMediaCodec/libavif` + `aom` + VideoLAN `dav1d` (official) | `libavif v1.3.0` (`1aadfad932c98c069a1204261b1856f81f3bc199`) + `libaom v3.13.1` (`d772e334cc724105040382a977ebb10dfd393293`, system `3.13.1-2ubuntu0.1`) + `dav1d 1.5.3` (`b546257f770768b2c88258c533da38b91a06f737`, AVX-512/AVX2 static build) | `avifenc --lossless -s 6 -j 16 --autotiling IN OUT` (Identity RGB `matrix=0`, YUV 4:4:4, full range, auto-tiled) | `avifDecoderReadMemory` (`AVIF_CODEC_CHOICE_DAV1D`, `maxThreads={1,16}`) + `avifImageYUVToRGB` |
| **PNG (crushed)** | `oxipng` + official `libpng` | `oxipng 10.2.0` + `libpng 1.6.57` (`libpng16-16t64` `1.6.57-1ubuntu0.1`, `zlib 1.3.1`) | `oxipng -o 4 --strip safe -q` | `libpng 1.6.57` in-memory `png_set_read_fn` + `png_read_image` (1t; single-threaded per image) |
| **PNG (libpng)** | official `libpng` | `libpng 1.6.57` (`1.6.57-1ubuntu0.1`, `zlib 1.3.1`) | `libpng` level 6, `PNG_FILTER_TYPE_DEFAULT` | `libpng 1.6.57` in-memory `png_read_image` (1t) |

### Timing Methodology
- Every image is pre-encoded to disk, then read into memory (`&[u8]`) before timing begins (zero disk I/O during timed decode).
- Each codec runs **1 untimed warmup decode** into a pre-allocated RGB8/RGBA8 buffer and asserts `memcmp == 0` against the canonical raw reference buffer.
- Timed iterations run until **`>= 5` iterations AND `>= 150 ms`** elapsed (`max 256` iterations), recording the **median** decode duration per image (`CLOCK_MONOTONIC` / `Instant::now()`).
- Corpus aggregates report **pixel-weighted `bpp = (sum bytes * 8) / sum pixels`** and **aggregate throughput `MP/s = (sum pixels / 1e6) / sum median_s`** (`GB/s = (sum raw_bytes / 1e9) / sum median_s`).
- Single-threaded decoders (`libpng`, `libwebp`) are marked `— (1t)` in 16-thread single-image columns.

## 2. Corpus Summary Results (Ryzen 9 9950X3D, Native 1t & 16t)

### 4K & 8K Real Photographs (5 scenes: Earth 4K/8K, St. Helens, Perito Moreno, Zabriskie)
*5 images · 66.36 MP total · 199.1 MB raw*

| Codec | bpp | 1t Decode (MP/s) | 1t GB/s | 16t Decode (MP/s) | 16t GB/s | Encode (MP/s) |
|---|---:|---:|---:|---:|---:|---:|
| IMI Compact (e10) | 7.379 | 476.8 | 1.43 | 4,780.2 | 14.34 | 0.8 |
| IMI Balanced (e7.5) | 7.436 | 538.5 | 1.62 | 5,485.0 | 16.46 | 1.2 |
| IMI Fast (misa77) | 8.549 | 1,042.4 | 3.13 | 8,658.6 | 25.98 | 0.6 |
| IMI Fast (MinLZ) | 9.477 | 1,097.6 | 3.29 | 8,069.1 | 24.21 | 29.3 |
| IMI Fastest (misa77) | 11.210 | **1,597.4** ★ | 4.79 | **10,774.2** ★ | 32.32 | 1.6 |
| IMI Quick | 11.300 | 263.3 | 0.79 | 2,996.0 | 8.99 | 174.8 |
| JPEG XL (e9) | **6.474** ★ | 8.9 | 0.03 | 91.8 | 0.28 | 3.5 |
| JPEG XL (e7) | 6.545 | 9.7 | 0.03 | 95.3 | 0.29 | 14.1 |
| WebP Lossless (m6) | 7.458 | 93.8 | 0.28 | — (1t) | — | 0.3 |
| WebP Lossless (m4) | 7.505 | 98.0 | 0.29 | — (1t) | — | 2.9 |
| AVIF Lossless (s6) | 10.567 | 16.1 | 0.05 | 93.0 | 0.28 | 8.4 |
| PNG (oxipng -o 4) | 9.567 | 103.2 | 0.31 | — (1t) | — | 1.3 |
| PNG (libpng lvl 6) | 10.507 | 92.5 | 0.28 | — (1t) | — | 6.3 |

### CID22-512 Validation Photos (all 41 images, 512×512 RGB8)
*41 images · 10.75 MP total · 32.2 MB raw*

| Codec | bpp | 1t Decode (MP/s) | 1t GB/s | 16t Decode (MP/s) | 16t GB/s | Encode (MP/s) |
|---|---:|---:|---:|---:|---:|---:|
| IMI Compact (e10) | 8.503 | 480.0 | 1.44 | 1,610.5 | 4.83 | 0.4 |
| IMI Balanced (e7.5) | 8.520 | 512.0 | 1.54 | 1,735.2 | 5.21 | 0.5 |
| IMI Fast (misa77) | 10.235 | 1,088.4 | 3.27 | 3,279.4 | 9.84 | 0.7 |
| IMI Fast (MinLZ) | 10.652 | 1,248.9 | 3.75 | 3,381.2 | 10.14 | 27.5 |
| IMI Fastest (misa77) | 13.393 | **1,669.5** ★ | 5.01 | **4,241.5** ★ | 12.72 | 2.3 |
| IMI Quick | 13.362 | 241.9 | 0.73 | 1,269.2 | 3.81 | 152.9 |
| JPEG XL (e9) | **7.593** ★ | 8.2 | 0.02 | 22.0 | 0.07 | 0.3 |
| JPEG XL (e7) | 7.707 | 7.8 | 0.02 | 20.9 | 0.06 | 1.6 |
| WebP Lossless (m6) | 8.214 | 89.6 | 0.27 | — (1t) | — | 0.1 |
| WebP Lossless (m4) | 8.442 | 92.6 | 0.28 | — (1t) | — | 2.8 |
| AVIF Lossless (s6) | 9.915 | 17.2 | 0.05 | 16.4 | 0.05 | 1.6 |
| PNG (oxipng -o 4) | 10.624 | 91.0 | 0.27 | — (1t) | — | 1.3 |
| PNG (libpng lvl 6) | 11.220 | 85.4 | 0.26 | — (1t) | — | 6.1 |

### gb82-sc UI Screenshots (all 11 images, desktop/mobile UI)
*11 images · 36.27 MP total · 110.3 MB raw*

| Codec | bpp | 1t Decode (MP/s) | 1t GB/s | 16t Decode (MP/s) | 16t GB/s | Encode (MP/s) |
|---|---:|---:|---:|---:|---:|---:|
| IMI Compact (e10) | 0.620 | 1,323.5 | 4.03 | 7,116.1 | 21.65 | 0.9 |
| IMI Balanced (e7.5) | 0.648 | 1,269.3 | 3.86 | 7,454.2 | 22.68 | 1.5 |
| IMI Fast (misa77) | 0.858 | 2,457.4 | 7.48 | 13,652.0 | 41.53 | 1.5 |
| IMI Fast (MinLZ) | 0.989 | 2,204.1 | 6.71 | 12,009.7 | 36.54 | 34.7 |
| IMI Fastest (misa77) | 0.977 | **3,660.2** ★ | 11.14 | **17,460.6** ★ | 53.12 | 1.5 |
| IMI Quick | 1.402 | 1,600.7 | 4.87 | 11,486.7 | 34.95 | 994.7 |
| JPEG XL (e9) | 0.556 | 23.8 | 0.07 | 192.3 | 0.59 | 5.7 |
| JPEG XL (e7) | 0.615 | 25.2 | 0.08 | 204.0 | 0.62 | 18.4 |
| WebP Lossless (m6) | **0.493** ★ | 762.2 | 2.32 | — (1t) | — | 1.5 |
| WebP Lossless (m4) | 0.544 | 534.9 | 1.63 | — (1t) | — | 9.5 |
| AVIF Lossless (s6) | 2.449 | 57.9 | 0.18 | 223.0 | 0.68 | 18.2 |
| PNG (oxipng -o 4) | 0.822 | 262.8 | 0.80 | — (1t) | — | 3.1 |
| PNG (libpng lvl 6) | 1.086 | 158.8 | 0.48 | — (1t) | — | 49.7 |

### imazen-26 Clipart & Vector Illustrations (8 images, 1024×1024–1024×1536)
*8 images · 11.53 MP total · 34.6 MB raw*

| Codec | bpp | 1t Decode (MP/s) | 1t GB/s | 16t Decode (MP/s) | 16t GB/s | Encode (MP/s) |
|---|---:|---:|---:|---:|---:|---:|
| IMI Compact (e10) | 1.560 | 684.7 | 2.05 | 4,686.3 | 14.06 | 1.0 |
| IMI Balanced (e7.5) | 1.563 | 694.7 | 2.08 | 4,852.5 | 14.56 | 1.5 |
| IMI Fast (misa77) | 1.901 | 2,368.9 | 7.11 | 9,858.4 | 29.58 | 0.8 |
| IMI Fast (MinLZ) | 2.317 | 1,717.3 | 5.15 | 7,667.6 | 23.00 | 30.9 |
| IMI Fastest (misa77) | 2.382 | **4,075.6** ★ | 12.23 | **13,015.5** ★ | 39.05 | 1.6 |
| IMI Quick | 2.625 | 783.3 | 2.35 | 6,106.7 | 18.32 | 566.1 |
| JPEG XL (e9) | **1.146** ★ | 11.6 | 0.03 | 82.7 | 0.25 | 0.6 |
| JPEG XL (e7) | 1.215 | 12.7 | 0.04 | 91.8 | 0.28 | 2.8 |
| WebP Lossless (m6) | 1.414 | 341.0 | 1.02 | — (1t) | — | 0.8 |
| WebP Lossless (m4) | 1.472 | 325.8 | 0.98 | — (1t) | — | 6.4 |
| AVIF Lossless (s6) | 1.908 | 65.2 | 0.20 | 179.8 | 0.54 | 12.1 |
| PNG (oxipng -o 4) | 1.969 | 192.6 | 0.58 | — (1t) | — | 1.5 |
| PNG (libpng lvl 6) | 2.186 | 176.9 | 0.53 | — (1t) | — | 29.9 |

### imazen-26 Scientific Line Plots (8 images, 1024×1024)
*8 images · 8.39 MP total · 25.2 MB raw*

| Codec | bpp | 1t Decode (MP/s) | 1t GB/s | 16t Decode (MP/s) | 16t GB/s | Encode (MP/s) |
|---|---:|---:|---:|---:|---:|---:|
| IMI Compact (e10) | **0.179** ★ | 359.1 | 1.08 | 2,818.3 | 8.45 | 1.3 |
| IMI Balanced (e7.5) | 0.179 | 361.2 | 1.08 | 2,800.6 | 8.40 | 1.7 |
| IMI Fast (misa77) | 0.436 | 2,838.0 | 8.51 | 9,574.9 | 28.72 | 0.3 |
| IMI Fast (MinLZ) | 0.900 | 2,436.1 | 7.31 | 8,563.3 | 25.69 | 26.9 |
| IMI Fastest (misa77) | 0.707 | **3,138.5** ★ | 9.42 | **9,802.1** ★ | 29.41 | 5.5 |
| IMI Quick | 1.711 | 1,258.1 | 3.77 | 8,652.5 | 25.96 | 885.2 |
| JPEG XL (e9) | 0.310 | 24.7 | 0.07 | 141.0 | 0.42 | 1.4 |
| JPEG XL (e7) | 0.424 | 26.8 | 0.08 | 162.6 | 0.49 | 4.1 |
| WebP Lossless (m6) | 0.406 | 742.3 | 2.23 | — (1t) | — | 0.7 |
| WebP Lossless (m4) | 0.425 | 962.2 | 2.89 | — (1t) | — | 16.9 |
| AVIF Lossless (s6) | 0.717 | 85.5 | 0.26 | 274.2 | 0.82 | 5.1 |
| PNG (oxipng -o 4) | 0.559 | 677.1 | 2.03 | — (1t) | — | 1.3 |
| PNG (libpng lvl 6) | 0.789 | 289.7 | 0.87 | — (1t) | — | 50.2 |

## 3. Per-File 4K & 8K Scene Breakdown (Live `/imi/benchmarks` Scenes)

### `earth-4k` (3840×2160, 8.29 MP, raw SHA-256 `51a149d0660faafa…`)

| Codec | Bytes | bpp | 1t Decode (MP/s) | 16t Decode (MP/s) | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| IMI Compact (e10) | 7,843,840 | 7.565 | 471.5 | 4,315.0 | `755624ce67c4` |
| IMI Balanced (e7.5) | 7,947,491 | 7.665 | 534.8 | 5,086.7 | `5a6878e0f601` |
| IMI Fast (misa77) | 9,140,800 | 8.816 | 1,022.1 | 8,146.6 | `fd9394a24d07` |
| IMI Fast (MinLZ) | 9,940,550 | 9.588 | 1,084.3 | 7,884.7 | `63807d1f7e7a` |
| IMI Fastest (misa77) | 12,073,141 | 11.645 | **1,561.6** ★ | **11,188.8** ★ | `1d9abdcf1da9` |
| JPEG XL (e9) | 7,035,168 | **6.785** ★ | 9.0 | 82.7 | `d7427e1b6357` |
| WebP Lossless (m6) | 7,651,092 | 7.380 | 98.0 | — (1t) | `7766497a11b3` |
| AVIF Lossless (s6) | 10,041,257 | 9.685 | 16.5 | 82.5 | `177bb4ce0adc` |
| PNG (oxipng -o 4) | 10,161,055 | 9.800 | 100.3 | — (1t) | `a2d606ca908d` |

### `st-helens-4k` (3840×2160, 8.29 MP, raw SHA-256 `a6bebc875fd11c16…`)

| Codec | Bytes | bpp | 1t Decode (MP/s) | 16t Decode (MP/s) | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| IMI Compact (e10) | 8,770,174 | 8.459 | 476.0 | 4,286.2 | `1e38e809de30` |
| IMI Balanced (e7.5) | 8,852,763 | 8.539 | 592.6 | 5,340.0 | `ca9042a8386d` |
| IMI Fast (misa77) | 10,041,367 | 9.685 | 1,063.3 | 7,706.5 | `b7da4dd8cf67` |
| IMI Fast (MinLZ) | 11,088,093 | 10.695 | 1,199.7 | 8,176.1 | `99429171d48f` |
| IMI Fastest (misa77) | 13,070,543 | 12.607 | **1,961.7** ★ | **10,639.6** ★ | `82e495053bae` |
| JPEG XL (e9) | 7,874,468 | **7.595** ★ | 7.8 | 85.6 | `4e1291f052f6` |
| WebP Lossless (m6) | 9,401,100 | 9.067 | 92.7 | — (1t) | `7f851a31bc6c` |
| AVIF Lossless (s6) | 16,415,662 | 15.833 | 11.2 | 65.4 | `14eaff4d5f31` |
| PNG (oxipng -o 4) | 12,481,030 | 12.038 | 86.5 | — (1t) | `f5e73cf33efe` |

### `perito-moreno-4k` (3840×2160, 8.29 MP, raw SHA-256 `6940bc23a63ebe55…`)

| Codec | Bytes | bpp | 1t Decode (MP/s) | 16t Decode (MP/s) | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| IMI Compact (e10) | 8,190,439 | 7.900 | 468.5 | 4,527.8 | `809028f4998e` |
| IMI Balanced (e7.5) | 8,248,376 | 7.956 | 646.9 | 5,684.8 | `4e47b79f0467` |
| IMI Fast (misa77) | 9,774,066 | 9.427 | 1,002.9 | 7,975.7 | `f812c7fa025d` |
| IMI Fast (MinLZ) | 10,387,443 | 10.019 | 1,149.1 | 6,591.6 | `f77d312d7e5d` |
| IMI Fastest (misa77) | 12,726,072 | 12.274 | **1,482.7** ★ | **9,807.1** ★ | `0b2186e512d7` |
| JPEG XL (e9) | 7,107,376 | **6.855** ★ | 8.2 | 84.1 | `4a9b4800b5a2` |
| WebP Lossless (m6) | 8,363,000 | 8.066 | 79.0 | — (1t) | `894656082b62` |
| AVIF Lossless (s6) | 10,661,205 | 10.283 | 17.8 | 119.1 | `686e256e592e` |
| PNG (oxipng -o 4) | 10,184,799 | 9.823 | 100.0 | — (1t) | `b4682f854eae` |

### `zabriskie-4k` (3840×2160, 8.29 MP, raw SHA-256 `82d7fd9e6389fa73…`)

| Codec | Bytes | bpp | 1t Decode (MP/s) | 16t Decode (MP/s) | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| IMI Compact (e10) | 9,038,789 | 8.718 | 464.0 | 4,360.9 | `5cd2ece02cea` |
| IMI Balanced (e7.5) | 9,067,222 | 8.745 | 477.9 | 4,536.5 | `6fb3a063a9de` |
| IMI Fast (misa77) | 10,370,483 | 10.002 | 970.0 | 7,961.3 | `0e347ffcb310` |
| IMI Fast (MinLZ) | 11,209,705 | 10.812 | 1,268.9 | 8,488.0 | `ea15efa88039` |
| IMI Fastest (misa77) | 14,500,222 | 13.986 | **1,762.7** ★ | **10,285.7** ★ | `949e7cd4b565` |
| JPEG XL (e9) | 8,132,581 | **7.844** ★ | 8.2 | 85.0 | `6960dd7f0418` |
| WebP Lossless (m6) | 9,401,782 | 9.068 | 82.7 | — (1t) | `8c7158b9bbe1` |
| AVIF Lossless (s6) | 14,794,648 | 14.270 | 12.3 | 84.3 | `640527765c05` |
| PNG (oxipng -o 4) | 12,327,930 | 11.890 | 79.2 | — (1t) | `47645fcefcfb` |

### `earth-8k` (7680×4320, 33.18 MP, raw SHA-256 `5f2b2e75df855e92…`)

| Codec | Bytes | bpp | 1t Decode (MP/s) | 16t Decode (MP/s) | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| IMI Compact (e10) | 27,358,964 | 6.597 | 483.8 | 5,274.7 | `a06ad86567f7` |
| IMI Balanced (e7.5) | 27,558,951 | 6.645 | 522.1 | 5,897.1 | `d7d4376c34ae` |
| IMI Fast (misa77) | 31,586,159 | 7.616 | 1,073.0 | 9,513.9 | `44f4165055c4` |
| IMI Fast (MinLZ) | 35,976,292 | 8.675 | 1,032.5 | 8,460.6 | `27b9bc2d9736` |
| IMI Fastest (misa77) | 40,607,408 | 9.792 | **1,528.9** ★ | **11,112.7** ★ | `05332b703d39` |
| JPEG XL (e9) | 23,549,926 | **5.679** ★ | 9.7 | 100.6 | `12f539a69291` |
| WebP Lossless (m6) | 27,046,104 | 6.522 | 101.1 | — (1t) | `19fc9fbc6a2e` |
| AVIF Lossless (s6) | 35,737,105 | 8.617 | 19.1 | 104.2 | `5c2d7f9c2443` |
| PNG (oxipng -o 4) | 34,197,430 | 8.246 | 119.8 | — (1t) | `a9fe37b281e6` |

## 4. Small-Image Single-Decode Latency (512×512, CID22 Validation Median of 41 Photos)

| Codec | Median 1t Latency | Median 16t Latency | Aggregate bpp |
|---|---:|---:|---:|
| IMI Compact (e10) | 539.6 µs (0.540 ms) | 164.0 µs (0.164 ms) | 8.503 |
| IMI Balanced (e7.5) | 488.5 µs (0.488 ms) | 145.7 µs (0.146 ms) | 8.520 |
| IMI Fast (misa77) | 245.0 µs (0.245 ms) | 79.7 µs (0.080 ms) | 10.235 |
| IMI Fast (MinLZ) | 212.6 µs (0.213 ms) | 78.0 µs (0.078 ms) | 10.652 |
| IMI Fastest (misa77) | 163.9 µs (0.164 ms) | 62.6 µs (0.063 ms) | 13.393 |
| IMI Quick | 1,102.4 µs (1.102 ms) | 210.6 µs (0.211 ms) | 13.362 |
| JPEG XL (e9) | 31,281.6 µs (31.282 ms) | 11,572.2 µs (11.572 ms) | 7.593 |
| JPEG XL (e7) | 33,488.7 µs (33.489 ms) | 11,784.5 µs (11.784 ms) | 7.707 |
| WebP Lossless (m6) | 2,992.0 µs (2.992 ms) | — (1t) | 8.214 |
| WebP Lossless (m4) | 2,868.6 µs (2.869 ms) | — (1t) | 8.442 |
| AVIF Lossless (s6) | 14,453.0 µs (14.453 ms) | 15,134.3 µs (15.134 ms) | 9.915 |
| PNG (oxipng -o 4) | 2,911.8 µs (2.912 ms) | — (1t) | 10.624 |
| PNG (libpng lvl 6) | 3,145.9 µs (3.146 ms) | — (1t) | 11.220 |

## 5. Browser 4K & 8K Live Decode Results (Chromium, Firefox, WebKit)

Measured 2026-12-14 on `dev` (AMD Ryzen 9 9950X3D) via Playwright headless browsers — **Chromium `153.0.8010.12`**, **Firefox `155.0`**, **WebKit `26.6`** — slowest of 3 timed trials after 1 untimed warmup on the live `/imi/benchmarks` page (IMI uses WebAssembly SIMD128 workers; PNG/WebP/AVIF/JXL use the browser's native C++ `createImageBitmap` decoder).

### 5A. NASA Blue Marble 8K (`7680×4320`, 33.18 MP, 99.5 MB raw)

| Browser | Codec / Mode | 8w WASM / Native | 4w WASM | 1w WASM |
|---|---|---:|---:|---:|
| Chromium 153 | IMI Fast-LZ · Fastest (misa77) | 525.8 MP/s (63.1 ms) | 662.2 MP/s (50.1 ms) | 281.4 MP/s (117.9 ms) |
| Chromium 153 | IMI Fast-LZ · Fast (misa77) | 565.2 MP/s (58.7 ms) | 558.5 MP/s (59.4 ms) | 232.5 MP/s (142.7 ms) |
| Chromium 153 | IMI Fast-LZ · MinLZ v1.1 | 552.0 MP/s (60.1 ms) | 519.2 MP/s (63.9 ms) | 188.7 MP/s (175.8 ms) |
| Chromium 153 | IMI Lossless · Balanced (e7.5) | 420.5 MP/s (78.9 ms) | 258.2 MP/s (128.5 ms) | 75.8 MP/s (437.5 ms) |
| Chromium 153 | IMI Lossless · Compact (e10) | 366.2 MP/s (90.6 ms) | 217.8 MP/s (152.3 ms) | 65.1 MP/s (510.0 ms) |
| Chromium 153 | IMI Lossy · Fast (q80.5) | 636.8 MP/s (52.1 ms) | 484.3 MP/s (68.5 ms) | 159.2 MP/s (208.4 ms) |
| Chromium 153 | PNG (native · oxipng4) | 175.9 MP/s (188.6 ms) | — | — |
| Chromium 153 | WebP Lossless (native · libwebp m6) | 82.7 MP/s (401.3 ms) | — | — |
| Chromium 153 | AVIF Lossless (native · libaom s6) | 35.4 MP/s (937.5 ms) | — | — |
| Chromium 153 | JPEG XL Lossless (native · libjxl e9) | browser cannot decode JPEG XL | — | — |
| Firefox 155.0 | IMI Fast-LZ · Fastest (misa77) | 510.4 MP/s (65.0 ms) | 442.4 MP/s (75.0 ms) | 235.3 MP/s (141.0 ms) |
| Firefox 155.0 | IMI Fast-LZ · Fast (misa77) | 474.0 MP/s (70.0 ms) | 502.7 MP/s (66.0 ms) | 201.1 MP/s (165.0 ms) |
| Firefox 155.0 | IMI Fast-LZ · MinLZ v1.1 | 510.4 MP/s (65.0 ms) | 404.6 MP/s (82.0 ms) | 168.4 MP/s (197.0 ms) |
| Firefox 155.0 | IMI Lossless · Balanced (e7.5) | 353.0 MP/s (94.0 ms) | 281.2 MP/s (118.0 ms) | 77.2 MP/s (430.0 ms) |
| Firefox 155.0 | IMI Lossless · Compact (e10) | 390.3 MP/s (85.0 ms) | 238.7 MP/s (139.0 ms) | 66.2 MP/s (501.0 ms) |
| Firefox 155.0 | IMI Lossy · Fast (q80.5) | 562.3 MP/s (59.0 ms) | 460.8 MP/s (72.0 ms) | 148.8 MP/s (223.0 ms) |
| Firefox 155.0 | PNG (native · oxipng4) | 165.1 MP/s (201.0 ms) | — | — |
| Firefox 155.0 | WebP Lossless (native · libwebp m6) | 78.6 MP/s (422.0 ms) | — | — |
| Firefox 155.0 | AVIF Lossless (native · libaom s6) | 79.8 MP/s (416.0 ms) | — | — |
| Firefox 155.0 | JPEG XL Lossless (native · libjxl e9) | browser cannot decode JPEG XL | — | — |
| WebKit 26.6 | IMI Fast-LZ · Fastest (misa77) | 809.2 MP/s (41.0 ms) | 754.0 MP/s (44.0 ms) | 395.0 MP/s (84.0 ms) |
| WebKit 26.6 | IMI Fast-LZ · Fast (misa77) | 873.1 MP/s (38.0 ms) | 754.0 MP/s (44.0 ms) | 263.3 MP/s (126.0 ms) |
| WebKit 26.6 | IMI Fast-LZ · MinLZ v1.1 | 771.6 MP/s (43.0 ms) | 614.4 MP/s (54.0 ms) | 218.3 MP/s (152.0 ms) |
| WebKit 26.6 | IMI Lossless · Balanced (e7.5) | 385.8 MP/s (86.0 ms) | 255.2 MP/s (130.0 ms) | 71.5 MP/s (464.0 ms) |
| WebKit 26.6 | IMI Lossless · Compact (e10) | 377.0 MP/s (88.0 ms) | 219.7 MP/s (151.0 ms) | 62.8 MP/s (528.0 ms) |
| WebKit 26.6 | IMI Lossy · Fast (q80.5) | 663.6 MP/s (50.0 ms) | 425.4 MP/s (78.0 ms) | 148.1 MP/s (224.0 ms) |
| WebKit 26.6 | PNG (native · oxipng4) | 104.0 MP/s (319.0 ms) | — | — |
| WebKit 26.6 | WebP Lossless (native · libwebp m6) | 79.0 MP/s (420.0 ms) | — | — |
| WebKit 26.6 | AVIF Lossless (native · libaom s6) | 19.3 MP/s (1721.0 ms) | — | — |
| WebKit 26.6 | JPEG XL Lossless (native · libjxl e9) | 9.1 MP/s (3631.0 ms) | — | — |

### 5B. NASA Blue Marble 4K (`3840×2160`, 8.29 MP, 24.9 MB raw)

| Browser | Codec / Mode | 8w WASM / Native | 4w WASM | 1w WASM |
|---|---|---:|---:|---:|
| Chromium 153 | IMI Fast-LZ · Fastest (misa77) | 564.2 MP/s 14.7 ms | 512.0 MP/s 16.2 ms | 282.1 MP/s 29.4 ms |
| Chromium 153 | IMI Fast-LZ · Fast (misa77) | 338.5 MP/s 24.5 ms | 384.0 MP/s 21.6 ms | 240.4 MP/s 34.5 ms |
| Chromium 153 | IMI Fast-LZ · MinLZ v1.1 | 471.3 MP/s 17.6 ms | 418.9 MP/s 19.8 ms | 212.1 MP/s 39.1 ms |
| Chromium 153 | IMI Lossless · Balanced (e7.5) | 391.2 MP/s 21.2 ms | 284.1 MP/s 29.2 ms | 95.0 MP/s 87.3 ms |
| Chromium 153 | IMI Lossless · Compact (e10) | 272.8 MP/s 30.4 ms | 198.0 MP/s 41.9 ms | 69.6 MP/s 119.2 ms |
| Chromium 153 | IMI Lossy · Fast (q80.5) | 396.9 MP/s 20.9 ms | 432.0 MP/s 19.2 ms | 145.8 MP/s 56.9 ms |
| Chromium 153 | PNG (native · oxipng4) | 133.8 MP/s 62.0 ms | — | — |
| Chromium 153 | WebP Lossless (native · libwebp m6) | 73.6 MP/s 112.7 ms | — | — |
| Chromium 153 | AVIF Lossless (native · libaom s6) | 32.3 MP/s 256.5 ms | — | — |
| Chromium 153 | JPEG XL Lossless (native · libjxl e9) | browser cannot decode JPEG XL | — | — |
| Firefox 155.0 | IMI Fast-LZ · Fastest (misa77) | 360.6 MP/s 23.0 ms | 436.5 MP/s 19.0 ms | 251.3 MP/s 33.0 ms |
| Firefox 155.0 | IMI Fast-LZ · Fast (misa77) | 377.0 MP/s 22.0 ms | 436.5 MP/s 19.0 ms | 230.4 MP/s 36.0 ms |
| Firefox 155.0 | IMI Fast-LZ · MinLZ v1.1 | 460.8 MP/s 18.0 ms | 436.5 MP/s 19.0 ms | 165.9 MP/s 50.0 ms |
| Firefox 155.0 | IMI Lossless · Balanced (e7.5) | 395.0 MP/s 21.0 ms | 319.0 MP/s 26.0 ms | 92.2 MP/s 90.0 ms |
| Firefox 155.0 | IMI Lossless · Compact (e10) | 267.6 MP/s 31.0 ms | 212.7 MP/s 39.0 ms | 71.5 MP/s 116.0 ms |
| Firefox 155.0 | IMI Lossy · Fast (q80.5) | 460.8 MP/s 18.0 ms | 436.5 MP/s 19.0 ms | 138.2 MP/s 60.0 ms |
| Firefox 155.0 | PNG (native · oxipng4) | 115.2 MP/s 72.0 ms | — | — |
| Firefox 155.0 | WebP Lossless (native · libwebp m6) | 65.3 MP/s 127.0 ms | — | — |
| Firefox 155.0 | AVIF Lossless (native · libaom s6) | 64.8 MP/s 128.0 ms | — | — |
| Firefox 155.0 | JPEG XL Lossless (native · libjxl e9) | browser cannot decode JPEG XL | — | — |
| WebKit 26.6 | IMI Fast-LZ · Fastest (misa77) | 460.8 MP/s 18.0 ms | 638.0 MP/s 13.0 ms | 360.6 MP/s 23.0 ms |
| WebKit 26.6 | IMI Fast-LZ · Fast (misa77) | 307.2 MP/s 27.0 ms | 553.0 MP/s 15.0 ms | 276.5 MP/s 30.0 ms |
| WebKit 26.6 | IMI Fast-LZ · MinLZ v1.1 | 518.4 MP/s 16.0 ms | 487.9 MP/s 17.0 ms | 259.2 MP/s 32.0 ms |
| WebKit 26.6 | IMI Lossless · Balanced (e7.5) | 414.7 MP/s 20.0 ms | 244.0 MP/s 34.0 ms | 95.3 MP/s 87.0 ms |
| WebKit 26.6 | IMI Lossless · Compact (e10) | 259.2 MP/s 32.0 ms | 192.9 MP/s 43.0 ms | 66.9 MP/s 124.0 ms |
| WebKit 26.6 | IMI Lossy · Fast (q80.5) | 487.9 MP/s 17.0 ms | 360.6 MP/s 23.0 ms | 123.8 MP/s 67.0 ms |
| WebKit 26.6 | PNG (native · oxipng4) | 85.5 MP/s 97.0 ms | — | — |
| WebKit 26.6 | WebP Lossless (native · libwebp m6) | 72.8 MP/s 114.0 ms | — | — |
| WebKit 26.6 | AVIF Lossless (native · libaom s6) | 17.4 MP/s 476.0 ms | — | — |
| WebKit 26.6 | JPEG XL Lossless (native · libjxl e9) | 8.6 MP/s 960.0 ms | — | — |

## 6. Step-by-Step Reproduction Instructions

### 6.1 Install / Build Official Upstream Codecs
```bash
# System Ubuntu 26.04 official packages:
#   libpng-dev (1.6.57), libwebp-dev (1.5.0) + cwebp, libjxl-dev + libjxl-tools (0.11.1), libaom3 (3.13.1), oxipng (10.2.0)

# Build pinned official dav1d 1.5.3 + libavif v1.3.0 (linked with system libaom v3.13.1):
ROOT=/var/tmp/imi-migrate/official-codecs && mkdir -p "$ROOT" && cd "$ROOT"
git clone --depth 1 --branch 1.5.3 https://code.videolan.org/videolan/dav1d.git dav1d
git clone --depth 1 --branch v3.13.1 https://aomedia.googlesource.com/aom aom
git clone --depth 1 --branch v1.3.0 https://github.com/AOMediaCodec/libavif.git libavif
meson setup dav1d/build dav1d --prefix="$ROOT/install" --buildtype=release --default-library=static -Denable_tools=false -Denable_tests=false -Denable_examples=false
ninja -C dav1d/build install
mkdir -p "$ROOT/install/include/aom" "$ROOT/install/lib/pkgconfig"
cp "$ROOT/aom/aom/"*.h "$ROOT/install/include/aom/"
ln -sf /usr/lib/x86_64-linux-gnu/libaom.so.3.13.1 "$ROOT/install/lib/libaom.so"
# Configure & build libavif v1.3.0 with -DAVIF_CODEC_AOM=SYSTEM -DAVIF_CODEC_DAV1D=SYSTEM -DAVIF_BUILD_APPS=ON
```

### 6.2 Encode Flags & Verification
```bash
# Official PNG (oxipng 10.2.0):   oxipng -o 4 --strip safe -q image.png
# Official WebP (libwebp 1.5.0):  cwebp -lossless -m 6 -q 100 in.png -o out.webp
# Official JXL (libjxl 0.11.1):   cjxl in.png out.jxl -d 0 -e 9 --num_threads=16
# Official AVIF (libavif 1.3.0):  avifenc --lossless -s 6 -j 16 --autotiling in.png out.avif
# IMI V4 (imij):                  DecodeSession::decode_into_threads(&imi, &mut out, stride, {1,16})
# Verify bit-exact round-trip:    memcmp(decoded_rgb_or_rgba, canonical_raw_input) == 0
```

### 6.3 Corpus Manifest (73 Images)

| Corpus | Count | Total MP | Source Directory |
|---|---:|---:|---|
| `4k8k-photos` | 5 | 66.36 | NASA Blue Marble 4K/8K, Mount St. Helens 4K, Perito Moreno 4K, Zabriskie Point 4K |
| `cid22-512` | 41 | 10.75 | `codec-corpus/CID22/CID22-512/validation/*.png` (all 41 files) |
| `gb82-sc` | 11 | 36.27 | `codec-corpus/gb82-sc/*.png` (all 11 files) |
| `clipart-8` | 8 | 11.53 | First 8 sorted `codec-corpus/imazen-26/9000-lilith-ai-clipart/*.png` |
| `plots-8` | 8 | 8.39 | First 8 sorted `codec-corpus/imazen-26/7000-lilith-plots/**/*.png` |

