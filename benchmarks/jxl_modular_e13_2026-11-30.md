# Maximum-effort JPEG XL Modular on the four-size IMI witnesses

The native IMI lossless permutation study used IMI Huffman and rANS.
Zstd was a separate block-codec control. For the 4000 × 3000
screenshot composite, the earlier standalone subtract-green C Zstd
file was 4,660,823 bytes and decoded in 11.789 / 1.886 ms at 1 / 8
workers. The experimental IMI full rANS choice was 2,376,521 bytes
and decoded in 62.468 / 12.556 ms in its own session. Both sessions
used the same Zen 4 machine and source pixels.
[Zstd control](lossless_techniques_scale_2026-11-30.md) ·
[Native IMI permutations](lossless_lz_permutations_2026-11-30.md)

## Method

This comparison uses all sixteen RGB8 inputs from the previous two
studies. Each of 512 × 512, 1000 × 1000, 2000 × 2000 and 4000 × 3000
has one photo, map, screenshot and indexed witness. The 12 MP
screenshot is the retained four-crop composite.

The JPEG XL files use `jxl-encoder` source `3cd8475b`, CLI version
0.4.0, `--distance 0 --effort 13 --threads 4`, with the default
lossless strategy and decoding-speed setting. Effort 13 is the
maximum supported preset. The scratch build used the normal parallel
and parallel-tree-learning features and omitted the optional lossy
learned-admission dependency, whose sibling build had an API
mismatch. The frozen prior CLI reproduced the current source's
512 × 512 and 1 MP screen files byte for byte.
[Encoder effort documentation](https://github.com/imazen/jxl-encoder#quality-distance-and-effort)

WebP uses the same complete zenwebp method-6, effort-100 files as
before. The crop PNG files are the original metadata-free RGB8 pixel
fixtures. The additional optimized PNG files use oxipng 10.2.0,
`-o 6 --strip all`. All optimized PNG files were compared byte for
byte after independent Pillow RGB decoding. All JXL files were
compared byte for byte after independent libjxl RGB8 decoding.

Native timings use resident compressed input on the Ryzen 9 7900X,
one process per image and worker count, fixed physical-core affinity,
24 interleaved zenbench rounds, a duplicate JXL A/A arm and the IMI
host lock. The two executables independently time the same WebP and
crop PNG controls. The Rust JXL decoder is zenjxl-decoder `6ed8878`
with normal SIMD dispatch and optional Rayon workers. It writes into
a reused RGB8 destination, as do zenwebp and the `png` 0.17.16 crate.
The independent libjxl 0.11.1 comparison uses its normal decoder
and native thread pool through jpegxl-rs 0.12.0, which returns
owned RGB8 output. Both exercise whole-image decoding, including
parsing. The reported PNG decode timings are for the crop files.
The timings are exploratory with resource thresholds disabled. The two
longest witnesses use a probe rebuild with the same measurement code
and a longer wall-clock allowance. Native ARM timings remain unmeasured.

## Largest-input admission

All four 12 MP effort-13 requests reached the encoder's default
8 GiB memory-accounting limit. The repeats retained the same effort,
default strategy and default decode-speed options. A scratch CLI
patch passed a 24 GiB accounting limit on the encode request. A
1 MiB refusal control verified that the public request carries
the override. The initial config-only override and its incomplete
runs are retained in the external receipts.

The repeated screenshot and indexed encodes requested four workers
with an 8 GiB OS memory cap. The repeated map and photo requested
eight workers with a 10 GiB OS memory cap. The photo repeat ran
on Zen 5. The measured peak RSS figures from the recovery commands
were 4.46 GiB for screenshot, 2.52 GiB for indexed, 5.04 GiB for map
and 5.50 GiB for photo. These RSS figures are separate observations
from the encoder's accounting limit.

## Size and decode trade-off

JXL e13 reduced the combined map bytes by 20.4% and photo bytes
by 20.8% relative to WebP, winning all eight individual image pairs.
The screenshot result was mixed. JXL won at 1 MP and 12 MP.
WebP won all four indexed pairs. Optimized PNG was larger than JXL
on all sixteen images.

The 12 MP screenshot JXL is 13.5% smaller than WebP, 41.6% smaller than
optimized PNG and 19.8% smaller than the earlier experimental IMI
file. It took 1,832 / 347 ms in zenjxl-decoder and 2,028 / 380 ms in
libjxl at 1 / 8 workers. The WebP and crop PNG controls in the same
Rust-decoder session took 93.5 and 34.7 ms at one worker.
The earlier ordinary IMI and experimental IMI files decoded in
5.46 and 12.56 ms at eight workers in their own session.

Across all sixteen inputs, libjxl's one-worker JXL decode ranged from
4.36× to 42.72× the one-worker WebP time and from 7.01× to 58.44× the
crop PNG time. At eight workers libjxl still took longer than
single-worker WebP on each image. The summed times were 2,562 ms
for eight-worker libjxl and 661 ms for single-worker WebP.
The initial zenjxl-decoder 12 MP photo run reached 23/24 rounds. Those timings are retained outside the tables.
The initial libjxl 12 MP photo run reached 21/24 rounds. Those timings are retained outside the tables.
16/16 JXL files independently exact and 128/128 timing groups complete.
Duplicate JXL A/A results for zenjxl-decoder span -3.32% (indexed-2000, 1t) to +9.76% (photo-2000, 8t).
Duplicate JXL A/A results for libjxl span -7.26% (screen-2000, 1t) to +2.84% (screen-4000, 8t).

## File sizes in bytes

| Size | Content | JXL e13 | WebP | Crop PNG | Optimized PNG |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 × 512 | screen | 3,416 | 3,150 | 10,643 | 4,410 |
| 512 × 512 | map | 164,217 | 188,612 | 241,455 | 235,737 |
| 512 × 512 | photo | 251,884 | 299,096 | 453,140 | 410,428 |
| 512 × 512 | indexed | 1,284 | 936 | 4,354 | 2,097 |
| 1 MP | screen | 9,252 | 10,696 | 37,869 | 25,907 |
| 1 MP | map | 656,130 | 788,500 | 1,032,637 | 1,006,396 |
| 1 MP | photo | 793,236 | 975,330 | 1,452,277 | 1,335,893 |
| 1 MP | indexed | 4,368 | 2,586 | 13,853 | 6,246 |
| 4 MP | screen | 95,808 | 78,558 | 239,720 | 172,819 |
| 4 MP | map | 2,536,478 | 3,131,274 | 3,966,900 | 3,869,127 |
| 4 MP | photo | 2,187,480 | 2,739,084 | 3,995,234 | 3,654,540 |
| 4 MP | indexed | 15,806 | 7,742 | 45,552 | 21,483 |
| 12 MP | screen | 1,906,155 | 2,202,820 | 3,502,989 | 3,261,492 |
| 12 MP | map | 6,587,068 | 8,383,860 | 10,420,811 | 10,165,516 |
| 12 MP | photo | 6,719,187 | 8,554,580 | 12,133,386 | 11,306,861 |
| 12 MP | indexed | 48,352 | 21,064 | 121,343 | 57,986 |

## Whole-image RGB8 decode with system libjxl in milliseconds

| Size | Content | JXL 1t | JXL 2t | JXL 4t | JXL 8t | WebP 1t | Crop PNG 1t |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | screen | 8.230 | 9.953 | 9.117 | 9.441 | 0.193 | 0.154 |
| 512 × 512 | map | 46.170 | 46.248 | 46.087 | 46.125 | 2.183 | 1.231 |
| 512 × 512 | photo | 46.604 | 46.628 | 46.648 | 46.631 | 3.367 | 1.649 |
| 512 × 512 | indexed | 4.738 | 6.048 | 5.638 | 6.017 | 0.748 | 0.625 |
| 1 MP | screen | 41.898 | 42.229 | 42.400 | 42.197 | 2.205 | 0.801 |
| 1 MP | map | 208.889 | 208.758 | 209.443 | 209.003 | 9.874 | 4.818 |
| 1 MP | photo | 191.056 | 191.249 | 190.707 | 191.625 | 12.671 | 6.016 |
| 1 MP | indexed | 20.253 | 20.848 | 21.410 | 21.492 | 4.232 | 2.891 |
| 4 MP | screen | 68.513 | 44.480 | 35.685 | 30.411 | 15.721 | 5.850 |
| 4 MP | map | 871.444 | 441.727 | 226.681 | 174.611 | 37.622 | 18.997 |
| 4 MP | photo | 768.187 | 390.537 | 199.587 | 149.295 | 41.498 | 21.554 |
| 4 MP | indexed | 183.468 | 102.318 | 65.066 | 60.244 | 20.943 | 11.360 |
| 12 MP | screen | 2027.967 | 1049.261 | 608.724 | 380.437 | 103.680 | 34.705 |
| 12 MP | map | 2808.314 | 1460.271 | 783.638 | 565.627 | 149.847 | 54.392 |
| 12 MP | photo | 2605.753 | 1352.151 | 716.948 | 460.870 | 164.163 | 64.061 |
| 12 MP | indexed | 564.887 | 329.332 | 214.212 | 168.159 | 91.848 | 33.792 |

## Whole-image RGB8 decode with zenjxl-decoder in milliseconds

| Size | Content | JXL 1t | JXL 2t | JXL 4t | JXL 8t | WebP 1t | Crop PNG 1t |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | screen | 7.079 | 7.971 | 7.956 | 7.996 | 0.189 | 0.155 |
| 512 × 512 | map | 40.378 | 44.026 | 44.144 | 44.121 | 1.908 | 1.206 |
| 512 × 512 | photo | 39.565 | 42.568 | 45.143 | 42.541 | 3.127 | 1.621 |
| 512 × 512 | indexed | 4.127 | 4.076 | 4.028 | 4.096 | 0.608 | 0.624 |
| 1 MP | screen | 35.449 | 38.871 | 38.969 | 39.069 | 2.237 | 0.805 |
| 1 MP | map | 191.826 | 202.000 | 202.281 | 202.732 | 8.936 | 4.822 |
| 1 MP | photo | 170.120 | 179.235 | 181.814 | 183.451 | 11.893 | 5.992 |
| 1 MP | indexed | 13.699 | 12.144 | 6.153 | 6.251 | 3.717 | 2.900 |
| 4 MP | screen | 30.980 | 24.741 | 22.316 | 23.936 | 13.060 | 5.778 |
| 4 MP | map | 807.680 | 421.152 | 217.317 | 131.104 | 32.517 | 19.002 |
| 4 MP | photo | 722.994 | 375.914 | 195.066 | 123.592 | 36.973 | 21.470 |
| 4 MP | indexed | 135.688 | 78.464 | 50.601 | 49.648 | 18.590 | 11.335 |
| 12 MP | screen | 1832.042 | 933.031 | 499.186 | 346.621 | 93.473 | 34.679 |
| 12 MP | map | 2587.274 | 1305.135 | 687.427 | 473.070 | 137.673 | 54.324 |
| 12 MP | photo | 2324.560 | 1198.391 | 627.332 | 339.096 | 153.641 | 63.815 |
| 12 MP | indexed | 422.348 | 215.137 | 116.864 | 89.197 | 85.642 | 33.841 |

## Totals

JXL versus WebP is 21,980,121 versus 27,387,888 bytes overall (-19.75%). JXL is smaller on 10/16 images.
JXL versus crop PNG is 21,980,121 versus 37,672,163 bytes overall (-41.65%). JXL is smaller on 16/16 images.
JXL versus optimized PNG is 21,980,121 versus 35,536,938 bytes overall (-38.15%). JXL is smaller on 16/16 images.

### libjxl decode time summed over sixteen images

| Implementation | 1t ms | 2t ms | 4t ms | 8t ms |
| --- | ---: | ---: | ---: | ---: |
| jxl | 10466.374 | 5742.038 | 3421.991 | 2562.184 |
| webp | 660.795 | — | — | — |
| png | 262.895 | — | — | — |

### zenjxl-decoder decode time summed over sixteen images

| Implementation | 1t ms | 2t ms | 4t ms | 8t ms |
| --- | ---: | ---: | ---: | ---: |
| jxl | 9365.809 | 5082.856 | 2946.597 | 2106.521 |
| webp | 604.184 | — | — | — |
| png | 262.369 | — | — | — |


## Receipts

Peak timing-process RSS was 0.61 GiB. The retained external receipt
`imi-jxl-modular-e13-2026-11-30-receipts.tar.gz` has 242,687 bytes and XXH3-128
`6691e00f2c961756fbf202c23b1115ed`. It contains the encoded sizes, exact-pixel
oracles, original failed attempts, all 128 complete timing groups,
the harness sources and the scripts used to generate the tables.
