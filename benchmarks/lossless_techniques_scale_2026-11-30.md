# Lossless WebP techniques at four raster sizes

This extends the [initial technique comparison](zstd_brotli_webp_techniques_2026-11-30.md)
to four exact raster sizes and independently decodable row bands.

| Requested size | Dimensions | Pixels |
| --- | --- | ---: |
| 512 × 512 | 512 × 512 | 262,144 |
| 1 MP | 1000 × 1000 | 1,000,000 |
| 4 MP | 2000 × 2000 | 4,000,000 |
| 12 MP | 4000 × 3000 | 12,000,000 |

Each size has one RGB8 photo crop, one map-scan crop, one screenshot witness,
and one synthetic eight-color witness. The photo and map come from
`12026` and `15017`. The 12 MP screenshot witness joins four distinct
2000 × 1500 crops (`18226`, `18234`, `18248`, `18252`). Smaller
witnesses crop that same composite. The indexed pattern is generated
deterministically from eight colors and repeated shapes. All inputs
use their original sample resolution. The four content families are
matched witnesses, with one source per family.

## Coverage

The whole-image encoder is frozen zenwebp `162e05de`, lossless method 6
and effort 100. The twelve routes include a full control, individual
palette, cache, distance, prediction, subtract-green, cross-color and
spatial Huffman ablations, a combined color-transform ablation, a
cache-and-distance pair, a literal-or-cache raster, and a combined
ablation. “Linear” emits valid WebP `distance + 120` codes and uses
their costs in the parser. The local two-dimensional search remains
available. Disabling prediction also disables dependent cross-color
prediction. The literal-or-cache arm disables main-raster copies
and retains the cache selector and transform subimage encoding.

The band prototype runs full, linear, no cache, cache-and-linear and
combined. Each band is an independent WebP stream with whole rows up
to 256 KiB of RGB. Its packet adds 32 fixed bytes and a 20-byte
length-and-digest record per band, including the WebP wrapper in each
band's measured bytes. The experiment uses restart boundaries suitable
for a potential IMI route. Timings belong to the VP8L implementation.

The native controls use IMI V4 at effort 7.5 on the same pixels, and
256 KiB independent blocks for C Zstd 12 and LZ4HC 12. C Zstd and
zenzstd decode the same Zstd streams. Raw RGB, subtract-green and
palette indexing use the same admission geometry. Palette indexing
is eligible exactly where the image has at most 256 colors. Table
storage and per-block framing are charged. IMI uses its normal
encoder and decoder.

Every generated WebP output was independently decoded with libwebp and
checked byte for byte. Both Zstd implementations decode the Zstd witness
bytes exactly, and the native C LZ4 outputs also passed an independent
block parser. The compared RGB8 images have matching XXH3-128 identities
across all study arms. The bare PNGs are locally re-encoded crop files
used as a positive pixel and decode control.

Native timing uses one process per case on a Ryzen 9 7900X, 24 interleaved
rounds, taskset physical-core affinity, the IMI host lock, a reused
output buffer and same-binary A/A arms. Native and band routes use
1, 2, 4 and 8 workers. Whole WebP is a serial stream. Band and block
timings include XXH3-128 verification, worker dispatch, and any inverse
transforms. The runs are exploratory with no layout-randomized gate.
Native ARM, first-row publication and a production IMI-native LZ syntax
remain unmeasured.

## Whole-image results

Each cell gives the change in bytes and one-thread decode time. Each
number sums the two independent map and screenshot observations before
normalizing to the full control at the same size. The indexed and
photographic results remain separate below.

| Disabled feature | 512 × 512 | 1 MP | 4 MP | 12 MP |
| --- | ---: | ---: | ---: | ---: |
| Two-dimensional distances | +1.1% / -1.5% | +0.5% / -9.3% | +0.3% / -0.6% | +0.1% / -0.1% |
| Color cache | +0.0% / -6.4% | +0.2% / -12.2% | +0.5% / -10.4% | +0.1% / -3.6% |
| Both cache and 2D distances | +1.2% / -6.1% | +0.7% / -15.6% | +0.7% / -13.5% | +0.1% / -4.8% |
| Palette | +0.2% / +5.8% | +0.0% / +0.2% | +0.0% / -0.0% | +0.0% / -0.2% |
| Spatial prediction | +37.7% / -25.0% | +36.9% / -17.0% | +36.0% / -19.7% | +46.0% / -14.8% |
| Subtract green | +0.0% / -0.0% | +0.3% / -0.1% | +0.1% / -0.9% | +1.4% / -0.7% |
| Cross-color transform | +1.7% / -3.7% | +1.4% / -4.5% | +1.5% / -5.8% | +1.1% / -2.5% |
| Both color transforms | +15.6% / -6.2% | +19.3% / -5.6% | +17.0% / -5.4% | +15.0% / -1.9% |
| Spatial Huffman groups | +3.4% / -10.7% | +2.8% / -11.6% | +2.1% / -8.6% | +2.8% / -3.0% |
| Main-raster LZ copies | +5.9% / +52.7% | +11.5% / +60.6% | +17.6% / +58.6% | +19.2% / +24.0% |
| Combined | +56.4% / -46.6% | +59.6% / -49.9% | +56.8% / -49.0% | +76.0% / -30.9% |

Two-dimensional distance codes have different byte effects by content.
This table shows the exact byte penalty of linear distances and the
observed time change on the screenshot and the indexed witnesses.

| Size | Screenshot bytes / time | Indexed bytes / time | Photo bytes / time |
| --- | ---: | ---: | ---: |
| 512 × 512 | +10.5% / -0.1% | +10.3% / +6.0% | +0.4% / -1.4% |
| 1 MP | +10.3% / -0.0% | +12.5% / +0.4% | +0.9% / -0.2% |
| 4 MP | +10.0% / -0.0% | +15.9% / -0.1% | +2.5% / -0.5% |
| 12 MP | +0.8% / +0.0% | +16.7% / -0.1% | -0.3% / -5.0% |

## Restartable row bands

These cells sum the map and screenshot medians in milliseconds. The
whole column is a one-thread control in the same binary. Banded bytes
include the full packet overhead. The color-cache and linear interaction
is listed as a change from full bands at the same worker count.

| Size | Whole bytes | Full band bytes | Whole 1t | Band 1t | Band 2t | Band 4t | Band 8t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 191,762 | 190,266 | 2.070 | 1.997 | 1.205 | 0.783 | 0.796 |
| 1 MP | 799,196 | 783,862 | 9.006 | 8.175 | 4.098 | 2.275 | 2.304 |
| 4 MP | 3,209,832 | 3,130,794 | 40.543 | 35.219 | 18.639 | 9.237 | 8.872 |
| 12 MP | 10,586,680 | 10,220,488 | 227.370 | 124.411 | 62.972 | 31.993 | 16.896 |

| Band variant | Size | Bytes change | 1t change | 2t change | 4t change | 8t change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 512 × 512 | +1.7% | -3.4% | -5.4% | -0.9% | -0.6% |
| Linear | 1 MP | +1.6% | -1.7% | -2.0% | -3.1% | -3.5% |
| Linear | 4 MP | +1.8% | -2.0% | -2.3% | -1.6% | -10.3% |
| Linear | 12 MP | +1.6% | -1.5% | -2.0% | -1.4% | -1.6% |
| No cache | 512 × 512 | +0.0% | +0.0% | -0.2% | -0.1% | -0.2% |
| No cache | 1 MP | +0.0% | -0.0% | -0.0% | -0.1% | -1.0% |
| No cache | 4 MP | +0.3% | -4.0% | -5.2% | -3.8% | -13.2% |
| No cache | 12 MP | +0.1% | -1.4% | -1.1% | -1.1% | -1.3% |
| Linear and no cache | 512 × 512 | +1.7% | -3.5% | -5.6% | -1.2% | -0.7% |
| Linear and no cache | 1 MP | +1.6% | -2.5% | -2.5% | -3.0% | -3.6% |
| Linear and no cache | 4 MP | +2.1% | -6.3% | -7.8% | -5.9% | -3.5% |
| Linear and no cache | 12 MP | +1.7% | -2.9% | -2.3% | -3.0% | -0.6% |
| Combined | 512 × 512 | +58.0% | -42.6% | -43.8% | -38.8% | -38.1% |
| Combined | 1 MP | +64.6% | -42.8% | -43.2% | -42.9% | -42.6% |
| Combined | 4 MP | +63.4% | -44.5% | -44.8% | -43.8% | -48.7% |
| Combined | 12 MP | +78.9% | -45.0% | -43.5% | -44.5% | -43.4% |

## Native controls

The map and screenshot sums use the same RGB8 pixels and the same 256 KiB
unit target for Zstd and LZ4. Each cell gives bytes and summed decode
milliseconds at 1 / 2 / 4 / 8 threads. Rates for all 16 images and
per-case timings are in the study receipts.

| Size | Encoder and decoder | Bytes | 1t | 2t | 4t | 8t |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | IMI V4 | 198,830 | 1.062 | 0.650 | 0.511 | 0.447 |
| 512 × 512 | C Zstd RGB | 299,706 | 0.374 | 0.253 | 0.190 | 0.240 |
| 512 × 512 | C Zstd subtract-green | 297,138 | 0.747 | 0.538 | 0.286 | 0.330 |
| 512 × 512 | zenzstd on C Zstd RGB | 299,706 | 1.032 | 0.784 | 0.442 | 0.466 |
| 512 × 512 | LZ4HC | 334,177 | 0.138 | 0.126 | 0.099 | 0.141 |
| 1 MP | IMI V4 | 811,555 | 4.373 | 2.471 | 1.765 | 1.455 |
| 1 MP | C Zstd RGB | 1,275,791 | 1.594 | 0.815 | 0.507 | 0.495 |
| 1 MP | C Zstd subtract-green | 1,219,011 | 3.029 | 1.550 | 0.926 | 0.820 |
| 1 MP | zenzstd on C Zstd RGB | 1,275,791 | 4.295 | 2.158 | 1.235 | 1.257 |
| 1 MP | LZ4HC | 1,393,270 | 0.574 | 0.297 | 0.181 | 0.193 |
| 4 MP | IMI V4 | 3,248,903 | 18.054 | 10.314 | 6.111 | 3.934 |
| 4 MP | C Zstd RGB | 5,066,739 | 6.451 | 3.372 | 1.731 | 1.214 |
| 4 MP | C Zstd subtract-green | 4,856,237 | 9.898 | 5.103 | 2.632 | 1.643 |
| 4 MP | zenzstd on C Zstd RGB | 5,066,739 | 18.009 | 9.546 | 4.717 | 2.697 |
| 4 MP | LZ4HC | 5,535,093 | 2.558 | 1.444 | 0.857 | 0.778 |
| 12 MP | IMI V4 | 10,517,026 | 55.415 | 31.254 | 19.541 | 10.464 |
| 12 MP | C Zstd RGB | 18,114,801 | 21.615 | 11.093 | 6.032 | 3.812 |
| 12 MP | C Zstd subtract-green | 17,316,633 | 29.864 | 15.205 | 7.969 | 4.521 |
| 12 MP | zenzstd on C Zstd RGB | 18,114,801 | 63.531 | 32.359 | 16.522 | 9.116 |
| 12 MP | LZ4HC | 20,042,689 | 8.249 | 4.767 | 3.491 | 3.155 |

Indexed Zstd includes its full color table. Both rows use the same
C Zstd decoder and include reconstruction to RGB in each median.

| Size | RGB bytes | Palette bytes | RGB 1t | Palette 1t | RGB 8t | Palette 8t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 2,750 | 1,940 | 0.035 | 0.177 | 0.045 | 0.109 |
| 1 MP | 13,901 | 7,580 | 0.198 | 0.676 | 0.103 | 0.198 |
| 4 MP | 41,115 | 30,065 | 0.961 | 2.783 | 0.290 | 0.550 |
| 12 MP | 124,538 | 92,415 | 2.771 | 8.218 | 1.404 | 1.785 |

## Decode and size trade-offs

- Two-dimensional distance codes reduced size on all 16 restartable band
  witnesses. Switching to linear distances added 1.6–1.8% to the combined
  map and screenshot band totals. At 12 MP, measured linear-band decode
  was 1.4–2.0% faster across worker counts. Differences of this size need
  a tighter timing control. Whole-image gains were largest on indexed
  and screenshot content.
- On the 1 and 4 MP screenshots, removing the color cache increased
  sizes by 11.7% and 14.8% and reduced median one-thread decode from
  1.190 to 0.628 ms and from 5.968 to 3.607 ms. The 512 × 512 and 12 MP
  screenshot full encodes already selected cache-free streams.
- Spatial prediction produced the largest single byte effect on the map
  and screenshot totals. At 12 MP, removing it raised the total by 46.0%
  and reduced decode time by 14.8%. Removing main-raster LZ copies raised
  bytes by 19.2% and decode time by 24.0%. Removing the palette raised
  indexed-witness sizes by 23.3–52.9%.
- At 12 MP, the map and screenshot totaled 10.52 MB in IMI, 10.59 MB
  in whole WebP, 10.22 MB in restartable WebP bands, 17.32 MB in
  subtract-green Zstd, and 20.04 MB in LZ4HC. The band experiment and
  native controls used separately built decoder probes on the same
  pinned host. Band parallelism improved throughput at this scale.
  The smaller cases can pay more in framing and worker dispatch.

## Receipts

All 192 whole-image WebP files and 80 band packets passed the pixel
oracle. The band packets contain 4,120 independently verified WebP
bitstreams. There are 69 exact native packet variants and 144 timing
groups: 16 whole-image, 64 band and 64 native. Observed same-binary A/A
ranges were −0.24% to +0.32% for whole WebP, −3.25% to +10.32% for
the bands, and −11.18% to +24.50% for native comparisons. The largest
native swings occurred in small multithreaded indexed cases.
Peak timing-run RSS was 0.77 GiB for whole WebP, 0.46 GiB for bands,
and 0.41 GiB for the native controls.

The retained `imi-lossless-techniques-2026-11-30-receipts.tar.gz`
has 1,378,458 bytes and canonical XXH3-128
`3e4b634100b65b51111e542f348f1819`. It contains the fixture generator,
frozen probe source and dependency manifests, timing commands,
per-case bytes and medians, and all 144 raw timing groups.
Run `python summary.py` in the corresponding study directory with its
preparation receipts and packet files to recheck completeness and render
the per-case summaries. The native control uses IMI `1f0fef00`,
zenzstd `21ba0c2`, C Zstd 1.6.0 and LZ4 1.11.1.
