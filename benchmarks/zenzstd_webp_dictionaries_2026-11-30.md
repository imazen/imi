# zenzstd, lossless WebP, dictionaries and browser size

The three [PNG-gap cases](v4_decoder_lossless_2026-11-29.md#lossless-cohort-at-effort-75)
total 1,093,076 bytes in IMI and 331,406 in lossless WebP. zenzstd's
level-15 pixel blocks total 518,176 bytes, 3.9% below the source PNGs and
56.4% above WebP. On the same level-19 frames from C Zstandard, the stock
Rust decoder took 2.718 ms at one thread across these three images.
The C decoder took 1.526 ms and the IMI decoder took 10.471 ms.

The measured sources are IMI `786e08fc`, zenzstd `21ba0c2` and
[C Zstandard 1.6.0](https://github.com/meta/zstd/releases/tag/v1.6.0).

## Compression on identical pixels

All sizes are bytes. Zstd blocks contain whole rows up to 256 KiB and
have the same probe framing as the [previous comparison](zstd_lz4_lossless_2026-11-30.md).
The whole-image columns use a single stream. The source PNGs retain their
ancillary chunks, and the new pixel-only WebP and Zstandard files omit them.
The PNG files' ancillary bytes total 850 in the three gap cases and 19,346
across all 45 files.

| Image | IMI | Source PNG | Lossless WebP | zenzstd 15 whole | zenzstd 15 blocks | C Zstd 19 whole | C Zstd 19 blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `18276` | 40,366 | 21,944 | 17,882 | 27,841 | 34,588 | 23,827 | 29,017 |
| `18217` | 189,724 | 75,044 | 34,500 | 53,505 | 67,309 | 45,986 | 58,425 |
| `17058` | 862,986 | 441,966 | 279,024 | 348,555 | 416,279 | 305,647 | 365,201 |
| Total | 1,093,076 | 538,954 | 331,406 | 429,901 | 518,176 | 375,460 | 452,643 |

Whole-image zenzstd 15 is 29.7% above WebP on these files. Whole-image
C Zstd 19 is 13.3% above. C Zstd 19 blocks are 36.6% above WebP.

| Cohort | Images | IMI | PNG | Lossless WebP | Smaller of IMI and zenzstd 15 blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web screenshots | 20 | 5,026,424 | 5,472,063 | 3,571,164 | 4,603,988 |
| Mobile screenshots | 17 | 13,681,196 | 17,339,258 | 12,470,254 | 13,651,983 |
| Plots | 4 | 1,927,578 | 1,137,717 | 735,526 | 986,889 |
| Photographs | 4 | 30,725,999 | 43,896,900 | 32,105,852 | 30,725,999 |
| Total | 45 | 51,361,197 | 67,845,938 | 48,882,796 | 49,968,859 |

The exact image criterion was expanded RGB8 byte equality. All 270
zenzstd combinations (45 files, levels 3/12/15, whole/blocks) passed
both zenzstd and C Zstandard decode. All 45 WebP files, encoded with
zenwebp `162e05de` at method 6 and quality 100, passed zenwebp and
libwebp 1.5.0 decode. zenzstd encoder levels 16–22 have a documented
correctness issue and were outside the encode comparison.

## Decode cost on Zen 4

Each cell is the sum of per-image medians in milliseconds. Both Zstd
decoders consume identical level-19 frames in the first pair of rows.
Zstd timings include block digest validation and reuse one decoder per
worker and caller-provided output. The PNG and WebP rows use their native
single-threaded readers. The WebP/PNG run is a separate binary with its
own PNG control, which took 3.480 ms across the three cases.

| Decode route | Images | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| C Zstd 19 blocks | 3 | 1.526 | 0.794 | 0.430 | 0.511 |
| zenzstd on the same blocks | 3 | 2.718 | 1.367 | 0.731 | 0.661 |
| zenzstd on its own level-12 blocks | 3 | 2.747 | 1.611 | 0.780 | 0.671 |
| IMI V4 | 3 | 10.471 | 5.859 | 3.871 | 2.428 |
| PNG | 3 | 3.565 | — | — | — |
| Lossless WebP | 3 | 5.925 | — | — | — |
| C Zstd 19 blocks | 8 | 25.606 | 13.294 | 9.253 | 5.879 |
| zenzstd on the same blocks | 8 | 58.091 | 32.225 | 20.926 | 11.456 |
| IMI V4 | 8 | 62.694 | 35.909 | 25.253 | 15.036 |
| PNG | 8 | 50.194 | — | — | — |
| Lossless WebP | 8 | 102.759 | — | — | — |

The trials used 24 interleaved rounds per cell on the Ryzen 9 7900X, with
one process per image and thread count, physical core affinity and the
IMI host lock. The Rust A/A ratios on the same C frames ranged from 0.901
to 1.070. These are exploratory measurements from a single link layout.
Native ARM, cold I/O and region reads remain open.

## Shared dictionaries and metadata

The held-out split retains all variants of each selected page or
plot family together. The study trained formatted dictionaries with
Zstandard's reference trainer on 29 other images. The pixel trainer used
924 samples (5,932,344 raw bytes). The metadata trainer used 29 bundles
(13,016 bytes). Both implementations decoded each of the 236 accepted
variants, and the output was compared byte for byte. Dictionary download
is charged once per cohort in the rows below. For per-file distribution,
each file would carry or otherwise acquire its dictionary.

| Held-out data | Level 12 encoder | Block target | Plain | With 8 KiB pixel dictionary, including dictionary | Saving |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 screenshots and plots | C Zstd | 32 KiB | 3,044,843 | 2,869,051 | 5.77% |
| 12 screenshots and plots | C Zstd | 256 KiB | 2,440,610 | 2,345,487 | 3.90% |
| 12 screenshots and plots | zenzstd | 32 KiB | 3,162,043 | 3,175,853 | −0.44% |
| 12 screenshots and plots | zenzstd | 256 KiB | 2,559,600 | 2,568,199 | −0.34% |
| Three gap cases | C Zstd | 32 KiB | 654,989 | 631,047 | 3.66% |
| Three gap cases | C Zstd | 256 KiB | 495,092 | 502,726 | −1.54% |

Across the three gap files, decoding C-level-12 32 KiB blocks on one
thread took 3.721 ms without the dictionary and 4.269 ms with it in
zenzstd. The C decoder took 1.834 and 2.097 ms in the same run. For
256 KiB blocks the zenzstd pair was 2.706 and 3.072 ms. The timings
reuse the decoder and include dictionary application per frame.

The 32 KiB dictionary gave no net size win in either encoder across the
held-out screenshots and plots. The zenzstd encoder uses the history
bytes and repeat offsets from a formatted dictionary. It adapts its own
entropy tables. This experiment leaves the cause of the small pixel
gains unmeasured.

The 13 held-out ancillary bundles include their original chunk framing
and total 4,864 bytes. The current IMI seeded pack produced 4,594 bytes.
A separately trained 1 KiB metadata dictionary reached 3,765 bytes
with C Zstd and 4,211 with zenzstd, including the dictionary and probe
framing. Reusing the trained pixel dictionary yielded 5,003 and 5,219
bytes respectively, even if the dictionary bytes were already paid.
Putting all 45 files' ancillary chunks in one ordinary compressed
stream took 4,267 bytes with C Zstd or 5,253 with zenzstd, compared with
19,346 original bytes. That trades independent read access for cross-file
matches.

Nineteen files contained ICC profiles. There were two exact raw profiles
(480 and 520 bytes) and two exact original compressed ICC chunks (342 and
320 bytes). The 19 original chunks sum to 6,124 bytes. Storing each chunk
once costs 662 bytes before references. With one selector byte per image
and one byte for the profile count, the model costs 708 bytes. The
[existing IMI seeded metadata pack](../docs/METADATA_COMPRESSION.md)
packed the two raw ICC blobs to 359 and 365 bytes respectively. Its size
on all 45 ancillary bundles was 18,680 bytes. The ICC-sharing byte model
assumes an enclosing archive with a profile table.

## Wasm cost and reuse

The existing strict-SIMD still-image polyfill was relinked from the same
source using `nightly-2026-09-02`, wasm-bindgen 0.2.127 and Binaryen 132
`-Oz`. The comparison adds a block decoder export and then a separate
formatted-dictionary parser export.

| Module | Stripped Wasm | Gzip 9 | Brotli 11 | Brotli delta |
| --- | ---: | ---: | ---: | ---: |
| IMI polyfill | 660,918 | 263,525 | 213,959 | — |
| IMI plus zenzstd decode | 697,960 | 279,233 | 226,812 | +12,853 |
| IMI plus zenzstd decode and dictionary loading | 702,551 | 281,019 | 228,539 | +14,580 |

The dictionary probe enabled `fuzz_exports` to reach zenzstd's existing
dictionary parser. A shipping consumer would need an approved integration
boundary. The module sizes exclude the dictionary contents. Node decoded
234 plain frames per augmented module, and the dictionary module also
checked 234 dictionary-compressed pixel blocks and 13 metadata blocks.
All outputs matched. The binding probes grew from 18 to 41 linear-memory
pages over the test,
including JS bridge and output buffers. This is an observed high-water
mark for those calls. Browser runtime, bounded worker memory and the size
of a custom IMI LZ mode remain unmeasured.

IMI already has [16-lane rANS](../imij/src/rans.rs),
[canonical length-limited Huffman](../imij/src/huffman.rs), integer tokens
and a bounded [seeded LZ4 pack](../imij/src/metadata_pack.rs). The rANS
format is tied to lanes and residual contexts. Reusing its machinery for
literals or LZ commands takes a new model and stream. An IMI-native mode
also needs a match finder, an encoder parse priced by bytes, repeat
offsets, checked fast overlapping copies and seekable restart framing.
The existing LZ4 pack measured 873,671 bytes across the three gap
rasters when applied to 64 KiB row blocks. WebP lossless also uses
color indexing, a recent-color cache and [two-dimensional distance coding](https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification#distance_mapping).
An entropy-coder change alone leaves those modeling differences in place.

The measurement supports testing an IMI-native mode against the measured
Zstd and WebP points. Keeping an IMI-specific prototype in IMI would let
it reuse private encode/decode machinery and preserve the existing
region and resource contracts. A separate generic crate is justified
when another codec needs the same LZ layer. Standard Zstd compatibility
can use the separate zenzstd crate. The Wasm delta comes from the code
kept by the linker and its integration, including any duplicate tables
or kernels.

## SWE-2.1 decoder optimization pass

On the `18217` level-19 block profile, `memmove` accounted for 39.8%
of sampled cycles, the fused sequence decoder for 36.9%, and FSE
table building for 12.7%. The lane tested caching and reusing decoded
FSE tables, followed by a second candidate that also used disjoint
copies in the flat buffer. Native before/after inputs were the same
frozen C Zstd frames. The following are one-thread changes in median
decode time from 24 interleaved rounds on Zen 4.

| Candidate | `18217` | `17058` |
| --- | ---: | ---: |
| Reuse FSE tables | −1.0% | −1.8% |
| FSE reuse plus disjoint copies | −0.4% | −1.6% |

Both candidates fell below the pass's 5% performance gate. Their
results are exploratory and the patches remain outside main. The
Wasm and dictionary measurements above use the stock decoder.
