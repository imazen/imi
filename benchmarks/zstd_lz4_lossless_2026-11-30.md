# Zstandard and LZ4 on lossless screenshots and plots

Independent 256 KiB Zstandard blocks at level 19 cut the three retained
PNG-gap cases from 1,093,076 to 452,643 bytes. On Zen 4, their sum of
one-thread median decode times fell from 10.286 to 1.507 ms. LZ4HC blocks
took 0.714 ms and occupied 675,829 bytes. A Zstandard wrapper around
existing IMI files saved 0.16% across all 45 images.

## PNG-gap cases

These are the three dictionary witnesses from the [lossless cohort](v4_decoder_lossless_2026-11-29.md#lossless-cohort-at-effort-75).
All sizes are bytes. Whole means one compressed stream for the pixel raster.
Blocks are independent groups of whole rows, capped at 256 KiB for these images.

| Image | IMI | PNG | Zstd 19 whole | Zstd 19 blocks | LZ4HC 12 blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `18276` | 40,366 | 21,944 | 23,827 | 29,017 | 48,653 |
| `18217` | 189,724 | 75,044 | 45,986 | 58,425 | 98,172 |
| `17058` | 862,986 | 441,966 | 305,647 | 365,201 | 529,004 |
| Total | 1,093,076 | 538,954 | 375,460 | 452,643 | 675,829 |

Each cell below sums the per-image medians in milliseconds. A dash denotes
a single-stream candidate measured at one thread.

| Decode path | Bytes | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| IMI V4 | 1,093,076 | 10.286 | 5.828 | 3.834 | 2.373 |
| Zstd 19 whole | 375,460 | 1.200 | — | — | — |
| Zstd 12 blocks | 495,092 | 1.381 | 1.054 | 0.445 | 0.475 |
| Zstd 19 blocks | 452,643 | 1.507 | 0.975 | 0.478 | 0.508 |
| LZ4HC 12 blocks | 675,829 | 0.714 | 0.576 | 0.239 | 0.316 |

Zstd 19 blocks used 14.7%, 16.7%, 12.5% and 21.4% of IMI decode time at
1, 2, 4 and 8 threads. The largest individual ratio across these three
files was 38.4% for `17058` at eight threads. All three block candidates
had a higher sum of medians at eight threads than at four. For example,
`18276` has three blocks, and Zstd 19 took 0.032 ms at four threads and
0.079 ms at eight.

## Full cohort

The size rule selects the smaller of the complete IMI file and the
prototype raw-pixel block file for each image. It measures the savings
available to a per-image selector.

| Cohort | Images | IMI bytes | IMI or Zstd 12 blocks | IMI or LZ4HC 12 blocks |
| --- | ---: | ---: | ---: | ---: |
| Web screenshots | 20 | 5,026,424 | 4,609,573 | 4,816,504 |
| Mobile screenshots | 17 | 13,681,196 | 13,654,597 | 13,681,196 |
| Plots | 4 | 1,927,578 | 926,490 | 1,147,329 |
| Photographs | 4 | 30,725,999 | 30,725,999 | 30,725,999 |
| Total | 45 | 51,361,197 | 49,916,659 | 50,371,028 |

Zstd blocks saved 2.8% across the cohort and won 13 files. LZ4HC blocks
saved 1.9% and won six files. Applying either block mode across the full
cohort yielded 98,238,647 bytes for Zstd and 111,633,340 bytes for LZ4HC.
The Zstd wrapper yielded 51,281,150 bytes and the LZ4HC wrapper yielded
51,451,082 bytes.

Timing also covers screenshots `18231`, `18415`, `18399`, `18005` and
photograph `13005`. Here are the sums of the eight per-image medians in
milliseconds.

| Decode path | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| IMI V4 | 57.994 | 32.302 | 20.359 | 11.777 |
| Zstd 12 blocks | 19.665 | 10.447 | 6.368 | 3.657 |
| Zstd 19 blocks | 24.985 | 13.025 | 6.884 | 4.390 |
| LZ4HC 12 blocks | 8.444 | 4.839 | 2.826 | 2.385 |
| Zstd 12 wrapped IMI | 58.455 | 32.834 | 20.726 | 12.593 |
| LZ4HC 12 wrapped IMI | 58.406 | 32.826 | 20.732 | 12.745 |

The closest raw-block result to IMI on an individual file was Zstd 19
on `13005` at one thread, 18.485 versus 18.543 ms. It used 9,794,689 bytes
versus 5,663,774. At eight threads the Zstd and LZ4HC wrappers were 6.9%
and 8.2% slower in aggregate, respectively. The same-binary IMI A/A
median ratios across all cells ranged from 0.953 to 1.067. The smaller
wrapper differences at one through four threads fall within this spread.

## Method

IMI source `786e08fcc76cba8350b5d334f3cc23dab06bdf40` used the default V4
feature graph and lossless effort 7.5. The 45 source PNGs stored 8-bit RGB
or indexed color. Every IMI file and prototype stream reproduced the
expanded PNG pixel bytes. The optional bytewise vertical delta resets
at each block boundary. Reversing it is included when timing that mode.
The byte tables above use raw-pixel modes, which gave the smallest results
for all three PNG-gap cases.

The release probe linked [Zstandard 1.6.0](https://github.com/meta/zstd/releases/tag/v1.6.0)
with its x86-64 assembly enabled and [LZ4 1.11.1](https://github.com/lz4/lz4/releases/tag/v1.11.1)
using the optimized safe block decoder. LZ4HC 12 is the encoder setting.
The probe tested Zstd levels 3 and 12 across the cohort and level 19 on
the eight timing inputs. Each prototype adds 32 bytes per file and a
4-byte payload length and 16-byte XXH3-128 digest per block. These are
probe sizes for pixel storage and framing. They exclude integration into
the IMI record directory and its metadata.

The in-memory probe ran on a Ryzen 9 7900X with separate physical cores
assigned through `taskset`, one file and worker count per process, under
the IMI host lock. The `measure <input-dir> <threads> <result.json>` entry
point used zenbench `73302a1` for 24 interleaved rounds per cell. Timing
includes compressed-block digest verification, predictor reversal when
used, and dispatch into a resident worker pool. IMI uses the public
`decode_into_threads` API. The wrapper includes both stages. Output
buffers are reused. The prototype block index is prepared before timing.
File I/O is outside both timers.

The two timing sessions recorded 0.17 and 0.60 GiB peak RSS for the
probe processes and peak system load of 1.52 and 3.10, respectively.
These are exploratory same-binary measurements with resource gating
disabled. Layout-randomized A/A, integrated streaming and region decode,
and native ARM timing remain open. The raw size rows, 32 timing receipts
and probe source are retained outside Git.
