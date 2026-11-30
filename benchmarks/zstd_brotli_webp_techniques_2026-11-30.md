# Zstd delivery and metadata versus WebP lossless techniques

IMI uses seeded LZ4 inside metadata and index records, and Brotli in the
browser artifact pipeline. The measurements compare each use with
Zstandard on the same bytes. They also isolate encoder choices in WebP
and apply two of its reversible pixel transforms to independent Zstd
blocks.

## Small metadata and archive bundles

The 45 PNG ancillary bundles, two unique decompressed ICC profiles and
the concatenated ancillary archive are the retained inputs from the
[previous study](zenzstd_webp_dictionaries_2026-11-30.md). All endpoints
reconstructed the exact input. The timings allocate the returned output
on all arms. C Zstd has both a reused context and a fresh one-shot
context control. Brotli uses its native one-shot buffer API, and seeded
LZ4 uses the actual IMI `pack` and `unpack` implementation.

The sizes include each native compressed stream or current IMI pack
record. Zstd and Brotli sizes exclude any new IMI method tag, inner
identity and container framing. Each decode number is the median time
to read the indicated batch on one thread.

| Input | Encoder and decoder | Bytes | Decode time |
| --- | --- | ---: | ---: |
| 45 small bundles | IMI seeded LZ4 | 18,680 | 9.4 µs |
| 45 small bundles | C Zstd 19, fresh | 17,895 | 65.9 µs |
| 45 small bundles | zenzstd 12, reused | 18,740 | 123.2 µs |
| 45 small bundles | Brotli 11 | 16,273 | 169.6 µs |
| Two raw ICCs | IMI seeded LZ4 | 724 | 1.6 µs |
| Two raw ICCs | C Zstd 19, fresh | 592 | 4.0 µs |
| Two raw ICCs | Brotli 11 | 591 | 8.6 µs |
| One pooled metadata bundle | IMI seeded LZ4 | 5,680 | 14.7 µs |
| One pooled metadata bundle | C Zstd 19, fresh | 4,158 | 5.2 µs |
| One pooled metadata bundle | Brotli 11 | 3,564 | 24.2 µs |

The fresh C Zstd decoder was about seven times slower on the small
records for 4.2% fewer bytes. On the pooled bundle it was 2.8 times
faster and used 26.8% fewer bytes than seeded LZ4. Bundling changes
random-access and admission granularity. The ICC population has two
profiles across 19 files, so the previously modeled profile table has
a larger byte effect than changing the per-profile compressor.
Plane directory pages were outside this timing set.

## Brotli and Zstd on the browser payload

These are the same three stripped SIMD128 still-image modules from the
[Wasm size study](zenzstd_webp_dictionaries_2026-11-30.md#wasm-cost-and-reuse).
The size and timing below are for the baseline 660,918-byte module.
C Brotli 1.2.0 and C Zstandard 1.6.0 wrote the respective rows. The last
row decodes the exact C Zstd 19 stream with the Rust decoder.

| Route | Bytes | One-thread decode |
| --- | ---: | ---: |
| Brotli 11 | 213,959 | 2.124 ms |
| Brotli 6 | 239,062 | 1.826 ms |
| C Zstd 3 | 263,763 | 0.590 ms |
| C Zstd 12 | 249,230 | 0.607 ms |
| C Zstd 19, fresh | 227,386 | 0.828 ms |
| zenzstd on C Zstd 19, fresh | 227,386 | 2.219 ms |

C Zstd 19 is 6.3% larger and 2.6× faster to decode than Brotli 11. It
also beats Brotli 6 on both measures here. The two augmented modules
give the same direction at level 19, with 6.2–6.3% larger files than
Brotli 11 and 0.565–0.584 ms decode versus 1.652–1.682 ms. The single
stream library timings exclude browser transfer, compilation, JS
startup and fetch policy.

For precompressed HTTP assets, a negotiated Zstd variant can trade
transfer bytes for client decode time. Brotli 11 retains the smallest
download from these tests. Cloudflare's Compression Rules choose an
encoding according to client support, and the site configuration and
asset route determine what actually gets served. [Cloudflare compression rules](https://developers.cloudflare.com/rules/compression-rules/settings/)

## WebP on eight screenshots and plots

The experiment froze zenwebp `162e05de` at method 6 and effort 100.
The complete encoding reproduced the retained WebP files byte for byte
for the eight old timing inputs. The ninth input `17001` adds an indexed
plot. For each change the encoder retained all its remaining choices.
For linear distances the encoder emitted the valid `distance + 120`
codes and priced them during parsing. Its local match search remained
available. Disabling prediction also disables cross-color when the
predictor would have enabled it. The combined case disables palette,
cache, 2D distance codes, predictor, color transforms and spatial
Huffman groups. Standard LZ77 copies and Huffman coding remain active.

Both zenwebp and libwebp independently reconstructed all 72 encoded
files as exact RGB8. The same zenwebp decoder read each file into a
caller-provided output buffer. Each row below sums per-image medians
and bytes for the eight non-photographic inputs.

| WebP setting | Bytes | Byte change | Decode | Time change |
| --- | ---: | ---: | ---: | ---: |
| Full | 724,162 | — | 30.999 ms | — |
| Color cache disabled | 759,016 | +4.8% | 21.866 ms | −29.5% |
| Linear distance codes | 758,386 | +4.7% | 31.310 ms | +1.0% |
| Palette disabled | 727,172 | +0.4% | 31.899 ms | +2.9% |
| Predictor disabled | 780,930 | +7.8% | 30.523 ms | −1.5% |
| Color transforms disabled | 767,840 | +6.0% | 30.691 ms | −1.0% |
| One Huffman group | 751,014 | +3.7% | 29.814 ms | −3.8% |
| Combined | 1,025,510 | +41.6% | 16.622 ms | −46.4% |

For the three original gap images, no-cache saved 29.8% decode time
for 4.4% more bytes. The indexed plot `17001` grew from 19,162 to
22,126 bytes when palette was disabled and took 3.116 versus 2.789 ms.
The photo responded differently to the cache-free path, growing 5.6%
and taking 82.301 versus 79.108 ms. Cache and predictor decisions
therefore need to depend on content.

The identical payload A/A control had one 12.4% spread on the mobile
case. Its separate repeat is recorded below. Small aggregate time
changes are descriptive, with no layout-randomized gate. The
[WebP lossless bitstream specification](https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification)
defines the transform and distance semantics exercised here.

The mobile repeat had 5.0% A/A spread. Its no-cache stream took 3.008 ms
versus 4.500 ms for the full stream, a 33.2% decrease. The original
observation was a 40.5% decrease. Both are retained.

## Palette and subtract-green in Zstd blocks

The same nine RGB8 rasters were written as raw RGB and subtract-green
RGB in independent whole-row blocks up to 256 KiB. Where an image had
at most 256 colors, a third variant used packed palette indices and an
explicit RGB palette. Sizes include the 32-byte probe header, 20 bytes
per block for block length and XXH3-128, and the full palette table
and count where used. C Zstd 12 produced every stream. Both it and
zenzstd decoded the 20 forms exactly. Timing includes checksum validation,
worker dispatch and reconstruction to RGB8. Scratch and output are
reused.

| Three gap images | Bytes | C 1 thread | C 2 threads | C 4 threads | C 8 threads | zenzstd 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw RGB | 495,092 | 1.443 ms | 1.018 ms | 0.662 ms | 0.579 ms | 2.750 ms |
| Subtract-green | 466,927 | 3.552 ms | 2.566 ms | 1.815 ms | 1.059 ms | 3.857 ms |
| Smallest measured form per image | 461,608 | 3.515 ms | 2.542 ms | 1.824 ms | 1.056 ms | — |

The per-image selection uses palette for `18276` and subtract-green
for `18217` and `17058`. It records a sum of measured per-image medians.
The three complete WebP files total 331,406 bytes and 6.477 ms.
Their cache-free versions total 346,132 bytes and 4.546 ms. The combined
ablation totals 395,050 bytes and 3.560 ms. The current transform
experiments therefore buy fewer bytes at a measurable decompression
cost. Their times include both the transformed Zstd stream's decode
and inverse transform.

| Indexed image | Zstd RGB bytes | Zstd palette bytes | C RGB 1 thread | C palette 1 thread |
| --- | ---: | ---: | ---: | ---: |
| `18276` | 34,549 | 22,777 | 0.079 ms | 0.207 ms |
| `17001` | 46,664 | 37,141 | 0.244 ms | 0.839 ms |

Across all eight screenshots and plots, subtract-green saved 6.4%
(1,565,359 to 1,465,230 bytes) while C decode moved from 7.893 to
14.370 ms at one thread. The plain C Zstd A/A controls had their largest
swings at two threads, from −20.3% to +19.0%. The point estimates are
exploratory. These represent simple inverse transforms, and they do
not measure a fused IMI implementation.

## Reproduction and scope

IMI source `5bcee0a4` supplies the seeded metadata pack. The zenzstd
decoder is `21ba0c2`. Reading and timing used the previous study's
frozen transport modules and fixtures. All 52 timing groups ran 24
interleaved rounds on the Ryzen 9 7900X and held the IMI timing lock.
The native compression, WebP and pixel-form sessions reported peak
RSS of 0.06, 0.37 and 0.20 GiB respectively. Full raw timing receipts,
input hashes, encoded files and study probes are retained outside Git.
Native ARM, browser transfer and integrated new IMI records remain
unmeasured.
