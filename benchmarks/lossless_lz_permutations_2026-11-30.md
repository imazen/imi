# Native lossless LZ technique permutations in IMI

The [earlier VP8L comparison](lossless_techniques_scale_2026-11-30.md)
put independent WebP bitstreams inside study packets. This experiment
writes RGB8 V4 IMI files. The public IMI whole-image, strided parallel
and region decoders read their numeric groups. The experimental header
and encoder are available through the `lab` feature.

## Implementation and inputs

- The LZ choices are literals with optional cache reuse, linear raster
  distances, and 72 short codes for nearby two-dimensional offsets.
  Linear and 2D use the same hash-chain and local-neighbor match search,
  with symbol prices reflecting the selected distance grammar. The
  encoder performs a second parse with prices learned from the first
  and compares complete encoded group sizes.
- Independent switches cover a 64-entry color cache, an adaptive
  palette of up to 256 colors, per-cell spatial prediction,
  subtract-green, a trained reversible cross-color transform, and two
  spatial entropy models. The encoder compares palette indices against
  direct color coding including the palette bytes. On palette groups,
  prediction operates on indices and the decoder uses the stored RGB values in
  the palette. Prediction and spatial models share a
  32 × 32 cell map when both are enabled.
- The entropy arms use the existing IMI Huffman and rANS table writers
  and Huffman reader. The rANS stream uses four interleaved states.
  Groups are independently scheduled by IMI's ordinary V4 driver.
  Per-worker scratch retains the transformed history between equal
  rectangles. Overlapping copies expand from initialized history.
  Entropy termination, palette indexes and match bounds validate
  before group output. Decoder work, the history, and bounded entropy
  tables use ordinary V4 admission.
- Twenty permutations per coder cover isolated tools, ablations from
  the full candidate, linear distances with and without the color
  cache, no copies with other tools enabled, and both color transforms
  disabled together. The full 384-way product runs on two constructed
  pixel controls. Additional tests exercise narrow overlapping copies,
  strided output, truncation, and full-image and region reconstruction.
- The sixteen matched RGB8 witnesses are the same frozen inputs as
  the earlier study. They span 512 × 512, 1000 × 1000, 2000 × 2000 and
  4000 × 3000, one photo, map scan, screenshot and eight-color witness
  per size. Lab groups target 256 KiB uncompressed whole rows. The
  ordinary IMI control uses its default group geometry at effort 7.5.
  Whole-image WebP and crop PNG byte totals come from the same source
  pixels and the earlier study's encoder settings.

Every measured permutation decoded byte-for-byte to the original raster
at all tested thread counts. Timings use the same native release binary,
same destination buffer, 24 interleaved rounds per image/thread group,
a duplicate ordinary IMI A/A arm, 1/2/4/8 physical workers, and the IMI
host lock on a Ryzen 9 7900X. The benchmark exercises complete files,
including V4 admission, scheduling, directory handling and reconstruction.
The exact codec bytes are independent of the decoder timing harness.

## What changed the outcome

- Switching from linear to 2D distances reduced the complete file in
  all 32 full-candidate comparisons. The reduction was 1.6–7.2% on
  screenshots, 6.4–12.7% on indexed input, 0.8–1.2% on the map scan, and
  0.3–2.4% on the photo. The direct distance switch changes code pricing
  and match choice. The much larger native decode differences come from
  comparing entire coding paths.
- With 2D copies and cross-color enabled in the Huffman candidate,
  the 512 × 512, 1 MP and 4 MP screenshots had smaller files and
  lower measured latency than ordinary IMI at every tested worker
  count. The best 12 MP screenshot file used full rANS and saved
  2.9% in bytes. It increased decode from 20.888 to 62.468 ms at one
  worker and from 5.462 to 12.556 ms at eight. No tested setting
  improved both axes on that screenshot at either worker count.
- The smallest map and photo candidates remained larger than ordinary
  IMI at all four sizes. Removing the cache gave the smallest rANS
  file on every map crop and three photo crops. The smallest indexed
  candidates used rANS, palette coding and 2D copies. Ordinary IMI
  was still smaller on all four indexed witnesses.
- The smallest experimental screenshot was 42.0%, 59.2%, 57.4% and
  7.9% larger than whole-image WebP at the four sizes respectively.
  Every one of those files was smaller than the corresponding crop
  PNG. See the absolute bytes in the image table.

These are matched witness results for a portable experimental
reconstruction kernel. The benchmark uses a same-binary A/A control
with resource thresholds disabled. Native ARM and layout-randomized
qualification remain open.

There are 656 pixel-verified files and 64 timing groups.
Ordinary IMI's duplicate A/A difference spans -9.95% (map-2000, 8t) to +13.27% (map-512, 8t).
The original long serial batches stopped at map-4000 22/24 rounds, photo-4000 15/24 rounds. Their observations are retained outside the tables.
The largest absolute repeat-batch anchor difference was -0.24% (photo-4000, imi). The tables use the first observation for repeated anchors.

## Smallest tested candidate by image

The candidate is selected by bytes. The relative decode numbers compare that file with ordinary IMI.

| Raster | Content | Candidate | IMI bytes | Candidate bytes | WebP bytes | PNG bytes | Decode time change at 1 / 2 / 4 / 8t |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 × 512 | screen | huff-cross-only | 5,611 | 4,472 (-20.3%) | 3,150 | 10,643 | -11.1% / -4.2% / -22.8% / -25.7% |
| 512 × 512 | map | ans-no-cache | 193,219 | 204,304 (+5.7%) | 188,612 | 241,455 | +332.4% / +387.6% / +284.7% / +514.9% |
| 512 × 512 | photo | ans-no-copies | 289,832 | 314,770 (+8.6%) | 299,096 | 453,140 | +752.5% / +863.5% / +514.8% / +694.4% |
| 512 × 512 | indexed | ans-palette-only | 2,978 | 3,026 (+1.6%) | 936 | 4,354 | -31.4% / -18.7% / -20.3% / -8.3% |
| 1 MP | screen | huff-cross-only | 20,530 | 17,032 (-17.0%) | 10,696 | 37,869 | -25.8% / -23.7% / -32.2% / -38.2% |
| 1 MP | map | ans-no-cache | 791,025 | 838,799 (+6.0%) | 788,500 | 1,032,637 | +360.2% / +355.1% / +247.3% / +287.4% |
| 1 MP | photo | ans-no-cache | 944,821 | 1,012,756 (+7.2%) | 975,330 | 1,452,277 | +645.2% / +644.5% / +520.1% / +489.0% |
| 1 MP | indexed | ans-palette-only | 8,417 | 12,052 (+43.2%) | 2,586 | 13,853 | -27.0% / -24.7% / -27.2% / -17.7% |
| 4 MP | screen | huff-cross-only | 171,162 | 123,680 (-27.7%) | 78,558 | 239,720 | -28.8% / -34.6% / -29.4% / -51.1% |
| 4 MP | map | ans-no-cache | 3,077,741 | 3,286,284 (+6.8%) | 3,131,274 | 3,966,900 | +412.9% / +404.2% / +361.6% / +327.5% |
| 4 MP | photo | ans-no-cache | 2,699,351 | 2,936,204 (+8.8%) | 2,739,084 | 3,995,234 | +585.5% / +564.6% / +546.1% / +488.8% |
| 4 MP | indexed | ans-palette-only | 25,157 | 45,823 (+82.1%) | 7,742 | 45,552 | -21.3% / -20.9% / -23.6% / -16.9% |
| 12 MP | screen | ans-full | 2,447,455 | 2,376,521 (-2.9%) | 2,202,820 | 3,502,989 | +199.1% / +149.2% / +160.8% / +129.9% |
| 12 MP | map | ans-no-cache | 8,069,571 | 8,718,859 (+8.0%) | 8,383,860 | 10,420,811 | +352.5% / +352.2% / +325.0% / +356.8% |
| 12 MP | photo | ans-no-cache | 8,359,610 | 9,001,043 (+7.7%) | 8,554,580 | 12,133,386 | +556.7% / +541.8% / +534.1% / +441.2% |
| 12 MP | indexed | ans-palette-only | 62,641 | 140,976 (+125.1%) | 21,064 | 121,343 | -17.8% / -15.7% / -13.3% / -14.3% |

## Feature effects

Each cell gives **bytes and decode time at 1 / 2 / 4 / 8 workers**, relative to that coder's full 2D candidate. Bytes and times are summed over the four images at each size before comparing.

### HUFF

| Feature variation | 512 × 512 | 1 MP | 4 MP | 12 MP |
| --- | --- | --- | --- | --- |
| Linear in place of 2D | +0.6% · -0.4% / -0.3% / -0.0% / +1.0% | +1.0% · -0.3% / -0.3% / +9.4% / +1.4% | +1.7% · -0.4% / -0.3% / +0.5% / +0.7% | +1.8% · -0.5% / -0.3% / -1.2% / -2.7% |
| No LZ copies | +14.9% · +72.0% / +70.4% / +63.9% / +63.3% | +17.3% · +83.3% / +79.9% / +79.6% / +76.6% | +34.5% · +96.9% / +93.5% / +94.2% / +87.3% | +35.0% · +85.7% / +82.1% / +77.3% / +71.2% |
| No color cache | +0.2% · -2.5% / -1.8% / -2.4% / -1.9% | +0.2% · -1.8% / -2.0% / -4.2% / -1.9% | +0.2% · -2.8% / -3.0% / -1.1% / +1.1% | +0.1% · -2.7% / -2.8% / -3.8% / +0.1% |
| No palette | +0.0% · +0.5% / +0.7% / +1.3% / +1.4% | +0.0% · +1.2% / +1.3% / +9.4% / +1.2% | +0.0% · +1.2% / +1.2% / +3.3% / +4.3% | +0.0% · +0.9% / +1.5% / -0.5% / -4.3% |
| No prediction | +62.4% · -22.9% / -22.4% / -21.4% / -22.2% | +61.5% · -22.9% / -20.7% / -18.5% / -19.0% | +59.6% · -20.7% / -20.9% / -19.6% / -19.2% | +58.4% · -20.0% / -20.4% / -18.6% / -17.0% |
| No subtract-green | +0.0% · -0.4% / -0.3% / -0.6% / -0.2% | -0.0% · -0.4% / -0.1% / +12.4% / +0.4% | -0.0% · -0.3% / -0.3% / +0.6% / +1.9% | +0.0% · -0.3% / -0.3% / -1.5% / -1.7% |
| No cross-color | +0.0% · -2.7% / -2.3% / -2.3% / -1.9% | -0.0% · -2.5% / -2.5% / -1.9% / -1.9% | +0.1% · -2.9% / -2.8% / -1.9% / +2.8% | +0.0% · -2.7% / -2.5% / -1.8% / -1.4% |
| No spatial models | +0.5% · -1.4% / -1.6% / -0.6% / -1.1% | +1.0% · -1.3% / -1.3% / -3.3% / -0.6% | +0.3% · -1.2% / -1.1% / +1.3% / +0.7% | +0.7% · -1.5% / -1.7% / -1.3% / -2.0% |
| Linear and no cache | +0.7% · -2.3% / -1.9% / -2.7% / -1.7% | +1.2% · -2.2% / -2.3% / +3.6% / -2.3% | +1.9% · -3.2% / -3.1% / +1.3% / -1.3% | +2.0% · -2.9% / -2.9% / -5.0% / -7.6% |
| No color transforms | +30.5% · -8.2% / -9.2% / -6.8% / -6.9% | +27.5% · -8.2% / -8.6% / -5.0% / -6.4% | +21.4% · -6.7% / -6.7% / -0.1% / -1.1% | +21.2% · -6.4% / -6.4% / -4.1% / -10.2% |

### ANS

| Feature variation | 512 × 512 | 1 MP | 4 MP | 12 MP |
| --- | --- | --- | --- | --- |
| Linear in place of 2D | +0.6% · -0.2% / +0.2% / -0.3% / +0.0% | +1.0% · -0.3% / -0.3% / +4.7% / -0.5% | +1.8% · -0.5% / -0.6% / -2.8% / -0.8% | +1.9% · -0.6% / -0.2% / -2.1% / +0.2% |
| No LZ copies | +4.9% · +53.6% / +52.8% / +50.5% / +50.4% | +6.8% · +67.5% / +65.0% / +67.6% / +58.8% | +17.5% · +79.6% / +75.6% / +70.8% / +78.1% | +19.9% · +69.8% / +66.6% / +63.8% / +53.7% |
| No color cache | -0.2% · -1.7% / -1.4% / -2.2% / -1.8% | -0.4% · -1.7% / -1.7% / -1.6% / -1.9% | -0.3% · -2.6% / -2.8% / -6.4% / +0.8% | -0.4% · -2.5% / -2.7% / -4.0% / -4.8% |
| No palette | +0.1% · +1.1% / +1.1% / +0.6% / +0.6% | +0.1% · +1.4% / +1.3% / +1.3% / +0.1% | +0.1% · +1.2% / +1.0% / -3.4% / +5.1% | +0.1% · +0.8% / +0.7% / -0.2% / +2.8% |
| No prediction | +68.3% · -26.3% / -27.0% / -26.4% / -26.7% | +67.2% · -26.1% / -26.5% / -20.5% / -25.4% | +63.7% · -22.8% / -23.2% / -23.3% / -17.9% | +63.6% · -21.8% / -22.3% / -21.7% / -23.9% |
| No subtract-green | +0.0% · -0.1% / -0.2% / -0.3% / -0.5% | -0.0% · -0.1% / -0.2% / +4.2% / -0.7% | -0.0% · -0.3% / -0.4% / -4.1% / +3.7% | +0.0% · -0.3% / -0.7% / -1.8% / -5.5% |
| No cross-color | +0.0% · -2.1% / -1.9% / -2.3% / -1.2% | -0.0% · -1.8% / -1.8% / +0.4% / -2.3% | +0.1% · -2.5% / -2.6% / -2.5% / +0.4% | -0.0% · -2.3% / -2.6% / -3.4% / +0.2% |
| No spatial models | +1.7% · -1.3% / -1.1% / -0.6% / -0.5% | +2.4% · -1.1% / -0.9% / -1.9% / -1.8% | +1.0% · -1.2% / -1.3% / -4.2% / +1.8% | +1.8% · -1.2% / -1.6% / -3.4% / -6.9% |
| Linear and no cache | +0.4% · -1.8% / -1.7% / -2.0% / -2.3% | +0.6% · -1.9% / -2.1% / +0.3% / -2.3% | +1.5% · -3.1% / -3.2% / -6.8% / +2.5% | +1.5% · -3.0% / -3.2% / +0.4% / -3.2% |
| No color transforms | +36.1% · -3.3% / -3.7% / -2.5% / -3.0% | +31.5% · -4.4% / -4.5% / -4.8% / -5.4% | +24.3% · -3.6% / -3.9% / -6.5% / -1.5% | +24.5% · -3.5% / -3.7% / -2.1% / -3.4% |

## 2D distance effect by content

Each pair gives the byte change and the one-worker decode change when switching from linear to 2D with the other switches on.

| Size | Coder | Screenshot | Map | Photo | Indexed |
| --- | --- | --- | --- | --- | --- |
| 512 × 512 | huff | -4.3% / -0.2% | -0.8% / +0.5% | -0.3% / +0.3% | -6.6% / -0.5% |
| 512 × 512 | ans | -4.2% / -0.5% | -0.9% / +0.1% | -0.3% / +0.3% | -6.4% / -0.4% |
| 1 MP | huff | -5.6% / +1.3% | -0.8% / +0.1% | -0.8% / +0.4% | -10.9% / -0.5% |
| 1 MP | ans | -5.3% / +0.3% | -0.9% / +0.2% | -0.9% / +0.4% | -11.0% / -0.0% |
| 4 MP | huff | -7.2% / +0.6% | -1.0% / +0.2% | -2.0% / +0.7% | -11.6% / -0.1% |
| 4 MP | ans | -7.1% / +0.5% | -1.0% / +0.2% | -2.1% / +0.7% | -11.8% / -0.2% |
| 12 MP | huff | -1.6% / +0.2% | -1.1% / +0.1% | -2.3% / +0.8% | -12.6% / +0.3% |
| 12 MP | ans | -1.7% / +0.4% | -1.2% / +0.2% | -2.4% / +1.1% | -12.7% / +0.1% |

## Candidates that improve both bytes and decode time

This comparison uses observed medians and the ordinary IMI control. A/A spread gives context for near ties. Each cell names the smallest byte count among qualifying options.

| Raster | Content | At 1 worker | At 8 workers |
| --- | --- | --- | --- |
| 512 × 512 | screen | huff-cross-only · -20.3% bytes · -11.1% time | huff-cross-only · -20.3% bytes · -25.7% time |
| 512 × 512 | map | None observed | None observed |
| 512 × 512 | photo | None observed | None observed |
| 512 × 512 | indexed | None observed | None observed |
| 1 MP | screen | huff-cross-only · -17.0% bytes · -25.8% time | huff-cross-only · -17.0% bytes · -38.2% time |
| 1 MP | map | None observed | None observed |
| 1 MP | photo | None observed | None observed |
| 1 MP | indexed | None observed | None observed |
| 4 MP | screen | huff-cross-only · -27.7% bytes · -28.8% time | huff-cross-only · -27.7% bytes · -51.1% time |
| 4 MP | map | None observed | None observed |
| 4 MP | photo | None observed | None observed |
| 4 MP | indexed | None observed | None observed |
| 12 MP | screen | None observed | None observed |
| 12 MP | map | None observed | None observed |
| 12 MP | photo | None observed | None observed |
| 12 MP | indexed | None observed | None observed |

## Absolute decode on the screenshot

| Size | Variant | Bytes | 1t ms | 2t ms | 4t ms | 8t ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 × 512 | imi | 5,611 | 0.301 | 0.200 | 0.213 | 0.213 |
| 512 × 512 | huff-cross-only | 4,472 | 0.268 | 0.192 | 0.164 | 0.158 |
| 512 × 512 | huff-full | 4,732 | 0.298 | 0.201 | 0.193 | 0.180 |
| 512 × 512 | ans-full | 4,952 | 0.286 | 0.179 | 0.192 | 0.184 |
| 1 MP | imi | 20,530 | 1.275 | 0.752 | 0.568 | 0.471 |
| 1 MP | huff-cross-only | 17,032 | 0.946 | 0.573 | 0.385 | 0.291 |
| 1 MP | huff-full | 18,138 | 0.999 | 0.614 | 0.448 | 0.336 |
| 1 MP | ans-full | 18,869 | 0.995 | 0.582 | 0.437 | 0.348 |
| 4 MP | imi | 171,162 | 6.031 | 3.681 | 2.175 | 1.840 |
| 4 MP | huff-cross-only | 123,680 | 4.297 | 2.409 | 1.536 | 0.900 |
| 4 MP | huff-full | 125,759 | 5.324 | 3.000 | 1.928 | 1.162 |
| 4 MP | ans-full | 128,913 | 5.783 | 3.278 | 2.041 | 1.188 |
| 12 MP | imi | 2,447,455 | 20.888 | 13.595 | 7.845 | 5.462 |
| 12 MP | ans-full | 2,376,521 | 62.468 | 33.884 | 20.463 | 12.556 |
| 12 MP | huff-full | 2,545,136 | 57.855 | 31.528 | 19.655 | 11.958 |

## Portability and build cost

Wasmtime 40.0.1 decoded all 48 full-candidate and ordinary-control
files (16 images × Huffman, rANS and ordinary IMI) to the exact source
RGB8 bytes. A frozen pre-change decoder decoded the ordinary file
and rejected the experimental head as unsupported.

The same stripped, thin-LTO WASI full-image decode driver, built
with the same `std,lab,extended` configuration and lockfile, grew
from 1,896,470 to 1,916,070 raw bytes (+19,600). Gzip level 9 without
a timestamp grew from 643,616 to 651,926 bytes (+8,310).
This measures the standalone WASI executable. Native ARM decode
timings and browser timing remain unmeasured.

## Reproduction and verification

The timed decoder and encoder are source `401e2541`. The ordinary
effort-7.5 controls are byte-identical to all 16 preceding IMI files.
Re-encoding with the final measurement build reproduced all 656 files
byte for byte. The benchmark example expects a directory with packed
RGB8 `pixels` and a `size` text file containing width and height.

```sh
cargo build --locked --release -p imij --features lab --example lossless_lz_study
target/release/examples/lossless_lz_study prepare INPUT_DIR FILES_DIR 1
target/release/examples/lossless_lz_study measure INPUT_DIR FILES_DIR 4 timing.json
```

The timings use 24 interleaved rounds per option. The two longest
one-worker comparisons needed two batches each. Each replacement
batch repeated the ordinary control, the A/A arm and both full
candidates. The original short runs are in the receipts. The landed
runner allows longer groups and requires the full round count.

The focused LZ tests, strict example Clippy, formatting, native
no-default-features checks with and without lab, and the Wasm lab
compile check passed. The broader library sweep completed 743 debug
tests with five existing ignores. The remaining wide lossy test passed
in the optimized profile, after which its redundant debug execution
was stopped.

Peak RSS for the timing processes was 0.69 GiB in the primary run
and 0.44 GiB for the replacements. The external receipt
`imi-native-lz-2026-11-30-receipts.tar.gz` has 1,467,729 bytes and XXH3-128
`94fc42824e2659d9d631163b682fb8bb`. It contains every raw comparison, the
replacement arm manifests, per-case medians, source pixel and file
identities, preparation checks, and the scripts used to validate them.
