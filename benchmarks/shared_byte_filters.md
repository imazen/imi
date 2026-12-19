# One filter registry for Zstd, MinLZ and misa77

[Group layout](../docs/spec/filters.md) · [Transform definitions](../docs/spec/byte-filters.md) · [Per-file bytes](baseline.csv)

A filtered group spends **one byte** on both decisions. The bottom three
bits name the method. The top five name a reversible transform. Width,
channel count and sample type come from the group and image headers.

Keep the broad search optional. Its largest savings came on screens, and
the smallest stream can be much slower to decode.

[Two bits per row](#two-bits-per-row) · [MED and filters 7–9](#med-and-the-cost-of-extra-predictors)

## Complete files

Compare `4ed7db8` with the shared selector in `78abb25` on eight 1024 × 512 RGB8 images.
Each column includes the complete image, setup, group framing, checks and
directory. The four photos and four screens contain 12,582,912 raw bytes.

| Encoder | Control bytes | Shared bytes | Change |
|---|---:|---:|---:|
| misa77 Compact, Auto | 2,325,322 | 2,325,258 | −64 B |
| misa77 Compact, Exact | 2,325,322 | 2,254,785 | −3.03% |
| MinLZ Compact, Auto | 2,516,064 | 2,516,000 | −64 B |
| MinLZ Compact, Exact | 2,516,064 | 2,488,468 | −1.10% |
| Zstd level 3, Full | 2,416,288 | 2,407,556 | −0.36% |

Each Auto file saved exactly eight bytes, one per group. Exact tries every
compatible intra filter through the requested backend. For misa77 it saved
1.07% on photos and 11.25% on screens. For MinLZ those figures were 0.52%
and 3.55%. Zstd Full screens at level 1 before encoding the winner at level 3.
The night photo accounted for 8,377 of its 8,732 net bytes saved. Three
files grew by 149, 37 and 20 bytes. Screening and dictionary selection can
change the winner.

## Throughput

Each cell goes from control to shared. Decode rates are megapixels per
second over all eight files with reused output. The last column is encode
time in milliseconds for the top 64 rows of baby and terminal together.
The encode sample covers 131,072 pixels.

| Mode | 1 thread | 2 threads | 4 threads | 8 threads | Encode ms |
|---|---:|---:|---:|---:|---:|
| misa77 Auto | 1,142 → 1,128 | 2,004 → 1,922 | 3,031 → 2,928 | 3,101 → 3,069 | 93.94 → 99.08 |
| misa77 Exact | 1,154 → 422 | 2,004 → 720 | 3,173 → 1,082 | 3,141 → 1,290 | 93.84 → 1386.73 |
| MinLZ Auto | 1,182 → 1,161 | 1,946 → 1,995 | 2,885 → 2,861 | 2,995 → 3,100 | 4.30 → 4.19 |
| MinLZ Exact | 1,193 → 350 | 2,064 → 590 | 3,115 → 911 | 3,004 → 1,052 | 4.35 → 18.41 |
| Zstd Full | 279 → 309 | 491 → 535 | 861 → 949 | 1,147 → 1,272 | 13.58 → 21.74 |

The table uses a repeat of the shared build and the matched control.
All 65 rounds on each passed the zenbench resource gate. Peak process RSS
was 0.16 GiB for the control and 0.18 GiB for the shared run. These peaks
include the benchmark setup, encoded files and output storage.

Exact reduced one-worker decode throughput by 63% for misa77 and 71%
for MinLZ. The corresponding encode samples took 14.8× and 4.2× as long.
The Zstd sample took 1.60× as long to encode and decoded faster at every
worker count. The Auto results are mixed.

In the initial combined run, zenbench flagged 6 of 15 single-thread
rounds for competing work. Its observed one-worker medians in table
order were 1,129, 421, 1,160, 350 and 310 MP/s. All 2/4/8-worker and encode
rounds passed that gate. A separate three-pair Auto comparison gave
1,160 → 1,132 MP/s for misa77, 1,186 → 1,166 for MinLZ and 278 → 312 for
Zstd at one worker. Earlier Exact runs overlapping builds were flagged
and excluded from speed conclusions. Small changes need more repetitions
on an isolated machine.

The [predictor comparison](#med-and-the-cost-of-extra-predictors) below
separates the cost of MED from the effect of filter selection.

Linux x86-64, Ryzen 9 7900X, fast-test profile. Zenbench measured 15
one-iteration decode rounds per cell and five encode rounds. Reported
throughput uses the median elapsed time. The harness checks exact pixels
at every worker count before measuring. These are in-memory codec calls.
No network, disk reads or transport model enters the timed loop.

## MED and the cost of extra predictors

[One to eight workers](med_decode.csv) · [Complete file sizes](baseline.csv) · [Row predictors](../docs/spec/byte-filters.md#row-prediction)

On the first eight images, two RGB reconstruction routines accounted for
68% of sampled cycles in misa77 Exact and 74% in MinLZ Exact. The encoder
had picked filters 7–9 in 18 and 31 of 64 groups respectively. The control
used a four-bit row mode (M4). It added Paeth, median edge detection (MED)
and Average to the four simpler choices.

MED dominated the extra modes. Of 4,096 rows per codec, misa77 used MED
on 891 rows, Paeth on 46 and Average on one. MinLZ used them on 1,113,
230 and two. These rows reconstruct pixels from left to right. Each pixel
depends on the one just written.

### What changed

The [MED implementation](../imij/src/v4/zstd_filter/simd.rs) now clips the
upper-left byte to the interval between the left and upper bytes, then
subtracts it from their sum. It avoids two data-dependent branches.
An [exhaustive test](../imij/src/v4/zstd_filter/tests.rs) compares all
16,777,216 triples with a signed, clamped gradient. The encoder emitted
identical bytes in all 80 comparisons across the two sets and five settings.

We also tried excluding filters 7–9 from Exact and Zstd Full. Filters
6, 15 and 16 still offer the same three layouts with two-bit row modes.
That trial keeps the decoder and all other candidates intact. It measures how
filter choice affects decoding. Decoder code size was outside the trial.

### Results

Read the speed column from left to right as **original → optimized MED →
filters 7–9 excluded**. Rates are for one worker. The last column gives the
increase in total file bytes when excluding those filters.

| First eight | Decode MP/s | Extra bytes |
|---|---:|---:|
| misa77 Exact | 420 → 724 → 1,179 | 0.51% |
| MinLZ Exact | 349 → 575 → 1,223 | 0.50% |
| Zstd Full | 309 → 444 → 688 | 0.49% |

| Holdout | Decode MP/s | Extra bytes |
|---|---:|---:|
| misa77 Exact | 325 → 528 → 1,037 | 0.42% |
| MinLZ Exact | 355 → 542 → 1,151 | 0.39% |
| Zstd Full | 296 → 404 → 630 | 0.56% |

The largest individual penalties on the first set were 2.12% on baby
(misa77), 1.38% on terminal (MinLZ) and 2.18% on graph (Zstd). On the
holdout, dog had the largest increase for each, up to 1.65% for Zstd.
Auto chose none of these filters on either set. Its file bytes stayed
identical, and its speed varied across runs.

The [two-bit comparison](#two-bits-per-row) below tests which of these
savings survive with fewer predictors.

### Measurement and reproduction

Use the [same build and inputs](#reproduction) with control `f85f986`.
The holdout uses GB82 bulb, dog, flowers and girl, then GB82-SC gmessages,
gui, imac_dark and imac_g3 in the same eight positions. The historical
control column in the size CSV only covers the original files.

For the exclusion trial, skip IDs 7 through 9 before ranking candidates
in [encode_group_exact](../imij/src/v4/fast_lz.rs) and
[select_group_candidate_rect_with_mode](../imij/src/v4/zstd_filter/selector.rs).
Re-encode with the same settings. Decode each set in memory using the
[filter_groups](../imij/examples/filter_groups.rs) decode loop with the
five cases in CSV order. Check every pixel at each worker count. The
reported speed is the median of three runs of 15 rounds each.
All 1,080 rounds in these six comparisons passed the zenbench resource
checks. The exclusion and optimized MED trials used the same decoder binary.

Two additional variants tested on the first eight files gave these
one-worker medians in misa77, MinLZ and Zstd order.

- Clipping the left byte between the two previous-row values gave
  622, 474 and 368 MP/s. Ten of 180 rounds had resource warnings.
- Moving predictor dispatch outside the pixel loop gave 747, 594 and
  449 MP/s. The small advantage over the simpler change varied across
  worker counts. Four-worker medians fell for all three codecs.

These are exploratory Linux x86-64 results. The measurements cover RGB8
and the named presets. They do not establish other platforms' speed or
a bound on size loss for other images.

## Isolating the filter choice

The [matrix](../imij/examples/filter_matrix.rs) splits the same images into
64 independent 1024 × 64 groups. Each eligible transform feeds the **same
filtered bytes** to misa77 EntropyOptimal, MinLZ FastestSimd and Zstd 3.
The table compares minima over two subsets of the same matrix with identical
framing. It isolates transform availability from writer heuristics.

| Method | Restricted → all, bytes | Smaller groups |
|---|---:|---:|
| misa77 | 2,265,786 → 2,249,532 | 29/64 |
| MinLZ | 2,497,010 → 2,483,209 | 35/64 |
| Zstd | 2,456,271 → 2,442,623 | 13/64 |

For RGB8, the restricted misa77 and MinLZ set uses IDs 0, 1, 3 and
13–26 where applicable. The Zstd subset uses 5–9, 15–17, 19 and 21.
These subsets model transform families. The production encoder can try
several predictor choices for one ID and accounts for framing separately.

Eight structured groups add gray, RGB, opaque RGBA, U16, F16 bit patterns,
F32, F64 and previous-frame prediction. All 27 filter IDs were exercised.
Every one of 992 valid bodies round-tripped through all three production
inverses with byte-exact output. The 13 additional rows measure palette
placement only.

## Where to put the palette

The alternative leaves the count and palette verbatim before the stream.
Both sides pay the same selector cost. A single-color external palette
needs no stream. These are size controls, outside the decoder grammar.

| Method | Inside, bytes | Outside, bytes |
|---|---:|---:|
| misa77 | 26,945 | 28,488 |
| MinLZ | 36,179 | 35,671 |
| Zstd | 29,933 | 29,679 |

The small sample gives mixed results. Keep one compressed body, including
the count and palette. This also gives single-color groups the same bounds,
frame validation and trailing-byte checks as every other group.

## Two bits per row

Use **None, Sub, Up and MED** for filters 7–9. The [row grammar](../docs/spec/byte-filters.md#row-prediction)
now differs from the basic byte filters only at code 3. It uses the same
prefix length, first-row rule and padding check. A 32-row group spends
eight bytes on selectors before compression, down from 16.

### Complete files on 16 images

Each comparison starts with the same eight photos and eight screens.
The control is `54a5fbd` with all seven predictors. Each encoder reruns its
own selection and fallback decisions. [Per-image bytes](row_predictors.csv)
include framing, directories and checks.

| Encoder | Control → MED, bytes | Change |
|---|---:|---:|
| Balanced hybrid | 4,160,711 → 4,160,749 | +38 |
| Compact hybrid | 4,140,509 → 4,140,469 | −40 |
| misa77 Exact | 4,912,252 → 4,908,080 | −4,172 |
| MinLZ Exact | 5,356,217 → 5,357,006 | +789 |
| Zstd Full | 5,201,085 → 5,201,576 | +491 |

The largest saving was 1,524 bytes on girl with misa77. The largest
increase was 305 bytes on imac_g3 with Zstd. The largest relative increase
was 0.50% on gui with MinLZ (+175 bytes).

### Which predictors earn a code?

- Removing just Average cost Balanced six bytes on gui. Compact tied and
  the direct totals fell by 36–118 bytes.
- Using Paeth in place of MED cost Balanced 3,224 bytes and Compact
  3,984 bytes on windows95 alone compared with the control. Direct totals
  grew by 15,288–24,383 bytes compared with the selected MED table.
- Keeping both and dropping Up saved 38–848 bytes per encoder compared
  with MED. In a separate four-run screen, one-worker decode fell from
  560 to 518 MP/s for MinLZ and 419 to 391 for Zstd compared with the
  control. One control run had resource warnings.
- Keeping both and giving up None after the first row saved 16–1,509
  bytes per encoder compared with MED. The trial assigned code zero to
  None on the first row and Paeth on later rows. It required a separate
  interpretation of that code and retained the Paeth decoder.

**Keep filter 8.** It stores packed RGB without subtracting green.
Removing it with the selected MED table cost 1,181 bytes on dog with
misa77, 1,337 with MinLZ and 2,037 with Zstd. On city it cost 107 bytes
with MinLZ and 101 with Zstd, while Compact saved 248. All other files
tied, including the entire Balanced set.

### Decode throughput

In-memory MP/s, control → MED. Each cell gives the median of four run
medians. Each run timed 15 rounds of all 16 images for each worker count.
The order alternated between builds. Every round passed the zenbench
resource checks. These are local observations without a matched noise
control. Small differences may be noise, including the lower Compact
medians at two and four workers.

| Encoder | 1 and 2 workers | 4 and 8 workers |
|---|---:|---:|
| Balanced | 455 → 462, 766 → 778 | 1,073 → 1,159, 1,243 → 1,312 |
| Compact | 456 → 459, 802 → 788 | 1,241 → 1,223, 1,463 → 1,465 |
| misa77 Exact | 613 → 642, 1,057 → 1,124 | 1,644 → 1,663, 1,616 → 1,700 |
| MinLZ Exact | 560 → 644, 969 → 1,052 | 1,447 → 1,592, 1,348 → 1,539 |
| Zstd Full | 419 → 457, 763 → 810 | 1,280 → 1,331, 1,558 → 1,664 |

To repeat the comparison, prepare both sets with the [recipe below](#reproduction).
Use the original basenames for the additional GB82 photos (bulb, dog,
flowers, girl, each with the `-lossless` suffix) and GB82-SC screens
(gmessages, gui, imac_dark, imac_g3). Pass `rows` instead of `full`
to the same [example](../imij/examples/filter_groups.rs) in both builds.
It uses Balanced at effort 7.5, Compact at 9, both direct LZ backends at
Compact Exact, and Zstd Full at level 3. Each build checks every decoded
byte against the input at 1, 2, 4 and 8 workers before timing.

## Reproduction

Use the same corpus and ImageMagick 7.1.2-18 for both builds. Use separate
Cargo target directories. For the control, copy the current
[benchmark example](../imij/examples/filter_groups.rs) into the control
checkout and declare its example target with `std,lab`.

```sh
mkdir -p "$out"
for path in gb82/{baby,city,grass,night}-lossless gb82-sc/{codec_wiki,graph,terminal,windows95}
do
  convert "$corpus/$path.png" -alpha off -resize '1024x512!' -depth 8 "rgb:$out/${path#*/}.rgb"
done
cargo run --locked --profile fast-test -p imij --features lab \
  --example filter_groups -- "$out" "$out/timing.json" full
cargo run --locked --profile fast-test -p imij --features lab,__fuzz \
  --example filter_matrix -- "$out" > "$out/groups.csv"
```

The matrix requires the shared registry. The control needs only the first
example. All timing and size comparisons are exploratory, limited to this
CPU and these inputs. The structured groups check reversibility and do
not establish compression ratios on scientific collections.
