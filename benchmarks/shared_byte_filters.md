# One filter registry for Zstd, MinLZ and misa77

[Group layout](../docs/spec/filters.md) · [Transform definitions](../docs/spec/byte-filters.md) · [Per-file bytes](baseline.csv)

A filtered group spends **one byte** on both decisions. The bottom three
bits name the method. The top five name a reversible transform. Width,
channel count and sample type come from the group and image headers.

Keep the broad search optional. Its largest savings came on screens, and
the smallest stream can be much slower to decode.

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

The full-file Exact reductions include different choices of predictor and
layout. Compression ratio alone cannot explain decoder cost. Measure the
chosen filter mix on the intended data before trading away decode speed.

Linux x86-64, Ryzen 9 7900X, fast-test profile. Zenbench measured 15
one-iteration decode rounds per cell and five encode rounds. Reported
throughput uses the median elapsed time. The harness checks exact pixels
at every worker count before measuring. These are in-memory codec calls.
No network, disk reads or transport model enters the timed loop.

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
