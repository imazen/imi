# Compression after physical Float32 quantization

Six cases use one checked scalar grid per source and bound. The four IMI
presets consume identical integer samples and reconstruct bit-identical
physical Float32 across 1, 2, 4, and 8 workers. The integer codec's own
error bound is zero in every case.

The grid covers ERA5 2 m air temperature and sea-surface temperature on a
1440 × 721 grid (2020-01-01 00:00 UTC). Sea-surface temperature has 351,876
missing cells. Elevation uses the central 2048 × 2048 crop from the retained
4096 × 4096 USGS 1/3-arc-second Rockies crop of tile `n40w106`. Temperature
bounds are in K and elevation bounds are in m. Air, sea and Rockies input
files have XXH3-128 identities `47cd79ea2b5204362cf336258cb78dc1`,
`cfc575fb34a878a0ce056c870e634fc2` and
`2cac0a5ae5b057d71f051a60c5719cdc`, respectively.
[Copernicus ERA5 single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) ·
[USGS 3DEP 1/3 arc-second DEMs](https://data.usgs.gov/datacatalog/data/USGS%3A3a81321b-c153-416f-98b7-cc8e5f0e17c3)

## Bytes

Values are decimal kB. Fixed-width packing uses enough bits to represent
the maximum code, including missing code zero, with no metadata or spatial
model. Balanced includes the complete scientific IMI file with its metadata.

| Field, bound | Packed grid | Balanced |
|---|---:|---:|
| Air, 0.01 | 1,687.1 | 566.2 |
| Air, 0.10 | 1,168.0 | 258.6 |
| Sea, 0.01 | 1,427.6 | 319.7 |
| Sea, 0.10 | 1,038.2 | 141.6 |
| Rockies, 0.01 | 8,912.9 | 3,400.2 |
| Rockies, 0.10 | 6,815.7 | 1,702.8 |

| Field, bound | Fast | Fastest |
|---|---:|---:|
| Air, 0.01 | 629.8 | 1,097.3 |
| Air, 0.10 | 323.5 | 725.7 |
| Sea, 0.01 | 407.8 | 768.1 |
| Sea, 0.10 | 197.4 | 492.3 |
| Rockies, 0.01 | 3,370.5 | 5,615.2 |
| Rockies, 0.10 | 1,765.3 | 3,614.0 |

Balanced saves 62–86% beyond fixed-width packing and 47–67% against Zstd
1.5.7 level 3 applied directly to the native-endian codes on these
little-endian machines. Compact matches Balanced on four cases and saves
0.08% and 0.89% on the two air-temperature cases. The 1 cm terrain grid
requires U32; the other grids fit U16. Peak observed absolute errors were
0.009979 and 0.099976 K for the weather fields, and 0.009766 and 0.099854 m
for terrain.

V4 inventory offsets and the group coder tags show that Balanced uses
adaptive rANS for 43 of 48 weather groups and Zstd filters for the other five.
It uses baseline coding for all 32 U32 terrain groups and adaptive rANS for
all 32 U16 terrain groups. Fast and Fastest use Fast-LZ on every group, with
different preset choices. Decode presets also choose group geometry, so
these are complete preset comparisons.

An outer Zstd level-3 pass adds 19–92 bytes to the Balanced files and
reduces Fastest files by 19–33%. The outer pass was measured for size.
It changes the access and decode path and was excluded from the speed runs.

The strict writer chooses a grid from the requested error and verifies each
delivered sample. Exact numeric coding then selects among its candidates for
that grid. The quantizer uses fixed starting rules for spacing, origin, and per-cell
rounding. The compressed byte cost enters during exact numeric coding. This comparison tests
the existing second-stage coders at equal delivered pixels.

## Decode throughput

Rates are MPix/s at 1, 2, 4, and 8 workers, in that order. Each number is
the median across the six per-field medians. Native measurements write
into a retained caller-owned buffer. Physical measurements start with an
open scientific reader and include output allocation, calibration,
Float32 rounding and validation. All comparisons use warm in-memory input
and 24 interleaved zenbench rounds per group.

| Native storage | Ryzen 7900X | Apple M6 |
|---|---|---|
| Balanced | 582 / 1,033 / 1,798 / 2,345 | 397 / 772 / 1,357 / 2,063 |
| Compact | 580 / 1,063 / 1,822 / 2,416 | 394 / 773 / 1,353 / 2,119 |
| Fast | 1,613 / 2,806 / 4,373 / 4,565 | 2,035 / 3,689 / 5,736 / 6,758 |
| Fastest | 2,931 / 4,528 / 6,377 / 7,139 | 5,348 / 9,158 / 12,151 / 12,993 |

| Physical Float32 | Ryzen 7900X | Apple M6 |
|---|---|---|
| Balanced | 340 / 429 / 521 / 561 | 278 / 422 / 580 / 696 |
| Fastest | 625 / 642 / 675 / 677 | 857 / 926 / 949 / 948 |

Fastest's speed advantage narrows on physical reads. The scientific reader
runs calibration and post-decode validation serially. For example, its
Fastest Apple M6 rate is 857 MPix/s at 1 worker and 948 MPix/s at 8 workers,
compared with 5,348 and 12,993 MPix/s for native integer output. The physical
path also has allocation and positional-read costs.

Linux inherited CPU affinity 2–9. The final Ryzen matrix flagged 67 of 432
rounds, including the A/A controls. Retries of the three flagged cases
retained 25 flagged rounds of 216. The Ryzen results are descriptive.
Apple M6 used `UNVERIFIED_UNRESTRICTED` placement with zero flagged
rounds of 432. The full-matrix native 1-worker A/A ratios were
0.966–1.002 on Ryzen and 0.995–1.004 on Apple M6. Per-case results and
the retries are in [decode-rates.tsv](decode-rates.tsv).

## Reproduction

Use the `science_raster_study` example with default codec features.
The measured source revision is `d51a23ae3fcb0d64f91a10f40aff6fef7717a5fe`.
The encoder uses effort 2 and one worker for exact Float32 and the four
quantized presets. For example:

```bash
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0 \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release -p imij --example science_raster_study
target/release/examples/science_raster_study era5_2t_t00.f32 1440 721 0 K 0.01 out timing
```

Pass `sizes` for a size-only run. Use crop size 2048 and unit `m` for the
4096 × 4096 Rockies input. The harness reports the original exact IMI
size, raw integer grid size and ideal fixed-width packed size. It checks
each physical reconstruction against the source and checks stored and
delivered parity across presets and workers. The four output files and
integer grid allow independent level-3 Zstd sizing and V4 inventory inspection.

## Float32 optimization follow-up

At effort 2, three shifts of the nearly maximal grid saved at most 0.50%
across 14 weather and terrain cases and four presets. Every finer grid
that maximized horizontal runs was larger. Clamping a local median
predictor into each finer grid's allowed interval won up to 2.90% on
some Fastest cases and lost up to 16.94% overall. Native Float32
power-of-two rounding and per-sample mantissa rounding both lost on
all 68 looser-bound preset comparisons, including precipitation and
column water vapor. Each candidate passed the Float32 bound and mask
oracle. The coarsest verified uniform grid stays the ordinary default.

The tight-bound case benefits from trying native Float32. When the
bound is below the minimum neighboring Float32 spacing in a one-sided
value range and the grid needs U32, positive effort compares both
complete files. The selected file is at most the grid's size and
preserves every valid value. The writer holds the first encoded
candidate while it encodes the second. The candidate source is
`fd486bd` over `4327c63`.

| Tight bound and preset | Grid bytes | Selected bytes |
|---|---:|---:|
| Sea t12, 0.00001 K, Balanced 2 | 1,036,435 | 720,409 |
| Sea t12, 0.00001 K, Fastest 2 | 1,492,630 | 1,351,663 |
| Sea t12, 0.00001 K, Balanced 7.5 | 1,029,079 | 716,096 |
| Rockies, 0.0001 m, Balanced 2 | 6,878,041 | 6,732,998 |

The effort-2 Balanced sea encode went 219 → 439 ms on Ryzen and
69 → 138 ms on Apple M6 in 24 paired rounds. The effort-zero path
skips the size competition. The ordinary-bound sea and Rockies
controls retained identical encoded bytes on each of the four presets.

Paired physical reads kept every output bit on ten files. Median speed ratios
at 1 / 2 / 4 / 8 workers follow. Ryzen used three shuffled link layouts.

| Stored signal | Ryzen 7900X | Apple M6 |
|---|---|---|
| Exact Float32 | 1.14 / 1.18 / 1.25 / 1.25× | 1.09 / 1.11 / 1.13 / 1.15× |
| Balanced grid | 1.42 / 1.65 / 1.88 / 2.13× | 1.23 / 1.42 / 1.69 / 1.95× |
| Fastest grid | 2.36 / 2.58 / 2.57 / 2.53× | 2.70 / 3.05 / 3.01 / 3.01× |

The final Ryzen matrix flagged 1 of 720 rounds. Exact air reached 0.92× at one worker and
0.85× at four on different layouts. Earlier trials also had isolated slow cells.
Apple M6 used unrestricted placement. Its sea Fastest A/A was 0.912× in the final
matrix and 1.000× in a retry on the earlier build of the same reader.
