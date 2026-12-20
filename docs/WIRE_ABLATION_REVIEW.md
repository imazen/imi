# Image and archive wire and factoring review

This review documents the pre-freeze simplification pass across the V4 IMIJ
image grammar, the version 2 IMIJ-set archive, and linked `-O3` WebAssembly
codegen. Every adopted change and rejected alternative below is backed by
runnable witnesses, paired WASM timings, and native 1/2/4/8-thread measurements
(no `target-cpu=native`).

## Summary of decisions

| Candidate | Decision | Evidence |
|---|---|---|
| Lossy setup record 15 (`recon_bias`, feature bit 9) | **Retire** | Neutral perceptual quality in VALIDATE with 2.5–3.8% slower decode; never emitted by default. Retiring bit 9 and record 15 (fail closed as `Unsupported`) saves −11.6 KB raw / −1.1 KB Brotli in `core-dec`, −14.1 KB raw / −3.8 KB Brotli in `core-codec`, and speeds 2.79 MP native lossy photo decode by 2–5% at 1t and 4–11% at 8t. |
| Tile `TILE_BEGIN` (65) and `TILE_END` (67) | **Retain** | Costs 0.004–0.356% of file bytes (42 B on 1-tile photos, 2,468 B across 60 tiles on a 5.62 MP UI screenshot); preserves forward-only streaming, advance `exact_plan`, extent/child-count/tile-digest checks, and open-`DATA` termination. |
| `imij-set` leaf kind 3 (`dictionary.rs`, 233 lines) | **Retire** | Under packed pages (kind 8 MinLZ), removing kind 3 yields 26–57% faster writes, 29–38% faster full listings, and 33–41% faster 500-key point lookups at −0.06% to +1.31% index size; packed kind 8 Pareto-dominates direct kind 3 on every metric (3.2–4.2× smaller and 1.3–1.8× faster). |
| `imij-set` v1 footer (`IMIJSET\x01`, 80 B) and branch kinds 1, 4, 5 | **Retire** | Writers already emit only `IMIJSET\x02` (136 B) and branch kind 6 (dimension + CICP + filename bounds); historical migration lives in `tools/imij-migrate`. Retiring v1/kinds 1/4/5 eliminates dual-length tail probing and optional-bounds fallbacks with zero `imij-set` public API change (`Snapshot::footer_len()` returns 136). |
| `imij-set` sequence seek (`IMIJSEQ\x05` only) and `SequenceIndexRef` = `BlobRef` | **Adopt** | One magic (`IMIJSEQ\x05`) with `bytes[18] ∈ {0, 32, 96}` (row stride 96/128/192 B) retires `\x03` (which required an extra `index.get(i - 1)` I/O seek) and `\x04`. Sharing `BlobRef` encoding (`[algo:u8][key:u64][length:u64][digest[width]]`) drops 16–24 B per sequence entry and reports `ErrorKind::Unsupported` for unknown hash IDs. |
| Sparse wide-digest suffix table for `IMIJSEQ` | **Reject** | One dependent range at 80 ms RTT and 25 Mbit/s costs ~250 KB equivalent transfer latency vs 10–31 µs for an extra 32 or 96 inline row bytes. Keep fixed-stride 96/128/192 B rows. |
| Factor portable 32-bit + near-lossless 16-bit recon, `SPAN8_SKIP`, `planar_pred`, heapsorts, float clamps, lazy `BANK1_COSTS`, `huf_channel_norm` | **Adopt** | Saves −336.3 KB raw / −40.5 KB Brotli in `core-dec` and −580.4 KB raw / −86.6 KB Brotli in `core-codec` (cumulative through W1b); speeds WASM HDR/RGB/UI decode by 2–16%; removes 49.3 KB raw / 12.9 KB Brotli of `core::slice::sort` from shipped browser `imij-web`. |
| Dynamic `pred` in lossless 16-bit `recon_portable::go16::<1\|3, false>` on `wasm32` | **Reject** | Saved only −15.6 KB raw / −1.3 KB Brotli (−0.31%) while slowing `d-hdr` by +1.73% (IQR `[+1.04%, +2.20%]`) and `d-rgb` by +1.57% (IQR `[+1.13%, +2.43%]`). Keep lossless `go16` const-specialized over `P`. |
| `-Zlocation-detail=file` on nightly WASM builds | **Opt-in** | Saves −40.0 KB raw / −8.9 KB Brotli in `core-dec` and −101.2 KB raw / −26.1 KB Brotli in `core-codec` while preserving all 101 `/imij/*.rs` source paths and `whereat` traces, at the cost of dropping line/column numbers (`:0:0`). Exposed as opt-in `IMIJ_WASM_LOCATION_DETAIL=file` in `tools/imij-wasm/web/scripts/build-wasm.sh`. |

## Image records

### Lossy setup record 15 (`recon_bias`, feature bit 9) — retired

Feature bit 9 and lossy setup record 15 are retired permanently before format
freeze and cannot be reassigned (enforced by compile-time assertions in
`imij/src/registry.rs`). Both fail closed with `Error::Unsupported`.
Every 8×8, subblock, superblock, and 4×4 coefficient now reconstructs directly
as `q * step` without a per-block bias branch across scalar, portable SIMD,
AVX-512, and trellis DP loops.

Retiring `ReconBias` removed 798 net lines across 42 files (including
deduplicating `huf_channel_norm` from 4 closure monomorphizations to 1),
saving −11,551 B raw (−1,058 B Brotli) in `core-dec` and −53,648 B raw
(−6,675 B Brotli) in `core-codec`, while improving native 2.79 MP photo
decode speed by 2–5% at 1 thread and 4–11% at 8 threads.
[Dequantization notes](LOSSY.md#dequantization-lossy-04).

### Spatial tile markers `TILE_BEGIN` (65) and `TILE_END` (67) — retained

Removing either marker from the multi-tile framing witness causes structural
refusal with integrity disabled and with `ObjectsAndTiles` integrity enabled.
Measured overhead on real V4 images (`wire_eval`, default lossless/lossy):

| Real image | Tiles | Total bytes | Tile marker bytes | Share |
|---|---:|---:|---:|---:|
| CID22 512×512 lossy q60 | 1 | 24,260 | 42 | 0.173% |
| CLIC 1360×2048 lossy q85 | 1 | 1,080,948 | 42 | 0.004% |
| CLIC 1360×2048 lossless | 32 | 3,426,906 | 1,344 | 0.039% |
| Dark UI 2940×1912 lossless def | 60 | 692,409 | 2,468 | 0.356% |

About 32 B of each 41–42 B tile marker pair are two 16-byte XXH3-128 object
checksums. Because total overhead stays under 0.36% even at 60 tiles while
preserving forward-only streaming, advance `exact_plan`, extent/child-count
verification, tile aggregate digests, and open-`DATA` termination, both markers
are retained. [Tile and directory contracts](../SPEC_V4.md#51-spatial-tiles-and-physical-order).

## Archive grammar, leaf kind 3, and packing

### Retiring leaf kind 3 (`dictionary.rs`)

Measured side by side across four real and synthetic catalog shapes (same
single-generation `AtCommit` writer, verifying every entry and full readback):

| Workload | Mode | Kind 3 on (size / write / list / 500 get) | Kind 3 retired (size / write / list / 500 get) |
|---|---|---|---|
| `cat_16k_rep_strings` | Direct | 1,536 KB / 29.2 ms / 13.6 ms / 87.5 ms | 2,662 KB / 17.8 ms / 9.7 ms / 52.0 ms |
| `cat_16k_rep_strings` | **Packed (kind 8)** | 358 KB / 33.3 ms / 13.0 ms / 84.1 ms | **363 KB / 17.2 ms / 8.1 ms / 54.5 ms** |
| `cat_16k_attrs_num` | Direct | 1,041 KB / 16.8 ms / 7.3 ms / 45.1 ms | 1,302 KB / 12.7 ms / 5.1 ms / 30.1 ms |
| `cat_16k_attrs_num` | **Packed (kind 8)** | 313 KB / 17.6 ms / 8.0 ms / 47.6 ms | **313 KB / 13.1 ms / 5.2 ms / 31.3 ms** |
| `ptc_305_rich` | **Packed (kind 8)** | 7.2 KB / 0.7 ms / 0.3 ms / 75.4 ms | **7.5 KB / 0.3 ms / 0.2 ms / 44.6 ms** |
| `synth_100k_basic_meta` | Direct | 6,255 KB / 107.5 ms / 37.7 ms / 38.6 ms | 7,847 KB / 77.1 ms / 26.3 ms / 25.2 ms |
| `synth_100k_basic_meta` | **Packed (kind 8)** | 1,955 KB / 110.8 ms / 37.9 ms / 40.2 ms | **1,954 KB / 78.1 ms / 27.0 ms / 27.1 ms** |

Under `with_packed_index(true)` (kind 8 MinLZ), retiring kind 3 makes writes
26–57% faster, full listings 29–38% faster, and 500 random point gets 33–41%
faster at −0.06% to +1.31% size. Even compared against Direct kind 3, Packed
kind 8 without kind 3 is 3.2–4.2× smaller and 1.3–1.8× faster on every
operation. Kind 3 is retired and fails closed.

### Single v2 footer and kind-6 branch descriptors

Every archive commit footer is `IMIJSET\x02` (136 B) and every branch page is
kind 6 (80 B per child before digest width: 24 B key/offset/length, full child
digest, 16 B dimension bounds, 8 B CICP bounds, 32 B filename prefix bounds).
Historical v1 footers (`IMIJSET\x01`, 80 B) and branch kinds 1, 4, and 5 fail
closed; `tools/imij-migrate` remains the standalone migrator for legacy v1
archives.

### When a field deserves a column

The [reproducible example](../imij-set/examples/attribute_ranges.rs) writes
16,384 distinct 16-byte blobs, a single segment, 64 leaves and a packed
index at commit (`cargo run --locked -p imij-set --example attribute_ranges`).

| Dimensions | Standard columns | Named u64 attributes |
|---|---:|---:|
| All 1920 × 1080 | 276,232 B | 269,809 B |
| Varying width and height | 374,693 B | 403,187 B |

With varied dimensions, standard columns save 28,494 bytes and provide kind-6
branch pruning. Arbitrary per-attribute min/max bounds remain excluded from
branch descriptors (dispersed score ranks skip 0 of 64 leaves while adding
1,024 raw bytes per attribute across 64 children).

## Sequence seek and digest widths

An `IMIJSEQ` blob remains an ordinary directly addressable archive entry with
one unified header magic `IMIJSEQ\x05` and `bytes[18] ∈ {0, 32, 96}` (fixed
row stride 96, 128, or 192 bytes). Pre-freeze versions `\x01`–`\x04` fail
closed, eliminating the legacy `\x03` fallback that required an extra
`index.get(i - 1)` I/O seek to recover implicit `fRAM` control boundaries.

The `imij.sequence-index` entry attribute now shares `BlobRef`'s exact wire
encoding (`[algo:u8][key:u64][length:u64][digest[algo.width()]]`, 33 B for
XXH3-128 vs 50 B under the retired padded v2 format), deduplicating parsing
and returning `ErrorKind::Unsupported` for disabled digest algorithms.

A separate sparse suffix table for wide digests was rejected: one extra
dependent HTTP range at 80 ms RTT and 25 Mbit/s costs ~250 KB equivalent
transfer latency vs 10–31 µs for 32 or 96 inline row bytes.
[Sequence binding and seek grammar](../imij-set/extensions.md#optional-sequence-seek-blob).

## Linked `-O3` WebAssembly factoring and rejected ablation

Measured on `wasm32-unknown-unknown` with `nightly-2026-09-02`, `-Z build-std`,
`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `wasm-bindgen 0.2.127`,
and `wasm-opt -O3` (with `--no-inline=*::parsed_into* --no-inline=*::go16*`):

| Build | Target | Raw bytes | Code bytes | Data bytes | Gzip-9 | Brotli-11 |
|---|---|---:|---:|---:|---:|---:|
| Baseline (`8b5444ef`) | `core-dec` | 1,809,650 | 1,659,400 | 148,053 | 611,318 | 473,173 |
| Factoring (`506d79d8`) | `core-dec` | 1,524,523 | 1,377,626 | 144,727 | 559,583 | 434,500 |
| + W1–W5 (`ec1ac670`) | `core-dec` | 1,512,972 | 1,366,220 | 144,603 | 557,591 | 432,701 |
| + `LOC_DETAIL=file` (opt-in) | `core-dec` | 1,472,937 | 1,356,269 | 114,520 | 544,067 | 423,817 |
| Baseline (`8b5444ef`) | `core-codec` | 4,158,032 | 3,806,849 | 347,556 | 1,429,527 | 1,088,033 |
| Factoring (`s1`) | `core-codec` | 3,631,251 | 3,375,985 | 251,635 | 1,326,796 | 1,008,138 |
| + W1 (`ReconBias`) | `core-codec` | 3,617,195 | 3,361,634 | 251,935 | 1,321,229 | 1,004,349 |
| + `huf_channel_norm` dedup | `core-codec` | 3,577,603 | 3,322,049 | 251,935 | 1,316,442 | 1,001,463 |
| + `LOC_DETAIL=file` (opt-in) | `core-codec` | 3,476,431 | 3,300,984 | 171,835 | 1,279,334 | 975,335 |
| Shipped browser (`imij-web` `full+simd`) | before region/set sort pass | 2,532,928 | 2,340,815 | 185,931 | 965,871 | 697,145 |
| Shipped browser (`imij-web` `full+simd`) | after `sort_slice_by` pass | 2,483,648 | 2,291,504 | 185,968 | 945,050 | 684,292 |

Key wins and verified constraints:

- **Shared `imij::byte_pack` dead-code elimination (W6):** verified 0 B of
  `MinlzPacker`, `minlz::encode`, `imij_set::dictionary`, and `read_bias` in
  shipped `imij-web` (`full + simd`).
- **Compacted `SPAN8_SKIP` + `planar_pred` + `recon_portable` + heapsorts +
  float clamps + lazy `BANK1_COSTS`:** eliminates 100% of `core::slice::sort`
  and `flt2dec` from `core-dec`, trims 94.2 KB of static `.rodata` under `std`,
  and speeds paired WASM decode by 2.0–3.1% on HDR/RGB strips and 2.5–16.1% on
  UI screenshots (100% bit-identical encode and decode).
- **Rejected `go16` dynamic predictor ablation (`s3`):** replacing `const P` in
  lossless `recon_portable::go16::<1|3, false>` on `wasm32` saved only −15.6 KB
  raw (−1,332 B Brotli, −0.31%) while slowing `d-hdr` by +1.73% and `d-rgb` by
  +1.57%. Rejected; lossless `go16` stays const-specialized over `P`.
