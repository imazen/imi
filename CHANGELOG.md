# Changelog

## 0.1.0

Initial coordinated Rust release candidate for the frozen IMI v1 image codec,
append-only archive library, and columnar table library.

### Images (`imij`)

- Frozen IMI v1 wire format (`\x89IMI\r\n\x1a\n`, header version `1`) with dense
  feature IDs (`0..=21`) and dense byte-filter IDs (`0..=24`).
- Lossy coding with `XYB` (half-strength nonlinear `JPEGLI_XYB` Matrix `0` and
  recalibrated quality tables) and `QYbr` (quadratic constant-luminance opponent
  space with chroma-capped Matrix `1`), RunLevel and SplitHuf entropy coders,
  and decode-speed presets.
- Lossless and bounded-error coding across `u8`–`u64`, `i8`–`i64`, `f16`, `f32`,
  and `f64`, combining adaptive row/byte-plane filters (`FILTER_BYTE_PLANES_SMART`)
  with rANS, Zstd, MinLZ, misa77, and unified template palettes.
- Native planar images, sequences/pages with inter-frame deltas, indexed tiled
  region reads, scoped XXH3-128 and BLAKE3 integrity checks, scientific
  calibration/bounds metadata, and `no_std + alloc` + WASM128 support.
- Private configuration and metadata fields through builders and accessors,
  `whereat` error traces, cooperative cancellation, and `zencodec 0.2.0` /
  `zenpixels 0.6.0` adapters.

### Archives and tables (`imij-set`, `imij-table`)

- `imij-set` provides append-only `IMIJSET\x02` archives, MinLZ-packed index
  pages, batched range lookups, pyramid selection, governed scopes, sequence
  seeking (`IMIJSEQ\x05`), and compaction.
- `imij-table` provides typed `.imitab` columnar tables with row-group pruning,
  bounded decode, and optional Apache Arrow interop.

### Build and release

- Rust 1.89 MSRV across workspace crates under `MIT OR Apache-2.0`.
- Cross-platform CI across Linux x86-64/ARM64/i686/AVX-512, Windows x64/ARM64,
  macOS ARM64, `no_std` WASM, Python dataset bindings, and coverage.
