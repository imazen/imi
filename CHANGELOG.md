# Changelog

## 0.1.0

The initial coordinated Rust release candidate includes the IMI V4 image codec,
the archive reader and writer, and the columnar table library.

### Images

- Report exact fidelity when a whole-image encoder switches from bounded-error
  coding to Quick.
- Read and write V4 stills, sequences, and named image levels. The codec
  supports lossless, bounded-error, and lossy coding, packed and native planar
  samples, and indexed crop reads. The V2/V3 image paths and experimental native
  JPEG component route were retired.
- Decode from a slice, a forward byte stream, or a positional source. The image
  crate includes a `no_std + alloc` decoder and WebAssembly SIMD kernels.
- Admit metadata before buffering it, enforce the V4 content-light and checksum
  chunk rules, and resolve alternate gain-map color authority.
- Use private image, metadata, and tuning fields through constructors, builders
  and accessors. Main decode and encode APIs return `whereat` traces. Common
  codec jobs use crates.io `zencodec 0.2.0` and `zenpixels 0.6.0`.

### Archives and tables

- `imij-set` supports append-only archives, indexed and batched entry reads,
  pyramid selection, governed scopes, and container compaction. Archive errors
  carry traces, and long operations accept cancellation.
- `imij-table` reads and writes typed column groups with projection, bounded
  decode, and optional Arrow interop. Trusted row-group statistics can prune
  groups before the caller applies row-level predicates.

### Build and release

- All three crates declare Rust 1.89 and package under MIT or Apache-2.0, with
  per-crate README files, license texts, and public API snapshots.
- Release-tag CI checks platforms, workspace docs, package assembly, minimum
  Rust, archive and table features, and test coverage.

Earlier development and format decisions are collected in the
[historical archive](docs/archive/README.md).
