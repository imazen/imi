# Architecture

Pure safe-Rust (`#![forbid(unsafe_code)]`) workspace organized into three library crates and supporting tooling.

## Workspace crates

| Crate | Role | Key modules |
|---|---|---|
| `imij` | Core IMI v1 image codec (`no_std + alloc` decode capable) | `parse/` (header, chunks, varints, records), `container.rs`, `read.rs`, `region.rs`, `frames.rs`, `planes/` (native multi-plane views & paged directories), `v4/` (tiled/grouped layout, Zstd/MinLZ/misa77 byte filters, smart byte-planes, inter-frame deltas, scoped integrity), `lossy/` (`qparams.rs`, `color.rs`, `qybr.rs`, `xyb_power.rs`, `dct.rs`, `coef.rs`, `huf.rs`, `trellis/`, `encode/`, `bounded/`), `codec/` (`zencodec` + `zenpixels` adapters) |
| `imij-set` | Append-only tamper-evident versioned archives (`.imijset`) | `wire.rs` (`IMIJSET\x03`), `algo.rs`, `commit.rs`, `writer.rs`, `reader.rs`, `v2_rewrite.rs` (isolated v2→v3 migrator), `pyramid.rs` (`IMIJPAT\x01`), `sequence.rs` (`IMIJSEQ\x05`), `policy.rs` |
| `imij-table` | Typed columnar tables (`.imitab`) over `imij-set` | `schema.rs`, `writer.rs`, `reader.rs` |

Supporting standalone crates under `tools/`: `imij-wasm` (WASI + browser WASM128/relaxed-SIMD/threads builds), `imij-dataset` (Rust/Python dataset reader), `imij-gigapixel` (pyramid producer), `imij-migrate` (archive/image utilities), and `codestream-atlas` (interactive bitstream inspector).

## Data flow

1. **Header & container (`parse/header.rs`, `container.rs`):** Validates the 8-byte signature (`\x89IMI\r\n\x1a\n`), header version (`1`), presence mask, required feature mask (`0..=21`), dimensions, sample type, channel layout, CICP/alpha/sig-bits, and header records.
2. **Spatial layout & routing (`v4/`, `planes/`, `region.rs`, `frames.rs`):** Parses spatial tiles (`TILE_BEGIN`/`TILE_END`), group records, typed model definitions, optional paged directories for crop/ROI reads, and sequence frames (`aNIM`/`fRAM`).
3. **Numeric & lossless decode (`v1.rs`, `rans.rs`, `recon.rs`, `v4/zstd_filter.rs`, `v4/fast_lz/`):** Reconstructs exact or error-bounded integer/float samples via rANS, Zstd, MinLZ, or misa77 paired with byte filters (`0..=24`, including 6-mode `FILTER_BYTE_PLANES_SMART`) and unified template palettes.
4. **Lossy decode (`lossy/`):** Unpacks RunLevel or SplitHuf AC coefficients + lossless DC, dequantizes via Matrix `0` (`JPEGLI_XYB` half-strength nonlinear) or Matrix `1` (`JPEGLI_YCBCR` chroma-capped `QYbr`), runs inverse 8×8 / subblock / superblock DCT, and converts `XYB` or `QYbr` back to output pixels bit-identically across ISAs.
5. **Integrity (`checksum.rs`, `pixelsum.rs`, `v4/scoped_checks.rs`):** Verifies optional XXH3-128 / BLAKE3 file, object, tile, and pixel-group digests independently per requested scope.

## SIMD dispatch

All platform intrinsics run through `archmage` + `magetypes` tokens with zero `unsafe` code (`#![forbid(unsafe_code)]`): x86-64 AVX-512 / AVX2, ARM64 NEON, and WASM128 / relaxed-SIMD, plus deterministic scalar fallbacks verified bit-identical in CI (`IMIJ_SCALAR=1`).
