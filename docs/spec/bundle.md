# Conformance artifacts

[Format guide](../../SPEC.md)

## Normative bundle

The text above and the documents it cites delegate some of the format to
bytes and code in this repository. These are part of the format: an
implementation reproduces their results exactly, and the format is the
text plus exactly these artifacts. Each is named by its XXH3-128: of the
file (source files with LF line endings), or of the artifact's bytes where
the row names a table (f32 tables as little-endian words, in order).
`imij/src/lossy/bundle_tests.rs` recomputes every hash and checks it against
this table, so a change to a listed artifact updates its row in the same
change; the byte gate and the decode-parity sets show whether decoded
pixels moved. The source files also hold encoder code, which is not
normative; their decoding behavior is.

| artifact | xxh3-128 | what it fixes |
|---|---|---|
| `imij/src/seeds/bank1.bin` | 705599fa656da80b0ff01dc1caa1ce2e | seed bank 1 ("Seed tables") |
| `metadata_pack::SEED` (`imij/src/metadata_pack.rs`, 1,163 bytes) | eda1afab24fe358f0e9e04fd3d83ea76 | the method 1 seed ([Bounded byte packing](../BYTE_PACK.md)) |
| `Transfer::Pq.table()` (`imij/src/lossy/transfer.rs`, 5,633 f32) | 534bf144ab0c745a7aca9719dd578b35 | 16-bit PQ code values to and from linear light (LOSSY.md "Input/output") |
| `Transfer::Hlg.table()` (5,633 f32) | 35bb30e22e0435e224fc5cf9405ac5d3 | the same for HLG |
| `QParams::base`, matrices 0-1 (`imij/src/lossy/qparams.rs`; 2 x 3 x 64 f32, matrix then channel, raster order) | 9f58a9944fd414cc03d9dde829769b78 | the base tables of matrix ids 0-1 (2.8; matrix 1 is 2.8.1) |
| `imij/src/bits.rs` | 344e0c4d614c84c489899e049dc93b33 | shared LSB-first packing and gamma codes for weights and context-map runs |
| `imij/src/lossy/coef.rs` | c1ddc4116207f0aecadbfd4f6144e760 | run-level tokens, their contexts and the AC table blob (`ac_tables`, 2.8) |
| `imij/src/lossy/huf.rs` | 763710628d9bf7584afaac6c4b00426d | the split-Huffman layout (LOSSY.md "AC, split-Huffman") |
| `imij/src/lossy/dct.rs` | 85efaf8b02efcec2eda9fde00490e695 | the 8x8 dequantization factors and inverse (its pass is 2.9.5's 8-point pass, columns then rows) |
| `imij/src/lossy/color.rs` | 52102ea5528496f29b7080ca310892db | the inverse color conversions (XYB, QYbr dispatch) and output rounding |
| `imij/src/lossy/qybr.rs` | 81a5c5a0996216c35a8116b8de056e4c | `QYbr` (`coding == 2`) 5-parameter quadratic constant-luminance opponent inverse and bit-4 parameter bounds |
| `imij/src/lossy/xyb_power.rs` | ea9093ce81e9665f39a3241c59004d5c | V4 XYB table-free unconditional sRGB reconstruction (`u8_dsqrt_d4`/`u16_dsqrt_d6`) and linear integer inverse |
| `imij/src/lossy/transfer.rs` | 960946f03877b71e1eab5ede9afb437e | how the transfer tables are generated and interpolated |
