# Conformance artifacts

[Format guide](../../SPEC.md)

## Normative bundle

The chapters in `docs/spec/` inline the complete self-contained wire grammars,
tables, and arithmetic needed for an independent implementation; `bank1.bin` is
the sole static binary seed artifact. The table below pins exact XXH3-128
digests for `bank1.bin`, generated tables, and the reference Rust modules
(source files with LF line endings; f32 tables as little-endian words, in order).
`imij/src/lossy/bundle_tests.rs` recomputes every hash and checks it against
this table, so any change to a listed artifact updates its row in the same
change. The source files also hold encoder code, which is not normative; their
decoding behavior is.

| artifact | xxh3-128 | what it fixes |
|---|---|---|
| `imij/src/seeds/bank1.bin` | 705599fa656da80b0ff01dc1caa1ce2e | seed bank 1 ([entropy.md](entropy.md#seed-bank-binary-layout-imsb-bank-1)) |
| `Transfer::Pq.table()` (`imij/src/lossy/transfer.rs`, 5,633 f32) | 534bf144ab0c745a7aca9719dd578b35 | 16-bit PQ lookup table ([settings.md](settings.md#color-admission-xyb-reconstruction-and-transfer-functions)) |
| `Transfer::Hlg.table()` (5,633 f32) | 35bb30e22e0435e224fc5cf9405ac5d3 | 16-bit HLG lookup table ([settings.md](settings.md#color-admission-xyb-reconstruction-and-transfer-functions)) |
| `QParams::base`, matrices 0-1 (`imij/src/lossy/qparams.rs`; 2 x 3 x 64 f32, matrix then channel, raster order) | 9f58a9944fd414cc03d9dde829769b78 | the base tables of matrix ids 0-1 at scale 0.2 ([transforms.md](transforms.md#281-matrix-0-and-matrix-1-deterministic-distance-dependent-tables)) |
| `imij/src/bits.rs` | 344e0c4d614c84c489899e049dc93b33 | shared LSB-first packing and gamma codes ([entropy.md](entropy.md#33-models)) |
| `imij/src/lossy/coef.rs` | 6655dbd6552350f0e590cc93890efa29 | RunLevel AC tables, contexts, and schedule ([transforms.md](transforms.md#282-runlevel-ac-entropy-ac_coder--0)) |
| `imij/src/lossy/huf.rs` | 71824647a01258c67e6990890e130f6a | SplitHuf AC layout and 4-stream Huffman ([transforms.md](transforms.md#283-splithuf-ac-entropy-ac_coder--1)) |
| `imij/src/lossy/ternary.rs` | 19992dbd883f8b27cfdb70588de54b3c | TernaryHuf (`QSH-144`) AC layout and 4-stream Huffman ([transforms.md](transforms.md#284-ternaryhuf-ac-entropy-ac_coder--2-qsh-144)) |
| `imij/src/lossy/dct.rs` | 85efaf8b02efcec2eda9fde00490e695 | 8×8 dequantization factors and AAN IDCT ([transforms.md](transforms.md#28-lossy-quantization-and-matrices-0-and-1)) |
| `imij/src/lossy/color.rs` | 601371611c4e625d153bb3951213758e | inverse color dispatch and output rounding ([settings.md](settings.md#color-admission-xyb-reconstruction-and-transfer-functions)) |
| `imij/src/lossy/qybr.rs` | ca46b8fcd41160872b67a5b98819ea6d | `QYbr` (`coding == 2`) 5-parameter quadratic CL inverse ([settings.md](settings.md#qybr-quadratic-constant-luminance-opponent-color-coding--2)) |
| `imij/src/lossy/xyb_power.rs` | b41ab54c6d3519ebc1c482b4f0bc02fc | XYB table-free sRGB (`u8_dsqrt_d4`/`u16_dsqrt_d6`) and linear inverse ([settings.md](settings.md#color-admission-xyb-reconstruction-and-transfer-functions)) |
| `imij/src/lossy/transfer.rs` | 960946f03877b71e1eab5ede9afb437e | transfer table generation and interpolation ([settings.md](settings.md#color-admission-xyb-reconstruction-and-transfer-functions)) |
