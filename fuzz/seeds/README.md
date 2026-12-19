# Fuzz seeds

Top-level `*.imi` files are whole images, replayed by `imij/tests/suite/fuzz_regression.rs`
through the shared file-level replay and the scalar/AVX2 tier hash check, and used as
starting corpora for `decode`, `differential`, `region`, `frames` and `checksum`.

- `60-seed-v4-fastlz-misa77-*`: encoder output, fast-LZ groups with the format's
  own filter and method 4 (misa77).
- `61-seed-v4-fastlz-{misa77-raw,minlz-classic,minlz-simd,minlz-simd-raw}-*`:
  the same images with groups re-encoded (raw filter 0 and/or method 3 MinLZ
  classic and SIMD blocks) and object integrity None. Generator:
  `cargo +nightly run --release --example fastlz_file_seeds -- <dir>` (from `fuzz/`).

Subdirectories hold raw inputs of the non-file targets and are replayed by
`imij/tests/lz_corruption_hooks.rs` (feature `__fuzz`):

- `minlz_block/`: MinLZ v1.1 blocks from the upstream encoder at all ten
  levels (`cargo +nightly run --release --example minlz_seeds`, curated).
- `fast_lz_group/`: `fast_lz_group` target inputs (geometry, format, filter,
  codec, mode bytes, payload).

From the repository root, replay whole files with
`cargo test --locked -p imij --test suite fuzz_regression::`. Replay raw target
inputs with `cargo test --locked -p imij --features __fuzz --test lz_corruption_hooks`.
