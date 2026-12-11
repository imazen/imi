# `minlz_block` regression inputs

Minimized (`cargo fuzz tmin`, verified with `-runs=1`) inputs of the `minlz_block`
target. `imij/tests/lz_corruption_hooks.rs` replays every file here (and in
`fuzz/seeds/minlz_block/`) through `fuzz/fuzz_targets/minlz_block_core.rs` on stable Rust:
`cargo test -p imij --features __fuzz --test lz_corruption_hooks`.
Inputs of the fuzz-only `minlz_differential` / `minlz_mutate` targets that
reproduce through the vendored decoder alone belong in `minlz_block/`.
