# Fuzz regression inputs

Minimized inputs (`cargo fuzz tmin` output, under 8 KB each) that once crashed or failed a fuzz target and
pass on `main` since their fix. `imij/tests/suite/fuzz_regression.rs` replays the top-level files through the shared
file-level target logic on stable Rust. Working corpora and raw crash artifacts are kept outside the repository.

The fast-LZ / MinLZ targets keep theirs in per-target subdirectories
(`minlz_block/`, `fast_lz_group/`), replayed by `imij/tests/lz_corruption_hooks.rs`
(feature `__fuzz`); the top-level replay skips subdirectories.

From the repository root, run `cargo test --locked -p imij --test suite fuzz_regression::`
or `cargo test --locked -p imij --features __fuzz --test lz_corruption_hooks`
for whole-file and raw-target entries, respectively.
