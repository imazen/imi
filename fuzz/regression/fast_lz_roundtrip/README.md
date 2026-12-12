# `fast_lz_roundtrip` regression inputs

Minimized (`cargo fuzz tmin`, verified with `-runs=1`) inputs of the
`fast_lz_roundtrip` target, replayed by `imij/tests/lz_corruption_hooks.rs`
(feature `__fuzz`) together with `fuzz/seeds/fast_lz_roundtrip/`.
