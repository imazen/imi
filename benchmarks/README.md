# Benchmarks

Summary perceptual and codec decisions live in [docs/METRIC_DECISIONS.md](../docs/METRIC_DECISIONS.md).
Small committed CSV snapshots in this directory (`baseline.csv`, `med_decode.csv`, `row_predictors.csv`) track local decode/predictor baselines.

## Running benchmarks locally

- Decode/encode microbenchmarks:
  ```sh
  cargo bench -p imij
  ```
- Cross-codec benchmark suite (`imij-bench/` is a standalone workspace):
  ```sh
  cargo run --manifest-path imij-bench/Cargo.toml --release -- --help
  ```
- Browser / WebAssembly decode measurements: see [tools/imij-wasm/web/README.md](../tools/imij-wasm/web/README.md).
