# Build and verify IMI

Install Rust 1.89 or newer. From the workspace root, build the libraries and
install either CLI directly from the checkout.

```sh
cargo build --locked --workspace
cargo install --locked --path imij-set --features cli
cargo install --locked --path imij-table --bin imitab
```

For an application outside the workspace, use a Cargo path dependency on the
checkout's `imij/`, `imij-set/`, or `imij-table/` directory. For example,
if the application and the checkout are siblings, put this in the
application's manifest.

```toml
[dependencies]
imij = { version = "0.1.0", path = "../imi/imij" }
```

The three 0.1.0 manifests have publication disabled. Path installs and
dependencies are available before registry publication.

## Feature matrix

| Configuration | Command from the workspace root |
| --- | --- |
| Native `std`, default image features | `cargo +1.89 check --locked -p imij` |
| Native decoder with `no_std + alloc` | `cargo +1.89 check --locked -p imij --no-default-features` |
| Browser-target decoder with `no_std + alloc` | `cargo +1.89 check --locked -p imij --target wasm32-unknown-unknown --no-default-features` |
| Archive `cli` with `std` | `cargo +1.89 check --locked -p imij-set --features cli` |
| Table with optional Arrow conversion and `std` | `cargo +1.89 check --locked -p imij-table --features arrow` |

Install the WebAssembly target with
`rustup target add --toolchain 1.89 wasm32-unknown-unknown`.
The table binary needs no feature flag. Add `encode` or `extended` explicitly
to a no-default image build when the application requires writers or wide
samples.

## Release verification

Run the commands on the candidate revision and retain the logs with its commit
ID. Give each checkout its own Cargo target directory.

```sh
cargo test --locked -p imij --all-targets
cargo test --locked --workspace --all-features --all-targets
cargo test --locked -p imij --doc
cargo test --locked -p imij --features encode,__fuzz --test lz_corruption_hooks
cargo test --locked -p imij-set --all-features
cargo test --locked -p imij-table --all-features --features arrow
cargo +1.89 check --locked --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
cargo fmt --check
just api-doc-check
cargo package --locked -p imij --no-verify
cargo package --locked -p imij-set --no-verify \
  --config 'patch.crates-io.imij.path="imij"'
cargo package --locked -p imij-table --no-verify \
  --config 'patch.crates-io.imij.path="imij"' \
  --config 'patch.crates-io.imij-set.path="imij-set"'
```

The command-line path patches let Cargo assemble the archive and table crates
before their dependencies are published. The packaged manifests still declare
registry dependency versions. Inspect each package with
`cargo package --locked -p <crate> --list`.
[CI](../.github/workflows/ci.yml) also runs the platform and coverage gates.

For `just api-doc` and `just api-doc-check`, install
`cargo-public-api 0.52.0` and the pinned `nightly-2026-12-03` toolchain.
The recipes generate all-feature signatures for `x86_64-unknown-linux-gnu`.
Install that target for the pinned toolchain if the host uses another target.
The check compares regenerated signatures without rewriting the snapshots.

## Historical build measurements

The [build audit](archive/BUILD_AUDIT_2026-10-27.md) describes earlier cold
build measurements and why independent target directories matter.
