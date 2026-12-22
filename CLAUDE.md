# IMI project notes

## Wire format & specs

- Normative wire specification lives in [SPEC.md](SPEC.md), [docs/spec/](docs/spec/), [imij-set/FORMAT.md](imij-set/FORMAT.md), and [imij-set/extensions.md](imij-set/extensions.md).
- Frozen IMI v1 uses 8-byte signature `\x89IMI\r\n\x1a\n` (`89 49 4D 49 0D 0A 1A 0A`) and header version `1`, cleanly separated from pre-freeze `IMIJ\r\n\x87\n` dev files.
- `imij-set` keeps `IMIJSET\x02`, `IMIJSEQ\x05`, and `IMIJPAT\x01`.
- Normative source/table digests are verified by `imij/src/lossy/bundle_tests.rs` against [docs/spec/bundle.md](docs/spec/bundle.md).

## Conventions

- Pure safe-Rust (`#![forbid(unsafe_code)]`), `no_std + alloc` core decoder, MSRV 1.89, edition 2024.
- Keep equivalent decode paths, row boundaries, streaming, and ISAs (x86-64 AVX-512/AVX2/scalar, ARM64 NEON, WASM128) bit-identical.
- Use XXH3-128 for hot-path diagnostic/pixel identities; record perceptual quality decisions in [docs/METRIC_DECISIONS.md](docs/METRIC_DECISIONS.md).
- Keep the repo lean: commit concise summaries and small CSV snapshots; keep large raw study artifacts outside Git.

## CI & Site Hosting

- `.github/workflows/ci.yml` runs on `main`, pull requests, release tags, and manual `workflow_dispatch`.
- Local verification recipes live in `justfile`; build/test commands in [docs/BUILDING.md](docs/BUILDING.md).
- Public site is Cloudflare Pages project `imi` at `https://imi.imazen.org` (`/` and `/gigapixel/` Explorer, `/imi/` landing/encode/benchmarks/qybr, `/spec/` rendered specification, `/codestream-atlas/` Atlas). Immutable tile data lives on R2 at `https://gigapixels.imazen.org`. See [docs/SITE_DEPLOY.md](docs/SITE_DEPLOY.md).
