# Offline IMI archive migration

`imij-migrate` converts the latest committed keys from a historical
little-endian XXH3 v1 or v2 archive to canonical XXH3-128 v2. It decodes
packed V2 and V3 images and writes lossless V4. The historical reader is pinned to public IMI revision
`4803f40aa4ca8e4d67859685eeae536540368ec4`.

```sh
cd tools/imij-migrate
cargo run --locked --release -- --threads 8 INPUT.imijset NEW.imijset
```

The defaults are `minlz-compact` and one codec worker. See `--help` for presets.
Use a fresh destination on a filesystem that supports hard links. The tool
publishes atomically after verification. An interrupted run may leave an
`.imij-migrate-*` directory beside the destination.

The output preserves keys, application metadata, opaque bytes, sequence
presentation and timing. It rebuilds existing indexes at their original keys
and checks every output blob and reconstructed sample byte before publication.
Indexed sequences can require roughly two output sizes of staging space.
Encoded images, decoded rasters and cached reference rasters each have a 1 GiB
limit. The migration refuses plane sets, preview-bearing images, shared
sidecars, and sidecars with independent archive metadata.
