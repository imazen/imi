# Reading IMI images and archives

An **.imi** file stores a single image, a multi-plane image, a paged plane set,
or a sequence of frames/pages. An **.imijset** archive indexes whole `.imi`
files and arbitrary blobs under numeric keys so listings never decode pixels.

![IMI v1 file and header layout](docs/diagrams/file-and-header.svg)

## Start here: read an image byte by byte

Follow the wire in file order:

1. **Container & header:** Read the 8-byte frozen v1 signature
   (`89 49 4D 49 0D 0A 1A 0A`), `header_len`, and the
   [version-1 header](docs/spec/container.md#10-header). Admit every bit in the
   [feature set](docs/spec/primitives.md#01-features) before reading chunks.
2. **Outer chunks:** Walk [chunks](docs/spec/container.md#11-chunks) for color
   metadata, [checksums](docs/spec/integrity.md), [sequences](docs/spec/sequences.md),
   or [planes](docs/spec/planes.md) until `DATA`.
3. **DATA framing & ROI:** Read the immutable setup, [directory placement](docs/spec/streaming.md),
   and framed spatial tiles in [SPEC_V1.md](SPEC_V1.md). Each spatial tile
   groups independent coding units for parallel decode and range reads.
4. **Payload grammar:** Decode each unit using the chapter for its coding mode
   below, then verify any declared [file/pixel checksums](docs/spec/integrity.md)
   and [group/tile checks](docs/spec/scopes.md) covering your read.

## Decode a group

| Coding / payload | Authoritative chapters |
|---|---|
| Numeric / lossless (rANS) | [Numeric setup & adaptive models](docs/spec/numeric.md) · [Lossless reconstruction](docs/spec/lossless.md) · [rANS, tokens & seed banks](docs/spec/entropy.md) · [Template palettes](docs/spec/special.md) |
| Byte-filtered lossless | [Group selector & limits](docs/spec/filters.md) · [Shared filters 0–24](docs/spec/byte-filters.md) · [Zstd frames](docs/spec/zstd.md) · [Byte packing & MinLZ](docs/spec/byte-pack.md) · [misa77 v0.9.0](docs/spec/misa77.md) |
| Lossy (XYB & QYbr) | [Lossy setup, color & settings](docs/spec/settings.md) · [Quantization, AC entropy & transforms](docs/spec/transforms.md) · [rANS & seed bank 1](docs/spec/entropy.md) |
| Sequences, planes & science | [Frames & pages](docs/spec/sequences.md) · [Planar images & plane sets](docs/spec/planes.md) · [Science records](docs/spec/science.md) · [Float guarantees](docs/spec/bounds.md) |
| Integrity & metadata | [cSUM, pSUM & algorithms](docs/spec/integrity.md) · [Counted scoped checks](docs/spec/scopes.md) · [Metadata & attachments](docs/spec/metadata.md) |

## Find a file or measurement in an archive

Start with the trailing 16-byte EOF trailer of an `.imijset` file (`IMIJSET\x03`),
which names the exact commit footer length (`68..=1024` bytes). The footer
locates the root index page that maps numeric keys to blob offsets, lengths,
full-width digests, and metadata, and hash-chains previous generations.

- [Archive index (`IMIJSET\x03`)](imij-set/FORMAT.md) — hash-chained commit
  footer, tombstones (kind 9), `commit_meta` + detached signatures, kind-6
  branches, leaf columns, and kind-8 MinLZ packed pages.
- [Metadata & attachments](docs/spec/metadata.md) — shared typed maps, `kVAL`,
  `sMDT`, `mCMP`, and `sDEF`.
- [Archive extensions](imij-set/extensions.md) — governed scopes, sequence seek
  blobs (`IMIJSEQ\x05`), flat pyramids (`IMIJPAT\x01`), and IQA catalogs.

## Implement the format

Use [primitive encodings and registries](docs/spec/primitives.md) for varints,
feature bits, and record IDs. The [normative bundle](docs/spec/bundle.md) pins
exact XXH3-128 digests for `bank1.bin` and the reference tables.
[Encoder guidance](docs/spec/encoder.md) describes optional encoder heuristics.
