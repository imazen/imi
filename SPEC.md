# Reading IMI images and archives

An **.imi** file describes an image, a set of planes or a sequence.
An **.imijset** archive gives whole files and other byte sequences numeric
keys. You can list the archive without decoding a single image.

## Find a file or a measurement

Start with the last 136 bytes of an archive. The footer points to an index
that maps each key to the location, length and digest of its blob.

- [Archive index](imij-set/FORMAT.md) explains how to find one key, list
  the latest entries or append a replacement.
- [Metadata](docs/spec/metadata.md) explains which fields a listing returns,
  how to store CBOR and how to attach a thumbnail or a score.
- [Archive extensions](imij-set/extensions.md) covers sequence seeking,
  image pyramids, governed datasets and image quality catalogs.

## Read an image

1. Read the [header and chunks](docs/spec/container.md). Check the
   [required features](docs/spec/primitives.md#01-features) before decoding.
2. Use the [image layout](SPEC_V4.md) to locate the groups you need.
   A spatial tile keeps nearby groups together for a range read.
3. Follow the coding rules selected by the image. Check the
   [file and pixel checksums](docs/spec/integrity.md) and
   [group and tile checks](docs/spec/scopes.md) that apply to your read.
   A successful crop leaves the rest of the file unchecked.

For multiple images, see [frames and pages](docs/spec/sequences.md).
For independent grids, previews and reduced resolutions, see
[planes and views](docs/spec/planes.md). For physical quantities, see
[calibration and coordinates](docs/spec/science.md) and
[floating-point error bounds](docs/spec/bounds.md).

## Decode a group

| When you see | Follow these rules |
|---|---|
| Numeric samples or Quick pixels | [Numeric setup](docs/spec/numeric.md), [lossless reconstruction](docs/spec/lossless.md) and [specialized modes](docs/spec/special.md) |
| Byte-filtered samples | [One-byte selector](docs/spec/filters.md) · [Shared filters](docs/spec/byte-filters.md) · [Zstd frames](docs/spec/zstd.md) |
| Transform coefficients | [Lossy settings](docs/spec/settings.md) and [transform arithmetic](docs/spec/transforms.md) |
| Entropy-coded symbols | [rANS, tokens and tables](docs/spec/entropy.md) |
| Packed metadata or archive pages | [Byte packing and codec payloads](docs/BYTE_PACK.md) |

## Implement the format

Use the [primitive encodings and registries](docs/spec/primitives.md) for
shared numbers and identifiers. The [normative bundle](docs/spec/bundle.md)
identifies the exact tables and arithmetic used by the format.
[Encoder guidance](docs/spec/encoder.md) describes optional choices a writer
can make within those rules.
