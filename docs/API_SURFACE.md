# IMI 0.1 API guide

The `imij`, `imij-set`, and `imij-table` 0.1.0 release candidates use V4 for
image codestreams. `imij-set` has its own archive container version, and
`imij-table` defines a columnar profile over that container. The codec adapter
uses crates.io `zenpixels 0.6.0` for pixels and `zencodec 0.2.0` for common jobs.

| Task | Public entry point |
| --- | --- |
| Encode or decode a complete image | `ImiEncoderConfig::encode_samples`, `imij::decode`, or `decode_into` for caller-owned storage |
| Stream input or output | `decode_reader`, `codec::FeedDecoder`, or `stream_encode::GroupEncodeSession` |
| Read a region of interest (ROI) | `region::RegionReader` for the primary image, `planes::PlaneSetReader` for named planes and stored levels |
| Run a codec-independent job | `ImiEncoderConfig` and `codec::DecodeConfig` with [zencodec](ZENCODEC.md) |
| Read or append archived images and blobs | `imij_set::Reader`, `Writer`, and `PyramidCatalog` |
| Project columnar data | `imij_table::TableReader`, `TableQuery`, and `TableWriter` |
| Verify the whole image file | `imij::validation::validate` with caller-provided scratch |

Use `ImageInfo::new` and `ImageRef::packed` or `ImageRef::new` to describe
native samples and byte stride. Read image declarations through accessors such
as `width()` and `cicp()`. Coding-independent code points (CICP) signal
primaries, transfer characteristics, matrix coefficients, and range. Use
`Metadata::default()` with typed setters and builders such as `with_xmp`.
Use the encoder presets and `with_effort`, `tune_lossless`, or `tune_lossy`
for explicit tuning. Lossy options include the XYB opsin color space
(X and Y opponent/luminance components with a blue-derived B component) and
adaptive quantization (AQ). Lossless tuning can choose range asymmetric numeral
systems (rANS) or Zstandard groups.

Primary native calls return `imij::At<imij::Error>`. The common decoder
returns `At<DecodeError>`. Archive calls use `At<SetError>` and table calls
use `At<TableError>`. Use `error()` to match the underlying variant while
keeping the trace available for diagnostics. Low-level wire and I/O interfaces
document their own error types. The generated catalogs record individual
signatures for [imij](public-api/imij.txt), [imij-set](public-api/imij-set.txt),
and [imij-table](public-api/imij-table.txt).

## Cargo features

The image defaults enable `std`, `encode`, `extended`, `rayon`, and
`avx512`. Disable defaults for a `no_std + alloc` decoder. Add `encode`
for writers or `extended` for signed and wide samples. `rayon` enables
parallel paths that use a Rayon pool, and `avx512` adds x86-64 kernels with
runtime dispatch. The archive CLI uses `imij-set/cli`. The table CLI is
`imitab`, and Arrow interoperability is opt-in with `imij-table/arrow`.
See the [build matrix](BUILDING.md#feature-matrix).

## Historical API before V4-only

The [API and feature audit](archive/API_SURFACE_2026-12-02.md) describes the
earlier V3 compatibility and `native-jpeg` component paths as of `cb8c64a`.
`9b0c58e` removed `native-jpeg`, and `4a8ed7e` removed the `v3` feature
and V2/V3 image wire paths. Use the [archive index](archive/README.md) for the
legacy wire and study references.
