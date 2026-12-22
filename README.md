# <img src="https://raw.githubusercontent.com/imazen/imi/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> imi

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/imi-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/imi-light.svg">
    <img alt="Imazen Support imi spec plate" src="https://www.imazen.io/badges/imi.svg">
  </picture>
</a>

Pure safe-Rust image format and archive ecosystem designed for fast decoding and compact files, whether lossy or bit-exact lossless. Built for photographs, UI graphics, scientific rasters, and gigapixel tiled pyramids.

As a modern alternative to TIFF, IMI v1 supports lossless integer and floating-point samples up to 64 bits, named planes, multiple pages, ICC profiles, CICP signaling, HDR metadata, tiled pyramids, timed frame sequences, and structured CBOR metadata.

- [`imij`](imij/README.md) — Pure safe-Rust (`no_std + alloc` capable) IMI v1 image codec with x86-64 AVX-512/AVX2, ARM64 NEON, and WASM128 SIMD.
- [`imij-set`](imij-set/README.md) — Append-only indexed archives (`.imijset`) with paged B-tree indexes, governed splits, and range-seekable image pyramids.
- [`imij-table`](imij-table/README.md) — Typed columnar tables (`.imitab`) stored over `imij-set`, with optional Apache Arrow conversion.

## Key capabilities

- **Lossy and lossless compression.** Lossy coding supports two perceptual spaces (`XYB` and `QYbr`), two entropy coders (RunLevel and SplitHuf), and decode-speed presets. Lossless coding combines adaptive row/byte-plane filters with rANS, Zstd, MinLZ, and misa77, plus unified template palettes for sparse/1-bit documents. [Specification](SPEC.md) · [Metric decisions](docs/METRIC_DECISIONS.md)
- **Full sample-type coverage.** Unsigned and signed integers up to 64 bits plus IEEE `f16`, `f32`, and `f64`, with ICC, authoritative CICP (including parametric curves), HDR metadata, and explicit alpha modes. [Container header](docs/spec/container.md) · [Numeric setup](docs/spec/numeric.md)
- **Tiled region reads and native pyramids.** Spatial tiles pack nearby groups into contiguous byte ranges for range-read crops while keeping groups independently parallelizable. Native pyramids index original, overview, and preview views. [Planes and views](docs/spec/planes.md)
- **Bounded streaming I/O.** Strided row input/output, incremental lossless writes, bounded-memory lossy encoding, and cooperative cancellation.
- **Sequences and pages.** Timed animations and mixed-format multi-page documents with optional inter-frame delta coding. [Sequences](docs/spec/sequences.md)
- **Structured and scientific metadata.** Schema-labeled CBOR/JSON attachments plus calibration, axes, coordinates, missing-data sentinels, and floating-point error bounds. [Science metadata](docs/SCIENCE_METADATA.md) · [Bounds](docs/spec/bounds.md)
- **Scoped integrity verification.** Optional XXH3-128 and BLAKE3 checksums scoped independently to whole files, encoded objects, spatial tiles, or decoded pixel groups. [Integrity](docs/spec/integrity.md) · [Validation scopes](docs/spec/scopes.md)

## Encode and decode in Rust

```rust
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

fn roundtrip_rgb8(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<(), imij::At<imij::Error>> {
    let info = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
    let image = ImageRef::packed(pixels, &info);
    let file = ImiEncoderConfig::lossless().encode_samples(image, &Metadata::default())?;
    let (_, decoded) = imij::decode(&file)?;
    assert_eq!(decoded, pixels);
    Ok(())
}
```

Use `ImiEncoderConfig::lossy(80.0)` for perceptual lossy coding or `ImiEncoderConfig::lossless()` for exact samples (`DecodeSpeed::Fastest` selects Fast-LZ lossless or QYbr SplitHuf lossy). See [`docs/public-api/imij.txt`](docs/public-api/imij.txt) and [`docs/ZENCODEC.md`](docs/ZENCODEC.md) for the full API surface and `zencodec` adapters.

## Pack and verify archives

```sh
cargo install --locked --path imij-set --features cli
imij-set pack images.imijset first.imi second.imi
imij-set list images.imijset
imij-set verify images.imijset
```

Validate an individual image file against strict structural and checksum checks:

```sh
cargo run --locked --release -p imij --example validate -- image.imi validation.scratch
```

## Live demos

- [Gigapixel Explorer](https://imi.imazen.org/gigapixel/) — tiled region reads and resolution switching on the 8.82-gigapixel VISTA Milky Way.
- [Encoder Lab](https://imi.imazen.org/imi/encode) — interactive in-browser WASM encoder and quality comparison.
- [Codestream Atlas](https://imi.imazen.org/codestream-atlas/) — byte-level interactive IMI bitstream inspector.
- [Specification](https://imi.imazen.org/spec/) — rendered wire specification with visual diagrams.

## Documentation

- [Format Specification](SPEC.md) (normative wire reference under [`docs/spec/`](docs/spec/))
- [Architecture](docs/ARCHITECTURE.md) · [Building & Testing](docs/BUILDING.md)
- [Archive Format](imij-set/FORMAT.md) · [Tabular Profile](docs/TABULAR_CONVENTION.md) · [Governed Datasets](docs/GOVERNED_DATASETS.md)
- [Science Metadata](docs/SCIENCE_METADATA.md) · [Metric Decisions](docs/METRIC_DECISIONS.md) · [zencodec Integration](docs/ZENCODEC.md)
- [Site Deployment](docs/SITE_DEPLOY.md) · [References](docs/REFERENCES.md)

## License & Support
**Imazen Support:** Tier 3 — Best-Effort / Niche · **Semver API:** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Project-authored source and documentation are available under either the
[MIT License](https://github.com/imazen/imi/blob/main/LICENSE-MIT) or [Apache License 2.0](https://github.com/imazen/imi/blob/main/LICENSE-APACHE), at your
option. Third-party material carries its applicable terms and notices.
[Third-party notices](THIRD_PARTY_NOTICES.md)

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] · **imi** |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ Pure safe-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
