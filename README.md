# <img src="https://raw.githubusercontent.com/imazen/imi/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> imi

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/imi?style=flat-square)](https://crates.io/crates/imi)
[![deps.rs](https://deps.rs/crate/imi/latest/status.svg?style=flat-square)](https://deps.rs/crate/imi)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/imi-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/imi-light.svg">
    <img alt="Imazen Support imi spec plate" src="https://www.imazen.io/badges/imi.svg">
  </picture>
</a>

IMI is an image format designed for fast decoding and compact files, even
when every sample must be preserved exactly. It supports photographs,
graphics, and scientific data.

As an alternative to TIFF, V4 supports lossless integer and floating-point
samples up to 64 bits, named planes, multiple pages, ICC profiles, HDR metadata,
and tiled pyramids. V4 also stores timed frame sequences for animation and
video and carries structured CBOR metadata.

The Rust codec, `imij`, writes `.imi` files using V4. V4 is implemented and
remains experimental.

## What V4 supports

- **Lossless and lossy compression.** Choose lossless, Quick lossless, or lossy coding. Lossy coding offers XYB and YCoCg, two entropy coders, and decode-speed presets. [Quick coding](docs/QUICK_PIXELS.md) · [Lossy coding](docs/LOSSY.md)
- **Sample types and color.** Preserve signed and unsigned integers up to 64 bits and 16-, 32-, and 64-bit floating-point samples. The format carries ICC profiles, CICP signaling, HDR metadata, and explicit alpha modes. [Sample types](docs/SAMPLE_TYPES.md) · [Color handling](docs/PNG_IMPORT.md)
- **Region reads and pyramids.** Read a crop from a slice or a positional source. Tiles put related groups in contiguous byte ranges and keep group decoding independently schedulable. Native pyramids index original, reduced, and preview views. [Image views and region reads](docs/PLANES_AND_ROI.md#native-original-and-pyramid-views-v4)
- **Bounded I/O.** Accept strided rows and write lossless groups incrementally. The bounded lossy writer uses a seekable source and caller-supplied scratch. [Streaming and bounded encoding](docs/STREAMING_AND_SETS.md)
- **Sequences.** Store timed frames or mixed-format pages. Frames can use delta coding against an earlier decoded image. [Frames and pages](docs/FRAMES_AND_INTRA.md)
- **Structured and scientific metadata.** Attach schema-labeled CBOR or JSON to images and sequence items. Record calibration, named axes, and coordinates for scientific samples and slices. [Structured data](docs/STRUCTURED_DATA.md) · [Scientific metadata](docs/SCIENCE_METADATA.md)
- **Integrity checks.** Verify encoded objects and reconstructed pixels. Readers can select group and tile pixel checks independently. [Validation](docs/VALIDATION.md) · [V4 checks](SPEC_V4.md#62-counted-scoped-checks)

## Encode and decode in Rust

```rust
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

fn roundtrip_rgb8(pixels: &[u8], width: u32, height: u32) -> Result<(), imij::Error> {
    let info = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
    let image = ImageRef::packed(pixels, &info);
    let file = ImiEncoderConfig::lossless().encode_samples(image, &Metadata::default())?;
    let (_, decoded) = imij::decode(&file)?;
    assert_eq!(decoded, pixels);
    Ok(())
}
```

Use `ImiEncoderConfig::lossy(80.0)` for lossy coding or
`ImiEncoderConfig::quick()` for Quick lossless coding. The codec also provides
caller-buffer and region decoding, with a `no_std + alloc` configuration.
[API and Cargo features](docs/API_SURFACE.md) · [zencodec adapters](docs/ZENCODEC.md)

## Pack and verify archives

`imij-set` packs images and other blobs into append-only archives with a paged
index. Applications can authorize and audit access to governed image and score
splits. [Archive guide](imij-set/README.md)

```sh
cargo install --locked --path imij-set --features cli
imij-set pack images.imijset first.imi second.imi
imij-set list images.imijset
imij-set verify images.imijset
```

To validate an individual image, pass the validator a fresh scratch path.

```sh
cargo run --locked --release -p imij --example validate -- image.imi validation.scratch
```

## Demos

- See tiled region reads and resolution changes in action on the 8.82-gigapixel VISTA Milky Way. [Gigapixel Explorer](https://imi.imazen.org/gigapixel/)
- Open an IMI file and follow the decoder from file bytes to image regions. [Codestream Atlas](https://imi.imazen.org/codestream-atlas/)
- Browse image pairs, thumbnails, and metric scores in an archive and download the original scoring inputs. [IQA browser guide](tools/imij-wasm/web/README.md#iqa-archive-browser)

## Read further

- [V4 wire specification](SPEC_V4.md)
- [V4 documentation guide](docs/START_HERE.md)
- [Implementation and validation coverage](docs/V4_IMPLEMENTATION.md)
- [Compatibility and historical archive](docs/archive/README.md)

## License & Support
**Imazen Support:** Tier 3 — Best-Effort / Niche · **Semver API:** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/imi/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/imi/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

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

<sub>¹ 100% safe, pure-Rust codecs</sub>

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
