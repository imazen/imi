# imij

IMI V4 image codec for Rust. It supports exact lossless, bounded-error and lossy compression, native planar samples, sequences, and indexed region reads.

```rust
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let info = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U8);
    let pixels = [23, 71, 109];
    let image = ImageRef::packed(&pixels, &info);
    let encoded = ImiEncoderConfig::lossless()
        .encode_samples(image, &Metadata::default())?;
    let (_, decoded) = imij::decode(&encoded)?;
    assert_eq!(decoded, pixels);
    Ok(())
}
```

Use `ImiEncoderConfig::lossless()` for exact native samples, `::quick()` for a lower-complexity lossless mode, or `::lossy(80.0)` for lossy coding. Disable default features for the `no_std` decoder with allocation support. Enable `extended` for signed and 32- or 64-bit samples.

Run `cargo doc -p imij --open` for examples of row decoding, caller-fed input, positional crops, pyramids, and planar components. The [wire specification](https://github.com/imazen/imi/blob/main/SPEC_V4.md) describes the format.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
