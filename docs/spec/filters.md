# Byte-filtered groups

[Format guide](../../SPEC.md) · [Filter registry](byte-filters.md) · [Byte codecs](byte-pack.md)

## 12. Byte-filtered groups

![IMI v1 lossless group selector, methods, and shared byte filters](../diagrams/lossless-pipeline.svg)

Choose how to arrange the samples and how to compress the resulting bytes.
All three compressors share [25 filters](byte-filters.md).
The image header supplies the channel count and sample type.

```text
group     = unit_id:varint | selector:u8 | compressed bytes | group pixel checks
selector  = (filter << 3) | method
              bits 7…3      bits 2…0
```

For example, [filter 14](byte-filters.md#packed-rows-palettes-and-opaque-alpha) predicts packed SubGreen rows. Its selector is `0x72` with
Zstd, `0x73` with MinLZ and `0x74` with misa77. The row modes and residuals
have the same layout in all three cases. A palette, including a single
color, goes inside the compressed bytes.

| Method | Exactly one payload | Required setup bit |
|---|---|---|
| 2 | [Zstd frame](zstd.md) | 3 |
| 3 | [MinLZ block](byte-pack.md#minlz-block) | 6 |
| 4 | [misa77 stream](byte-pack.md#misa77-stream) | 6 |

Methods 2 and 3 have the same meaning in [byte packs](byte-pack.md).
Method 4 is available only for pixel groups.
Groups derive their length bounds from geometry and the filter. They carry
no separate pack length, filter flags or compressor tag.

**Mixing with [rANS](numeric.md)**

- With bit 3 or 6 set, every kind-59 group carries a selector, even if
  only one method is enabled. Exactly `0x00` selects rANS when permitted.
- With both bits clear, follow the [numeric grammar](numeric.md).
  A baseline-only stream has no selector.
- Reject missing selectors, other values with method 0, methods 1 and 5–7,
  disabled methods and unassigned filters as `Corrupt`.

### 12.1 Setup and group boundaries

The [numeric head](numeric.md) enables each method. Its presence bits
require the corresponding [outer features](primitives.md).

| Setup bit | Feature | Effect |
|---|---|---|
| 2 `H_NO_RANS` | — | Removes rANS (requires bit 3 or 6) |
| 3 `H_ZSTD_GROUPS` | 17 | Enables method 2 |
| 4 `H_ZSTD_DICT` | 18 | Adds a [shared dictionary](zstd.md). Requires bit 3 |
| 6 `H_FAST_LZ` | 19 | Enables methods 3 and 4 |

A missing required feature or dependency is `Corrupt`. A feature declaration
alone enables nothing. Nested numeric definitions admit only bits 0 and 1.
Bits 7 and above are unassigned in conforming builds. Reject unknown setup bits
as `Unsupported`.

**Bit 2 (`H_NO_RANS`) determines whether baseline coding is available**

- Set, `H_NO_RANS` removes rANS. Require bit 3 or 6 and one lane (`lanes = 1`).
  Omit maps, `models_len` and models. Forbid `H_PALETTE`, `H_ADAPTIVE_MODELS`,
  seed banks, and head records **`19` (`HEAD_NEAR`)** and **`35` (`HEAD_TEMPLATE`)**
  (`Corrupt` if present; a reader without that feature may reject earlier at the header).
- Clear, it allows 1–16 lanes. Maps, models and head records apply only
  to rANS. Filtered groups reconstruct stored samples directly.

After the optional head records, read the [adaptive table](numeric.md)
(bit 5), then the [Zstd context](zstd.md) (bit 4), then any scoped checks.
Each present field must be complete. Reject trailing bytes.

ExactNumeric and Complete admit every supported lossless format.
NarrowStill admits Gray, GrayAlpha, Rgb or Rgba with U8, U16 or F16.
Fixed8x8Photo excludes lossless images. Profile violations are `Unsupported`.

**Reading a group**

The enclosing object sets the end of the payload. Remove the object integrity
trailer and any declared GroupPixels suffix. Check `unit_id` against the tile
schedule and derive the clipped rectangle from the image dimensions,
`stripe_rows` and `group_cols`.

Reset predictors and compressor state at each group. Workers may share the
immutable dictionary. Rectangles do not overlap. Every traversal order and
worker count must produce identical pixels.

For a dependent frame (`F_PREVIOUS`), start with the reconstructed reference
rectangle. Filters 0–20 overwrite it. Filters 21–24 update only that rectangle
in place and require a reference. Reject inter use of ClusteredRes or Nctx
adaptive models as `Unsupported`.

#### Decoder limits

Validate the outer header, profile, setup and schedule before admitting group
work. Use checked arithmetic. Let `w` and `h` be the positive clipped dimensions,
`bpp` the stored bytes per pixel, `P = w*h*bpp` and `L = 2,093,056` bytes.
All three methods require `w*h ≤ 524,288` and `P+h ≤ L`.

Before reading the selector, bound the largest expanded body `R` for scratch
admission, and separately check each selected filter's exact maximum body length
before allocating decompression output:

1. Start with `P + h`.
2. Include Filter 11 (`BYTE_PLANES_SMART`) worst-case overhead `bpp * (w * h + 131)`
   (for example, a 1×1 Gray U8 `DictPack` body `04 01 00 ff 00` takes 5 bytes).
3. For 1–4 bytes per pixel include `P + ceil(h/8) + ceil(h*ceil(w/8)/4)` (filters 20/23/24).
4. For 3–4 bytes per pixel also include `1 + 256*bpp + ceil(h/4) + w*h` (palette filters)
   and Filter 18's wrapped RGB8 maximum (`1 + max(3*N + ceil(3*h/4), 3*(N + 131), 1 + 768 + ceil(h/4) + N, 3*N + ceil(h/8) + ceil(h*ceil(w/8)/4))`).
5. Take the largest applicable value and cap it at `L = 2,093,056`.

(Note: a decoder's pre-selector group working estimate may use steps 1, 3, and 4
before reading the selector, then enforce the selected filter's exact cap up to
`L` before expanding; `w*h <= 524,288` and `P + h <= L` always apply.)

| Enabled family | Working bytes | Work units |
|---|---|---|
| Zstd | `3*R + 2*w*bpp + 32768` | `12*R + 128 + h` |
| MinLZ and misa77 (bit 6) | `R + 2*w*bpp + max(1150000, 800000+R)` | `8*R + h + 64` |

For a mixed group, add the working bytes of eligible families, including
baseline scratch where applicable, and charge the largest work count.
At dispatch enforce the selected family's geometry. Overflow, excess geometry,
exhausted caller limits and allocation failure return `TooLarge`.

**Expanding the selected payload**

1. Check [filter admission and length](byte-filters.md) before allocating
   scratch. Cap the selected length at `L`. Fixed lengths must fit in full.
2. Check the [Zstd content size](zstd.md) or the
   [misa77 header](byte-pack.md#misa77-stream) before allocation.
   Bound MinLZ output by the same cap. Consume the entire stream or block.
3. Require the exact fixed length, or for filters 11, 15, 18–20, 23 and 24,
   derive the exact length from the expanded prefix and check it.
   Reverse the transform and verify any declared pixel checks.

Invalid selectors, formats, prefixes, body lengths, padding, references,
checksum mismatches and decompression errors are `Corrupt`. Unsupported
outer features and unavailable sample types are `Unsupported`.
Honor cancellation and surface reader failures.

#### Conformance vectors

The conformance manifests give every vector's identity, size, coverage and
expected pixel digest or error class. Pixel digests are canonical XXH3-128
over tightly packed little-endian sample bytes.

| Scope | Positive vectors | Negative vectors |
|---|---|---|
| Standalone | [108 stills](../../imij/tests/vectors/v4_byte_filters/MANIFEST_POS.tsv) | [110 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_NEG.tsv) |
| Inter-frame | [40 two-frame animations](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_POS.tsv) | [16 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_NEG.tsv) |
