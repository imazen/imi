# Byte-filtered groups

[Format guide](../../SPEC.md) · [Filter registry](byte-filters.md) · [Byte codecs](../BYTE_PACK.md)

## 12. Byte-filtered groups

Choose how to arrange the samples and how to compress the resulting bytes.
All three compressors share [27 filters](byte-filters.md).
The image header supplies the channel count and sample type.

```text
group     = unit_id:varint | selector:u8 | compressed bytes | group pixel checks
selector  = (filter << 3) | method
              bits 7…3      bits 2…0
```

For example, [filter 15](byte-filters.md#packed-rows-palettes-and-opaque-alpha) predicts packed rows. Its selector is `0x7a` with
Zstd, `0x7b` with MinLZ and `0x7c` with misa77. The row modes and residuals
have the same layout in all three cases. A palette, including a single
color, goes inside the compressed bytes.

| Method | Exactly one payload | Required setup bit |
|---|---|---|
| 2 | [Zstd frame](zstd.md) | 5 |
| 3 | [MinLZ block](../BYTE_PACK.md#minlz-block) | 8 |
| 4 | [misa77 stream](../BYTE_PACK.md#misa77-stream) | 8 |

Methods 2 and 3 have the same meaning in [byte packs](../BYTE_PACK.md).
Method 4 is available only for pixel groups.
Groups derive their length bounds from geometry and the filter. They carry
no separate pack length, filter flags or compressor tag.

**Mixing with [rANS](numeric.md)**

- With bit 5 or 8 set, every kind-59 group carries a selector, even if
  only one method is enabled. Exactly `0x00` selects rANS when permitted.
- With both bits clear, follow the [numeric or Quick grammar](numeric.md).
  A baseline-only stream has no selector.
- Reject missing selectors, other values with method 0, methods 1 and 5–7,
  disabled methods and unassigned filters as `Corrupt`.

### 12.1 Setup and group boundaries

The [numeric head](numeric.md) enables each method. Its presence bits
require the corresponding [outer features](primitives.md).

| Setup bit | Feature | Effect |
|---|---|---|
| 5 `H_ZSTD_GROUPS` | 34 | Enables method 2 |
| 6 `H_ZSTD_DICT` | 35 | Adds a [shared dictionary](zstd.md). Requires bit 5 |
| 8 `H_FAST_LZ` | 36 | Enables methods 3 and 4 |

A missing required feature or dependency is `Corrupt`. A feature declaration
alone enables nothing. Bits 5 and 8 are incompatible with `H_QUICK_BITS`.
Nested numeric definitions admit only bits 0 and 1. Standalone bit 2 and
bits 9 and above are unassigned. Reject unknown setup bits as `Unsupported`.

**Bit 3 determines whether baseline coding is available**

- Set with bit 5 or 8, `H_QUICK` removes rANS. Require one lane. Omit maps,
  `models_len` and models. Forbid `H_PALETTE` and seed banks. This combination
  does not require the QuickPixels feature.
- Clear, it allows 1–16 lanes. Maps, models and head records apply only
  to rANS. Filtered groups reconstruct stored samples directly.

After the optional head records, read the [adaptive table](numeric.md)
(bit 7), then the [Zstd context](zstd.md) (bit 6), then any scoped checks.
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
rectangle. Filters 0–22 overwrite it. Filters 23–26 update only that rectangle
in place and require a reference. Reject inter use of ClusteredRes or Nctx
adaptive models as `Unsupported`.

#### Decoder limits

Validate the outer header, profile, setup and schedule before admitting group
work. Use checked arithmetic. Let `w` and `h` be the positive clipped dimensions,
`bpp` the stored bytes per pixel, `P = w*h*bpp` and `L = 2,093,056` bytes.
All three methods require `w*h ≤ 524,288` and `P+h ≤ L`.

Before reading the selector, bound the largest expanded body `R`.

1. Start with `P+h`.
2. For 1–4 bytes per pixel include `P + ceil(h/8) + ceil(h*ceil(w/8)/4)`.
3. For 3–4 bytes per pixel also include `1 + 256*bpp + ceil(h/4) + w*h`.
4. Take the largest applicable value and cap it at `L`.

| Enabled family | Working bytes | Work units |
|---|---|---|
| Zstd | `3*R + 2*w*bpp + 32768` | `12*R + 128 + h` |
| MinLZ and misa77 (bit 8) | `R + 2*w*bpp + max(1150000, 800000+R)` | `8*R + h + 64` |

For a mixed group, add the working bytes of eligible families, including
baseline scratch where applicable, and charge the largest work count.
At dispatch enforce the selected family's geometry. Overflow, excess geometry,
exhausted caller limits and allocation failure return `TooLarge`.

**Expanding the selected payload**

1. Check [filter admission and length](byte-filters.md) before allocating
   scratch. Cap the selected length at `L`. Fixed lengths must fit in full.
2. Check the [Zstd content size](zstd.md) or the
   [misa77 header](../BYTE_PACK.md#misa77-stream) before allocation.
   Bound MinLZ output by the same cap. Consume the entire stream or block.
3. Require the exact fixed length, or for filters 17, 20–22, 25 and 26,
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
| Standalone | [112 stills](../../imij/tests/vectors/v4_byte_filters/MANIFEST_POS.tsv) | [104 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_NEG.tsv) |
| Inter-frame | [40 two-frame animations](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_POS.tsv) | [16 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_NEG.tsv) |
