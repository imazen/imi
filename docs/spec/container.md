# Image header and chunks

[Format guide](../../SPEC.md)

Start with the signature, then read the [header](#10-header) to learn
the dimensions and sample type. Use the [chunk list](#11-chunks) to find
image data, metadata and checksums. The sole frozen header version is
**1** (under signature `\x89IMI\r\n\x1a\n`). Reject other signatures as
`NotImij` (including pre-freeze `IMIJ\r\n\x87\n` dev files) and other version
bytes as `Unsupported`.

## 1. Container

![IMI v1 file container and header bitfield layout](../diagrams/file-and-header.svg)

```
signature    8 bytes   89 49 4D 49 0D 0A 1A 0A  ("\x89IMI\r\n\x1a\n")
header_len   varint    n
header       n bytes   section 1.0
chunks       ...       until the end of the file
```

The signature names the format and catches common transport damage: the high-bit
byte `0x89` detects 7-bit transports, `IMI` identifies the frozen v1 format
(cleanly distinct from pre-freeze `IMIJ` development files), CR LF detects
text-mode line-ending conversion, `0x1A` stops legacy DOS text display, and the
final LF detects LF-to-CR-LF conversion.

### 1.0 Header

The header tells a reader how to interpret the pixels before anything else.
Every field except width and height has a default; the `present` mask says
which fields are written, and the defaults never change.

```
version       u8      1 (sole frozen wire version; every other version is Unsupported)
present       varint  bit i set: the field marked "bit i" is written;
                      clear: it takes its default (table below); a set bit
                      not defined here is Unsupported
features      bits    bit 2   the feature mask (0.1): bit i = feature id i;
                              written right after present (encoding below)
then the other present fields in bit order:
coding        u8      bit 0   0 lossless; 1 lossy, internal color XYB;
                              2 lossy, internal color QYbr (open, 0.3)
sample        u8      bit 1   0 u8, 1 u16, 2 f16 (IEEE binary16 bit patterns);
                              3 u32, 4 i32, 5 f32 (IEEE binary32);
                              6 i8, 7 i16 (two's complement; signed_samples);
                              8 u64, 9 i64, 10 f64 (IEEE binary64;
                              wide_samples) (open, 0.3)
channels      u8      bit 3   1 Gray, 2 GrayAlpha, 3 RGB, 4 RGBA;
                              5 CMYK, 6 Oklab, 7 OklabAlpha, 8 Scalar,
                              9 Perceptual, 10 PerceptualAlpha
orientation   u8      bit 4   EXIF orientation 1 ..= 8 (1 = as stored);
                              decoders return pixels as stored
decode_speed  u8      bit 5   decode-complexity tier the encoder chose:
                              0 compact, 1 balanced, 2 fast, 3 fastest
                              (informational; unknown values read as fastest)
cicp          4 x u8  bit 6   color_primaries, transfer_characteristics,
                              matrix_coefficients (0 = RGB/identity),
                              full_range (0 or 1)
sig_bits      u8 x C  bit 7   significant bits of each of the C channels,
                              1 ..= storage bits; float samples declare all
                              their bits
alpha_mode    u8      bit 8   0 straight, 1 premultiplied, 2 opaque, 3 undefined padding
width         varint          1 ..= 2^32 - 1 (always written)
height        varint          1 ..= 2^32 - 1 (always written)
records       ...             header record list to the end of the header
```

| Field | Default when its bit is clear |
|---|---|
| features | none |
| coding | 0 (lossless) |
| sample | 0 (u8) |
| channels | 3 (RGB) |
| orientation | 1 |
| decode_speed | 1 (balanced) |
| cicp | layouts 1–4: 1, 13, 0, 1 (sRGB); CMYK, Scalar, Perceptual/PerceptualAlpha: 2, 2, 0, 1 (unspecified); Oklab/OklabAlpha: 1, 2, 0, 1 |
| sig_bits | every channel uses all storage bits (8 for u8, 16 for u16, ...) |
| alpha_mode | 0 (straight) |

Channel layouts 5–10 require `pixel_models` and lossless/numeric coding. The layout
identity is not a channel count: CMYK and OklabAlpha have four stored slots;
Oklab has three. The fourth CMYK slot is black ink, never alpha or padding.
Oklab stores L, a, b samples without applying an RGB transfer function. All
sample types retain their exact numeric bits; this storage contract introduces
no integer Oklab normalization or device-CMYK-to-RGB conversion. CMYK display
conversion requires a suitable source ICC profile and a color-management engine;
unspecified CICP does not supply one. Model identity is retained independently
of the color metadata. Shared pixel adapters expose Oklab/OklabAlpha F32 and
CMYK U8 directly and refuse unsupported model/sample conversions.

Scalar holds one numeric component and has zero color components and no
alpha. It uses the unspecified CICP tuple from the table. The numeric
encoder uses the stored component directly, including both words of wide
samples. Channel layout 1 (Gray) continues to describe visual luminance.

Alpha modes 2 and 3 require `alpha_interpretation` (feature bit 11) and a
packed layout with a stored final alpha/padding slot: `GrayAlpha` (2),
`RGBA` (4), `OklabAlpha` (7), or `PerceptualAlpha` (10). Mode 2 declares that
slot fully opaque; mode 3 says it is undefined padding rather than opacity.
These are distinct source declarations, not instructions to rewrite samples.
All stored slots participate in lossless coding, significant-bit declarations
and bitmap checksums. Readers preserve the declaration and bytes; encoders do
not ablate padding or synthesize opaque values. Straight/premultiplied retain
values 0/1 and their existing encoded bytes.


The bits are ordered by how often the reference encoder writes the field, so
common files keep `present` in one byte. A sample type 6-10 in a file whose
mask lacks its feature is `Corrupt`. `coding` 1-2 implies the feature
`lossy` and `sample` 3-5 and 8-10 the feature `samples_32`: they join the
mask in the header's feature set (0.1) without a mask bit.

**Feature mask encoding.** The mask is a little-endian LEB128 bit string of
any length: each byte carries the next 7 bits (byte k holds feature ids 7k
to 7k + 6 in bits 0-6), bit 7 set means another byte follows. Masks below
2^64 are therefore exactly the varint of the same value; only a mask with a
feature id of 64 or more goes past a varint's range (a tenth byte above 1,
or more than ten bytes). The varint
rules hold except the 10-byte limit: the last byte is nonzero unless it is
the only byte (minimal encoding; otherwise `Corrupt`), and the mask ends
inside the header (`header_len` bounds it; running past it is `Corrupt`). A
decoder reads it in one pass and needs to store only the ids it knows: any
set bit at an id it does not implement is `Unsupported` (0.1), at whatever
byte it sits.

**Two ways to write the same header.** The *full* form sets every bit
(`present` = 0x1FF, varint bytes `FF 03`) and writes every field, the feature
mask included (`0` when there are none): it reads without the defaults table.
The *masked* form sets only the bits of fields that differ from their
defaults; encoders write it, and the header of an 8-bit sRGB RGB lossless
image is four bytes: `01 00 width height`. Decoders accept any mask,
including fields written with their default value, and both forms decode to
the same image description.

**Worked header examples (bytes immediately after the 8-byte signature):**
- Minimal 1×1 RGB u8 lossless: `04  01 00 01 01` (`header_len=4`, `ver=1`,
  `present=0`, `width=1`, `height=1`).
- Same 1×1 image declaring feature bit `20` (`parametric_cicp`) in the feature
  mask: `07  01 04 80 80 40 01 01` (`header_len=7`, `ver=1`, `present=0x04`
  bit 2, 3-byte feature bitstring `80 80 40`, `width=1`, `height=1`).
- Lossy QYbr RGBA 64×32: `06  01 09 02 04 40 20` (`present = coding|channels`,
  `coding=2`, `channels=4`, `width=64`, `height=32`; `lossy` bit 9 is implied).
- Lossy XYB RGB with `seed_bank_1` (bit 0) and `exact_blocks` (bit 1):
  `01 05 03 01 ...` (`present = coding|features`, feature mask `03` comes first,
  then `coding=1`).

**Internal representation.** Lossless coding stores the samples exactly:
integer prediction with a per-stripe reversible residual decorrelation
(section 2); the samples themselves are never color-transformed. Lossy coding
converts to three f32 planes in the named internal color space (XYB: Y, X,
B - Y; QYbr: quadratic constant-luminance opponent Y_cl, By, Rg) before the
transform, and the decoder converts back to the output format the header
describes. The header's `coding` is the only statement of the lossy color;
the payload does not repeat it. Lossy coding takes u8, u16, u32, f16 and f32
samples; signed integer (i8, i16, i32) and 64-bit samples are lossless only,
and a lossy file with such a sample type is corrupt. `QYbr` operates on
unsigned integer samples (u8, u16, or u32); float `QYbr` is corrupt on the wire.

**Header extensions.** New fixed fields take new presence bits. Their
absence preserves the existing defaults. Other extensions use the
[record list](primitives.md#record-lists-and-identifiers).

| ID | Class | Meaning |
|---|---|---|
| 2 | ignorable | [Checksum announcement](integrity.md#14-file-checksum-csum) |
| 6 | ignorable | [Floating-point guarantees](bounds.md#14-reconstructed-floating-point-guarantees) |
| 8 | ignorable | [Metadata resource hint](../../SPEC_V1.md#metadata-resource-hint) |
| 31 | critical | [Parametric color](../../SPEC_V1.md#parametric-cicp) (feature 20) |
| 33 | critical | [Planar image layout](planes.md#planar-images) (feature 21) |

IDs 1 and 3 are unassigned (`Unsupported`). Writers keep records in strictly
increasing ID order. Unknown even IDs (including historical ID 4) are skipped as
ignorable when well-framed; writers do NOT emit record 4. Indexed random access
uses the directory placement prefix after setup ([SPEC_V1.md §6](../../SPEC_V1.md#6-one-index-schema-including-model-definitions)).
Changing a default requires a new header version, which v1 readers reject as
`Unsupported`.

### 1.1 Chunks

```
tag          4 bytes   ASCII letters
length       varint    payload bytes + 1; 0 = open (see below)
payload
```

Tag letter case carries the chunk's handling, as in [PNG](../REFERENCES.md#standards-and-format-specifications):

| letter | upper case | lower case |
|---|---|---|
| 1st | critical: a decoder that does not know the tag fails (`Unsupported`) | ancillary: skipped when unknown |
| 2nd | public (defined here) | private |
| 3rd | reserved: writers emit uppercase | readers check ASCII letters and 1st-letter criticality only (e.g. bounded unknown `abcd` is skipped as ancillary) |
| 4th | unsafe to copy into an edited file whose pixels changed | safe to copy |

An **open** chunk (length 0) runs until its payload ends by its own rules.
Only critical chunks may be open (a decoder that cannot parse one fails
anyway). `DATA` is self-delimiting (section 2), so a writer can stream the
pixel data without knowing its size and still append chunks after it.

A decoder validates the bytes it reads and need not read bytes it does not
use. One that outputs only the primary image (the `DATA` image) may stop at
the end of `DATA`: the chunks after it (further frames and pages, section
1.3, and any others) hold no part of that image. It applies the rules here
that a chunk's header and first payload bytes show (tag syntax,
criticality, chunks allowed once, the size caps, the `aNIM` kind, an `mCMP`
chunk's identity) to every chunk before `DATA` and to the chunks it reads
after `DATA`, and need not read a metadata payload it does not return (so it
need not check an `mCMP` record's syntax). It may therefore return the
primary image of a file a full decoder refuses (the reference region reader
does this, as do `header` and `previews`, which stop before `DATA`).

A decoder that delivers rows as it decodes (a row stream, a callback) may
deliver some rows before it finds an error later in the file. Rows it
delivers are correct, but how many it delivers before reporting the error is
not specified: a decoder may read and decode a whole record, or a whole
nested DC unit of a lossy stripe, before it writes the stripe's first row.
The reference `StreamDecoder`, `decode_reader` and `DecodeSession` rows do
so for lossy files, so on a file whose DC record is damaged they report the
error with fewer rows delivered than a row-by-row nested decode would
(review P3-1, 2026-10-09).

| tag | payload |
|---|---|
| `DATA` | image data (section 2); exactly once. Chunks may precede and follow it |
| `iCCP` | ICC profile (authoritative ONLY when header CICP is explicit `2/2/0/1` unspecified and no `HEADER_PARAMETRIC_CICP` is present; strictly ancillary otherwise) |
| `cORg` | historical color origin, never an active rendering profile (1.1.1) |
| `eXIf` | Exif (TIFF header onward) |
| `xMPp` | XMP packet |
| `mCMP` | compressed ICC, Exif or XMP, with the original chunk identity |
| `mDCv` | 24 bytes: SMPTE ST 2086 mastering display, as PNG `mDCV` |
| `dWHI` | 4 bytes: finite, strictly positive IEEE 754 binary32, big-endian; diffuse white luminance in cd/m² |
| `cLLI` | 8 bytes: MaxCLL, MaxFALL (two u32 big-endian values in 0.0001 cd/m² units, as PNG third-edition `cLLI`; zero means unknown) |
| `pRVW` | preview layer: a complete nested IMI file (e.g. a 50% downscale), repeatable; writers place before `DATA` so prefix reads see it |
| `gMAP` | ISO 21496-1 gain map (1.2) |
| `aNIM` | animation / pages control (1.3); MUST appear before `DATA`, at most once |
| `fRAM` | a further frame or page (1.3), repeatable; writers place after `DATA` |
| `cSUM` | optional file checksum in pieces (1.4); anywhere after the header, at most once |
| `pSUM` | optional decoded bitmap digest table (1.4.1); MUST appear bounded before `DATA`, at most once |
| `cALB` | calibration, units and missing data of each channel (1.5) |
| `aXES` | axes, per-level transforms, affine and pixel convention (1.5) |
| `sDEF` | advisory sequence metadata defaults (1.5); MUST appear bounded before `DATA`, at most once |
| `cORD` | integer coordinates on the image's non-raster axes (1.5) |
| `kVAL` | typed item key/value attributes ([structured metadata](metadata.md)) |
| `sMDT` | structured metadata: schema id + text, JSON or CBOR (1.5), repeatable |
| `cATG` | categories: value to color, name and description per channel (1.5) |
| `pREC` | native plane record with a local ordinal ([Paged native records](planes.md#13-paged-native-records-and-forward-publication)) |
| `pIPG` | page of native plane record lengths ([Paged native records](planes.md#13-paged-native-records-and-forward-publication)) |
| `pIDX` | plane, level and attachment directory, with image views and page references |
| `sLOC` | fixed 37-byte end locator for the plane directory |
| `uIDX` | trailing unit index (`SPEC_V1.md` §6): MUST appear bounded after `DATA` as the file's final chunk |

The table lists public chunk spellings. Version and container rules determine
which chunks may appear together. Archive magic, inner numeric record kinds and
scoped check suites have separate registries.

**Singleton & placement rules.** `iCCP`, `eXIf`, `xMPp`, `mDCv`, `cLLI`, `dWHI`,
`gMAP`, `aNIM`, `sDEF`, `cSUM`, `pSUM`, `uIDX`, and `DATA` occur at most once
(note that `mCMP` counts against the singleton identity of its wrapped `iCCP`,
`eXIf`, or `xMPp` tag). A reader that disables checksum verification still
rejects a repeated `cSUM` chunk. At the chunk layer, `aNIM`, `sDEF`, and `pSUM`
MUST precede `DATA` (`Corrupt` after `DATA`), and `uIDX` MUST follow `DATA` as
the final chunk (`Corrupt` before `DATA` or when followed by another chunk).
Writers place early metadata (`iCCP`, `gMAP`, `pRVW`) before `DATA` and `fRAM`
chunks after `DATA`; at the shared chunk layer, a bounded `fRAM` before `DATA`
or a bounded `pRVW` after `DATA` is accepted by whole-file readers, while
prefix-only readers (`previews`, `header`, primary-only readers) stop at `DATA`
and therefore only see `pRVW` chunks placed before `DATA`.
Any other ancillary tag carries application data (libraries return it as is).

`cLLI` payloads are always 8 bytes (two u32 big-endian values in 0.0001 cd/m²
units); other lengths are `Corrupt`. No pixel values depend on this record;
renderers may use it for tone mapping. See PNG import and HDR
metadata for the source-format mapping.

`dWHI` is an explicit absolute-luminance anchor: the luminance represented
by relative-linear white (1.0), independent of peak content or display
luminance. It does not rescale stored samples or redefine an absolute PQ EOTF.
Preserve its exact bits, including positive subnormal values. Other lengths,
zero (either sign), negative values, infinities and NaNs are `Corrupt`.
Absence means no explicit anchor; it is not equivalent to a stored zero.
For authoritative CICP PQ or HLG without an explicit anchor, the shared
pixel adapter reports the 203 cd/m² HDR reference-white convention from
[ITU-R BT.2408 section 2.1](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-6-2023-PDF-E.pdf)
(the HLG reference display is 1000 cd/m²), even if an ancillary `iCCP`
chunk is attached. This is a rendering convention, not a claim of measured
mastering luminance. The native metadata retains absence. With authoritative
ICC (explicit `Cicp::UNSPECIFIED` `2/2/0/1` without `HEADER_PARAMETRIC_CICP`)
or another transfer, no implicit anchor is reported. An explicit `dWHI` anchor
takes precedence in all cases. This ancillary chunk requires no new coding
feature; old readers can retain it opaquely.

**Authoritative CICP rule.** Header CICP (including omitted `F_CICP`, which
defaults to sRGB `1/13/0/1` for RGB/Gray) is always authoritative over `iCCP`.
An `iCCP` chunk defines the active color space only when header CICP is
explicitly `2/2/0/1` (`Cicp::UNSPECIFIED`) with no `HEADER_PARAMETRIC_CICP`
record (for example ICC-defined RGB/Gray or CMYK). Encoders writing an
ICC-authoritative RGB or Gray image MUST explicitly emit `F_CICP = (2, 2, 0, 1)`
so decoders determine authority in `O(1)` at header parse without scanning
chunks. When CICP is specified, any attached `iCCP` chunk is strictly ancillary
and preserved in metadata without overriding CICP primaries, transfer, range,
or HDR diffuse-white defaults. Native `Oklab`/`OklabAlpha`, `Perceptual`/
`PerceptualAlpha`, and `Scalar` models retain their native identity and are
never overridden by `iCCP`.

HDR content is signaled with CICP (for example 9/16/0/1 for BT.2100 PQ,
9/18/0/1 for HLG) plus optional `mDCv` / `cLLI`. Samples are always R, G,
B(, A) or Gray(, A); YCbCr is out of scope.

### 1.1.1 Historical color origin (`cORg`)

An optional ancillary, safe-to-copy record describes the original source color
independently of the current header CICP and any `iCCP` chunk. It never affects
pixel reconstruction or current color authority (where specified header CICP is
always authoritative over `iCCP`). Editors may retain it after
converting pixels, while updating current color information separately.

Version 1 payload, in order:

- Version byte `1`.
- Provenance byte: `0` assumed, `1` ICC, `2` CICP, `3` legacy gAMA/cHRM.
- Historical authority byte: `0` ICC, `1` CICP.
- Presence flags: canonical unsigned varint, bit 0 ICC, bit 1 CICP.
- If CICP is present: four bytes (primaries, transfer, matrix, full range 0/1).
- If ICC is present: all remaining payload bytes, unchanged. An empty present
  profile is distinct from absence; this record does not validate ICC contents.

No other trailing bytes are permitted. Typed origin readers reject duplicates,
truncation, nonboolean range or trailing data as `Corrupt`; unknown versions,
provenance, authority or flag bits return `Unsupported`. Pixel readers may
ignore this optional record, as with `kVAL`. Declared historical authority is
not a requirement for a carrier to exist: assumed and legacy origins can have
neither carrier. No deprecated gamma/chromaticity values are encoded here.

The API uses `zenpixels::ColorOrigin`. PNG import records cICP over ICC without
activating the superseded ICC. Named sRGB uses its equivalent CICP origin;
legacy normalization and absent descriptions remain distinguishable. PNG export
uses only active color and omits this historical record and its carriers.

### 1.2 Gain map (`gMAP`)

```
version      u8        0 (other versions, or metadata that does not
                       parse: skip the chunk; the base image is unaffected)
meta_len     varint
metadata     ISO 21496-1 gain map metadata in its binary form, the bare
             payload (no URN, no version byte; what JXL's jhgm bundle
             carries in gain_map_metadata). The reference library parses
             and writes it with `zenmeta::gainmap`.
flags        varint    bit 0: alternate CICP follows; bit 1: alternate ICC;
                       bit 2: alternate parametric CICP follows (requires bit 0, else Corrupt)
alt_cicp     4 x u8    (bit 0) color of the alternate rendition
alt_param_len varint   (bit 2) byte length of alt_parametric_cicp
alt_param    bytes     (bit 2) HEADER_PARAMETRIC_CICP payload (bits 0..=3 only; bit 4 forbidden)
alt_icc_len  varint    (bit 1)
alt_icc      (bit 1)
image        rest      the gain map image: a complete nested IMI file (any
                       size, lossless or lossy)
```

The `DATA` image is the base rendition; ISO 21496-1 defines how the
metadata and gain map image produce the alternate rendition. Decoders that
do not know `gMAP` show the base image.

If alternate CICP is absent, the alternate inherits the base image's active
color declaration, including any authoritative ICC, white point, and range.
An alternate ICC carried without alternate CICP is ancillary. With alternate
CICP present, that tuple and its parametric extension, if present, determine
the alternate transfer, primaries, matrix, range and white point. There is no
per-field inheritance. The alternate ICC is authoritative only with the
explicit unspecified tuple `2/2/0/1` and no parametric extension. With neither
an authoritative ICC nor a specified tuple, the alternate color is unspecified.
The nested gain-map image's color fields do not supply the alternate color.

Readers skip unknown versions or outer flags and unparseable ISO metadata.
They may preserve skipped chunks as ancillary bytes. A recognized alternate
CICP range byte must be 0 or 1. An invalid alternate parametric declaration,
including bit 2 without bit 0, is `Corrupt`. A truncated non-parametric body
or an image without the IMI signature may be skipped.

## Explicit source precision (2026-10-04)

In packed images, the `sig_bits` header field (section 1.0, present bit 7)
declares each source component's significant integer bits, one byte per channel,
each in `1..=storage_bits`; floating components must declare all storage bits,
and zero or oversized widths are `Corrupt`. Full-storage encodes omit the field
in the masked form. (In planar images with `HEADER_PLANAR` record 33, `F_BITS`
is clear in the outer header and each plane's `sig_bits` byte instead uses `0`
for full depth—required for all floats—or `1..=storage_bits - 1` for custom
integer precision; see [Planar images](planes.md#planar-images).)

Lossy unsigned samples use the declared right-aligned code range, independently
per source component. They are normalized before color conversion and rounded
directly back to the declared grid. Lossless coding still preserves all stored
bits. Source declarations do not reduce color-transform or coefficient widths.
See [Channel precision](numeric.md) for numerical contracts and
[Plane precision](planes.md) for indexed-tile binding.

## Signed 8/16-bit and 64-bit samples (2026-10-08)

Features `signed_samples` (i8, i16; Lossless 0.2) and `wide_samples` (u64,
i64, f64; Extended 0.2): sample types 6-10 in 1.0, order maps and coded
words in 2.1, slots in 2.2, output in section 4. Complex samples are a
plane-pair convention (roles 12 and 13 in the plane directory,
[Planes and ROI](planes.md)), not a sample type.
The design, the profile choice and measurements are in
[Sample types](numeric.md).

## Complete end-to-end byte walkthrough

### Minimal 1×1 Gray U8 Zstd file (129 bytes, pixel `0x42`)

```text
Offset  Bytes                                             Meaning
0x00    89 49 4d 49 0d 0a 1a 0a                           Frozen v1 signature
0x08    08                                                header_len = 8
0x09    01                                                version = 1
0x0a    0c                                                present = 0x0C (bit 2 features + bit 3 channels)
0x0b    80 80 08                                          features = 1 << 17 (zstd_groups)
0x0e    01                                                channels = 1 (Gray; default coding=0, sample=U8)
0x0f    01 01                                             width = 1, height = 1
0x11    44 41 54 41                                       chunk tag = "DATA"
0x15    6c                                                chunk_len_plus_1 = 108 => DATA payload = 107 bytes
0x16    0c                                                setup_len = 12 bytes (0x17..0x22)
0x17    01 40 00                                          tile_cols=1, tile_rows=64, tile_order=0
0x1a    0c 01 01 00 04 01 01 10                           numeric head: present=0x0C (H_NO_RANS|H_ZSTD_GROUPS),
                                                          lanes=1, stripe_rows=1, group_cols=0,
                                                          scoped_checks: scopes=4 (encoded objects), count=1, suite=1 (XXH3-128), width=16, param_len=0
0x23    02 16 15 ...                                      directory placement = 2 (Front), len=22, 1-tile front uIDX (kind 21)
0x3b    41 11 00 [16-byte XXH3-128]                       TILE_BEGIN (kind 65, len=17): tile_id=0 + scope-2 digest
0x4e    3b 1c 00 02                                       UNIT_STRIPE (kind 59, len=28): unit_id=0, selector=0x02 (filter 0 Raw, method 2 Zstd)
0x52    28 b5 2f fd 20 01 0b 00 00 42                     Zstd single-segment frame (content_size=1, raw block => 0x42)
0x5c    [16-byte XXH3-128]                                UNIT_STRIPE scope-2 encoded-object digest
0x6c    43 13 00 31 01 [16-byte XXH3-128]                 TILE_END (kind 67, len=19): tile_id=0, bytes_before_end=49, child_count=1 + digest
```

Note the two length conventions: the outer `DATA` chunk encodes `len + 1` (`0x6c = 108`
for a 107-byte bounded payload; `0x00` means an **open** `DATA` chunk extending until a
sentinel or tail `uIDX`), whereas `setup_len` (`0x0c = 12`) and framed object lengths
(`kind`, `len`, `body` inside `DATA`) are exact byte lengths without `+ 1`.

### Open `DATA` with tail `uIDX`

When streaming forward without knowing total `DATA` length upfront, write:
1. `DATA` chunk header with `len_plus_1 = 0x00` (open `DATA`),
2. `setup_len`, `immutable_setup`, and `directory_placement = 1` (Tail),
3. All framed objects (`TILE_BEGIN`, units, `TILE_END`, ...) consecutively,
4. Explicit end-of-DATA marker object `kind = 0, len = 0` (`00 00`),
5. A bounded `uIDX` chunk (`"uIDX"`, `len_plus_1`, directory entries whose relative
   offsets are measured from the first byte after `directory_placement`, i.e., byte 0 of
   the first framed object!).
