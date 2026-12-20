# Image header and chunks

[Format guide](../../SPEC.md)

Start with the signature, then read the [header](#10-header) to learn
the dimensions and sample type. Use the [chunk list](#11-chunks) to find
image data, metadata and checksums. The only supported header version is
**4**. Reject other versions as `Unsupported`.

## 1. Container

```
signature    8 bytes   49 4D 49 4A 0D 0A 87 0A  ("IMIJ\r\n\x87\n")
header_len   varint    n
header       n bytes   section 1.0
chunks       ...       until the end of the file
```

The signature names the format and catches common transport damage: CR LF
detects text-mode line-ending conversion, the high-bit byte 0x87 detects
7-bit transports, and the final LF detects LF to CR LF conversion.

### 1.0 Header

The header tells a reader how to interpret the pixels before anything else.
Every field except width and height has a default; the `present` mask says
which fields are written, and the defaults never change.

```
version       u8      4 (sole wire format; every other version is Unsupported)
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
                              9 Perceptual, 10 PerceptualAlpha (version 4)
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

Alpha modes 2 and 3 require `alpha_interpretation` and a GrayAlpha/RGBA/OklabAlpha
stored final slot. Mode 2 declares that slot fully opaque; mode 3 says it is
undefined padding rather than opacity. These are distinct source declarations,
not instructions to rewrite samples. All stored slots participate in lossless
coding, significant-bit declarations and bitmap checksums. Readers preserve the
declaration and bytes; encoders do not ablate padding or synthesize opaque values.
Straight/premultiplied retain values 0/1 and their existing encoded bytes.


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
(`present` = 0x1FF, varint bytes FF 03) and writes every field, the feature
mask included (0 when there are none): it reads without the defaults table.
The *masked* form sets only the bits of fields that differ from their
defaults; encoders write it, and the header of an 8-bit sRGB RGB lossless
image is four bytes: `02 00 width height`. Decoders accept any mask,
including fields written with their default value, and both forms decode to
the same image description. Examples (masked): lossy QYbr RGBA 64 x 32 is
`04 09 02 04 40 20` (present = coding | channels; then coding 2, channels 4,
width, height); a lossy file with seed tables and exact blocks declares
`features` = 3 in one byte (`04 05 03 01 ...` for XYB RGB).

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

| ID | Meaning |
|---|---|
| 2 | [Checksum announcement](integrity.md#14-file-checksum-csum) |
| 4 | DATA locator, below |
| 6 | [Floating-point guarantees](bounds.md) |
| 8 | [Metadata resource hint](../../SPEC_V4.md#metadata-resource-hint) |
| 31 | [Parametric color](../../SPEC_V4.md#parametric-cicp) |
| 33 | [Planar image layout](planes.md#planar-images) |

IDs 1 and 3 are unassigned. Reject them as `Unsupported`.
Writers keep the records in
increasing id order when they add one to a finished file. Changing a default
requires a new header version, which older readers reject.

V4 additionally defines ignorable header record 6 for
[reconstructed floating-point guarantees](bounds.md#14-reconstructed-floating-point-guarantees).

**DATA locator** (record 4, even: ignorable). Written by writers that know
every byte up to the end of DATA's head before they write the header
(writers buffer up to the start of DATA; metadata such as ICC, Exif and XMP
stays before DATA, where a streaming decoder needs it):

```
prefix       varint    bytes from the DATA chunk's tag to the end of its
                       head (2, 2.8: through the head's record list and,
                       lossy, its nested heads), where the first unit
                       record starts
count        varint    chunks between the header and DATA
lengths      count x varint: each chunk's whole length (tag, length varint,
                       payload), in file order
```

The chunks start right after the header; DATA starts after the last one.
A reader that uses the locator first checks it against the file: every
listed chunk's header (fetched in one batch with the DATA prefix) must have
a valid tag that is not DATA or an unknown critical tag, a length field
that makes the chunk exactly its listed length, and the chunk after them
must be DATA with a head that ends exactly at `prefix`. When anything
disagrees (a stale locator after an editor changed the chunks, or any other
mismatch), the reader ignores the locator and walks the chunks. Writers rewrite the locator whenever
they change the chunks before DATA. A `cSUM` chunk before DATA (1.4) is
listed like any other; the checksum covers the locator, so a writer settles
the locator (with the chunk's length, which follows from the covered length)
before it computes the digests. Nested files (frames and pages after the
first, previews, plane tiles, the gain map image) carry none: their reader
already holds their bytes.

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
| 3rd | (reserved, upper case) | |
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
| `pRVW` | preview layer: a complete nested IMI file (e.g. a 50% downscale), repeatable; placed before `DATA` so it can be read from a file prefix |
| `gMAP` | ISO 21496-1 gain map (1.2) |
| `aNIM` | animation / pages control (1.3), before `DATA` |
| `fRAM` | a further frame or page (1.3), after `DATA`, repeatable |
| `cSUM` | optional file checksum in pieces (1.4); anywhere after the header |
| `pSUM` | optional decoded bitmap digest table (1.4.1); before `DATA`, at most once |
| `cALB` | calibration, units and missing data of each channel (1.5) |
| `aXES` | axes, per-level transforms, affine and pixel convention (1.5) |
| `sDEF` | advisory sequence metadata defaults (1.5) |
| `cORD` | integer coordinates on the image's non-raster axes (1.5) |
| `kVAL` | typed item key/value attributes ([structured metadata](../STRUCTURED_DATA.md)) |
| `sMDT` | structured metadata: schema id + text, JSON or CBOR (1.5), repeatable |
| `cATG` | categories: value to color, name and description per channel (1.5) |
| `pDAT` | flat plane tile or attachment record ([planes and regions](../PLANES_AND_ROI.md)) |
| `pREC` | V4 native plane record with a local ordinal ([V4 §1.3](planes.md#13-paged-native-records-and-forward-publication)) |
| `pIPG` | V4 page of native plane record lengths ([V4 §1.3](planes.md#13-paged-native-records-and-forward-publication)) |
| `pIDX` | plane, level and attachment directory, with V4 image views and page references |
| `sLOC` | fixed end locator for the plane directory |
| `uIDX` | trailing unit index (2.7): after `DATA` (before it: `Corrupt`), the file's last chunk |

The table lists public chunk spellings across the supported versions. Version
and container rules determine which chunks may appear together. Archive magic,
inner numeric record kinds and V4 scoped check suites have separate registries.

`iCCP`, `eXIf`, `xMPp`, `mDCv`, `cLLI`, `dWHI`, `gMAP`, `aNIM`, `cSUM`, `uIDX` and `DATA` occur at most once. A reader that disables checksum verification still rejects
a repeated `cSUM` chunk. V4 rejects historical four-byte `cLLI` payloads.
Any other ancillary tag carries application data (libraries return it as is).
Writers place metadata a streaming decoder needs early (`iCCP`, `gMAP`,
`pRVW`) before `DATA`; anything may follow `DATA`, and a trailing unit index
comes last.

Readers also accept the legacy 4-byte `cLLI`: two u16 big-endian whole-nit
values. They multiply each by 10,000 when returning metadata. Writers emit
only the 8-byte form; other lengths are `Corrupt`. Older implementations
that accept only 4 bytes reject the new form. A metadata-only remux may
retain an existing legacy record unchanged. No pixel values depend on this
record; renderers may use it for tone mapping. See [PNG import and HDR
metadata](../PNG_IMPORT.md) for the source-format mapping.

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

The `sig_bits` header field (section 1.0, present bit 7) declares each
source component's significant integer bits, one byte per channel, each in
`1..=storage_bits`; floating components must declare all storage bits. Zero
or oversized widths are corrupt. Full-storage encodes omit the field in the
masked form.

Lossy unsigned samples use the declared right-aligned code range, independently
per source component. They are normalized before color conversion and rounded
directly back to the declared grid. Lossless coding still preserves all stored
bits. Source declarations do not reduce color-transform or coefficient widths.
See [Channel precision](../CHANNEL_PRECISION.md) for numerical contracts and
[Plane precision](../PLANE_PRECISION.md) for indexed-tile binding.

## Signed 8/16-bit and 64-bit samples (2026-10-08)

Features `signed_samples` (i8, i16; Lossless 0.2) and `wide_samples` (u64,
i64, f64; Extended 0.2): sample types 6-10 in 1.0, order maps and coded
words in 2.1, slots in 2.2, output in section 4. Complex samples are a
plane-pair convention (roles 12 and 13 in the plane directory,
[Planes and ROI](../PLANES_AND_ROI.md#complex-planes)), not a sample type.
The design, the profile choice and measurements are in
[Sample types](../SAMPLE_TYPES.md).
