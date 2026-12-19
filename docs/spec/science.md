# Calibration, axes and scientific samples

[Format guide](../../SPEC.md)

### 1.5 Science records (`cALB`, `aXES`, `cORD`, `sMDT`, `cATG`)

Five ancillary, public, unsafe-to-copy chunks say what stored samples mean:
how they map to a physical quantity or to named categories, which of them
are missing, where they sit in a physical coordinate space, and the domain
metadata they came with.
They never change decoding: a decoder that does not know them skips them
(1.1) and decodes the same samples, so they need no profile. They are
unsafe to copy because they describe the samples and the geometry: an
editor that changes the pixels must drop them. The guide with mappings from
FITS, CF/netCDF, OME-Zarr, DICOM and GeoTIFF is
[docs/SCIENCE_METADATA.md](../SCIENCE_METADATA.md).

The records describe the file's image. Under `aNIM` kind 4, the outer image
is item 0 and each nested item can carry its own science records, including
`sMDT` in CBOR or JSON, `cALB` and `cATG`. A reference supplies pixels only.
Each item uses its own records with zero cross-item inheritance. Legacy
`aNIM` kinds 1–2 use the outer science records. In kind 3, mixed pages have
their own science records, with the outer image supplying page 0. Preview,
gain-map and plane-tile children do not carry these chunks. Plane sets keep
per-plane records in one attachment (below).

`cALB`, `aXES`, `cORD` and `cATG` occur at most once per image or item.
`sMDT` occurs with distinct pairs of schema ID and optional instance key,
bounded by caller `MetadataLimits` / `SecurityProfile` (no arbitrary 64-record
wire cap). Writers place these records before the image's `DATA`.

**Encoding.** Integers are little-endian, `varint` is LEB128 (section 0),
`zigzag` is a varint `z` holding the signed value `(z >> 1) ^ -(z & 1)`,
`f64` is IEEE binary64, and `str` is a varint byte length followed by that
many bytes of UTF-8 containing no NUL. Every payload starts with
`version u8`. All records define version 1; `sMDT` and `cATG` also define
version 2, and `cALB` defines versions 2 and 3 below.

**Unknown versus malformed.** A reader skips a record whose version it does
not know, an `sMDT` whose format it does not know, and a `cORD` whose
`aXES` it skipped. Any other violation of the grammar or the rules below
(truncation, trailing bytes, a reserved flag bit set, a value out of range,
a repeated record) makes the record malformed. Malformed records never fail
an image decode; a reader of the records reports them (the reference
library returns `Corrupt` from `ScienceRecords::from_metadata`).

**Stored values.** A stored value is a sample as the decoder outputs it
(after the channel maps, 2.1). `cALB` compares and scales it as a binary64
number. That conversion is exact for integer samples of up to 32 bits and
for every float type, but not for 64-bit integer samples (u64, i64, where a
profile defines them) whose magnitude exceeds 2^53: for those, a nodata
value or a valid-range bound also matches the neighbouring stored values
that round to the same binary64, and the physical value is rounded.
`cALB` v2 can test integer sentinels in their exact stored domain. Scaling
and valid-range bounds still use binary64.
`cATG` compares integer samples as integers (below).

#### `cALB`: calibration, units and missing data

```
version      u8       1, 2, or 3
count        u8       C = the image's channel count (v1/v2: 1..=4; v3: 1..=255, or plane_count on Feature::Planar)
C entries, in channel/plane order:
  flags      varint   bit 0 linear: slope and offset follow (else 1 and 0)
                      bit 1 unit
                      bit 2 quantity
                      bit 3 the quantity is a CF standard_name (needs bit 2)
                      bit 4 valid_min (f64); bit 5 valid_max (f64)
                      bit 6 NaN means missing
                      bit 7 mask plane
                      bit 8 (v2/v3): exact integer nodata
                      bit 9 (v3): exact 64-bit integer valid_min / valid_max (forbids bits 4 and 5)
                      bit 10 (v3): bitwise exact float nodata (replaces f64 nodata; forbids bits 6 and 8)
                      bits above the version's last flag: reserved (v1/v2: Corrupt; v3 > 0x7FF: Unsupported)
  slope      f64      (bit 0) finite, nonzero
  offset     f64      (bit 0) finite
  unit       str      (bit 1) v1/v2: 1..=256 bytes; v3: bounded by MetadataLimits; UDUNITS-2
  quantity   str      (bit 2) v1/v2: 1..=256 bytes; v3: bounded by MetadataLimits
  valid_min  f64      (bit 4) not NaN
  valid_max  f64      (bit 5) not NaN, >= valid_min when both are present
  mask       varint   (bit 7) plane id (< plane count; on Feature::Planar, k != self and U8 sig_bits=1)
  [unless bit 10]:
    nodata_kind u8    (bit 8) 0 unsigned, 1 signed
    nodata_n   varint 0..=16
    nodata     f64 x nodata_n (no bit 8), not NaN
               u64 or i64 x nodata_n (bit 8), in the declared integer domain
  [if bit 9 (v3)]:
    range_kind u8     bit 0: 0=u64, 1=i64; bit 1 (0x02): has_min; bit 2 (0x04): has_max
                      requires integer sample type with matching signedness; bits 4 and 5 must be 0
    [has_min]  u64/i64 LE
    [has_max]  u64/i64 LE  (min <= max)
  [if bit 10 (v3)]:
    fnodata_n  varint 1..=16 (requires float sample type F16/F32/F64)
    fnodata    [u8; fnodata_n * sample.bytes()]  exact LE IEEE-754 bit patterns
```

With bit 8 set the count is positive and the stored sample type must be
integer, with matching signedness and representable sentinels. The typed list
replaces the binary64 nodata list for that channel. Writers use v1 when every
channel has only binary64 nodata.

The physical value of a stored value `v` is `slope * v + offset`, computed as
a binary64 multiply followed by a binary64 add (FITS `BSCALE`/`BZERO`, CF
`scale_factor`/`add_offset`, DICOM Rescale Slope/Intercept, GDAL band
scale/offset). A sample is missing when it is NaN and bit 6 is set, when it
equals a nodata value (binary64 equality, so 0 matches -0), when it is not
NaN and lies below `valid_min` or above `valid_max`, or when the mask
plane's sample at the same position is 0. Missing samples have no physical
value. Nodata values and the valid range are stored values, as CF
`_FillValue`/`valid_range`, FITS `BLANK` and GDAL nodata are.

The mask plane is a plane of the file's plane set ([Planes and
ROI](../PLANES_AND_ROI.md)); a reader uses its first level whose width
and height equal the image's. Without such a plane or level the image has
no mask. The unit is a UDUNITS-2 string because CF and OME-NGFF, the two
schemas these records map to field for field, both use UDUNITS-2. The
quantity is a CF `standard_name` when bit 3 is set, else free text such as
a DICOM Rescale Type (`HU`).

#### `aXES`: axes and coordinate transforms

```
version      u8       1
flags        varint   bit 0 pixel is area; bit 1 affine; bit 2 method;
                      bits 3 and up: reserved, 0
N            u8       2..=32 axes
N axes:
  name       str      1..=256 bytes, unique within the record
  kind       u8       0 space, 1 time, 2 channel, 3 other
  type       str      (kind 3 only) 0..=256 bytes, a custom type; empty: unspecified
  binding    u8       0 coordinate, 1 columns (x), 2 rows (y), 3 channels, 4 frames
  unit       str      0..=256 bytes, UDUNITS-2; empty: none
L            varint   0..=64 levels
L levels:    scale f64 x N (finite, nonzero), then translation f64 x N (finite)
method       str      (bit 2) 1..=256 bytes: how lower levels were made
affine       f64 x N(N+1)  (bit 1) finite, row-major
```

Exactly one axis is bound to columns and one to rows; at most one to
channels and at most one to frames. The index of a sample is a vector with
one entry per axis, in axis order: columns and rows give the pixel's x and
y, channels its channel (0-based, in channel order), frames its frame or
page (0 for `DATA`), and coordinate axes take their values from `cORD`. At
level `k` (level 0 is the image itself; plane levels are numbered as in
the plane directory), `u = scale_k * i + translation_k` element by element,
and the physical position is `A * [u; 1]` when the affine `A` is present,
else `u`. The physical space has the record's axes, names and units.

These records describe coordinates of stored 2D rasters, components and
sequence items. An external array manifest can use those coordinates to map
a logical N-dimensional array onto planes or items. The manifest supplies
the shape, chunk grid, missing-chunk fill policy and coordinate-to-item index.

Bit 0 clear: index `i` is the center of pixel `i`, which covers
`[i - 0.5, i + 0.5)` (OME-NGFF RFC-5, DICOM, GeoTIFF PixelIsPoint). Bit 0
set: pixel `i` covers `[i, i + 1)` (GeoTIFF PixelIsArea, the GDAL
GeoTransform). Writers keep the scale and translation of every non-raster
axis equal across levels, because levels resample only x and y. Plane
registration origins are not part of this mapping.

#### `cORD`: coordinates

```
version      u8       1
K            varint   1..=32: the number of coordinate-bound axes of the aXES
K values     zigzag   one signed index per coordinate-bound axis, in axis order
```

A `cORD` without an `aXES`, or whose `K` differs from that record's number
of coordinate-bound axes, is malformed.

For structured `sMDT` documents and `sDEF` defaults, see [metadata](metadata.md#smdt-structured-metadata).

#### `cATG`: categories

A categorical channel stores integer category values (a label image, a
land-cover class map, a segmentation mask, a palette image's indices) as
ordinary samples, typically a Gray integer image, and `cATG` says what each
value means. The palette stripes of section 2.5 are a coding choice that
decodes to the stored samples; they carry no categories.

Version 1 (compact unpacked form for small `1..=4` channel tables):

```
version      u8       1
flags        varint   bit 0: colors have 16-bit components (else 8-bit);
                      bits 1 and up: reserved, 0
count        u8       C = the image's channel count (1..=4)
C channels, in channel order:
  n          varint   0..=65536 categories (0: the channel is not categorical)
  n entries, in strictly increasing value order:
    value    zigzag   the category's stored value
    eflags   varint   bit 0 color; bit 1 name; bit 2 description;
                      bits 3 and up: reserved, 0
    color    4 x u8, or 4 x u16 when flag bit 0 is set   (eflags bit 0)
                      R, G, B, A: display color, straight alpha, A = 0
                      transparent, maximum opaque
    name     str      (eflags bit 1) 1..=256 bytes
    description str   (eflags bit 2) 1..=1024 bytes
```

Version 2 (packed via `metadata_pack` Mode 0/1/2, `1..=255` planes, unbounded
item count & string length governed by caller `MetadataLimits`, supports `""`,
`'\0'`, unsigned `u64` keys, dense contiguous tables, and raw byte labels):

```
version      u8       2
count        u8       1..=255 (channel count, or plane_count on Feature::Planar)
body         metadata_pack record (Mode 0 raw | Mode 1 LZ4 | Mode 2 Zstd)

Expanded body:
  flags      varint   bit 0: color16; bit 1: raw_bytes_names; flags & !0x03 != 0 -> Unsupported
  count channels/planes:
    ch_mode  u8       0=Empty, 1=SparseSigned, 2=SparseUnsigned,
                      3=DenseUnsigned, 4=DenseSigned (> 4 -> Unsupported)
    [ch_mode in 1..=2]:
      n      varint   >= 1
      n entries (strictly increasing keys):
        key  zigzag (mode 1) | varint (mode 2)
        ef   varint   bit 0 color, bit 1 name, bit 2 desc (ef & !0x07 != 0 -> Unsupported)
        [ef & 1] color : 4*u8 | 4*u16 LE
        [ef & 2] name  : len:varint + bytes (allows "" and '\0'; UTF-8 unless flags bit 1)
        [ef & 4] desc  : len:varint + UTF-8 bytes
    [ch_mode in 3..=4]:
      start  varint (mode 3) | zigzag (mode 4)
      n      varint   >= 1 (checked start + (n - 1) must not overflow)
      n entries:
        len  varint   0.. (allows "" and '\0')
        bytes [u8; len] (UTF-8 unless flags bit 1)
```

At least one channel has a category. A sample belongs to a category when
its stored value equals the category's value: integer samples compare as
integers, exactly (a u64 sample above 2^63 - 1 matches no category), and
float samples compare in binary64: the category value is converted to
binary64 rounding to nearest, ties to even, then compared with the sample
(0 matches -0; NaN matches nothing). Integers of magnitude up to 2^53
convert exactly. Beyond 2^53 the conversion can round distinct category
values to the same binary64: a float sample equal to it then belongs to all
of those categories, and a category can match samples that differ from its
value (2^53 + 1 rounds to 2^53; 2^53 + 3 and 2^53 + 5 both round to
2^53 + 4). The record does not say which of several matching categories a
sample takes, so writers keep the categories of float channels within
±2^53, where this cannot happen. Values without a category have none. A 16-bit color
component `v16` and an 8-bit one `v8` are the same color when
`v16 = v8 * 257`; writers use 8-bit components when every component of the
record is such a multiple. A categorical channel has no physical value: its
`cALB` entry, if any, keeps slope 1 and offset 0, while its nodata values,
valid range and mask plane still mark missing samples. A categorical
channel with any other slope or offset is malformed.

#### Plane sets

A plane set holds per-plane records in one attachment with MIME type
`application/x.imij-science` (the reference builder names it `imij.science`,
group 0). The plane directory is unchanged, and readers that do not know
the records see an opaque attachment.

```
entries      to the end of the attachment:
  target     varint   0: defaults for every plane; k + 1: plane k (< plane count)
  tag        4 bytes  ASCII letters: cALB, aXES, cORD, sMDT or cATG; skip other tags
  length     varint   payload bytes + 1 (>= 1)
  payload    the record, as above, for a one-channel image
```

For each target the single-image rules apply with `C = 1`, no channels or
frames bindings, and no `cORD` for target 0. A plane's records of a tag
are its own entries of that tag if it has any, else the defaults' entries
of that tag (an own `cORD` refers to the plane's effective `aXES`). A plane
set holds at most one attachment of this MIME type. The primary image keeps
its own records as chunks; its mask plane, like a plane's, is a plane id
of this set.

## Named planes and compressed metadata (2026-10-04)

[Planes and ROI](../PLANES_AND_ROI.md) specifies the `pDAT`, `pIDX` and
`sLOC` extension, independently typed tiled levels, packed-color sharing,
attachment references and seek validation. The plane directory (`pIDX`) is
a record list (section 1): 1 the primary file's length (varint), 3 the tile
records, 5 the planes with their levels, 7 the attachments (absent when
there are none), each payload in the fixed little-endian layout of
[Planes and ROI](../PLANES_AND_ROI.md); even ids are ignorable directory
extensions and unknown odd ids `Unsupported`. The 37-byte `sLOC` footer is
end-anchored and keeps its fixed layout, `PSET` and version bytes
included. Ordinary primary decoders skip these ancillary chunks; indexed
readers validate the requested records.
[Metadata compression](../METADATA_COMPRESSION.md) specifies `mCMP`.
[Bounded byte packing](../BYTE_PACK.md) defines the shared pack envelope,
method IDs and codec profiles for metadata, directories and archive pages. Neither extension
changes native image entropy or existing encoder defaults.
