# Planes, levels and image views

[Format guide](../../SPEC.md)

> **Two distinct multi-plane entry points — choose the right one first:**
> - **Planar images (`HEADER_PLANAR`, record 33, below):** replaces the primary
>   packed raster with headerless per-plane subpayloads inside `DATA` (e.g.,
>   4:2:0 YCbCr, subsampled chroma, or mixed-depth planes), forbids outer
>   `uIDX`, and uses the planar `pSUM` v2 domain `"IMI/v1/pSUM/pt\0\0"`.
> - **Plane sets (`pREC` / `pIPG` / `pIDX` / `sLOC`, [§1.1](#11-plane-set-composition)):**
>   keeps an ordinary packed primary image (with front or no unit directory) and
>   appends independently addressable named auxiliary planes / pyramid views as
>   complete v1 `.imi` tile records (`pREC`), indexed by a 37-byte trailing
>   `sLOC` locator.

#### Planar images

A planar image describes each plane separately. Declare feature 21
(`Planar`) and critical header record 33 (`HEADER_PLANAR`).

| Outer field | Required value |
|---|---|
| `F_SAMPLE`, `F_CHANNELS`, `F_BITS` | All zero. Reject other values as `Corrupt`. |
| `coding_byte` | `0` lossless, `1` XYB lossy, or `2` QYbr lossy. When `flags & 4` is set, outer `coding_byte` MUST equal `1` if ANY plane uses XYB, else `2` if ANY plane uses QYbr, else `0` (`Corrupt` otherwise). |
| `F_ALPHA` | If set, an `Alpha` plane MUST exist (forward implication only); if omitted, alpha mode defaults to `Straight` even when an `Alpha` plane is present. |
| `uIDX` | Forbidden at the outer level. Reject as `Corrupt`. |
| `features` | Include every feature required by any plane. |

Read record 33 in this order. Return `Unsupported` for flag bits outside `0x07`.

```text
flags: varint
plane_count: u8                       1..=255
if flags & 1: crop_origin_x, crop_origin_y   u32 varints (not both 0)
if flags & 2: chroma_siting: u8              1..=6 (absent => Unknown)
repeat plane_count:
    role_kind: u8                     0..=11 (>11 => Unsupported)
    if role_kind == 11: generic_id    varint fitting u16
    sample: u8                        same sample type enum as header §1.0
    sig_bits: u8                      0 = full storage depth (required for all
                                      floats); else integer only, 1..=depth - 1
                                      (sig_bits == depth is Corrupt)
    hx: u8                            >= 1 (horizontal subsampling factor)
    vy: u8                            >= 1 (vertical subsampling factor)
    if flags & 4: coding: u8          0 lossless, 1 XYB lossy, 2 QYbr lossy
                                      (>= 3 => Unsupported; absent => inherit outer)
```

**Plane roles (`role_kind`) & chroma siting:**
- `role_kind`: `0 = Y`, `1 = Cb`, `2 = Cr`, `3 = R`, `4 = G`, `5 = B`,
  `6 = Cyan`, `7 = Magenta`, `8 = Yellow`, `9 = Key`, `10 = Alpha`, `11 = Generic`.
- `chroma_siting`: absent = `Unknown`, `1 = Center`, `2 = Left`, `3 = TopLeft`,
  `4 = Top`, `5 = BottomLeft`, `6 = Bottom` (other values `Corrupt`).
- Require unique roles (for `Generic`, unique `generic_id`) and at least one
  full-resolution plane (`hx = vy = 1`).
- **Absent outer CICP default:** `(2, 2, 0, 1)` (`UNSPECIFIED`) when the image
  is CMYK or has no primary color family (Generic/Alpha only); otherwise sRGB
  `(1, 13, 0, 1)`. Apply family, precision, and coding checks after resolving
  this default.

Compute the plane dimensions with checked `u64` arithmetic. Here `ox` and
`oy` are the crop origin, and `W` and `H` are the image dimensions.

```text
pw = (ox + W).div_ceil(hx) - ox / hx
ph = (oy + H).div_ceil(vy) - oy / vy
```

Keep the three primary families separate.

- Y/Cb/Cr requires `MC != 0` when Cb or Cr is present. Mono Y requires `MC == 0`.
- R/G/B requires `MC == 0`.
- CMYK or Generic-only images require `Cicp::UNSPECIFIED` and no `HEADER_PARAMETRIC_CICP`.

**Reading planar DATA (headerless subpayloads)**

1. Read `data_flags: u8`: `0` makes every plane `Intra`; `1` requires
   `inter == true` and reads `ceil(plane_count * 2 / 8)` bytes carrying two
   bits per plane LSB-first (`0 = Intra`, `1 = Inter`, `2 = Skip`, `3` →
   `Unsupported`; unused high bits must be `0`). Any `data_flags >= 2` returns
   `Unsupported`.
2. Read one varint byte length per plane (`0` iff `Skip`). The sum of all
   plane lengths MUST match the exact remaining `DATA` bytes (`Corrupt` otherwise).
3. Decode each non-`Skip` plane's headerless `DATA` payload (setup + placement +
   framed objects, with placement restricted to `0 None` or `2 Front`; nested
   `1 Tail` is `Corrupt`) using the following **synthetic `ImageInfo`** (also
   used as the setup-hash interpretation prefix for any scoped checks inside
   that plane):
   - Dimensions: `(pw, ph)`; sample type: plane's `sample`; `sig_bits`: plane's
     raw `sig_bits` (with `0` meaning full depth); `alpha_mode`: `Straight`.
   - Channels: `Channels::Scalar` (`8`) ONLY when `plane_coding == Lossless` AND
     `role == Generic`; **`Channels::Gray` (`1`)** in all other cases.
   - CICP: `(2, 2, 0, 1)` when `plane_coding == Lossless`; when `plane_coding`
     is lossy, `CP = 2`, `MC = 0`, `full_range = 1`, and `TC = 2` for `QYbr`,
     `TC = 8` for float `XYB`, or the outer header's `TC` for integer `XYB`.
     Inherit the outer `HEADER_PARAMETRIC_CICP` ONLY for lossy `XYB` planes.

**Dependent frames**

A dependent planar `fRAM` must match the reference plane layout (excluding
per-plane coding) and `chroma_siting`. For each plane, check the horizontal
edges of the rectangle and apply the same checks vertically with `vy`, `y0`,
`rh`, and `H`:

```text
if x0 > 0:      (canvas_ox + x0) % hx == 0
if x0 + rw < W: (canvas_ox + x0 + rw) % hx == 0
nested_ox = if x0 == 0 { canvas_ox } else { 0 }
plane_ref_x0 = floor((canvas_ox + x0) / hx) - floor(canvas_ox / hx)
plane_ref_y0 = floor((canvas_oy + y0) / vy) - floor(canvas_oy / vy)
```

Use the reference plane's cropped span at `(plane_ref_x0, plane_ref_y0, pw, ph)`
for both `Skip` copying and `Inter` prediction input.

**Planar pixel digest preimage (`pSUM` v2 and `FRAME_REFERENCE`):**

Version 2 cuts each plane's canonical tightly packed little-endian sample rows
into frozen 64 KiB (`65_536`-byte, `chunk_log2 = 16`) unprefixed slices
`C_{k,0}, ..., C_{k,m_k-1}` (`m_k = ceil(plane_bytes_k / 65_536)`), hashes each
leaf `L_{k,i} = H_algo(C_{k,i})`, and hashes the planar root:

```text
domain        16 bytes   ASCII "IMI/v1/pSUM/pt\0\0" (14 ASCII bytes + 2 NULs)
W, H, ox, oy  4 x u32 LE canvas dimensions and crop origin
plane_count   u8
ordinal       u64 LE     zero-based item ordinal
chunk_log2    u8         16 (frozen 64 KiB leaf size)
for each plane in plane order:
  role_kind   u8         0..=11
  generic_id  u16 LE     always written (0 for named roles 0..=10)
  sample      u8         sample type code
  raw_sig     u8         raw sig_bits byte from record 33 (0 = full depth)
  hx, vy      2 x u8
  pw, ph      2 x u32 LE plane dimensions
  chunk_count u64 LE     m_k = ceil(pw * ph * sample_bytes / 65_536)
  leaves      m_k x W    L_{k,0} || ... || L_{k,m_k-1}
```

Legacy `pSUM` version `1` planar files (read-only compatibility) omit
`chunk_log2` / `chunk_count`, use domain `"IMI/v1/pSUM/pl\0\0"`, and feed each
plane's little-endian sample rows directly into the root hasher. All writers
emit version 2. Preserve all storage bits, including signaling NaNs.

### 1.1 Plane-set composition

![IMI v1 named planes, direct-original levels, and seekable ROI](../diagrams/planes-roi.svg)

Plane role **14, Scalar** describes a non-color plane. It has unspecified
CICP, no ICC reference, and levels with numeric Scalar tiles. The reference
plane reader and writer admit up to 1,024 planes by default, subject to the
independent directory, level and request budgets.

The reference sparse plane API defaults to addressability of 2^40 pixels per
level and 2^46 bytes per file. Positional ranges and cumulative record lengths
use checked 64-bit arithmetic. Opening charges directory and checksum table
capacity separately. Each ROI admits the page and tile bytes it needs and
checked sample work independently of canvas area. Optional checksum rounding
admits the pieces it will read before reading them. Full-raster APIs apply
their output limits before allocating.

The default sparse release gate opens a 32,768 × 32,768 paged view, reads a
bottom-right crop from a tile beyond an 8 GiB offset, and checks exact output
and untouched row padding. The file is generated by the same forward plane
writer through a write-only destination with caller-owned index scratch.
[Sparse and metadata access measurements](../../imij/examples/metadata-range-study.md)
record the observed read costs and the browser controls.

A plane set uses the paged `pREC` / `pIPG` / `pIDX` / `sLOC` structure and
directory IDs (`91`, `95`, `97`, `99`, `101`, `103`; historical flat `pDAT` /
record `93` is retired). Its primary v1 image uses **front** or **no** unit
directory: a tail unit directory must be the final image chunk, which would
conflict with the appended plane records. An encoded-domain writer can relocate
the directory from tail to front without changing setup, object bytes, relative
object offsets, entropy or local digest identities. Absolute plane offsets and
the outer encoded checksum are finalized after that relocation.

Each independently encoded plane tile (`pREC`) remains a complete v1 `.imi`
image. A tile may carry `cSUM` and `pSUM` before `DATA` and an optional `uIDX`
after `DATA`; it cannot introduce metadata, frames, nested plane sets or
temporal references. Stored sample, precision, color, orientation and component
geometry must match its plane descriptor.

#### `sLOC` locator and `pIDX` directory records

The fixed **37-byte `sLOC` chunk** sits at the exact end of the file:

```text
bytes  0..4   tag            ASCII "sLOC"
byte   4      chunk_len_v    0x21 (canonical varint for 32 + 1)
bytes  5..9   magic          ASCII "PSET"
bytes  9..13  version        u32 LE = 1
bytes 13..21  pidx_offset    u64 LE (absolute offset of pIDX chunk; >= 8)
bytes 21..29  pidx_chunk_len u64 LE (complete pIDX chunk byte length; >= 5)
bytes 29..37  file_len       u64 LE (total file byte length)
```

Validate `pidx_offset >= 8`, `pidx_chunk_len >= 5`, `file_len == actual_file_len`,
and `pidx_offset + pidx_chunk_len == file_len - 37` (`Corrupt` otherwise).
Read the `pIDX` chunk at `pidx_offset`, unpack its payload using
[byte-pack method 0 or 2](byte-pack.md), and parse the resulting ordered record
list directly:
- **Mandatory critical records:** `91` (`DIRECTORY_PRIMARY`: one varint
  `primary_len`), `95` (`DIRECTORY_PLANES`), `99` (`DIRECTORY_RECORD_PAGES`).
- **Optional critical records:** `97` (`DIRECTORY_ATTACHMENTS`), `101`
  (`DIRECTORY_IMAGES`), `103` (`DIRECTORY_PLANE_PARAMETRIC_CICP`).
- Unknown even IDs are skipped; unknown odd IDs are `Unsupported`.

**Record 95 (`DIRECTORY_PLANES`):** fixed little-endian integers; UTF-8 strings
are `len: u16 LE` followed by `len` non-NUL UTF-8 bytes (`0` bytes allowed only
where specified):

```text
plane_count   u32 LE
repeat plane_count:
  name          str (u16 LE len + UTF-8, unique within its group)
  sample        u8       sample type enum (unknown => Unsupported)
  precision     u8       declared significant bits (1..=storage_bits; full for floats)
  role_kind     u8       0 Auxiliary, 1 Luma, 2 Red, 3 Green, 4 Blue, 5 Alpha,
                         6 Depth, 7 Disparity, 8 Confidence, 9 PortraitMatte,
                         10 Segmentation, 11 Raw, 12 ComplexReal,
                         13 ComplexImaginary, 14 Scalar, 15 ChromaCb,
                         16 ChromaCr, 255 Custom (followed by custom str);
                         other values => Unsupported
  origin_x, y   2 x i64 LE
  group         u32 LE
  calibration   u32 LE   attachment index, or 0xFFFF_FFFF (u32::MAX) if absent
  units_flag    u8       0 = none, 1 = followed by str (else Corrupt)
  cicp          4 x u8   primaries, transfer, matrix, full_range (0 or 1)
  icc_profile   u32 LE   attachment index, or 0xFFFF_FFFF (u32::MAX) if absent
  level_count   u32 LE
  repeat level_count (each level is 24 bytes):
    width, height, tile_width, tile_height  4 x u32 LE (> 0)
    coding      u8       0 = numeric/lossless, 1 = lossy (else Unsupported;
                         note: differs from standalone header coding 0/1/2!)
    source      u8       0 = SuppliedReference, 1 = DirectFromOriginal (else Corrupt)
    channels    u8       tile header channel layout (1..=10)
    component   u8       component index inside tile (< channels.count())
    record_start u32 LE  first pREC ordinal for this level's ceil(w/tw)*ceil(h/th) tiles
```

Validate across record 95: plane names are unique per `group`, complex roles
(`12 ComplexReal` / `13 ComplexImaginary`) pair properly, shared packed tiles
have matching geometry/coding/channels across all components sharing a span,
level tile spans do not overlap unshared spans or attachment record IDs, and
all record IDs fit in `0..record_count`.

**Record 97 (`DIRECTORY_ATTACHMENTS`, optional):**

```text
att_count     u32 LE
repeat att_count:
  name        str (u16 LE len + UTF-8)
  mime        str (u16 LE len + UTF-8)
  group       u32 LE
  record      u32 LE     pREC ordinal (disjoint from tile spans)
  timing_flag u8         0 = none, 1 = followed by:
                           start_num: i64 LE, start_den: u32 LE (> 0),
                           dur_num: u64 LE, dur_den: u32 LE (> 0)
```

**Record 103 (`DIRECTORY_PLANE_PARAMETRIC_CICP`, optional, feature 20):**

```text
count         varint     1..=plane_count
repeat count (strictly increasing plane_idx < plane_count):
  plane_idx   varint
  len         varint
  payload     bytes[len] HEADER_PARAMETRIC_CICP payload (bits 0..=3 only; bit 4 forbidden)
```

No trailing bytes are permitted (`Corrupt`).

### 1.2 Native image views

Optional critical pIDX record **101** supplies native original/reduced/preview
view discovery. It reuses existing primary and plane-level storage; it creates
no additional pixel payload or second tile table. The directory uses the paged
record authority in section 1.3 and retains fixed sLOC discovery.

All fields in record 101 are canonical uvarints except explicit UTF-8 bytes:

```
schema = 1, original_view_id, view_count
repeat view_count, strictly increasing view_id:
    view_id
    role                    0 original, 1 reduced, 2 preview
    label_bytes, label      bounded UTF-8, nonempty, no NUL
    backing                 0 primary; 1 plane level
    if backing == 1: plane_id, level_ordinal
    registered              0 unregistered, 1 explicit mapping
    if registered == 1, for x then y:
        scale_numerator, scale_denominator
        zigzag_offset_numerator, offset_denominator
```

There is exactly one role-0 entry, named by `original_view_id`; zero is a valid
ID. No ID sizes an allocation. The original has no registration and defines
the reference grid. Other views map directly into that grid, with no recursive
view references or parent graph. An absent mapping explicitly means unregistered;
dimensions alone do not establish pixel-center alignment.

Each axis maps native, unoriented pixel-edge coordinates as
`original = offset + scale * view`; a pixel center has coordinate `i + 1/2`.
Scale numerators/denominators and offset denominators are nonzero; scale is
positive. Each fraction is in reduced form, including zero offset as 0/1.
Offset numerators use canonical u64 zigzag for signed i64 values. The directory
performs no resampling, color conversion or orientation transform.

Primary backings inherit the stored primary header and metadata. A plane-level
backing selects the existing level's complete native packed-color backing;
component references, dimensions, precision, type and CICP come from the checked
plane descriptors. That profile requires straight alpha and orientation 1;
calibration/ICC references remain the existing attachment references. All
components must have one complete compatible backing. No duplicate dimensions,
color contract or payload spans are stored in a view. Unknown schemas, roles
or backing kinds are Unsupported; missing references, duplicate IDs and
noncanonical mappings are Corrupt before pixel reconstruction.

`PlaneSetLimits::with_views` bounds the count (default 1024); existing label and
index-byte limits bound strings and record bytes. Existing planes/levels and
primary ROI readers reconstruct the selected view. Ordinary primary decoding
retains its existing behavior, including files with no native view directory.

The native directory is authoritative for pyramid discovery, registration and
tile extents. An archive index serves item lookup and carries small search
summaries. A publication catalog binds the file to its URL, immutable length
and any part mapping. A client may retain verified native extents for reuse.
Publication catalogs need only the information required to locate and open
the chosen representation.

An application can publish advisory startup ranges for an immutable native
file and selected view. It can also publish exact copies of those file bytes
in a cache object. Readers use the file's usual validation and directory
discovery with the resulting byte cache. The startup profile adds no V4
records and leaves the file's offsets and integrity scopes intact.

### 1.3 Paged native records and forward publication

A plane directory uses critical record **99** as its sole record authority
(historical flat `pDAT` / record `93` is retired).

The paged physical order is:

```
primary image (front/no uIDX)
pREC ... pREC              contiguous bound native tiles/opaque attachments
pIPG ... pIPG              contiguous independently checked record pages
pIDX                      bounded packed metadata and page root
sLOC                      fixed 37-byte locator
```

Every chunk has the ordinary bounded `tag, uvarint(body_bytes + 1), body`
framing. A pREC body is `record_id, original_payload`, where `record_id` is a
canonical uvarint. IDs are consecutive zero-based ordinals in physical order;
tile and attachment descriptors select these ordinals. Native tile payloads
remain complete independently decodable images. A native tile can retain
its `cSUM` and `pSUM` before `DATA` and an optional `uIDX` after `DATA`. Readers verify
supported encoded checksums before reconstructing the tile and supported pixel
checksums before supplying its pixels to a view.

Record 99 contains canonical uvarints and fixed 16-byte digests:

```
schema = 1
record_count                  u32 (0 allowed iff records_end == primary_len == index_offset,
                                   with 0 pages and 0 attachments)
records_per_page              power of two, 16 through 4096
records_end                   absolute end of the last pREC
repeat ceil(record_count / records_per_page):
    data_bytes                complete framed pREC bytes covered by this page
    packed_page_bytes         pIPG body length, 1 through 65536
    page_digest               XXH3-128, 16 canonical digest bytes
attachment_length_count
repeat attachment_length_count, increasing record_id:
    record_id, original_payload_bytes
```

The first page's data starts at `primary_len` (record 91); subsequent starts
are cumulative `data_bytes`. The first pIPG starts at `records_end`; subsequent
page starts are cumulative ordinary framed chunk lengths. The data extents
must end exactly at `records_end`, and the pIPG extents exactly at pIDX. No
second array of absolute per-record offsets is stored. The final page holds
the remaining records; all earlier pages hold `records_per_page` records.

The attachment-length declarations cover exactly the attachment descriptor
IDs. They preserve zero-I/O length discovery and do not supply offsets. Each
selected leaf must agree with the declared original length. Ordinary image
lengths remain only in leaves. Unknown schemas are Unsupported; malformed
counts, bounds, coverage, lengths or identities are rejected before using the
selected record. Counts, root expansion, page allocation and request work are
bounded independently of encoded file size. Readers may fetch independent
selected leaves in one positional source batch. Each leaf still validates
against its own root descriptor before its records are used.

A pIPG body uses [byte pack methods 0 or 2](byte-pack.md). Its expanded bytes
begin with `first_record_id, page_record_count`, followed by either plain
positive varint lengths or the compact residual form identified by a zero in
the first length position:

```
first_record_id, page_record_count
plain:
  repeat page_record_count:
    pREC_body_bytes            includes the canonical record_id prefix
packed:
  0, base                      positive uvarint base length
  width                        u8, 0..32
  residuals                    page_record_count values, width bits each, LSB-first
```

Each packed length is `base + residual` with checked addition. Width zero
sets every residual to zero. The packed byte length is exactly
`ceil(page_record_count * width / 8)`, with zero high padding bits in the
last byte. Both forms cover the same record ordinals and carry the same
lengths including record ID prefixes. Writers compare the completed
metadata-packed leaves and emit whichever form is smaller.

Expansion is limited to 65536 bytes. Complete record offsets are inferred by
summing their ordinary chunk lengths. The lengths must cover the root's data
extent exactly. Before parsing a leaf, verify XXH3-128 over, in order:

```
ASCII "IMI/v1/plane-record-page" followed by NUL
canonical uvarints: first_record_id, page_record_count, data_start, data_bytes
exact packed pIPG body
```

The root's digest is the 128-bit XXH3 digest in upstream xxHash canonical
big-endian byte order (`XXH128_canonicalFromHash`: `high64` big-endian in bytes
`0..8`, `low64` big-endian in bytes `8..16`).
The selected pREC must then carry the requested ID and expected native header.
A forged root cannot silently redirect one tile to another valid tile merely
by supplying its offset. This is an accidental-corruption/consistency check,
not cryptographic authentication. An enclosing supported cSUM remains an
independent encoded-file check. Opening checks the root and metadata, not
unfetched page contents or entropy. Full validation walks every leaf and record.
A sparse read verifies only its selected pages and tiles.

A forward writer declares the bounded plane/view layout, publishes complete
pREC records in physical order, and spools only their lengths in caller-owned
scratch. Completed records can be flushed before any pIPG, pIDX or sLOC exists;
publication is provisional until finalization. Finishing checks/replays scratch,
emits one bounded leaf at a time, then the small root and fixed locator. Neither
the wire nor this schedule requires seeking in the destination, retaining a
whole raster, buffering a whole output, or retaining a per-record array.
Metadata and the page root still grow with levels/attachments and page count.

The current `PlaneSetWriter` accepts a primary without an enclosing cSUM and
retains supplied child checks. It refuses a primary requesting complete-file
cSUM before publishing bytes; that policy needs replayable/seekable destination
output. The buffered builder supports cSUM directly. Scratch,
output or validation errors prevent successful finalization; early published
records remain provisional. These implementation limits do not add wire flags.
