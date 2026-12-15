# IMI format, version 4

**Status** — V4 is implemented on `main` and remains unreleased.
[Implementation coverage](docs/V4_IMPLEMENTATION.md) records native x86 and
ARM, i686 library, no_std, browser, gigapixel, and Atlas checks.
The [structural decoder audit](tools/v4-decoder/README.md) originally identified
exact-packing geometry and index proof obligations; section 11 records their
resolution and the corresponding production validation.
All image, row/group, frame/page, streaming-lossless and bounded-lossy writers
emit header version 4, and the decoder accepts **only** wire version 4 (every
other version byte returns `Unsupported`). Pre-freeze V2/V3 compatibility
readers, writers, and `imij::upgrade_image` / `imij_set::upgrade` have been
removed.
Base-V4 browser pixel/range, explorer and Atlas trace/grid/encode checks pass
in three engines for the frozen source recorded in the implementation report.
Native-directory open and crop pass through the local production browser
reader. Live CDN qualification and browser coverage for scoped checks remain
separate. The complete site is packaged separately from deployment. Windows
qualification and the other release-platform CI checks remain required before
publication; these gates do not constitute a release.
This document defines the V4 wire grammar. [SPEC.md](SPEC.md) supplies the
shared container, feature/record registry, sample, transform, quantizer,
entropy, and normative-bundle rules cited below.
The [independent design review](docs/V4_DESIGN_REVIEW.md) records alternatives,
access costs and corrections to the review; it adopts no grammar change.

### V4 coding profiles

A coding profile constrains an independently addressed V4 image or native
view. Profiles share V4 framing, tile extents, group identities, directories,
forward publication and integrity rules. A profile adds no wire field.

| Profile | Admitted coding |
|---|---|
| `narrow-still` | U8 and U16 Gray/GrayAlpha/RGB/RGBA exact numeric or DCT, and exact F16 in those layouts. Every numeric model, including DC and alpha, uses at most 16-bit slots and exact arithmetic. DCT may use adaptive settings and exact overlays. Keep/reference controls are outside the profile. |
| `fixed-8x8-photo` | RGB8 DCT with exact biased-U16 three-component DC (constant components can omit a slot), control 0, and ordinary 8×8 plans and partition zero after resolving settings. AC scale may come from the quantizer, inherited settings or a per-parent override. Both AC coders are available. |
| `exact-numeric` | Exact numeric coding, including Quick and supported signed, wide and floating-point samples. Typed metadata and plane crop access are available. |
| `complete-v4` | All V4 coding, including bounded numeric arithmetic and sequences. A reader's available feature and integrity implementation still applies. |

The three restricted contracts apply to still payloads. Sequence containers
use Complete V4. Independent images extracted from them can be checked
under the restricted contracts. A profile applies to the payloads actually
read. An outer header or a directory open alone cannot establish conformance
of an unread tile or model. A reader checks the selected sample layout, each
resolved model and any required group constraints before delivering its
pixels. A violation on an otherwise supported payload is an unsupported
profile. Ordinary structural checks remain mandatory.

A publication catalog can record a checked `codingProfile` for a view
bound to its content identity and view ID. Publishers should check every
backing tile for that view. Decoder verification still covers the data
selected by each request.

**Pre-freeze additions, 2026-11-17:** section 6.2 specifies counted integrity
lists and independent group/tile raster checks. XXH3-64/128 and optional
BLAKE3 generation and verification are implemented. Keyed and public-key
suites have opaque framing.
The [native directory proposal](docs/V4_PREFREEZE_NATIVE_DIRECTORIES_AND_PIXEL_SUMS.md)
still records separate pyramid-directory and public exercise work before freeze.
See the [pre-freeze wire choices](docs/V4_FREEZE_WIRE_CHOICES.md) for the
FourCC decision and the gigapixel and digest design tradeoffs.

V4 makes defaults, model definitions and geometry part of one lossy grammar.
They are no longer optional parallel ways of interpreting an AC prefix.
Both AC coders and the existing transform choices remain available. Recovery
of the original bytes of an input JPEG is outside the V4 format scope.

## 1. Version boundary and unchanged parts

The signature is unchanged. The header version byte is **4** (sole wire format;
any version byte `!= 4` returns `Unsupported`). Header fields,
canonical u64 LEB128 integers, record framing, chunk framing, metadata, feature
admission and checksum algorithms follow [SPEC.md](SPEC.md) unless overridden
here. All integers introduced below are canonical uvarints. Fixed-width
end-anchored locator fields remain fixed-width. IDs never size allocations.

V4 is the only supported wire format: pre-freeze V2 and V3 readers/writers and
image-level upgrade APIs were removed before freeze. Archive-container upgrades
remain available via `imij_set::upgrade_container`.

V4 writers use `kVAL` for [typed attributes](SPEC.md#13-frames-and-pages-anim-fram)
on ordinary images, sequence items and inside `sDEF`. The attribute payload,
limits and merge rules are unchanged. Readers also accept `kVMD` from
earlier files. The two FourCCs identify one slot and may not coexist in it.

Physical transport splitting is outside the image grammar. A complete image
remains one logical byte stream; offsets and checksums refer to that stream.
Its header carries no physical part size or part count. A transport manifest
must supply the mapping from logical offsets to separately stored objects.
Changing that mapping alone does not change image bytes. Spatial tiles below
are codec access units, not transport parts; a part boundary may cross a tile.
This imposes no advance encoded-length requirement on a streaming writer: its
transport can finalize part count and total length when output completes.

V3 feature bits 26–31 describe replaced syntax and are reserved, required zero
in V4. Feature bit 32 (`adaptive_color`, [SPEC 2.4.1](SPEC.md#241-adaptive-color-stripes-feature-adaptive_color))
and other feature declarations still gate actual algorithms: merged/small
transforms, alternate sample maps, explicit quantization tables, adaptive
pixel-color stripes, and so on. Core V4 syntax needs no second feature bit to
turn it on. Profile versions remain human-facing feature bundles.

`samples_32` (feature bit 15) declares 32-bit sample coding. U32, I32,
F32 and 64-bit sample declarations imply it, including when the actual
coded width is narrower. Lossy DC storage 1 (I32) requires it even when
the output sample type is narrower. Enclosing collections declare the
features required by their contained images under the existing nesting
rules. The reference decoder requires `extended` for `samples_32`;
thus it can reject a file using this capability before decoding DATA.
The baseline reference build decodes U8, U16 and F16. Sample IDs,
feature IDs, and encoded bytes keep their existing meanings.

`near_lossless` (feature bit 4) declares bounded residuals in numeric
models. It is independent of sample width and DCT coding. An exact-model
reader may refuse this feature as Unsupported and still decode ordinary
lossy images with exact numeric DC. The Rust `near-lossless` option
supplies the bounded reconstruction kernels. Exact-model builds also
check this capability when entering nested numeric models or independent
plane tile codestreams. A missing required declaration in the local file
is Corrupt. Native view directory and integrity semantics apply to both
reader configurations.

Header channel layout **8, Scalar** is available in versions 3 and 4. It has one stored numeric
component, zero color components and no alpha. It requires `pixel_models`
and numeric coding (header coding byte 0). The CICP tuple is **2, 2, 0, 1**
(unspecified primaries and transfer, identity matrix, full range). Scalar
slot order is its single component, with high and low words in the existing
order for wide samples. Gray remains visual luminance, with the existing
sRGB default. Channel values 9–11 remain unassigned.

V4 structural and admission failures return directly; they must not trigger
an unadmitted checksum rescan on an error path. For parseable files, supported
container checksums are verified under the request's work/cancellation policy.

**Authoritative CICP.** In V4, specified header CICP (standard `F_CICP`,
including omitted `F_CICP` defaulting to sRGB `1/13/0/1`, or extended with
`HEADER_PARAMETRIC_CICP`) is unconditionally authoritative over `iCCP`. An
`iCCP` chunk defines color only when header CICP is explicitly `(2, 2, 0, 1)`
with no `HEADER_PARAMETRIC_CICP` record; encoders writing ICC-authoritative
RGB/Gray images must explicitly emit `F_CICP = (2, 2, 0, 1)`. The same rule
applies to `PlaneDescriptor` color declarations in plane sets.

**Parametric CICP (`Feature::ParametricCicp = 37`, `HEADER_PARAMETRIC_CICP = 31`).**
Critical header record `31` (gated by feature `37`) extends header CICP to full
`zenpixels 0.6.0` color parity without adding bytes to standard H.273 files:
- `flags: varint` (`0` → `Corrupt`; `flags & !0x1F != 0` → `Unsupported`):
  - bit 0: `custom_primaries` (32 B: eight big-endian `i32` `s15Fixed16Number` `[xR, yR, xG, yG, xB, yB, xw, yw]`, requires `CP == 2`, mutually exclusive with bits 3 and 4, invertible projective RGB→XYZ matrix).
  - bit 1: `custom_gamma` (4 B BE `f32` decoding exponent `0.0 < gamma <= 100.0`, requires `TC == 2`, mutually exclusive with bits 2 and 4).
  - bit 2: `hlg_rendering` (12 B BE `f32` triple `peak_nits > 0`, `0 <= black_nits <= 0.01 * peak_nits` rejecting `-0.0`, `0.5 <= system_gamma <= 3.0`, requires `TC == 18`, mutually exclusive with bits 1 and 4).
  - bit 3: `white_point` (8 B: two BE `i32` `s15Fixed16Number` `[xw, yw]`, physical CIE 1931 `xw > 0, yw > 0, xw + yw < 1`, valid only when `CP == 10` XYZ or achromatic Gray/GrayAlpha/mono planar `Y` with `CP == 2`, mutually exclusive with bits 0 and 4).
  - bit 4: `perceptual_space` (1 B: `0=Oklch, 1=CieLab, 2=CieLch, 3=Jzazbz, 4=Jzczhz, 5=Hsl, 6=Hsv`; `>6` → `Unsupported`; mutually exclusive with bits `0..=3`; valid and required ONLY on `Channels::Perceptual (9)` / `PerceptualAlpha (10)` with `Cicp::UNSPECIFIED` and `Coding::Lossless`).
- Plane sets may attach per-plane parametric CICP via critical directory record `103` (`DIRECTORY_PLANE_PARAMETRIC_CICP`, sorted `(plane_index, len, payload)` entries, bit 4 forbidden) and lift `MC != 0` on `Luma`/`ChromaCb`/`ChromaCr` planes.

**Metadata Resource Hint (`HEADER_RESOURCE_HINT = 8`).**
Ignorable header record `8` (feature `none`, omitted when absent) advertises upfront
expanded metadata requirements for O(1) header-time admission under caller
`SecurityProfile::{WebUntrusted, LocalTrusted, Unbounded}` / `MetadataLimits`:
- `flags: varint` (`0` → `Corrupt`; `flags & !0x0F != 0` → `Unsupported`):
  - bit 0: `total_metadata_raw_bytes: varint`
  - bit 1: `max_single_metadata_raw_bytes: varint`
  - bit 2: `max_cbor_depth: varint` (`u32`)
  - bit 3: `profile_tier: u8` (`0=WebCompact <=16 MiB`, `1=Extended <=256 MiB`, `2=Large >256 MiB`; `>2` → `Unsupported`).
- Readers with caller `SecurityProfile` / `MetadataLimits` admit the header hint
  before reading metadata bodies. Sequential and caller-fed readers admit each
  metadata buffer before reading it. For `mCMP` they read a bounded prefix to
  admit expansion and the Zstd window before buffering the rest. With no session
  policy the compatibility decoder caps expanded `mCMP` at 16 MiB with no ratio
  cap. The default session applies the WebUntrusted 100× ratio above 64 KiB.
  Mode 2 limits the Zstd window to the smaller of the applicable single-record
  limit and 128 MiB. Sparse readers can skip unused bodies, so opening does not
  validate their actual expanded size or CBOR depth. Where checked, actual
  metadata that exceeds a present hint is `Corrupt`; caller-policy failure is
  `TooLarge`.
- **Lifted wire limits & `metadata_pack` Mode 2 (Zstd):** Arbitrary wire caps on expanded metadata size (previously 16 MiB), `sMDT` count, `cATG` v2 entry counts/string lengths, and `kVAL` v2 attribute/string sizes are replaced by caller `SecurityProfile` / `MetadataLimits` (`Error::TooLarge` on overflow). `metadata_pack` Mode `2` (`2u8, unpacked_len:varint, Zstd_frame`) adds bounded single-frame Zstd validated before output allocation and auto-selected across `mCMP`, `sMDT`, `cATG` v2, and tabular manifests (`docs/TABULAR_CONVENTION.md`). `cALB` v3 adds `1..=255` plane calibration, bit 9 exact 64-bit integer `valid_min`/`valid_max`, bit 10 bitwise exact float nodata, and `Feature::Planar` `mask_plane` validation. `cATG` v2 adds `metadata_pack` compression, `1..=255` planes, `SparseSigned`/`SparseUnsigned`/`DenseUnsigned`/`DenseSigned`, `""` & `'\0'` strings, and raw-byte labels.

**Native V4 Planar Images (`Feature::Planar = 38`, `HEADER_PLANAR = 33`, Option A `DATA`).**
Critical header record `33` (gated by feature `38`) declares a multi-plane image:
- Outer header `F_SAMPLE`, `F_CHANNELS`, and `F_BITS` MUST be `0` (`Corrupt` otherwise); `coding_byte == 2` (YCoCg) is forbidden; `F_ALPHA` is valid iff an `Alpha` plane exists; outer `uIDX` is forbidden (`Corrupt`); outer `features` MUST declare the union of all features required by any plane.
- Record payload: `flags: varint` (bit 0 `crop_origin`, bit 1 `chroma_siting`, bit 2 per-plane `coding`; `flags & !0x07 != 0` → `Unsupported`), `plane_count: u8` (`1..=255`), optional `(crop_origin_x, crop_origin_y)` (not both 0), optional `chroma_siting` (`1..=6`), then `plane_count` entries of `(role_kind: u8 [0..=11, Generic=11 + generic_id: varint u16; >11 Unsupported], sample: u8, sig_bits: u8, hx: u8 >= 1, vy: u8 >= 1 [, coding: u8 0=Lossless 1=Lossy])`.
- Plane geometry uses checked `u64` `zenpixels` formula: `pw = (ox + W).div_ceil(hx) - ox / hx`, `ph = (oy + H).div_ceil(vy) - oy / vy`; requires a `(1, 1)` anchor plane, unique roles, mutually exclusive primary families (`Y/Cb/Cr` vs `R/G/B` vs `Cyan/Magenta/Yellow/Key`), `MC != 0` when `Cb`/`Cr` present, `MC == 0` for `R/G/B` or mono `Y`, and `Cicp::UNSPECIFIED` without `HEADER_PARAMETRIC_CICP` for `CMYK`/`Generic`-only.
- **Option A `DATA` framing:** `data_flags: u8` (`0x00` all-Intra, `0x01` per-plane 2-bit LSB-first `plane_modes` [`0=Intra, 1=Inter, 2=Skip, 3=Unsupported`], valid ONLY when `inter == true`, unused high bits 0), followed by `plane_lens: [varint; plane_count]` (`0` iff `Skip`), followed by `plane_0 .. plane_{N-1}` standard 1-channel V4 `DATA` payloads (`DirectoryPlacement::None | Front` only; `Tail` inside a sub-plane is `Corrupt`).
- **Planar inter-frame encoding (`aNIM` / `fRAM` / `FRAME_REFERENCE` / `pSUM`):** Dependent planar `fRAM`s require plane layout equality, grid alignment (`(canvas_ox + x0) % hx_k == 0` if `x0 > 0`, `(canvas_ox + x0 + rw) % hx_k == 0` if `x0 + rw < W`, symmetrically for `y`), and canonical nested `crop_origin` (`if x0 == 0 { canvas_ox } else { 0 }`). Canonical planar `pSUM` and `FRAME_REFERENCE` digests use domain `*b"IMIJ/pSUM/pl/v1\0"` followed by LE canvas dims, crop origin, `plane_count`, `ordinal`, and each plane's descriptor and tight LE sample rows (preserving signaling NaNs and exact storage bits).

### 1.1 Plane-set composition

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
[Sparse and metadata access measurements](imij/examples/metadata-range-study.md)
record the observed read costs and the browser controls.

A plane set retains its existing outer `pDAT` / `pIDX` / `sLOC` structure and
versioned directory IDs. Its primary V4 image uses **front** or **no** unit
directory: a tail unit directory must be the final image chunk, which would
conflict with the appended plane records. An encoded-domain writer can relocate
the directory from tail to front without changing setup, object bytes, relative
object offsets, entropy or local digest identities. Absolute plane offsets and
the outer encoded checksum are finalized after that relocation.

Each independently encoded plane tile remains a complete image. A V4 tile may
contain its DATA and its ordinary final `uIDX`; it cannot introduce metadata,
frames, nested plane sets or temporal references. Stored sample, precision,
color, orientation and component geometry must match the existing plane profile.
Each tile selects its own header version and explicit payload reader. Migration
rewrites every image tile, retains opaque attachments and ancillary directory
records, and rebuilds offsets under the caller's byte/depth/plane limits.

### 1.2 Native image views

Optional critical pIDX record **101** supplies native original/reduced/preview
view discovery. It reuses existing primary and plane-level storage; it creates
no additional pixel payload or second tile table. It is legal only beneath a
V4 primary. The directory selects either the existing flat record table or the paged
record authority in section 1.3. Both retain fixed sLOC discovery.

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

A V4 plane directory contains exactly one record authority: flat record **93**
(the retained pDAT form), or critical record **99** below. Both use the same
plane/level, attachment and optional image-view descriptors. Record 99 is
illegal beneath V2/V3. Mixing the two authorities is Corrupt.

The paged physical order is:

```
primary image (front/no uIDX)
pREC ... pREC              contiguous bound native tiles/opaque attachments
pIPG ... pIPG              contiguous independently checked record pages
pIDX                      bounded packed metadata and page root
sLOC                      unchanged fixed 37-byte locator
```

Every chunk has the ordinary bounded `tag, uvarint(body_bytes + 1), body`
framing. A pREC body is `record_id, original_payload`, where `record_id` is a
canonical uvarint. IDs are consecutive zero-based ordinals in physical order;
tile and attachment descriptors select these ordinals. Native tile payloads
remain complete independently decodable images. A V4 native tile can retain
its `cSUM` and `pSUM` before `DATA` and an optional `uIDX` after `DATA`. Readers verify
supported encoded checksums before reconstructing the tile and supported pixel
checksums before supplying its pixels to a view. The distinct pREC tag exposes
its identity framing before finalization; pDAT never changes meaning.

Record 99 contains canonical uvarints and fixed 16-byte digests:

```
schema = 1 or 2
record_count                  positive u32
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

A pIPG body uses the existing `metadata_pack` envelope. Its expanded bytes
begin with `first_record_id, page_record_count`. Schema 1 then contains
positive varint lengths. Schema 2 allows those same lengths or the packed
form identified by a zero in the first length position.

```
first_record_id, page_record_count
plain:
  repeat page_record_count:
    pREC_body_bytes            includes the canonical record_id prefix
packed (schema 2):
  0, base                      positive uvarint base length
  width                        u8, 0..32
  residuals                    page_record_count values, width bits each, LSB-first
```

Each packed length is `base + residual` with checked addition. Width zero
sets every residual to zero. The packed byte length is exactly
`ceil(page_record_count * width / 8)`, with zero high padding bits in the
last byte. Both forms cover the same record ordinals and carry the same
lengths including record ID prefixes. Writers compare the completed
metadata-packed leaves and emit schema 2 only when at least one leaf uses
the compact form. Readers that lack schema 2 reject it at the root.

Expansion is limited to 65536 bytes. Complete record offsets are inferred by
summing their ordinary chunk lengths. The lengths must cover the root's data
extent exactly. Before parsing a leaf, verify XXH3-128 over, in order:

```
ASCII "IMI/v4/plane-record-page" followed by NUL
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

The current `PlaneSetWriter` accepts a V4 primary without an enclosing cSUM and
retains supplied child checks. It refuses a primary requesting complete-file
cSUM before publishing bytes; that policy needs replayable/seekable destination
output. The buffered builder still supports cSUM with both authorities. Scratch,
output or validation errors prevent successful finalization; early published
records remain provisional. These implementation limits do not add wire flags.


### 1.4 Reconstructed floating-point guarantees

Optional outer header record 6 declares excluded IEEE classes for each
channel of the reconstructed image. It is even and can be skipped by readers
that do not use it. Its scope is the stored channels of this header's image.
Previews, later sequence items, and nested plane tiles have their own headers.
The declaration has no effect on entropy or sample reconstruction.

```
version     u8                 1
excluded    u8 × channel_count  stored channel order
```

In version 1, bit 0 excludes all NaNs, bit 1 excludes both infinities, and
bit 2 excludes both signs of subnormal. Bits 3–7 are reserved and zero.
A zero mask makes no claim for that channel. All-zero declarations are
omitted. The record is valid only for F16, F32, and F64. A recognized
version with the wrong length, a reserved bit, an all-zero list, or a
non-floating storage type is corrupt. Readers skip unknown versions without
using any guarantee. An empty record is corrupt.

Verification classifies the original exponent and fraction bits at the
stored width. It occurs before widening, calibration, or conversion.
Both signed zeros are allowed. The guarantee applies to reconstructed
samples, irrespective of the encoder's source, and excludes row padding.
Exact writers can verify the source directly. A forward writer can write
the declaration in its opening header and check each group before
publishing the group's bytes. A producer must finish successfully for the
declaration to cover a complete image.

A reader can inspect the bounded header before requesting pixels. Strict
validation checks every reconstructed sample covered by a recognized
guarantee. A checked crop or group establishes the guarantee for the samples
it checks. A declaration from an untrusted producer requires sample
verification before it can drive a specialized kernel. File checksums
check the declared bytes and do not authenticate the producer or establish
sample-class guarantees. The ordinary decoding contract returns the
stored samples. Calibration ranges and missing-value rules in
[SPEC 1.5](SPEC.md#15-science-records-calb-axes-cord-smdt-catg) are separate.

## 2. Payload setup

Every DATA payload begins with a canonical uvarint setup byte length followed
by exactly that many immutable setup bytes, then the common directory-placement
prefix of section 6, then framed objects. The image header selects numeric/Quick
or lossy setup grammar; readers do not probe both. Placement/reservation bytes
are outside setup so a seekable writer can patch them without changing object
integrity contexts.

### 2.1 Numeric and Quick setup

A standalone lossless/Quick setup contains, in order:

```
tile_cols, tile_rows, tile_order, object_integrity    uvarints
numeric_head                                       V3 numeric head grammar
scoped_checks                                      optional suffix, section 6.2
```

The four spatial/integrity fields have the same meanings as below. Derive the
coding-group grid from the numeric head's stripe rows/column width and image
geometry. Its fixed root models, maps, sample arithmetic, Quick controls and
remaining numeric head records retain V3 meanings. Standalone research bank
bit 2 is not allocated here. No record-63 model switching is introduced for
standalone numeric/Quick; its main records remain kind 59 with mandatory
`unit_id` followed directly by the existing stripe entropy.

Writer policy is independent of this grammar. Completed ordinary numeric/Quick
images use one coding-group column per spatial tile and a front directory.
A tile contains one native stripe, or enough shorter stripes for a nominal
height of at least 64 pixel rows, clipped at the image edge. This bounds fetch
granularity without a marker pair per tiny source stripe. Large-image crops
avoid the previous image-sized tile policy and directory EOF probe. Explicit spatial writers retain caller-selected multi-group tiles and
order; forward-only writers retain their publication and index strategy. Old
valid V4 tile layouts and tail directories remain readable. Re-upgrading an
already-V4 file retains its bytes rather than silently retuning its layout.

Legacy index/reservation/ordinal head records 10, 12 and 37 are invalid.
Directory placement is common to all payloads and is not a numeric model record. Numeric root models belong to
setup rather than separate directory entries. A numeric directory's main
entries use role 0 and follow each tile's complete group schedule. Ignorable
even objects may occur before/between tiles or between their children, without
advancing that schedule; their ordinal is global among ignorable objects.

The semantic setup is the four spatial/integrity values and complete immutable
numeric head above; its outer length and following placement are not part of
those bytes. Directory/padding bytes have separate index/input/work admission
rather than inflating the semantic header budget. Explicit numeric outer-file,
forward-directory, ordinary entry points and indexed-tile adapters are
implemented; their qualification is tracked in the implementation coverage.

#### 2.1.1 Unified Adaptive rANS Models (Feature 33: `adaptive_models`)

In V4 standalone numeric setup (header version 4), the numeric head's presence
bitfield adds four V4 coder-family bits beyond V3:

| Presence bit | Mask | Feature bit | Meaning |
|---|---|---|---|
| 5 (`H_ZSTD_GROUPS`) | `0x20` | 34 (`zstd_groups`) | Enables Zstd filter groups (compacted group tag `1`). |
| 6 (`H_ZSTD_DICT`) | `0x40` | 35 (`zstd_dict`) | Shared Zstd dictionary setup record. |
| 7 (`H_ADAPTIVE_MODELS`) | `0x80` | 33 (`adaptive_models`) | Replaces V3 root slot models with the V4 `AdaptiveModelTable` below. |
| 8 (`H_FAST_LZ`) | `0x100` | 36 (`fast_lz`) | Enables Fast LZ groups (compacted group tag `2`). |

Presence bit 7 (`H_ADAPTIVE_MODELS`) is invalid in header versions 2 and 3 and
in nested numeric heads. Setting bit 7 requires declaring feature 33
(`adaptive_models`), clearing bits 2 (`H_LAB_BANK`), 3 (`H_QUICK`), and 4
(`H_QUICK_BITS`), and setting `lanes = 16` whenever any declared model uses
`ClusteredRes` or `NorthOnly`. Presence bit 9 (`0x200`) and higher, and
feature bit 37 and higher, are unallocated (`Unsupported`).

##### Compacted kind-59 group coder tags

Up to three coder families may be enabled in one V4 standalone numeric setup:
Adaptive/baseline rANS (`!H_QUICK`, tag `0`), Zstd filters (`H_ZSTD_GROUPS`,
tag `1`), and Fast LZ (`H_FAST_LZ`, tag `2`). When two or more families are
enabled, each kind-59 group begins with a 1-byte coder tag (`0`, `1`, or `2`);
tags `3..=255` or any tag whose family is disabled are `Corrupt`. When only one
family is enabled, the tag byte is omitted.

##### `AdaptiveModelTable` setup grammar

When bit 7 (`H_ADAPTIVE_MODELS`) is set, V3 channel maps, palette (bit 0), and
optional head records (bit 1) retain their V3 grammar and govern coded slot
count (`num_slots`), per-slot coded depth, 64-bit hi/lo word splitting, and
sample-domain inversion (including self-inverse `F16` ordering
`f16_order(v) = v ^ (((v as i16) >> 15) as u16 & 0x7FFF)`). The V3 root slot
models are omitted (when bit 0 is set, the V3 `models_len` blob carries only
the palette `Model`; when bit 0 is clear, `models_len` is omitted). Immediately
after the optional V3 head records, read:

```
adaptive_table_len   uvarint          (1..=262144; 256 KiB cap)
table_flags          u8               bit 0: per_slot_select
                                      bit 1: allow_const_slot
                                      bits 2..=7: reserved (must be 0)
model_count          u8               (1..=16)
models[model_count]  AdaptiveModelDef (exact length == adaptive_table_len)
```

Each `AdaptiveModelDef` contains, in order:

1. `header_0: u8`:
   - bits `0..=2` `ctx_model`: `0` = `NeighbourSum`, `1` = `ClusteredRes`,
     `2` = `NorthOnly`, `3..=7` = reserved (`Corrupt`).
   - bits `3..=4` `scale_code`: `0` -> `log_m = 8` (`M = 256`), `1` -> `log_m = 9`
     (`M = 512`), `2` -> `log_m = 10` (`M = 1024`), `3` = reserved (`Corrupt`).
   - bits `5..=6` `pred_set`: `0` = `Base7`, `1` = `Mod10`, `2` = `Nctx5`,
     `3` = reserved (`Corrupt`).
   - bit `7` `table_scope`: `0` = `SetupImmutable`, `1` = `InlinePerGroup`.
2. `header_1: u8`:
   - bits `0..=1` `nctx_code`: `0` -> `nctx = 4`, `1` -> `nctx = 8`,
     `2` -> `nctx = 16`, `3` = reserved (`Corrupt`).
   - bit `2` `allow_runs`: zero-run token coding enabled.
   - bit `3` `cross_channel`: cross-channel context enabled.
   - bit `4` `direct_u8`: direct 8-bit residual symbols (requires `allow_runs == 0`
     and `max_depth <= 8`; `Corrupt` otherwise).
   - bit `5` `per_slot_predictors`: `0` = shared per-row predictors once per
     group; `1` = independent per-slot per-row predictors.
   - bits `6..=7`: reserved (nonzero = `Corrupt`).
   - Syntactic checks: `ClusteredRes` and `NorthOnly` require `lanes == 16`;
     `NorthOnly` requires `nctx == 4`.
3. `token_params` (omitted when `direct_u8 == 1`): `k: u8`, `m: u8`
   (`k <= 16`, `m <= 4`, `k <= max_depth`, and `k >= m` when `max_depth >= m`),
   followed by `rk: u8`, `rm: u8` (`rk <= 16`, `rm <= 4`, `rk >= rm`) when
   `allow_runs == 1`. Every coded slot's token alphabet must fit in `1..=256`.
4. `ctx_params`:
   - `NeighbourSum`: `ctx_shift: u8` (`<= 31`) when `max_depth > 16`; omitted otherwise.
   - `ClusteredRes`: `ctx_shift: u8` (`<= 24`) when `max_depth > 8`; omitted otherwise.
   - `NorthOnly`: `thresh_mode: u8` (`0` = default thresholds: `[0, 6, 24]` for
     U8 / `P_NCTX_U8`, `[16, 128, 1024]` for U16/F16 / `P_NCTX_U16`;
     `1` = three explicit `uvarint` thresholds `t0 < t1 < t2 <= 2^24`;
     `2..=255` = `Corrupt`).
5. `slot_tables` (present iff `table_scope == SetupImmutable`, repeated for each
   of the `num_slots` coded slots):
   - Context map: for `NeighbourSum` with `nctx == 4`, 4 bytes packing 16
     2-bit entries (low bits first); for `NeighbourSum` with `nctx > 4`, 8 bytes
     packing 16 4-bit entries; for `ClusteredRes`, 32 bytes packing 64 4-bit
     entries (every entry `< nctx`); for `NorthOnly`, omitted.
   - `nctx` exact frequency tables encoded with the unified `freq` codec below
     (`allow_unused = false`), summing to `M = 2^log_m`. When `allow_runs == 1`,
     any nonzero frequency on a run token past `RUN_CAP = 32768` is `Corrupt`.

Any reserved bit, out-of-range field, unnormalized table, run token past
`RUN_CAP`, or trailing byte inside `adaptive_table_len` is `Corrupt`. The sum
of expanded setup LUT bytes `sum(num_slots * nctx * 2^log_m * 4)` across all
`SetupImmutable` models must not exceed `2,097,152` bytes (2 MiB, an active
normative check enforced before allocation; `Corrupt` otherwise) and is charged
against the decoder's retained model budget before allocating any LUT. Setup
work admission charges `adaptive_table_len + 1 + expanded_lut_bytes / 1024`
work units.

##### Unified exact frequency-table codec (`freq`)

Shared by both `SetupImmutable` and `InlinePerGroup` models for alphabets
`1..=256` and scales `M ∈ {256, 512, 1024}`:

- `mode = 0` (unused): allowed only for `InlinePerGroup` contexts with
  `ctx > 0` (`Corrupt` for `SetupImmutable` and for `NorthOnly` context 0).
  Marks every entry as missing; referencing it while decoding a pixel is `Corrupt`.
- `mode = 1` (singleton): `sym: u8` (`< alphabet_size`), implicit frequency `M`.
- `mode = 2` (sparse exact): `nz: uvarint` (`2..=alphabet_size`), then `nz`
  strictly increasing `(sym: u8, freq: uvarint)` pairs (`1 <= freq <= M`)
  summing to `M`.
- `mode = 3` (zero-run exact): walks `sym = 0..alphabet_size`; byte `0` followed
  by `run: u8` (`1..=alphabet_size - sym`) skips `run` zeros; `1..=127` sets
  `freq = first`; `128..=255` followed by `hi: u8` (`1..=8`, and `<= 4` when
  `M = 512`) sets `freq = (first & 127) + (hi << 7)`. Must cover all
  `alphabet_size` symbols and sum to exactly `M`.
- `mode = 4..=255`: reserved (`Corrupt`).

##### Enumerated admitted profiles

Any syntactically valid `AdaptiveModelDef` whose parameter tuple is outside the
table below, or any table setting `table_flags.allow_const_slot == 1` when not
every declared model uses `NorthOnly`, is rejected with `Error::Unsupported` at
setup time before allocating LUTs. Adding a new profile or admitting a reserved
flag combination in a future revision requires a new feature bit.

| Profile | `ctx_model` | `log_m` | `nctx` | `pred_set` | `table_scope` | Flags & tokens | Admitted sample layouts & `inter` |
|---|---|---|---|---|---|---|---|
| `P_NSUM_STD` | `NeighbourSum (0)` | `10` | `4` | `Base7 (0)` | `SetupImmutable (0)` | `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=0`, `TokenCfg::v1(k, m, max_depth)` | All coded depths `1..=32` (including 64-bit hi/lo split); `inter` **supported**. |
| `P_CRES_L8` | `ClusteredRes (1)` | `8` | `8` | `Mod10 (1)` | `SetupImmutable (0)` | `allow_runs=1`, `cross_channel=(color_slots>=3)`, `direct_u8=0`, `per_slot_predictors=1`, `k∈{3,4,5}, m=2, rk=k, rm=2`, `ctx_shift=0` | Exact identity U8 Gray/RGB/RGBA (including `MapMode::Const` alpha with 3 coded slots); `inter` **Unsupported**. |
| `P_CRES_L9` | `ClusteredRes (1)` | `9` | `8` or `16` | `Mod10 (1)` | `SetupImmutable (0)` | `allow_runs=1`, `cross_channel=(color_slots>=3)`, `direct_u8=0`, `per_slot_predictors=1`, `k∈{3,4,5}, m=2, rk=k, rm=2`; `ctx_shift=0` (U8) or `ctx_shift∈0..=15` (U16/F16; `16..=24` **Unsupported**) | Exact identity U8, U16, or F16 Gray/RGB/RGBA (including `MapMode::Const` alpha with 3 coded slots; `U32`/`F32`/wider **Unsupported**); `inter` **Unsupported**. |
| `P_NCTX_U8` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=1`, `per_slot_predictors=1`, `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U8 Gray/RGB/RGBA; `inter` **Unsupported**. |
| `P_NCTX_U16` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=0`, `per_slot_predictors=1`, `k=4, m=2` (64 tokens), `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U16/F16 Gray/RGB/RGBA (`U32`/`F32`/wider **Unsupported**); `inter` **Unsupported**. |

##### Unified canonical predictor numbering & `ClusteredRes` context derivation

All profiles share one canonical predictor ID table (`0..=9`), evaluated in
unsigned `D`-bit wrapping arithmetic (`D ∈ {8, 16}` for `Mod10`/`Nctx5`;
with lane-local borders `W = N, NW = N` at `lx = 0`, `NE = N` at `lx + 1 = w_l`,
and row 0 using `P_W` with `W = 0` at `lx = 0`):

- `0 = W`, `1 = N`, `2 = AvgWN = (W + N) >> 1`, `3 = MED`, `4 = Grad = W + N - NW`,
  `5 = Paeth`, `6 = AvgWNe = (W + NE) >> 1`,
- `7 = ClampedGradMod = W + clamp(dn - dnw, min(0, dn, dne), max(0, dn, dne))`
  where `dn, dnw, dne` are signed `D`-bit differences from `W` (`dn - dnw`
  saturating in `i8`/`i16`),
- `8 = AvgNNeMod = N + ((NE - N) as signed >> 1)`,
- `9 = Planar3Mod = W + (((3 * dn - 2 * dnw + 2) >> 2) truncated to D bits)`
  evaluated in `i32` with `dn = (N - W) as i8/i16`, `dnw = (NW - W) as i8/i16`.

`Base7` admits `0..=6` (and reuses `7 = Ref`, `8 = RefW`, `9 = RefN`
exclusively when `inter == true` on `P_NSUM_STD`); `Mod10` admits `0..=9`;
`Nctx5` admits `{0, 1, 2, 3, 7}` directly without remapping. Any predictor ID
outside the model's admitted set is `Corrupt`.

For `P_CRES_L8` and `P_CRES_L9`, each decoded zigzag residual `u` (`0..=255` on
U8, `0..=65535` on U16/F16) is stored in the per-lane 8-bit `Grid3Res` residual
history as `res_ctx8(u, ctx_shift) = min(u >> ctx_shift, 255)` (identity on U8
where `ctx_shift == 0`). Zero-run tokens emit `run_len` exact zeros (`u = 0`,
`res_ctx8 = 0`). At lane step `(lx, dy)` with neighbor history codes
`uw` (`0` if `lx == 0`), `un` (`0` if `dy == 0`), `unw` (`un` if `lx == 0`,
`0` if `dy == 0`), `une` (`un` if `lx + 1 == w_l`, `0` if `dy == 0`), and
slot-0 history `u_cr` (when `cross_channel` and slot `s ∈ {1, 2}`):

```text
base_sum = (uw + un) if (lx>0 && dy>0) else (2*uw) if lx>0 else (2*un) if dy>0 else 0
act      = (base_sum << 1) + unw + une
act8     = min(bitlen(act), 7)
cr_bit   = (u_cr > 2) if (cross_channel && s in {1, 2}) else (unw + une > uw + un + 2)
raw_ctx  = (act8 << 3) | (cr_bit << 2) | ((uw & 1) << 1) | (un & 1)   // 0..=63
ctx      = ctx_map[raw_ctx]                                           // 0..nctx
```

##### Kind-59 Adaptive rANS group payload

Each Adaptive rANS group (tag `0` body when `H_ADAPTIVE_MODELS == 1`) begins
with `model_select`:

- Omitted when `model_count == 1` (all slots use model `0`).
- One `uvarint` model ID (`< model_count`) when `per_slot_select == 0`.
- One byte packing 2 bits per slot (low bits first, unused high bits must be 0,
  each entry `< model_count`) when `per_slot_select == 1`, `model_count <= 4`,
  and `num_slots <= 4`.
- `num_slots` `u8` bytes (each `< model_count`) otherwise.

All slots selected in one group must belong to the same `ctx_model` family
(`Unsupported` if mixed within one group). When `H_PALETTE` or `H_RECORDS`
enables V3 special stripes (`decor ∈ {0x80..=0x84}`: palette, bilevel, or
template stripes), special stripes must select canonical `model_id == 0` on all
slots (`Corrupt` otherwise) and follow their V3 stripe grammar starting at
`decor`.

Otherwise, the group continues with `decor: u8` (`0` = None; `1..=3` on
`P_NSUM_STD`; `1` = SubGreen (`[G, R - G, B - G, (A)]`) on `P_CRES_*` and
`P_NCTX_*`; `4` = `DECOR_ADAPT_PIX`, strictly requiring feature 32
`adaptive_color`, **8-bit** 3+-channel color slots, and `!inter` — `Corrupt`
on U16/F16 — followed by `AdaptWeights` for `active` lanes) and the profile
payload:

- **`P_NSUM_STD`**: `ceil(rows / 2)` nibble-packed shared row predictors (low
  nibble first, unused high nibble 0; row 0 in `{P_W}` or `{P_W, P_REF}` when
  `inter`), then for each slot: `active` LE `u32` initial rANS states
  (`>= 65536`), `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_CRES_L8` / `P_CRES_L9`**: for each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Mod10` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble 0), `active` LE `u32` initial states (`>= 65536`),
  `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_NCTX_U8` / `P_NCTX_U16`**: for each slot: when `allow_const_slot == 1`,
  `slot_mode: u8` (`0` = constant sample value `u8` for U8 or `u16 LE` for
  U16/F16, skipping predictors, tables, and rANS stream; `1` = coded;
  `2..=255` = `Corrupt`). For each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Nctx5` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble 0), four inline `freq` tables (`M = 512`, context 0 must
  be populated, cumulative inline table wire bytes across all slots in the
  group `<= 16,384` bytes), **16** LE `u32` initial states (`>= 65536`,
  covering all 16 SIMD lanes), `word_count: uvarint`
  (`<= rows * steps * 16 * (2 if wide else 1)`), and `word_count` LE `u16` words.

All 16-lane rANS profiles use lower bound `B = 2^16 = 65536` and scale
`M = 2^log_m`. Upon completing the final row of every coded slot, the word
cursor must equal `word_count`, every run counter must be zero, every lane
state (`active` lanes for `P_NSUM_STD`/`P_CRES_*`, all 16 lanes for
`P_NCTX_*`, and inactive lanes initialized to `65536`) must equal `65536`, no
decoded symbol may reference an unused (`mode = 0`) inline context, and zero
trailing bytes may remain in the group payload; any violation is `Corrupt`.

Coding profiles (`narrow-still`, `exact-numeric`, `complete-v4`) admit
`H_ADAPTIVE_MODELS` wherever their sample-layout and depth rules already permit
lossless coding (`narrow-still`: exact U8/U16/F16 Gray/GrayAlpha/RGB/RGBA with
`max_slot_bits <= 16`; `exact-numeric` and `complete-v4`: all exact sample
types and layouts).

### 2.2 Lossy setup

The lossy setup contains this sequence:

| Field | Meaning |
|---|---|
| `ac_rows` | Positive AC stripe height, in 8×8 parent rows. |
| `group_cols` | Zero for full width, otherwise a positive multiple of 8 below image width. |
| `tile_cols, tile_rows, tile_order` | Positive spatial tile dimensions in coding-group columns and AC stripes; order 0 tile-raster or 1 compact Morton, section 5.1. Edge tiles are clipped. |
| `object_integrity` | 0 absent, 1 XXH3-128 per encoded object, or 2 per object plus aggregate spatial-tile digest, section 6.1. Unknown modes are Unsupported before pixels. |
| `ac_coder` | 0 run-level ANS or 3 split-Huffman. Other values are Unsupported. |
| `quantizer_len, quantizer` | Image quantizer parameters below. |
| `block_control` | 0 ordinary, 1 AQ, 2 exact, 3 keep, 4 AQ+keep; other values Unsupported. Existing channel/code interpretations apply. |
| `dc_storage` | 0 biased U16 or 1 I32, with existing precision admission. |
| `settings_len, settings` | Image delta and reusable settings sets, section 3. |
| `coverage_len, coverage` | Complete DC coverage declaration, section 5. |
| `bank_count, bank_ids` | Strictly increasing nonzero immutable bank IDs allowed by definitions in this payload. |
| `numeric_plane_count, numeric_planes` | Descriptors below, in role order. |
| `records_len, records` | Sorted V3-style extension records; only meanings not replaced here remain valid. |
| `scoped_checks` | Optional final counted integrity suffix, section 6.2. |

The outer setup length is a uvarint byte count. Every inner length must fit
inside it; bytes after the optional integrity suffix are Corrupt. Unknown required fields/versions are
Unsupported, not guessed from remaining bytes. Unknown declared banks are
Unsupported before any pixels. A later definition may only name bank 0 or a
bank in this declaration; bank 0 means explicitly serialized unseeded tables.

`quantizer` contains `present`, `quant_scale:f32`, then present fields in bit
order: bit 0 matrix:uvarint, bit 1 three nonzero DC multipliers:uvarint,
bit 2 floor:f32, bit 3 three color scales:f32, bit 4 three channel multipliers:f32.
Bit 5 selects the sRGB XYB power reconstruction below and carries no value.
Defaults, bounds, matrix code points and operation order are exactly V3 2.8
and [LOSSY.md](docs/LOSSY.md). DC multipliers remain 1..255. Higher presence
bits are Unsupported. Existing extension records 13, 15 and 17 retain explicit
tables, reconstruction bias and color-transform meanings. There is no packed
seed field, global restart field or AC-table blob in this setup.

#### sRGB XYB power reconstruction

Quantizer bit 5 is valid only for XYB with full-precision U8 or U16 samples and
full-range sRGB CICP `(1, 13, 0, 1)`. A mismatched declaration is Corrupt.
With bit 5 clear, use the existing inverse and table. With bit 5 set, use
the following binary32 operations for each output pixel. Decimal constants
round to binary32. Round each arithmetic operation to nearest-even,
including square root, and do not contract multiply and add. `Y`, `X`, `Z`
are the reconstructed Y, X, B−Y planes in coded units. `iy`, `ix`, `iz`
are their reciprocal scales.

```text
cube(t) = (clamp(t, -64, 64) * clamp(t, -64, 64)) * clamp(t, -64, 64)
base = (Y * iy) + 0.1559542
x = X * ix
m = cube(base - x)
u = cube(base + x) - m
v = cube(base + (Z * iz)) - m
q = m - 0.0037930733
rg = q - (0.164623 * v)
r = rg + (11.031567 * u)
g = rg - (3.2541473 * u)
b = (q + (1.9459282 * v)) - (3.6588512 * u)
```

For each linear component `c`, let `a = clamp(c, 0, 1)`.

For U8 samples (`u8_dsqrt_d4`), if `a < 0.0031308` the code value is
`a * 3294.6`. Otherwise, evaluate this degree-4 Estrin polynomial in
`t = sqrt(sqrt(a))` approximating `255 * (1.055 * a^(5/12) - 0.055)`:

```text
s = sqrt(a)
t = sqrt(s)
p01 = -16.476618 + (50.019123 * t)
p23 = 286.274 + (-85.544365 * t)
code = (p01 + (p23 * s)) + (20.736712 * a)
```

Round `code` to nearest-even and saturate to 0 through 255.

For U16 samples (`u16_dsqrt_d6`), if `a < 0.0031308` the code value is
`a * 846712.2`. Otherwise, evaluate this degree-6 Estrin polynomial in
`t = sqrt(sqrt(a))` approximating `65535 * (1.055 * a^(5/12) - 0.055)`:

```text
s = sqrt(a)
t = sqrt(s)
p01 = -3902.434 + (9149.475 * t)
p23 = 89513.41 + (-55893.758 * t)
p45 = 43063.316 + (-20864.195 * t)
p03 = p01 + (p23 * s)
p46 = p45 + (4469.2793 * s)
code = p03 + (p46 * a)
```

Round `code` to nearest-even and saturate to 0 through 65535.

Exact blocks and alpha retain their existing reconstruction. Checks over
decoded pixels use the selected reconstruction. Encoded-domain migration
from V2/V3 leaves bit 5 clear to retain the original reconstructed pixels.

Plane roles are 0 DC, 1 AC, 2 alpha, 3 exact. Numeric descriptors exist for DC,
for alpha when the image has alpha, and for exact when selected. Each contains
`role, lanes`, with lanes 1..16; its sample/channel interpretation is derived
from the image and block-control declaration. DC has three color channels plus
the existing control channel when required. Alpha retains source sample bits.
The exact descriptor additionally contains positive `packed_block_width` and
`exact_rows`, with `exact_rows` a multiple of eight pixels. Per-group block
counts occur in each spatial tile's begin declaration; each packed stripe has
its own framed unit and optional directory entry.
Packing is shared within that tile, not across tiles. No nested full-image
header follows these declarations.

This setup has no nested DC stripe height, DC column width or repeated image
dimensions. Numeric model definitions contain interpretation and probabilities,
not another geometry declaration. Alpha rectangles follow AC units; exact
rectangles follow their tile's packing declaration; DC rectangles follow coverage.

## 3. One settings grammar

`settings` contains `set_count`, sorted pairs `(nonzero set_id, delta)`, then
the image `delta`. A delta is a field mask followed by fields in bit order:

| Bit | Field | Representation |
|---|---|---|
| 0 | Partition | Existing 2×2-parent pattern, 0..7 (V3 2.9.2). |
| 1 | Plane plans | A 12-bit edit mask, then one plan per set bit, parent-major then color-plane order. |
| 2 | AC multiplier | 0 ordinary numeric AQ, 1..255 an explicit a/64, or 256 followed by four parent codes 0..255. |

The built-in state is partition 0, twelve plane plans 0, and AC multiplier 0.
Absent fields inherit. Plane-plan edits affect only their named positions.
Sets contain deltas, never references to other sets. No recursive resolution
exists. Plane plans are:

- 0: the existing ordinary full-resolution 8×8 path.
- 1: the existing four-4×4-plane path of V3 2.11.
- `2 + layout`: the existing channel-layout algorithm and byte code from
  [subblock.rs](imij/src/lossy/subblock.rs). The valid layout bytes are 0..11,
  except 8: full 8×8 is represented only by plan 0. The arithmetic and
  coefficient arrangement of the selected path remain distinct and unchanged.

Unrecognized plan codes are Unsupported. Existing capability requirements
still apply. A merged parent must have plan 0 on its affected color planes;
merging missing edge parents, or selecting an incompatible plan, is Corrupt.
Plane plans for absent edge parents create no samples; only present parents
are reconstructed. No new transform, sampling scheme or rounding rule is introduced.

An AC unit's `settings` is empty to inherit the image throughout. The
nonempty forms are:

```
sparse  = group_selection, override_count, overrides...
range   = 3, group_selection, partition_byte_count, partition_bytes,
          override_count, overrides...
joint   = 4, joint_range_bytes
override = position_gap, cell_selection
```

A selection is 0 inherit, 1 inline delta, or 2 followed by a defined set ID.
Markers 3 and 4 are single bytes and occur only at the beginning of
their respective forms. Counts and positions are varints. Sorted positions and gaps follow
V3 2.15. After resolving the group selection, the range form replaces its
partition field with the decoded partition at each transform cell. Any sparse
override then applies to that cell's state. Plane plans and AC scales inherit
from the group and can still be overridden. Every transform cell resolves
independently. The 16×16 settings positions called
"tiles" in V3 are **transform cells** here. A spatial tile is the larger disk
layout unit of section 5.1. These forms are the V4 partition and plane-plan prefixes.

The range form uses the probability model, raster traversal, symbols,
neighbor classes and range arithmetic of V3 2.9.2. The coder and all contexts
start fresh for each AC group. An odd bottom-right singleton cell has
partition zero and consumes no bits. Every coded symbol must fit its cell's
available parents before sparse overrides. The range form requires
`Superblocks` and at least one nonzero map symbol.

The map uses strict termination. The encoder emits the lower endpoint of the
final interval with the existing five-byte carry flush, discards the leading
carry byte, and retains all remaining bytes including terminal zero bytes.
The decoder takes four initial bytes and one additional byte per
renormalization. It must consume exactly `partition_byte_count` bytes and
finish with `code = 0`. Missing bytes, unread bytes, an invalid symbol, or a
nonzero final code are Corrupt. The length must be between 4 and
`4 * cell_count + 4` inclusive. Range state never crosses an AC group
boundary. Group and spatial-tile index entries and publication order follow
the existing framing.

For a transformed parent, AC code 0 restores ordinary numeric AQ, or 64 when
AQ is absent. A positive code replaces that multiplier. It does not multiply
an already applied AQ value. Exact and keep decisions are evaluated first;
settings never turn bypassed parents into transformed parents. DC steps stay
unchanged. The a/64 multiply uses the existing operation order.

Examples, bytes excluding the enclosing length:

```
image settings: 00 01 01   # no sets; image delta mask=1, partition=16×16
uniform AC unit: 00       # settings_len=0; no tile selectors

group settings: 01 04 20 00
                │  │  │  └─ zero tile overrides
                │  │  └──── AC code 32 = 0.5
                │  └─────── delta mask bit 2
                └────────── inline group delta
AC prefix:      04 01 04 20 00  # settings_len=4, then those settings

range body:     03 00 04 7f ff f8 00 00
                # inherit group, one fully present cell with partition 1,
                # no sparse overrides (uniform would be smaller here)
```

### 3.1 Joint partition and 4×4 range form

The joint form requires the built-in image defaults and the SmallTransforms
capability. Each group starts a new range stream. Bits use the same 32-bit
range, 12-bit probabilities, adaptation by 1/32 and byte renormalization as
the partition range form. Every probability starts at 2048.

1. Read one bit with a fresh probability. A zero gives partition 0 for
   every cell. A one requires Superblocks and codes the partition symbols
   with the same model and cell raster traversal as the partition range
   form. At least one cell must then be merged. Every footprint must fit
   inside the group.
2. Continue the same range stream over present unmerged 8×8 parents in
   parent raster order. Read a bit under one of four probabilities indexed
   by `2 * (left_mask != 0) + (upper_mask != 0)`. Zero gives mask 0.
   Outside the group and in merged parents, neighboring masks are zero.
3. For a nonzero mask, read flags in color-plane order. The plane probability
   index is `8 * plane + 4 * left_flag + 2 * upper_flag + luma_flag`.
   The luma term is zero for plane 0 and otherwise this parent's plane 0
   flag. If the first two flags are zero, infer one for plane 2 and
   consume no bit for it. Each set flag gives plane plan 1. Other
   present planes use plan 0.

At least one plane flag must be set. AC multipliers inherit numeric AQ
throughout. The joint form has no group delta, override list or nested
stream length. Its one range endpoint consumes exactly the bytes after
marker 4 and leaves a zero decoder remainder. The stream has at least four
bytes and at most `4 * (cells + parents) + 5` bytes, using the whole group
geometry. Readers validate the map before delivering resolved settings.
Group and tile boundaries, model references and coefficient syntax follow
the same rules for all settings forms.

A one-parent group with an ordinary partition and only plane 0 using four
4×4 transforms has settings bytes `04 5f ff f8 00`.

## 4. One model definition and one model ID at use

Critical record **63** is a typed model definition, with the same payload
wherever it appears in DATA. It is a V4 allocation; it is not accepted in V3.
Definitions may occur before the first unit or between units. There is no
separate catalog encoding, first-use selector, local-ANS sentinel or reference
to a defining record ordinal.

```
plane_role       uvarint   0 DC, 1 AC, 2 alpha, 3 exact
model_id         uvarint   0 is this plane's root
lifetime         uvarint   0 payload, 1 next unit
target_unit      uvarint   only for lifetime 1
bank_id          uvarint   0 explicit; otherwise a declared immutable bank
definition_len   uvarint
definition       exactly definition_len bytes
```

Each active plane has exactly one root, lifetime 0, before the first main
unit. Subsequent model IDs strictly increase **within that plane**, with gaps
allowed. Root 0 cannot be redefined. One high-water ID per plane detects reuse
without a bitmap indexed by ID magnitude. Definitions are immutable. Numeric
models use ANS; AC uses the setup's coder. Role, coder and seed scope are
inferred from the plane, not redundantly repeated at each use.

An AC definition is the existing coefficient-table blob. A numeric definition
contains `present`, channel maps, `models_len, models`, and the optional head
record list in V3 section 2 order, with **lanes, stripe_rows and group_cols
removed**. `present` allows only palette bit 0 and head-record bit 1. Numeric
maps, predictions, table encodings and the existing nested-plane restrictions
are unchanged. Geometry, numeric precision and lane count come from setup.
Model-specific maps remain legal; this preserves the alternative mapped DC
heads exercised by the V3 prototype. No definition contains other model IDs.

For a bank-backed definition, its plane supplies the existing seed role
(DC, AC or alpha); exact has no bank-backed form in this version. Bank meaning
never depends on decoder software version. Unknown bank/coder is Unsupported;
wrong role, malformed body, geometry fields or trailing bytes are Corrupt.

Every unit names exactly one `model_id`, including zero for the root. Only
definitions physically preceding that unit can be used. A lifetime-1 definition
must target and be used by the immediately following main unit of the same role;
the next main record must have that role and target ID. It expires after that
unit, even if its ID is retained in an index. A later reference is Corrupt.
Payload-lifetime definitions may be reused throughout this DATA payload.

```
definition (AC, 0, payload)       root
definition (AC, 17, payload)     once, before use
AC unit 0: model_id=17           fresh entropy states
AC unit 1: model_id=0            fresh entropy states
AC unit 2: model_id=17           same immutable tables, fresh states
```

There are no forward references, chains, cross-payload references, predictor-row
inheritance or carried entropy states. An ANS AC unit carries restart 0 full or
1 compact after its model ID. Numeric units use the existing full restart;
Huffman has no restart field. No redundant numeric restart selector is stored.

## 5. One authority for DC geometry and unit identity

`coverage` begins with a form:

- 0: one positive uniform span length, counted in AC stripes. Repeat within
  each spatial tile's stripe range, clipping its final span. Apply it to every
  column group. No uniform span crosses a spatial tile-row boundary.
- 1: list count 1 or NG, then each list's span count and positive coverage
  counts. Each list sums exactly to the actual AC stripe count.

There is no nested DC stripe height to reconcile with this declaration. Derive
the maximum DC rectangle from the admitted counts. Numeric tables cannot change
geometry. Counts must fit the AC geometry and enclosing bytes before allocation.

```
AC stripe:    0    1    2    3    4    5
DC coverage: [1]  [------ 3 ------]  [-- 2 --]
DC start:     D0   D1                 D2
```

Within each spatial tile traverse its AC stripes, then its column groups.
Emit DC when its span starts,
then alpha when present, AC, then each exact stripe whose first block belongs
to that AC group. Model definitions may
precede any main unit. Existing main record kinds retain their roles: 51 DC,
53 alpha, 55 AC and 57 exact. Standalone numeric/Quick uses kind 59. Each main body starts with its **plane-local unit ID**:

- AC and alpha: `stripe * NG + group`.
- DC: `span_start_stripe * NG + group`.
- Exact: packed-stripe ordinal within the current spatial tile; its index
  identity also includes the spatial tile ID.

Walking decoders check this identity against geometry. Indexed decoders check
it when fetching the unit. There is no optional ordinal capability or global
main-record ordinal affected by inserted model definitions.

An AC body is `unit_id, settings_len, settings, model_id`, then ANS restart
when applicable and the existing entropy bytes. Numeric DC/alpha bodies are
`unit_id, model_id, existing numeric entropy bytes`. Exact has the same prefix
before its existing packed-stripe body. Counts and packing follow setup.

### 5.1 Spatial tiles and physical order

Spatial tiles contain coding groups; they do not combine their entropy or
predictor states and do not reduce the decoder to one work item per tile.
Let `NG` be group columns, `NS` AC stripes, `TX=ceil(NG/tile_cols)` and
`TY=ceil(NS/tile_rows)`. A tile at `(x,y)` has stable ID `y*TX+x`. AC group
IDs remain `stripe*NG+group` regardless of physical tile order. All arithmetic
is checked before allocation; no permutation is sized by an ID.

Order 0 visits tile coordinates row-major. Order 1 sorts their interleaved
coordinate bits (x at even positions, y at odd positions), omitting coordinates
outside the rectangular tile grid. Implementations must not enumerate the
padded square to find a tile on a skinny grid. The Rust
[rank/select implementation](imij/src/v4/layout.rs) visits at most 32 levels.
Inside each tile the coding groups are row-major. This can differ from global
group raster order even under tile order 0.

Critical DATA record **65** begins a tile; critical record **67** ends it.
These IDs are V4-only. Begin contains `tile_id`, followed, only when the exact
role exists, by a length-delimited exact plan: one count per group in the tile,
in that tile's group order. There are no serialized stripe counts or compressed
stripe lengths in this plan. Packed
width is `8*packed_block_width`; packed height is
`8*ceil(sum(counts)/packed_block_width)`; stripe count is
`ceil(packed_height/exact_rows)`. Empty exact content has no stripes. Admit
counts, extents and serialized lengths before allocation.

Derive stripe ownership/count from this geometry. Each kind-57 object frames
exactly one packed stripe and carries its stripe ID and model ID. Its object
length bounds its entropy bytes; the common directory additionally provides
its complete record extent for indexed reads. Requiring future compressed
stripe lengths at tile begin would duplicate those boundaries and prevent a
forward writer from publishing the tile before encoding its final exact stripe.

End contains `tile_id, bytes_before_end, child_object_count`, then the aggregate
tile digest in integrity mode 2. Byte count starts at the begin record's first
byte and includes all bytes before end, including child integrity trailers.
Child count excludes begin/end and includes ignorable child objects.
Every object between a tile's begin and end belongs to that
one contiguous tile extent. A tile index entry covers the complete extent,
including both markers, so one range read obtains all its encoded groups.

An opening tile marker cannot require the final encoded tile byte length:
a forward-only writer must be able to publish a completed group before later
groups arrive. The closing marker and final directory establish that length.
Reader delivery before final structural validation is provisional. Seekable
writers may additionally patch an admitted front-directory reservation.

DC coverage must stop at spatial tile-row boundaries. Packed exact pixels may
be shared among groups inside a tile but cannot require a pixel payload in
another tile. A one-tile image retains image-wide DC/exact sharing. Immutable
model definitions remain separately indexed dependencies and must precede use;
they never carry another group's pixels or entropy states.

A raster supplier can use explicit caller-owned tile-band reorder scratch.
The codec must not hide a retained full-image raster. A spatial tile is an I/O
coalescing boundary, not one decoder job or a group-completion barrier.
Random-access readers may fetch the full tile once and enqueue its groups
independently, including while another tile is fetched. A feed reader may
publish a complete group before the tile ends; structural completion and an
aggregate tile digest remain pending until close. Shared model definitions
can require separate indexed reads when not already available. Smaller-group
fetches remain subject to the selected directory-validation contract.

### 5.2 Work admission

Dimensions and counts must bound entropy output before expansion. Runs exceeding
remaining samples/coefficients, arithmetic overflow and nonminimal integers
are Corrupt; host capacity or caller-budget denial is TooLarge. Charge actual
model/table expansion, metadata expansion, record/index visits and integrity
work as well as reconstructed samples. A crop's budget includes its complete
DC/exact/model dependency closure and concurrently retained state, not only its
returned pixels. New IDs are keys, never allocation sizes.

No file-level speed hint overrides admission. Cooperative cancellation and
implementation accounting provide operational limits; the wire makes no
hardware-independent elapsed-time promise. Large canvases with bounded requested
work remain valid; implementations may deny them under explicit caller limits.

## 6. One index schema, including model definitions

V4 has one directory body and one common placement prefix, immediately after
immutable setup. All values in this prefix are canonical uvarints:

| Placement | Following fields |
|---|---|
| 0 none | No directory or reservation. |
| 1 tail | Directory is the final `uIDX` chunk. |
| 2 front | `capacity`, then exactly `capacity` reserved bytes containing `index_len`, `index_body`, then zero padding. |

None and tail each cost one byte. Front capacity includes the encoded
`index_len` integer, body and padding, and must be positive. The index body is
identical for front/tail placement. No model-head record, fixed-slot entry width
or legacy reservation state participates. An unknown placement is Unsupported
before pixels. Capacity, active length, input/work and actual allocation are
admitted before use. Integers remain minimal even when a growing index length
needs another byte inside its slot.

A front slot with index_len zero is an unfinished seekable reservation, not a
validated finalized index. Its object-stream start is already determined by
capacity; the writer patches the final minimal length/body/zero padding within
that same extent. Final completion requires a nonempty checked directory. A
front index that cannot fit its declared reservation fails finalization; it is
not silently discarded. A forward-only writer selects tail and spools entries
to caller-owned scratch. Completed units never wait for the final directory.

A payload has at most one directory. None forbids a directory chunk; tail
requires one at the actual file end with the V3 locator/chunk validation rules;
front forbids a trailing directory. Readers never combine competing indexes.
Front placement preserves sparse access for embedded/DATA-only planes and
containers whose footer occupies the end. Numeric nested-plane definitions
carry no placement/index of their own.

For every open DATA chunk, the end marker of the last
geometry-declared tile ends DATA. A forward reader can therefore return to
outer chunk framing without reading ahead for another object. No objects may
follow that marker inside open DATA. A present directory must end at that same
marker. Bounded DATA uses its checked declared/indexed extent, including any
permitted ignorable objects after its last tile. Completing the last group does not finalize its tile
or the image: trailing integrity and metadata still apply.

The index has `entry_count`, then entries in increasing physical offset order:

```
kind             uvarint   0 main unit, 1 payload-lifetime model,
                          2 tile begin, 3 tile end, 4 ignorable object,
                          5 next-main model
plane_role       uvarint   0..3; zero for tile/ignorable objects
id               uvarint   unit/model/tile ID; zero-based global ordinal
                          among ignorable objects
record_len       uvarint   complete framed length, including integrity trailer
```

Both placements append `objects_len:u64` after entries. It counts only the
framed object stream, excluding setup and placement/reservation. The trailing
chunk then appends the existing `chunk_len:u64` and `uIDX` end-locator tag;
front index_body has no locator or padding. This objects_len is deliberately
not V3's whole-DATA data_len. The actual DATA extent must independently agree
with its setup/placement plus this object extent.
Offsets are prefix sums from the first object after setup/placement/reservation.
Entries cover every object exactly once, including tile markers and ignorable
objects; there are no unaccounted byte gaps. Count,
extent, overlap, duplicate keys and expected geometry are checked before use.
A fetched record's kind, role, ID and length must agree with its entry.
The existing DATA extent/chunk-locator validation remains required: a matching
tail tag alone is not proof of an index. Begin/end entries determine each
contiguous tile extent. Unit keys include their tile ID; model keys remain
`(model, plane_role, model_id)`. Exact stripe IDs are local to their tile.

The directory is authoritative for indexed boundaries and identity. A forward
reader can walk framed objects before the tail arrives, but must reconcile its
complete observed entry stream before validated file completion. Caller-owned
scratch is allowed; no count-sized in-memory observation vector is required.

Model entry kinds 1 and 5 share the same `(plane_role, model_id)` namespace;
changing lifetime never permits ID reuse. Their codes each occupy one byte,
so the distinction adds no field or byte to an entry. Kind 5 binds to the
immediately following main entry, across intervening definitions, ignorable
objects and tile markers. Only one such binding may be pending globally; the
following main must have the definition's role. Its encoded model selector
must choose that model. A fetched definition's lifetime and target ID must
match its directory kind and derived next-main identity. Root 0 always uses
payload lifetime and precedes every main. A definition must have a later main
before image completion.

This metadata lets a sparse reader locate and enforce a next-main binding
without reading unrelated definition headers or prior unit prefixes/entropy.
It does not prove unfetched definition bodies agree with the directory; full
physical reconciliation retains that separate obligation. Unreleased V4
prototypes that labelled transient definitions as kind 1 must be regenerated.

An indexed query validates the complete directory structure, identity and tile
schedule, then the prefixes/integrity of fetched objects and their dependencies.
This is **fetched-object validation**, not validation of unread bodies. Prefix
sums alone do not establish that unread physical prefixes match the directory.
Full structural validation additionally reconciles every physical prefix; full
pixel validation decodes all required entropy. APIs expose that scope. No
V2/V3 hint-validation contract is redefined.

An ROI can locate `(model, AC, 17)` directly. It reads the definition record,
not an earlier AC unit prefix or entropy. It also verifies the definition
precedes the dependent unit and checks transient target/lifetime rules.
Checksum coverage can require additional encoded bytes; that does not make
the earlier entropy a decode dependency.

Numeric-only lossless DATA retains its V3 head and stripe arithmetic. Its main
records use role 0 and stripe-major plane-local unit IDs; its V4 index uses
this same schema and common placement. Legacy head records 10, 12 and 37
are invalid; no index control is hidden inside the numeric model head.
A standalone lossless main body is `unit_id` followed by
the existing stripe bytes; its head supplies the fixed root model. This
proposal does not introduce standalone lossless local
model switching or change Quick's algorithms.

### 6.1 Object and spatial-tile integrity

Modes 1 and 2 append exactly 16 XXH3-128 bytes to every framed model, unit,
tile marker and ignorable object. Record length includes the trailer; the hash
covers the encoded tag/length and body, excluding its own trailer. Bytes use
the canonical big-endian XXH3-128 digest representation
(`XXH128_canonicalFromHash`). Mode 0 adds none.

Object hash input is `IMI/v4/object`, a zero byte, the 16-byte setup context,
then the exact encoded prefix/body. The context is XXH3-128 of `IMI/v4/setup`,
a zero byte, and the canonical image interpretation/coding setup. Mutable
front reservations, directory offsets, locators and padding are excluded;
patching them cannot invalidate previously emitted object digests. All routes
use the same production context serializer.

The canonical stored-sample interpretation prefix consists of uvarints in this
order: width, height, coding (0 numeric/Quick, 1 lossy), channel code, sample
code, CICP primaries, transfer, matrix, full-range (0/1), alpha interpretation,
and four effective significant-bit depths in memory-channel order (unused
slots zero). Then lossy coding alone appends color code 0 XYB or 1 YCoCg.
Append the immutable setup byte length as a uvarint and its bytes. Effective
depths normalize an absent/full-width declaration to the same storage width.
The domain-separated setup hash covers that complete prefix and setup. Container
metadata that does not affect stored-sample reconstruction, such as orientation
or an ICC profile, is outside this object context and retains its separate
container-integrity policy.

Mode 2 additionally hashes each tile's bytes from begin through its final child,
including their object digests. The input prefix is `IMI/v4/tile`, a zero byte
and the setup context; append the canonical end fields
`tile_id, bytes_before_end, child_object_count` before finalizing. Store that
aggregate in the end body before the end object's own digest. The end object
is not recursively included in its aggregate.

Both scopes can be computed as groups are published; no upfront checksum list
or final tile byte length is required. Verified output may buffer/spool one
admitted encoded object until its trailer arrives. Earlier rows are provisional
until their required dependencies/scope validate. A tile digest alone cannot
verify a crop without the other tile bytes; local object checks remain available.
Hashing and integrity bytes consume request budgets. XXH3 is corruption detection,
not authentication or a substitute for framing validation. Optional canonical
decoded-group digests are a distinct, separately declared scope.

### 6.2 Counted scoped checks

The immutable setup may end in the following suffix, after the complete numeric
head or lossy parameter-record section. Absence consumes **zero bytes** and
means no scoped checks. A present suffix must enable at least one scope; an
explicit zero flag in this setup tail is noncanonical and Corrupt.

```
scopes          uvarint  bits 0 group pixels, 1 tile pixels, 2 encoded objects
for each enabled scope in bit order:
    check_count uvarint  positive
    repeat check_count:
        suite_id        uvarint
        result_bytes    uvarint  positive, fixed for this descriptor
        parameter_bytes uvarint
        parameters      exactly parameter_bytes bytes
```

Other scope bits are Unsupported. Descriptors strictly increase by
`(suite_id, parameters)` using lexicographic byte order; duplicates are Corrupt.
Each descriptor is declared once per image. Each protected object stores only
its results in declaration order, with no repeated IDs, counts or lengths.
Aggregate counts, parameter bytes and result widths are admitted before model
retention or pixel allocation. The production default envelope limits are 1,024
descriptors, 128 KiB parameter bytes and 128 KiB result bytes across all scopes;
callers may use tighter envelope limits. IDs do not size allocations.

| Suite | Meaning | Result bytes | Parameters |
|---|---|---|---|
| 0 | XXH3-64, unseeded/default secret, canonical big-endian (`XXH64_canonicalFromHash`) | 8 | empty |
| 1 | XXH3-128, unseeded/default secret, canonical big-endian (`XXH128_canonicalFromHash`) | 16 | empty |
| 2 | Unkeyed BLAKE3-256, in output order | 32 | empty |
| 3 | Reserved for keyed BLAKE3 MAC | 32 | opaque |
| 4 | Reserved for Ed25519 signature | 64 | opaque |
| 5 | Unkeyed BLAKE3 XOF from output byte zero | 32, 64 or 128 | empty |

The suite IDs are separate from the [image hash registry](SPEC.md#142-digest-algorithms).
Verify supported suites and check framing and bounds for every suite.
Reserved and unknown suites never report verification. A complete integrity
validator must verify every declared result and reject a suite it cannot
verify. Ordinary decoders may decode with opaque unverified checks.
A writer needs an implementation to generate a result. Suites 3 and 4 still
require exact preimages, canonical public parameters, a trusted-key policy
and independent test vectors before writers can emit them.

**Pixel preimages.** Group and tile lists independently select any built-in
suites, including both. Hash the exact concatenation:

```
"IMI/v4/pixel-group\0" or "IMI/v4/pixel-tile\0"    ASCII domain, final NUL
image_ordinal, logical_id, x, y, width,
channel_code, sample_storage_code                  canonical uvarints
visible native sample bits                        raster rows, little endian
actual_height, visible_byte_count                  canonical uvarints
```

Each standalone or nested image uses local image ordinal 0. `x,y` are the
logical image coordinates; IDs are geometry-derived group/tile IDs. Pixel bits
are final reconstruction, after reference/exact/alpha assembly, including all
stored channels. Float NaNs, signed zero and infinities are hashed as bits;
there is no float load, normalization, color conversion or stride padding.
Height and byte count close the preimage, permitting a writer to discover
height. Exact visible rows must be supplied, once, in raster order.

A numeric group appends its group results after kind-59 stripe entropy. A lossy
group appends them after kind-55 AC entropy; the DC/alpha/exact records do not
carry duplicate final-color results. Tile results follow the existing optional
encoded-tile aggregate in kind 67, before encoded-object results and the legacy
object trailer. A tile pixel digest is its **direct native raster**, not an
aggregate of group hashes. Group boundaries, scheduling and physical tile order
do not determine raster traversal.

**Encoded-object preimages.** Every framed object, including begin/end markers,
definitions and ancillary objects, appends its encoded results before its legacy
object trailer. Each built-in encoded check hashes:

```
"IMI/v4/encoded-check\0" || suite_setup_context ||
canonical kind/length prefix || body || applicable pixel results
```

The prefix length includes all results and the legacy trailer. The check's own
encoded results and legacy trailer are excluded. Existing object/tile XXH3-128
modes retain their grammar: their encoded-byte preimages include the newly
inserted result bytes. For suites 0 and 1, `suite_setup_context` is the
section-6.1 16-byte context. For suites 2 and 5 it is the first 32 bytes of
unkeyed BLAKE3 over ASCII `IMI/v4/setup-blake3\0` followed by the canonical
immutable image/coding declaration used in section 6.1. A trusted expected
value is required to use an unkeyed digest as an authenticity check.
Directory record lengths include every result byte and trailer.

Readers can select group checks, tile checks or both. Disabled scopes retain
framing/bounds validation and do not establish pixel integrity. A selected group
is verified after full group reconstruction even for a cropped ROI. A tile can
be verified only when its complete visible raster is available; partial tiles
remain unverified. Unread groups/tiles have no pixel-validation claim. No extra
range request or unrelated pixel reconstruction is required merely to read an
ROI. Sequential rows may be delivered provisionally before tile/file close;
a later failed result prevents successful completion. These checks do not
replace outer `cSUM` or whole-image `pSUM` v1.

## 7. Decoder structure and resource contract

Each version parser produces the same checked descriptions: image setup,
numeric interpretations, immutable model handles, and group work. Before a
group's entropy loop, resolve its rectangle, partition/plane plans, quantizer
codes and model handles once. Whole-image, row/feed and ROI drivers use that
description. A live reader does this as each group arrives, not by constructing
an image-wide decoded plan or waiting for the tail index.

Admit serialized bytes, counts, decoded model tables, retained definitions,
current work and output before allocation. A payload-lifetime definition may
be kept compressed and expanded lazily within the same cumulative budget.
Expiring a transient permits reclamation; it never permits ID reuse. Sparse
IDs are map keys. Model sharing never authorizes unbounded retained memory.

## 8. Pre-freeze removals and potential post-freeze extensions

Before freeze, the following pre-release representations were removed outright
(V4 is the sole wire format; `imij::upgrade_image` and `imij_set::upgrade` are
removed):

- **V2/V3 framing and compatibility adapters:** header versions `!= 4` return
  `Unsupported`; V3 syntax feature bits `26..=31` remain reserved and required
  zero in V4.
- **Pre-freeze Block2D lossless filter** (formerly Zstd kind 8 and Fast-LZ
  filter ID 18): removed before freeze; active IDs compacted with no gaps
  (Tag 1 Zstd kinds `0..=10`, Tag 2 Fast-LZ filter IDs `0..=22` including `22`
  `Span8Skip` sequential span/row repeat); unassigned IDs (`>= 11`, `>= 23`)
  are rejected fail-closed as corrupt.
- **Native JPEG/component experiment (former feature bit 18):** dropped from
  the V4 pre-freeze format; bit 18 is unassigned.

**Potential post-freeze extension — native component images:** Native component
images (subsampled YCbCr, independent component grids, and explicit chroma
siting) are not part of the frozen V4 wire format and may be proposed as a
post-freeze extension gated by a newly assigned feature bit if adopted later.

## 9. PR89 and PR90 scope

Audited heads: PR89 `98013cd7da7954b1a2224d1a5b4c6b2c3aa7d293`, PR90
`95114ae374c73ca2e5d8b20fca21a9d03b56c691`. Branches and bases are preserved.

**PR89 has no new wire requirement.** Its uniform AC control writes existing
image-level channel/DC fields with exact compensation checks. V4 retains
those quantizer values and operation order. The finite-grid callback search,
public API and metric choice remain encoder work, not a decoder feature.
The selected uniform helper is already on main; the bounded search module is not.
For its image-wide factor `a`, multiply each channel multiplier by `a` and
divide its DC multiplier by `a`. Admit the request only when the compensated
DC codes are exact integers 1..255, all existing step bounds hold, DC step
bits are unchanged and every AC step equals the original multiplied by `a`
in the specified f32 order. Refuse unrepresentable compensation; do not clamp
or round it. V4 stores the resulting ordinary quantizer values, not `a`.


**V4 subsumes PR90's wire purpose.** Keep its image quantizer fields, use an
empty image AC delta, and translate its per-unit byte as follows:

| PR90 byte | Group settings AC field |
|---|---|
| 0 (inherit) | Omit the field; ordinary AQ is neutral because PR90 excludes AQ. |
| 16 (0.25) | Explicit code 16. |
| 32 (0.5) | Explicit code 32. |
| 128 (2) | Explicit code 128. |

Apply the multiplier in the existing a/64 operation order relative to the
already resolved image quantizer. Do not fold it into the image multiplier:
changing floating-point evaluation order is not an exact migration. PR90's
factor 4 is not represented by rounding to 255/64; that remains disallowed.
With a nonneutral image settings delta, byte 0 must inherit that same intended
state explicitly; importers must not accidentally multiply two scoped settings.

No separate per-group AC record or decoder algorithm is needed. V4 does not
implement PR90's greedy quality-constrained unit search, establish a quality
win, or supersede its retained mixed/cross-metric observations. Those are
separate encoder integration and evaluation questions. Neither PR is closed
or merged by this specification change.

## 10. Finite implementation acceptance

The specification and structural audit preceded production implementation.
PR92's completed implementation is qualified against these finite gates:

1. Implement setup/definitions/unit parsing and writing, preserving separate
   V2/V3 compatibility adapters and their existing positive/negative fixtures.
2. Require exact coefficients and pixels across whole, row/feed, ROI and
   1/2/4/8-thread paths for both AC coders, native depths, strides, alpha,
   merges, small/alternate layouts and exact blocks. Check explicit model IDs,
   transient expiry, DC spans and malformed/admission cases.
3. Migrate a bounded witness set from V3 and PR90 with exact sample comparison;
   deny earlier entropy reads during direct indexed model lookup. Test indexed
   and unindexed output and unit delivery before the final index arrives.
4. Check setup/unit/index byte counts on those witnesses. No new population
   quality or timing campaign is required for unchanged arithmetic. New rate
   or speed claims require their own measurements.

Implemented runtime includes lossy setup/models, all four unit roles and
shared pixel reconstruction, ordinary serial/threaded slice and complete-input
row entry points, numeric/lossy caller-fed rows, and single-image encoded-domain
migration, recursive containers/planes, ordinary default output, bounded lossy
and numeric writers, and indexed/unindexed ROI. Current browser HTTP and Atlas
checks also pass. Full public-consumer regression, the explorer/site package and
current platform gates are recorded with source identities in the implementation
coverage, including the unavailable Windows release gate. The
existing [V3 receipts](docs/archive/WIRE_DEFAULTS.md#qualification-receipts-2026-11-12)
remain useful evidence for shared algorithms, not evidence of V4 completion.


## 11. Executable decoder audit, 2026-11-12

The [complexity scorecard](docs/DECODER_COMPLEXITY_METRICS.md) quantifies the structural
subset and reviewed joint constraints. It does not assign absent V4 kernels
zero complexity or infer speed/size from parser counts.

[The unoptimized Python structural decoder and pixel pseudocode](tools/v4-decoder/README.md)
exercise the proposed control grammar without implementing entropy/transform
kernels. Synthetic model/entropy bodies are opaque, not valid codec streams.
Its 15 checks establish structural cases and counterexamples, not V4 pixels.

- **Exact packing was underspecified.** The imported packed-stripe length list
  needs the exact image's stripe height, removed from the old numeric head.
  Four blocks packed two per row have height 16: heights 8 and 16 require
  different numbers of length entries. The exact descriptor must state one
  packing geometry, or exact storage must become unit-local. That wire choice
  is now resolved by the exact descriptor's `packed_block_width`/`exact_rows`
  and tile-local plans above. The historical Python subset still raises
  `SpecGap`; it is not a decoder for those newer exact-plane declarations.
  Historical evidence already exists: the [2026-10-11 unit-local study](benchmarks/exact_blocks_per_unit_2026-10-11/README.md)
  rejected that shared-model prototype on measured size/speed tradeoffs.
  Its raw tables were rechecked on 2026-11-12; it is not a V4 measurement.
- **Indexed definitions need a framing proof.** Matching the selected record's
  apparent type/role/ID/extent does not show that it is an actual DATA record
  boundary or that another definition is not hidden in an unverified gap.
  The safe structural reference walks all record headers and lengths, checks
  model sequencing, then binds the entry to an observed definition boundary.
  It skips unrelated entropy decoding. A sparse implementation needs an
  equivalent proof to claim complete physical framing. Section 6 now makes
  the directory authoritative and distinguishes fetched-object validation
  from full structural completion; sparse access does not claim unread
  physical-prefix validity.
- **Transient adjacency is global.** At most one transient definition can be
  pending. Two plane-local transients cannot be batched before a group's first
  main record. The target identity is already supplied by the schedule;
  removing the repeated target field is a possible, unadopted simplification.
- **Resolution is staged.** Resolve structural declarations first; after DC
  decoding resolve effective AQ/exact/keep and validate their merge/plane-plan
  interactions, then decode/reconstruct AC. Section 7's pre-entropy resolution
  refers to this pre-AC stage, not a check that can finish before numeric DC.

The audit also stops on nonempty extension lists and side records: the former
is an implementation limit while its whitelist is inherited across documents;
the latter needs an explicit V4 placement table now that definitions may occur
between main units. These limits are not silently treated as successful decode.
No production codec, wire choice, pixel fixture or performance claim changes
in this audit. The existing V3 receipts are unchanged.

## 12. V4 Lossless Filter-Group Coders: Zstd Groups (Tag 1) and Fast-LZ Groups (Tag 2)

This section specifies the two byte-filtered lossless group coders added to V4
standalone numeric payloads: **Tag 1 Zstd filter groups** (features 34–35) and
**Tag 2 Fast-LZ groups** (feature 36). Tag 0 (`adaptive_models`, feature 33,
head presence bit 7) is specified separately under section 2.1. Shared
registries (header feature mask in [SPEC §0.1](SPEC.md#01-features) and
numeric setup framing in section 2.1) remain coordinated across all three tags.

All byte and multi-byte sample arithmetic in this section is unsigned wrapping
modulo $2^8$, $2^{16}$, $2^{32}$, or $2^{64}$ unless explicitly stated
otherwise. Multi-byte stored samples use canonical little-endian byte order on
the wire and in pixel hash preimages; floating-point samples (`F16`, `F32`,
`F64`) are preserved bit-for-bit (including `-0.0`, subnormals, `±Inf`, and all
NaN payloads) with zero float loads, conversions, or canonicalization.

### 12.1 Setup, Feature Declarations, and Group Framing (Tags 1 and 2)

#### Outer feature declarations and presence bits

In header version 4 lossless payloads (`coding == 0`), the standalone numeric
head extends the V3 presence `uvarint` ([SPEC §2](SPEC.md#2-data-chunk)) with
the following bits for Tags 1 and 2 (bit numbers start at 0):

| Presence bit | Mask | Name | Required outer feature | Meaning |
|---|---|---|---|---|
| 5 | `0x20` | `H_ZSTD_GROUPS` | 34 (`zstd_groups`) | Enables Tag 1 Zstd filter groups. Adds no head field of its own. |
| 6 | `0x40` | `H_ZSTD_DICT` | 35 (`zstd_dict`) | Appends a shared Zstd context blob to setup. Requires bit 5 (`H_ZSTD_GROUPS`). Does not add a coder tag. |
| 8 | `0x100` | `H_FAST_LZ` | 36 (`fast_lz`) | Enables Tag 2 Fast-LZ groups. Adds no head field of its own. |

Presence bit 7 (`0x80`, `H_ADAPTIVE_MODELS`, feature 33) belongs to Tag 0.
Presence bit 2 (`0x04`) is unallocated in standalone V4 setup; presence bit 9
(`0x200`) and higher bits are unallocated (`Unsupported`). Setting any of bits
5–8 in a V2 or V3 header is `Unsupported`. Setting any presence bit above bit 1
in a geometry-free nested numeric definition (section 4, lossy DC/alpha/exact)
is `Unsupported`.

The following setup rules are normative:

1. **Feature gating.** Enabling bit 5, 6, or 8 without its corresponding outer
   header feature declaration (34, 35, or 36) is `Corrupt`. Declaring a feature
   in the outer header without setting its presence bit is permitted and does
   not enable the coder, alter setup fields, or add a group tag byte.
2. **Dictionary dependency.** Setting bit 6 (`H_ZSTD_DICT`) with bit 5
   (`H_ZSTD_GROUPS`) clear is `Corrupt`.
3. **Standalone independence.** Setting bit 5 or bit 8 with `H_QUICK_BITS`
   (bit 4) or in a nested payload is `Corrupt`.
4. **Format admission at setup.**
   - Both bit 5 (`H_ZSTD_GROUPS`) and bit 8 (`H_FAST_LZ`) admit the unified
     geometry domain `CH_ALL × S_FAST_LZ`:
     - `CH_ALL` = `{Gray, GrayAlpha, Rgb, Rgba, Cmyk, Oklab, OklabAlpha, Scalar, Perceptual, PerceptualAlpha}` (all 10 channel layouts).
     - `S_FAST_LZ` = `{U8, U16, F16}` in baseline builds; all 11 sample types
       `{U8, U16, F16, I8, I16, U32, I32, F32, U64, I64, F64}` in builds with
       `samples_32` (`extended`).
     - Any format outside the compiled domain is `Corrupt` (or `Unsupported`
       when rejected earlier by outer sample/feature admission).
   - Individual Tag 1 kinds and Tag 2 filters gate strictly on pixel **geometry**
     (channel count `ch`, sample byte width `sb`, alpha presence `has_alpha`,
     and `bpp = ch * sb`) rather than arbitrary color-space exceptions:

| Geometry class | Channel / sample set | Tag 1 Zstd kinds | Tag 2 Fast-LZ filters |
|---|---|---|---|
| `CH_ALL × S_FAST_LZ` | All 10 channels × all compiled samples | `15` (`GenericSplit`), `11` (`TempSub`, inter) | `0` (`RAW`), `23` (`TEMP_SUB`, inter) |
| `CH_ALL × S_NARROW` | All 10 channels × `1B`/`2B` samples | `10` (`S_2B`), `15` | `18` (`PLANAR_PLAIN`) |
| `CH_ALL × S_WIDE` | All 10 channels × `32`/`64`-bit (`extended`) | `15`, `11` (inter) | `13` (`ORDERED_WIDE`), `14` (`PLANAR_WIDE`) |
| `CH_1 × S_1B` / `S_2B` | `{Gray, Scalar}` × `1B` / `2B` | `8` (`S_1B`), `10` (`S_2B`) | `3, 9` (`S_1B`), `6, 12` (`S_2B`) |
| `CH_3 × S_1B` / `S_2B` | `{Rgb, Oklab, Perceptual}` × `1B` / `2B` | `0..=7` (`S_1B`), `10` (`S_2B`) | `1, 7, 17` (`S_1B`), `4, 10` (`S_2B`) |
| `CH_4 × S_1B` / `S_2B` | `{Rgba, Cmyk, OklabAlpha, PerceptualAlpha}` × `1B` / `2B` | `9/1..=3` (`S_1B`), `10` (`S_2B`) | `2, 8` (`S_1B`), `5, 11` (`S_2B`) |
| `CH_4_ALPHA × U8` | `{Rgba, OklabAlpha, PerceptualAlpha}` × `U8` | `9/0` (`OpaqueRgb`) | `20` (`ZSTD_OPAQUE_RGBA_RGB`) |
| `CH_3_4 × S_1B` | 3- or 4-channel × `{U8[, I8]}` | `12` (`TempSubSgPlanar`, inter) | `15, 16, 21`, `24` (inter) |
| `CH_MULTI × S_1B` | `ch >= 2` × `{U8[, I8]}` | `15` (`flags = 1`) | `19` (`ZSTD_RAW_PLANES`) |
| `bpp ∈ {1, 2, 3, 4}` | Any `(ch, sample)` with `ch * sb <= 4` | `13, 14` (`TempSpan8*`, inter) | `22` (`SPAN8_SKIP`), `25, 26` (`TempSpan8*`, inter) |
5. **Interaction with `H_QUICK` (bit 3).**
   - When `H_QUICK == 1` and (`H_ZSTD_GROUPS == 1` or `H_FAST_LZ == 1`): Tag 0
     is removed from the enabled coder set; `Feature::QuickPixels` (feature 22)
     is **not** required; the head omits baseline channel maps, `models_len`,
     and baseline rANS models; `lanes` MUST equal `1` (`Corrupt` otherwise);
     `H_PALETTE` (bit 0) and seed banks are `Corrupt`.
   - When `H_QUICK == 0`: Tag 0 remains enabled alongside Tag 1 and/or Tag 2;
     `lanes ∈ 1..=16`; baseline maps, models, and head records retain their
     normal V3/section-2.1 grammar and govern Tag 0 groups only. Tag 1 and
     Tag 2 groups always reconstruct native stored samples directly from the
     outer image header's `channels` and `sample` declarations and ignore
     baseline channel maps.
6. **Setup tail order.** Immediately after the V3 head through its optional
   head records (bit 1), append present setup fields in strict order:
   1. If bit 7 (`H_ADAPTIVE_MODELS`) is set: Tag 0 adaptive model table.
   2. If bit 6 (`H_ZSTD_DICT`) is set: `context_len: uvarint`
      (`1 <= context_len <= 65,552`) followed by `context[context_len]`
      (section 12.2.2).
   3. Optional section 6.2 `scoped_checks` suffix.
   Any truncated field, out-of-range length, or trailing bytes inside or after
   these fields is `Corrupt`.
7. **Coding profiles.** `CodingProfile::ExactNumeric` and
   `CodingProfile::Complete` admit all lossless Tag 1 and Tag 2 images.
   `CodingProfile::NarrowStill` admits lossless Tag 1 and Tag 2 images whose
   format is in `{Gray, GrayAlpha, Rgb, Rgba} × {U8, U16, F16}` and refuses
   other formats as `Unsupported`. `CodingProfile::Fixed8x8Photo` refuses all
   lossless images as `Unsupported`.

#### Group framing and coder tag dispatch

Each kind-59 main object body in a V4 standalone numeric payload is:

```text
unit_body := unit_id: uvarint, coder_payload: bytes[...], group_pixel_checks: bytes[fixed]
```

Strip any declared `GroupPixels` check suffix (section 6.2) before parsing
`coder_payload`. Encoded-object check results and object integrity trailers sit
outside `unit_body`. `unit_id` MUST agree with the tile's group schedule; the
clipped group rectangle `(x, y, w, h)` is derived solely from `unit_id` and
setup geometry (`stripe_rows`, `group_cols`, image `width`, `height`).

Reference-group reconstruction (`inter == true`, from a dependent animation
frame with `F_PREVIOUS` set) is admitted for Tag 1 (`H_ZSTD_GROUPS`) and Tag 2
(`H_FAST_LZ`), including hybrid setups combining Tag 0 baseline / `NSum` with
Tag 1 or Tag 2. Tag 0 adaptive models that do not support inter reconstruction
(`ClusteredRes`, `Nctx`) MUST still be rejected as `Unsupported` when
`inter == true`.

When `inter == true`, caller output storage already holds the previous frame's
reconstructed pixels for the clipped group rectangle `(x, y, w, h)` before the
group decoder runs:

- Intra-capable kinds/filters (Tag 1 kinds `0..=10, 15`, Tag 2 filters `0..=22`)
  overwrite every pixel of `(x, y, w, h)` unconditionally without reading the
  reference.
- Inter-only kinds/filters (Tag 1 kinds `11..=14`, Tag 2 filters `23..=26`)
  reconstruct `(x, y, w, h)` in place against the previous frame's pixels
  already in `output` (leaving untouched bytes intact and adding wrapping
  deltas directly onto `output`). If any inter-only kind or filter appears when
  `inter == false`, the decoder MUST reject the group as `Corrupt`.

Let `coder_count = (!H_QUICK) as u8 + H_ZSTD_GROUPS as u8 + H_FAST_LZ as u8`.
(`H_ZSTD_DICT` does not change `coder_count`.)

- **Single coder (`coder_count == 1`):** No coder-tag byte is present.
  `coder_payload` begins immediately with the sole enabled coder's bytes.
- **Multi-coder (`coder_count >= 2`):** `coder_payload` begins with exactly one
  `coder_tag: u8` byte, followed by that coder's bytes, even if every group in
  a tile or image selects the same coder:

| `coder_tag` | Selected coder | Admitted when |
|---|---|---|
| `0` | Baseline V4 numeric / Adaptive rANS | `H_QUICK == 0` |
| `1` | Tag 1 Zstd filter group (section 12.2) | `H_ZSTD_GROUPS == 1` |
| `2` | Tag 2 Fast-LZ group (section 12.3) | `H_FAST_LZ == 1` |
| `3..=255` | Reserved / unassigned | Never (`Corrupt`) |

An empty `coder_payload` when `coder_count >= 2`, a tag for a disabled coder,
or any tag in `3..=255` is `Corrupt`.

#### Thread and group independence

Every Tag 1 and Tag 2 group is completely self-contained:

- Predictor rows, row ring buffers, Zstd/misa77/MinLZ decoder state, and filter
  scratch start fresh at the start of every group. No mutable state flows from
  one group to another.
- When `H_ZSTD_DICT` is set, the parsed `SharedZstdContext` is immutable across
  the entire payload and may be shared read-only by any number of concurrent
  workers.
- Group rectangles never overlap, and inter-only filters read and write ONLY
  bytes inside their own group rectangle `(x, y, w, h)`; decoding groups in any
  spatial tile order or with any worker thread count (`1..N`) MUST produce
  bit-identical pixels on both independent (`inter == false`) and dependent
  (`inter == true`) frames.

---

### 12.2 Tag 1: Zstd Filter Groups (`zstd_groups`, `zstd_dict`)

#### 12.2.1 Admitted formats and geometry bounds

Tag 1 admits `CH_ALL × S_FAST_LZ` (all 10 channel layouts × `{U8, U16, F16}` in
baseline builds, or all 11 sample types under `extended`). Let `w, h` be the clipped
group dimensions in pixels, `P = w * h`, `ch ∈ {1, 2, 3, 4}`, `sb ∈ {1, 2, 4, 8}`,
and `bpp = ch * sb`. Every Tag 1 group MUST satisfy (with overflow-checked integer
arithmetic):

- `w >= 1` and `h >= 1`
- `w * h <= 524,288`
- `h * (w * bpp + 16) <= 2,093,056` (`2 MiB - 4 KiB`)

Any group rectangle violating these bounds is `TooLarge`. The bounds apply to
the image's full declared `bpp`, including `RGBA_SUB_OPAQUE_RGB` (`bpp = 4`).

#### 12.2.2 Shared Zstd context (`H_ZSTD_DICT`)

When presence bit 6 (`H_ZSTD_DICT`) is set, the setup field is:

```text
zstd_shared_field := context_len: uvarint, context: bytes[context_len]
context           := flags: u8, dict_len: uvarint, dict: bytes[dict_len]
```

Constraints (any violation is `Corrupt`):

- `1 <= context_len <= 65,552` (`64 KiB + 16`).
- `flags == 0x01`. `flags == 0x00`, bit 1 (`0x02`, reserved for a future global
  palette extension), and bits `2..=7` are `Corrupt`.
- `8 <= dict_len <= 65,536` (`64 KiB`).
- `dict` ends at the exact end of `context` (zero trailing bytes).
- `dict[0..4]` equals the [RFC 8878 §5](https://www.rfc-editor.org/rfc/rfc8878.html#section-5)
  formatted-dictionary magic `37 a4 30 ec`.
- `dict` MUST parse eagerly during setup as a valid RFC 8878 §5 formatted
  dictionary (4-byte magic, 4-byte LE `Dictionary_ID`, literal Huffman table,
  FSE tables for offset/match-length/literal-length codes, three 4-byte LE
  repeat offsets, and dictionary content).
- `Dictionary_ID` (bytes `4..8` of `dict`, little-endian `u32`) MUST be
  nonzero (`0` is `Corrupt`).

A shared context may be referenced by any subset of Tag 1 groups. Groups in the
same file may also omit the dictionary (`dict_id_flag == 0`).

#### 12.2.3 Single-segment Zstd frame constraints (`frame(S)`)

Except for single-entry palettes (`C = 1`), every Tag 1 group carries exactly
one [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878.html) Zstandard frame,
denoted `frame(S)`, where `S` is the exact filtered byte count required by the
group's kind and dimensions. Every frame MUST satisfy all of the following
constraints (any violation is `Corrupt`):

1. **Magic:** 4 bytes `28 b5 2f fd` (`0xfd2fb528` LE).
2. **Frame Header Descriptor (`d: u8`):** `(d & 0x3c) == 0x20`.
   `Single_Segment_flag` (bit 5) MUST be `1`; `Unused_bit` (bit 4),
   `Reserved_bit` (bit 3), and `Content_Checksum_flag` (bit 2) MUST be `0`.
   Accordingly, there is no `Window_Descriptor` byte and no 4-byte trailing
   checksum.
3. **Dictionary ID (`dict_id_flag = d & 3`):** selects a little-endian
   unsigned integer field of `0, 1, 2, 4` bytes for codes `0, 1, 2, 3`:
   - If `dict_id_flag == 0` (no `Dictionary_ID` field): decompress **without**
     any dictionary (valid both with and without `SharedZstdContext`).
   - If `dict_id_flag != 0`: the decoded `dict_id` MUST be nonzero, setup MUST
     carry a `SharedZstdContext`, and `dict_id` MUST equal that shared
     dictionary's nonzero 32-bit LE `Dictionary_ID` (bytes `4..8` of `dict`);
     decompress using that dictionary. Any violation — including an explicit
     `dict_id == 0` with or without `SharedZstdContext`, a missing shared
     context, or a mismatched ID — is `Corrupt`. Encoders MUST NOT emit
     `dict_id_flag != 0` with `dict_id == 0`.
4. **Frame Content Size (`fcs_flag = d >> 6`):** selects `1` byte (`size = u8`),
   `2` bytes LE (`size = u16 + 256`), `4` bytes LE (`size = u32`), or `8` bytes
   LE (`size = u64`) for codes `0, 1, 2, 3`. For fixed-size kinds (`0..=12, 15`),
   `size` MUST equal `S`; for variable-size self-describing inter kinds
   (`13..=14`), `ceil(h / 8) <= size <= min(temp_span8_len_cap, 2,093,056)`
   MUST hold and `size` MUST equal the exact parsed `expanded_len` after
   decompression. `size` MUST NOT exceed `2,093,056`.
5. **Encoded envelope cap:** `frame.len() <= size + floor(size / 256) + 96`.
6. **Block framing:** walk at least one block. Each block begins with a 3-byte
   LE header `v`: `last = v & 1`, `block_type = (v >> 1) & 3`,
   `block_size = v >> 3`.
   - `block_size <= min(size, 131,072)`.
   - `block_type == 3` (Reserved) is `Corrupt`.
   - Skip `block_size` bytes for `block_type ∈ {0 (Raw), 2 (Compressed)}` or
     `1` byte for `block_type == 1 (RLE)`.
   - Stop after the first block with `last == 1`. The cursor MUST reach the
     exact end of the coder body: trailing bytes or a concatenated second frame
     are `Corrupt`.
7. **Decompression:** RFC 8878 decompression MUST consume exact `frame.len()`
   bytes and produce exact `S` output bytes.

#### 12.2.4 Row operators (`M2`, `M4`), predictors, and SubGreen

- **`M2` selector prefix:** `ceil(h / 4)` bytes, 2 bits per row `y = 0..h`,
  LSB-first: `mode(y) = (M2[y >> 2] >> ((y & 3) * 2)) & 3`. If `h & 3 != 0`,
  unused high bits `(2 * (h & 3))..=7` of the final byte MUST be `0` (`Corrupt`
  otherwise).
- **`M4` selector prefix:** `ceil(h / 2)` bytes, 4 bits per row `y = 0..h`,
  LSB-first: `mode(y) = (M4[y >> 1] >> ((y & 1) * 4)) & 0x0f`. Values `7..=15`
  are `Corrupt`. If `h & 1 != 0`, bits `4..=7` of the final byte MUST be `0`
  (`Corrupt` otherwise).

For standard pixel row filters, a single `mode(y)` governs all planes or byte
lanes of row `y`. Row `y == 0` allows ONLY modes `0` and `1`; any mode in
`2..=6` on row `0` is `Corrupt`. Within each component stream, let `W`, `N`,
and `NW` be the previously reconstructed **coded** (pre-SubGreen-inverse)
values at `(x - 1, y)`, `(x, y - 1)`, and `(x - 1, y - 1)` respectively, with
`W = 0` and `NW = 0` at `x = 0`. In packed data with `ch` bytes per pixel,
`W` is byte `(x - 1) * ch + c` (the previous pixel's matching component).

| Mode | Name | Forward residual `r` (mod 256) | Inverse `v` (mod 256) | Allowed in |
|---|---|---|---|---|
| `0` | `None` | `v` | `r` | `M2`, `M4`, row 0 |
| `1` | `Sub` | `v - W` | `r + W` (left-to-right prefix sum) | `M2`, `M4`, row 0 |
| `2` | `Up` | `v - N` | `r + N` | `M2`, `M4`, `y > 0` |
| `3` | `Grad` | `(v - N) - (W - NW)` | `prefix_sum(r) + N` (`= r + W + N - NW`) | `M2`, `M4`, `y > 0` |
| `4` | `Paeth` | `v - paeth_u8(W, N, NW)` | `r + paeth_u8(W, N, NW)` | `M4`, `y > 0` |
| `5` | `MED` | `v - med_u8(W, N, NW)` | `r + med_u8(W, N, NW)` | `M4`, `y > 0` |
| `6` | `Avg` | `v - avg_u8(W, N)` | `r + avg_u8(W, N)` | `M4`, `y > 0` |

Exact helper definitions (in signed/unsigned integer arithmetic without overflow):

- **`paeth_u8(w, n, nw)`:** let `p = i32(w) + i32(n) - i32(nw)`,
  `pa = |p - i32(w)|`, `pb = |p - i32(n)|`, `pc = |p - i32(nw)|`. Return `w` if
  `pa <= pb && pa <= pc`; else `n` if `pb <= pc`; else `nw`.
- **`med_u8(w, n, nw)`:** let `lo = min(w, n)`, `hi = max(w, n)`. Return `lo`
  if `nw >= hi`; else `hi` if `nw <= lo`; else `(w + n - nw) mod 256`.
- **`avg_u8(w, n)`:** `((u16(w) + u16(n)) >> 1) as u8` (`floor((w + n) / 2)`).

**8-bit SubGreen:**
- *Planar layout* (kinds `3, 4, 6`, and kind `9 / 2` with `flags = 1`): coded
  planes are `[G, dR, dB]` (plus `[A]` for RGBA), where `dR = (R - G) mod 256`
  and `dB = (B - G) mod 256`. Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.
- *Packed layout* (kinds `5, 7`, and kind `9 / 3` with `flags = 1`): coded
  tuples are `(dR, G, dB [, A])` (byte 0 is `dR`, byte 1 is `G`, byte 2 is
  `dB`). Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.
- When `flags = 0`, coded components are already in output channel order
  `(R, G, B [, A])`. Every explicit `flags: u8` byte accepts ONLY `0` or `1`
  (`flags & !1 != 0` is `Corrupt`).

**Palette row-mix `M2` operators** (used by Tag 1 kind `2`, kind `9 / 1`, and
Tag 2 filter `21`):

| Mode | Name | Forward residual `r[x]` | Inverse index `idx[x]` | Allowed on row 0? |
|---|---|---|---|---|
| `0` | `PAL_NONE` | `idx[x]` | `r[x]` | Yes |
| `1` | `PAL_XOR_UP` | `idx[x] ^ prev[x]` | `r[x] ^ prev[x]` | No (`Corrupt`) |
| `2` | `PAL_SUB` | `(idx[x] - idx[x-1]) mod 256` | `(r[x] + idx[x-1]) mod 256` (`idx[-1] = 0`) | Yes |
| `3` | `PAL_UP` | `(idx[x] - prev[x]) mod 256` | `(r[x] + prev[x]) mod 256` | No (`Corrupt`) |

Standard `M2` zero-padding rules apply. After row reconstruction, every
reconstructed index MUST satisfy `idx < C` (`Corrupt` otherwise).

#### 12.2.5 Tag 1 filter kind registry (`0..=15`)

A Tag 1 coder body begins with `kind: u8`, followed by uncompressed
kind-specific header bytes and (except for `C = 1` palettes) `frame(S)`.
Any `kind >= 16`, any `kind` whose admitted geometry does not match the image's
`(channels, sample)`, any inter-only kind (`11..=14`) when `inter == false`, or
any unknown subkind or invalid flags byte is `Corrupt`.

In the table below, `S_1B = {U8[, I8]}`, `S_2B = {U16, F16[, I16]}`,
`CH_1 = {Gray, Scalar}`, `CH_3 = {Rgb, Oklab, Perceptual}`,
`CH_4 = {Rgba, Cmyk, OklabAlpha, PerceptualAlpha}`,
`CH_4_ALPHA = {Rgba, OklabAlpha, PerceptualAlpha}`, and `CH_3_4 = CH_3 ∪ CH_4`.

| Kind | Admitted format | Uncompressed header after `kind` | Frame `frame(S)` & reconstruction |
|---|---|---|---|
| `0` | `CH_3 × S_1B` | *(none)* | `frame(3P)`: planes `[c0][c1][c2]`. Interleave directly. |
| `1` | `CH_3 × S_1B` | `len0: u8`, `C*3` 3-byte entries (`C = len0 + 1`) | If `C = 1`: **no frame** (trailing bytes `Corrupt`); fill `palette[0]`. Else `frame(h * packed_row_bytes(w, bpp))`: LSB-first packed indices (below). |
| `2` | `CH_3 × S_1B` | `len0: u8`, `C*3` 3-byte entries (`C = len0 + 1`) | If `C = 1`: **no frame** (trailing bytes `Corrupt`); fill `palette[0]`. Else `frame(ceil(h/4) + P)`: `M2` palette row-mix + `P` filtered indices; validate `< C`; map through `palette`. |
| `3` | `CH_3 × S_1B` | *(none)* | `frame(3P)`: planes `[G][dR][dB]`, every row filtered with `Sub` (`1`); invert `Sub` per plane row, then SubGreen inverse. |
| `4` | `CH_3 × S_1B` | *(none)* | `frame(ceil(h/4) + 3P)`: `M2` + planes `[G][dR][dB]`; invert row modes, then SubGreen inverse. |
| `5` | `CH_3 × S_1B` | `flags: u8` (`0` or `1` = SubGreen) | `frame(ceil(h/4) + 3P)`: `M2` + packed triples (`[dR,G,dB]` if `flags=1`, `[c0,c1,c2]` if `flags=0`). |
| `6` | `CH_3 × S_1B` | *(none)* | `frame(ceil(h/2) + 3P)`: `M4` + planes `[G][dR][dB]`; invert modes `0..=6`, then SubGreen inverse. |
| `7` | `CH_3 × S_1B` | `flags: u8` (`0` or `1` = SubGreen) | `frame(ceil(h/2) + 3P)`: `M4` + packed triples (`[dR,G,dB]` if `flags=1`, `[c0,c1,c2]` if `flags=0`). |
| `8` | `CH_1 × S_1B` | `subkind: u8` (`0` or `1`; `>= 2` `Corrupt`) | `subkind = 0`: `frame(P)` raw 1-channel bytes. `subkind = 1`: `frame(ceil(h/4) + P)` `M2` + filtered 1-channel plane. |
| `9` | `CH_4 × S_1B` (`subkind 0`: `CH_4_ALPHA × U8`) | `subkind: u8` (`0..=3`; `>= 4` `Corrupt`) + subkind header | See 4-channel subkinds below. |
| `10` | `CH_ALL × S_2B` | `flags: u8` (`0` or `1`; `1` forbidden when `ch < 3`) | `frame(ceil(h/4) + 2*ch*P)`: `M2` + `2*ch` byte planes (see Wide16Split below). |
| `11` | `CH_ALL × S_FAST_LZ` (**inter-only**) | *(none)* | `frame(P * bpp)`: `TempSub` — byte-wise wrapping `cur - prev`; add in place onto `output` (identical body layout to Tag 2 filter `23`, section 12.3.4). |
| `12` | `CH_3_4 × S_1B` (**inter-only**) | *(none)* | `frame(P * ch)`: `TempSubSgPlanar` — planar temporal SubGreen `[dG][dR-dG][dB-dG]([dA])`; invert SubGreen and add in place onto `output` (identical to Tag 2 filter `24`, section 12.3.4). |
| `13` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` (**inter-only**) | *(none)* | Variable `frame(expanded_len)`: `TempSpan8Up` — self-describing `[row_flags][ops][solids][literals]` in-place temporal span/row skip + `COPY_UP1` (identical to Tag 2 filter `25`, section 12.3.4). |
| `14` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` (**inter-only**) | *(none)* | Variable `frame(expanded_len)`: `TempSpan8Delta` — self-describing `[row_flags][ops][solids][deltas][literals]` in-place temporal span/row skip + `DELTA_PREV` (identical to Tag 2 filter `26`, section 12.3.4). |
| `15` | `CH_ALL × S_FAST_LZ` | `flags: u8` (`0`, `1`, or `2`; `>= 3` `Corrupt`) | `GenericSplit` — universal raw / MSB-first byte-planes / byte-planes + `M2` rowmix (below). |

**Packed palette bit widths (Tag 1 kind `1` and Tag 2 filter `17`):**
For palette length `C = len0 + 1` (`1..=256`):

| `C` | `bpp` (bits/index) | `packed_row_bytes(w, bpp)` |
|---|---|---|
| `1` | `0` | `0` (no index payload) |
| `2` | `1` | `ceil(w / 8)` |
| `3..=4` | `2` | `ceil(w / 4)` |
| `5..=16` | `4` | `ceil(w / 2)` |
| `17..=256` | `8` | `w` |

Each row starts on a byte boundary with indices packed LSB-first. For
`bpp ∈ {1, 2, 4}`, any unused high bits in the final byte of a row MUST be `0`,
and every unpacked index MUST satisfy `idx < C` (`Corrupt` otherwise). Palette
entries need not be unique or sorted.

**4-channel 1-byte subkinds (`kind == 9`):**
- `subkind = 0` (`OpaqueRgb`): admitted ONLY on `CH_4_ALPHA × U8` (rejected as
  `Corrupt` on alpha-less `Cmyk` or signed `I8`). Read `rgb_kind: u8` (`0..=7`;
  `>= 8` is `Corrupt`), decode the complete 3-channel body at `(w, h)` using the
  same `SharedZstdContext` (including frame-free `C = 1` palettes), then expand
  each pixel `(c0, c1, c2)` to `(c0, c1, c2, 255)`.
- `subkind = 1` (`Palette`): `CH_4 × S_1B`. `len0: u8`, `C * 4` 4-byte entries.
  If `C == 1`, no frame follows (trailing bytes `Corrupt`) and every pixel is
  filled with `palette[0]`. Otherwise `frame(ceil(h/4) + P)` holds `M2` palette
  row-mix + `P` filtered indices; validate `< C` and look up `palette[idx]`.
- `subkind = 2` (`FourPlaneRowMix`): `CH_4 × S_1B`. `flags: u8` (`0` or `1`),
  then `frame(ceil(h/4) + 4P)` holding `M2` + 4 planes (`[G, dR, dB, A]` if
  `flags = 1`, `[c0, c1, c2, c3]` if `flags = 0`).
- `subkind = 3` (`PackedRowMix`): `CH_4 × S_1B`. `flags: u8` (`0` or `1`),
  then `frame(ceil(h/4) + 4P)` holding `M2` + packed quadruples (`[dR, G, dB, A]`
  if `flags = 1`, `[c0, c1, c2, c3]` if `flags = 0`).

**Wide16Split (`kind == 10`):**
Admits `CH_ALL × S_2B` (`{U16, F16[, I16]}`). Reads `flags: u8`; `flags & !1 != 0`
or (`flags == 1 && ch < 3`) is `Corrupt`. Let `sg16 = (flags == 1)` and
`nplanes = 2 * ch`. `frame(ceil(h/4) + nplanes * P)` holds `M2` followed by
`2 * ch` byte planes of length `P` each, grouped by byte significance in
MSB-first order — ALL high-byte planes first, then ALL low-byte planes:
`[c0_hi, ..., c_{ch-1}_hi, c0_lo, ..., c_{ch-1}_lo]`, where
`hi = (word >> 8) as u8` and `lo = (word & 0xff) as u8`:
- If `sg16 == false`: channels are `[c0, ..., c_{ch-1}]` (`ch ∈ {1, 2, 3, 4}`).
- If `sg16 == true`: channels are `[G, dR, dB]` (`ch = 3`) or
  `[G, dR, dB, A]` (`ch = 4`), where `dR = (R - G) mod 65536` and
  `dB = (B - G) mod 65536`.

Invert each of the `2 * ch` byte planes independently using the shared row
mode `M2[y]`, reassemble each 16-bit word `(hi << 8) | lo`, apply word-level
`R = (dR + G) mod 65536` and `B = (dB + G) mod 65536` when `sg16 == true`, and
write interleaved little-endian 16-bit words. All 16 bits of every `F16` sample
are preserved verbatim.

**GenericSplit (`kind == 15`):**
Admits ALL `CH_ALL × S_FAST_LZ`. Reads `flags: u8` (`0`, `1`, or `2`; `>= 3` is
`Corrupt`), followed by `frame(S)` (using `SharedZstdContext` if present):
- `flags == 0` (`GENERIC_RAW`): `frame(P * bpp)` holds raw row-major,
  channel-interleaved, little-endian pixel bytes directly.
- `flags == 1` (`GENERIC_BYTE_PLANES`): `frame(P * bpp)` holds `nplanes = bpp`
  contiguous byte planes of `P = w * h` bytes each, ordered **MSB-first by byte
  significance across channels**: for byte lane `b = sb - 1` down to `0` (where
  `b = 0` is the LSB of each little-endian sample word and `b = sb - 1` is the
  MSB), for channel `c = 0..ch`, plane `(sb - 1 - b) * ch + c` holds byte `b`
  of channel `c` for all `P` pixels in row-major order. (When `sb == 1`, this is
  channel-planar `[c0]..[c_{ch-1}]`; when `sb ∈ {2, 4, 8}`, all MSB planes sit
  first down to all LSB planes.)
- `flags == 2` (`GENERIC_BYTE_PLANES_ROWMIX`): `frame(ceil(h / 4) + P * bpp)`
  holds `M2` row-predictor modes (validated with standard row-0 and zero-tail
  rules) followed by the exact same `bpp` MSB-first byte planes as `flags == 1`;
  invert each byte plane independently row-by-row with `M2[y]`, then reassemble
  little-endian interleaved pixels. Zero float canonicalization or sign-flips
  are performed; all sample bits are preserved verbatim.

---

### 12.3 Tag 2: Fast-LZ Groups (`fast_lz`)

#### 12.3.1 Admitted formats and geometry bounds

Tag 2 admits all image layouts in `CH_ALL × S_FAST_LZ`:
- **Baseline builds:** `channels ∈ {Gray, GrayAlpha, Rgb, Rgba, Cmyk, Oklab, OklabAlpha, Scalar, Perceptual, PerceptualAlpha}` (`CH_ALL`) × `sample ∈ {U8, U16, F16}`.
- **Extended builds (`samples_32` / `extended`):** additionally admits `sample ∈ {I8, I16, U32, I32, F32, U64, I64, F64}`.

Let `w, h` be the clipped group dimensions, `ch = channels.count()`,
`sb = sample.bytes()`, `bpp = ch * sb`, and `P = w * h * bpp`. Every Tag 2
group MUST satisfy (with overflow-checked arithmetic):

- `w >= 1` and `h >= 1`
- `w * h <= 524,288`
- `P + h <= 2,093,056` (`2 MiB - 4 KiB`)

Violation is `TooLarge`.

#### 12.3.2 Group header and byte codecs

```text
fast_lz_group := filter: u8, codec: u8, payload: bytes[rest of group]
```

A group body shorter than 2 bytes is `Corrupt`. Bit 7 of `codec` (`0x80`,
`CODEC_OPTIONS_BIT`) is reserved for future per-group codec options and MUST be
`0` (`Corrupt` if set). Only codec IDs `0` and `1` are assigned; `2..=255` are
`Corrupt`:

| `codec` | Stream / block grammar | Normative specification reference |
|---|---|---|
| `0` | One complete `misa77` stream (**Light** `0x00`, **Heavy** `0x01`/`0x05`, or **Entropy** `0x02`) | `misa77` v0.9.0 `docs/format.md` (`https://github.com/welcome-to-the-sunny-side/misa77`, commit `8d437fe4222ea83d3cccfd14067d209139ceb679`); pure-Rust crate `misa77` `0.1.2` (`src/header.rs`). |
| `1` | One MinLZ v1.1 **single block** (Literal, Classic, or SIMD block), beginning with the block's leading `0x00` byte. Stream framing (stream identifier, chunk headers, CRCs, index, and search tables) is NOT used. | MinLZ specification v1.1 (`SPEC.md` and `SPEC_SIMD.md` of `https://github.com/minio/minlz`, tag `v1.3.3`, commit `abe94029793af949bd3e2ca2e22ea0d7efe61aa1`); in-repository pure-Rust block decoder at `imij/src/v4/minlz/mod.rs`, `classic.rs`, `simd_decode.rs`, and `pivco/`. |

**Decompressed size and trailing-byte validation:**
Let `max_cap = min(raw_len(w, h, ch, sample), 2,093,056)` from the filter
registry below.
- For `codec == 0` (`misa77`): parse the 8-byte `misa77` stream header's
  `decompressed_size` BEFORE allocating the raw buffer. For fixed-size filters,
  `decompressed_size` MUST equal `max_cap`; for variable-size filters,
  `decompressed_size <= max_cap` MUST hold. Decompression MUST consume exact
  `payload.len()` bytes (zero trailing bytes) and write exact
  `decompressed_size` bytes.
- For `codec == 1` (`MinLZ`): decode exactly one MinLZ v1.1 block whose decoded
  size is at most `max_cap`. All MinLZ header/stream/size errors map to
  `Corrupt`; trailing bytes after the block are `Corrupt`.
- For variable-size filters (`17, 20, 21, 22, 25, 26`), compute the exact `expanded_len`
  from the self-describing decoded prefix; `written` MUST equal `expanded_len`
  (`Corrupt` otherwise). For fixed-size filters, `written` MUST equal `max_cap`.

#### 12.3.3 Filter registry (`0..=26`)

Filter IDs `0..=26` are dense. **Every unassigned ID (`27..=255`), IDs `13..=14`
in builds without `extended`, any inter-only ID (`23..=26`) when `inter == false`,
and any ID whose admitted `(channels, sample)` set does not contain the image
format MUST fail closed as `Corrupt`.**

In the table below, `CH_1 = {Gray, Scalar}`, `CH_3 = {Rgb, Oklab, Perceptual}`,
`CH_4_ALPHA = {Rgba, OklabAlpha, PerceptualAlpha}`,
`CH_4 = CH_4_ALPHA ∪ {Cmyk}`, `CH_3_4 = CH_3 ∪ CH_4`,
`CH_MULTI = {GrayAlpha} ∪ CH_3_4`, `CH_ALL = CH_1 ∪ CH_MULTI`,
`S_1B = {U8[, I8]}`, `S_2B = {U16, F16[, I16]}`, `S_NARROW = S_1B ∪ S_2B`,
`S_WIDE = {U32, I32, F32, U64, I64, F64}` (`extended`), and
`S_FAST_LZ = S_NARROW ∪ S_WIDE`.

| ID | Name | Status | Admitted `channels × sample` | Decompressed length `R` (`max_cap` for variable) |
|---|---|---|---|---|
| `0` | `RAW` | Production | `CH_ALL × S_FAST_LZ` | Fixed: `P` |
| `1` | `PGD_RGB8` | Production | `CH_3 × S_1B` | Fixed: `P` |
| `2` | `PGD_RGBA8` | Production | `CH_4 × S_1B` | Fixed: `P` |
| `3` | `VDELTA_GRAY8` | Production | `CH_1 × S_1B` | Fixed: `P` |
| `4` | `PGD_RGB16` | Production | `CH_3 × S_2B` | Fixed: `P` |
| `5` | `PGD_RGBA16` | Production | `CH_4 × S_2B` | Fixed: `P` |
| `6` | `SPLIT16_GRAY` | Production | `CH_1 × S_2B` | Fixed: `P` |
| `7` | `PLANAR_RGB8` | Production | `CH_3 × S_1B` | Fixed: `ceil(3h / 4) + P` |
| `8` | `PLANAR_RGBA8` | Production | `CH_4 × S_1B` | Fixed: `ceil(4h / 4) + P` |
| `9` | `PLANAR_GRAY8` | Production | `CH_1 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `10` | `PLANAR_RGB16` | Production | `CH_3 × S_2B` | Fixed: `ceil(3h / 4) + P` |
| `11` | `PLANAR_RGBA16` | Production | `CH_4 × S_2B` | Fixed: `ceil(4h / 4) + P` |
| `12` | `PLANAR_GRAY16` | Production | `CH_1 × S_2B` | Fixed: `ceil(h / 4) + P` |
| `13` | `ORDERED_WIDE` | Production (`extended`) | `CH_ALL × S_WIDE` | Fixed: `P` |
| `14` | `PLANAR_WIDE` | Production (`extended`) | `CH_ALL × S_WIDE` | Fixed: `ceil(h / 4) + P` |
| `15` | `ZSTD_ROWMIX` | Production | `CH_3_4 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `16` | `ZSTD_ROWMIX_SG` | Production | `CH_3_4 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `17` | `ZSTD_PALETTE` | Production | `CH_3 × S_1B` | Variable: `<= 1 + 768 + w*h` |
| `18` | `PLANAR_PLAIN` | Production | `CH_ALL × S_NARROW` | Fixed: `ceil(ch*h / 4) + P` |
| `19` | `ZSTD_RAW_PLANES` | Production | `CH_MULTI × S_1B` | Fixed: `P` |
| `20` | `ZSTD_OPAQUE_RGBA_RGB` | Production | `CH_4_ALPHA × U8` | Variable: `<= 1 + max(planar_rgb8, pal_rowmix_rgb8, span8_rgb8)` |
| `21` | `ZSTD_PALETTE_ROWMIX` | Production | `CH_3_4 × S_1B` | Variable: `<= 1 + 256*ch + ceil(h/4) + w*h` |
| `22` | `SPAN8_SKIP` | Production | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `23` | `TEMP_SUB` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ` | Fixed: `P` |
| `24` | `TEMP_SUB_SG_PLANAR` | Production (**inter-only**) | `CH_3_4 × S_1B` | Fixed: `P` |
| `25` | `TEMP_SPAN8_UP` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `26` | `TEMP_SPAN8_DELTA` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |

#### 12.3.4 Exact filter wire layouts and inverse arithmetic

Let `N = w * h` be pixel count.

- **Filter `0` (`RAW`):** `P` bytes in row-major, channel-interleaved,
  little-endian pixel order. Copy each row of `w * bpp` bytes directly to output.

- **Filters `1..=3` (`PGD_RGB8`, `PGD_RGBA8`, `VDELTA_GRAY8`):** `ch` planes of
  `N` bytes each: `[G, dR, dB]` (`1`), `[G, dR, dB, A]` (`2`), or `[Y]` (`3`).
  Each plane stores vertical N-deltas mod 256 (`r[y][x] = (v[y][x] - v[y-1][x]) mod 256`,
  with `v[-1][x] = 0`). Inverse: accumulate `v[y][x] = (v[y-1][x] + r[y][x]) mod 256`
  per plane; for `1` and `2`, emit `R = (dR + G) mod 256`, `G`,
  `B = (dB + G) mod 256` (and `A` for `2`).

- **Filters `4..=6` (`PGD_RGB16`, `PGD_RGBA16`, `SPLIT16_GRAY`):** 16-bit
  SubGreen (`4, 5`: `[G, dR, dB (, A)]` with `dR = (R - G) mod 65536`,
  `dB = (B - G) mod 65536`) or `[Y]` (`6`), then 16-bit vertical N-delta
  `d[y][x] = (v[y][x] - v[y-1][x]) mod 65536` (`v[-1][x] = 0`), **without**
  zigzag. Byte layout places ALL high-byte planes first, then ALL low-byte
  planes: `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, each plane `N`
  bytes. Inverse: form `d = (hi << 8) | lo`, accumulate `v[y][x] = (v[y-1][x] + d) mod 65536`,
  apply 16-bit SubGreen inverse for `4` and `5`, emit little-endian 16-bit words.

- **Filters `7..=12` (`PLANAR_{RGB,RGBA,GRAY}{8,16}`):**
  Begins with `ceil(ch * h / 4)` bytes packing `ch * h` two-bit predictor IDs
  LSB-first in **plane-major** order (plane `p`, row `y` sits at index
  `i = p * h + y`, `mode = (packed[i >> 2] >> ((i & 3) * 2)) & 3`). Validation
  (any failure is `Corrupt`): for every `p ∈ 0..ch`, `mode(p, 0) ∈ {0, 1}`; if
  `(ch * h) & 3 != 0`, unused high bits of the final prefix byte MUST be `0`.

  Per plane row `y` with mode `m`, row above `n[x]`, and `v[-1] = n[-1] = 0`:

  | `m` | Name | Prediction of `v[x]` | Inverse (wrapping mod `2^B`) |
  |---|---|---|---|
  | `0` | `None` | `0` | `v[x] = r[x]` |
  | `1` | `W` | `v[x-1]` | `v[x] = prefix_sum(r)[x]` |
  | `2` | `N` | `n[x]` | `v[x] = r[x] + n[x]` |
  | `3` | `Grad` | `v[x-1] + n[x] - n[x-1]` | `v[x] = prefix_sum(r)[x] + n[x]` |

  - *8-bit (`7..=9`):* prefix is followed by `ch` residual planes (`[G, dR, dB (, A)]`
    or `[Y]`) of `N` bytes each. Invert each plane row mod 256, then apply 8-bit
    SubGreen inverse for `7` and `8`.
  - *16-bit (`10..=12`):* 16-bit signed residuals `r` are zigzag-coded as
    `z = ((r as i16) << 1) ^ ((r as i16) >> 15)` (as `u16`), with exact inverse
    `r = (z >> 1) ^ 0u16.wrapping_sub(z & 1)`. Prefix is followed by ALL `ch`
    high-byte planes `(z >> 8) as u8` in plane order, then ALL `ch` low-byte
    planes `(z & 0xff) as u8` in plane order (`[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`).
    Unzigzag `r = unzigzag16((hi << 8) | lo)`, invert each plane row mod 65536,
    apply 16-bit SubGreen inverse for `10` and `11`, emit little-endian 16-bit
    words.

- **Filters `13` (`ORDERED_WIDE`) and `14` (`PLANAR_WIDE`) (`extended`):**
  Let word bit-width `W = 32` (`B = 4` bytes) for `{U32, I32, F32}` or `W = 64`
  (`B = 8` bytes) for `{U64, I64, F64}`, `MSB = 1 << (W - 1)`, and
  `nwords = w * h * ch`.

  1. *Total-order word bijection:*
     - `U32`/`U64`: `ordered(u) = u`, `unordered(v) = v`.
     - `I32`/`I64`: `ordered(u) = u ^ MSB`, `unordered(v) = v ^ MSB`.
     - `F32`/`F64`:
       - Forward: `ordered(u) = if (u & MSB) != 0 { !u } else { u | MSB }`.
       - Inverse: `unordered(v) = if (v & MSB) != 0 { v ^ MSB } else { !v }`.
  2. *Word-width zigzag:* `zigzag(r) = ((r as iW) << 1) ^ ((r as iW) >> (W - 1))`
     as `uW`; inverse `unzigzag(z) = (z >> 1) ^ 0uW.wrapping_sub(z & 1)`.
  3. *MSB-first byte-shuffled layout:* Words are indexed in native
     pixel-interleaved order `idx(y, x, c) = (y * w + x) * ch + c`
     (`0 <= idx < nwords`). The shuffled body of `nwords * B` bytes holds `B`
     contiguous byte planes `p = 0..B` in **MSB-first** order (`p = 0` is
     `byte_{B-1}` MSB, ..., `p = B - 1` is `byte_0` LSB):
     `plane[p][idx] = ((z[idx] >> (8 * (B - 1 - p))) & 0xff) as u8`, and
     `z[idx] = sum_{p=0..B} (uW(plane[p][idx]) << (8 * (B - 1 - p)))`.
  4. *Filter `13` (`ORDERED_WIDE`):* No predictor prefix; body is the shuffled
     `nwords * B` bytes directly. For each `(y, x, c)` in raster order:
     - `pred = if x > 0 { ord(y, x - 1, c) } else if y > 0 { ord(y - 1, 0, c) } else { 0 }`.
     - `ord(y, x, c) = (pred + unzigzag(z[idx])) mod 2^W`.
     - Emit `unordered(ord(y, x, c))` as `B` little-endian bytes.
  5. *Filter `14` (`PLANAR_WIDE`):* Begins with `ceil(h / 4)` bytes packing
     **one** 2-bit predictor ID per pixel row (`1 * h` IDs, LSB-first, zero
     unused high bits, row `0` forbids `2, 3`), shared by all `ch` channels on
     row `y`, followed by the `nwords * B` shuffled bytes. For each row `y` and
     channel `c`, reconstruct `ord(y, x, c)` with the planar predictor table
     above (`0=None, 1=W, 2=N, 3=Grad` using each channel's own west/north
     history in the ordered domain, `v[-1] = n[-1] = 0`), update the previous
     row's ordered values, and emit `unordered(ord(y, x, c))` as `B`
     little-endian bytes.

- **Filters `15` (`ZSTD_ROWMIX`) and `16` (`ZSTD_ROWMIX_SG`):**
  Self-contained `M2` + packed `1`-byte pixels (`CH_3_4 × S_1B`), `R = ceil(h / 4) + P`.
  No flags byte. Identical to Tag 1 kind `5` / kind `9 / 3` decompressed body
  with `sg = false` for `15` and `sg = true` for `16`.

- **Filter `17` (`ZSTD_PALETTE`):**
  Variable-size self-describing `CH_3 × S_1B` packed palette:
  `len0: u8 || palette[C * 3] || packed_indices[h * packed_row_bytes(w, bpp)]`,
  where `C = len0 + 1` and `bpp` follows section 12.2.5. When `C == 1`, `bpp = 0`
  and `expanded_len = 4` (no index bytes). Exact length, zero row-tail padding
  bits, and `idx < C` are validated before writing pixels.

- **Filter `18` (`PLANAR_PLAIN`):**
  Format-polymorphic per-plane planar predictor for `CH_ALL × S_NARROW`
  (`R = ceil(ch * h / 4) + P`). Uses the exact same prefix and 8-bit/16-bit
  plane layout as filters `7..=12`, **without** SubGreen (planes are in native
  channel order `[c0, ..., c_{ch-1}]`). For signed sample types `I8` and `I16`,
  XOR every sample with the sign bit (`xor_mask = 0x80` for `I8`, `0x8000` for
  `I16`) before forward prediction and XOR again when emitting decoded output.
  For `U8`, `U16`, and `F16`, `xor_mask = 0`.

- **Filter `19` (`ZSTD_RAW_PLANES`):**
  `CH_MULTI × S_1B`, `R = P`. `ch` contiguous raw channel planes
  `[c0][c1]...` of `N` bytes each; interleave directly with zero color
  transform and zero sign-flip.

- **Filter `20` (`ZSTD_OPAQUE_RGBA_RGB`):**
  Variable-size `CH_4_ALPHA × U8` wrapper: `inner_id: u8 || inner_body`. `inner_id`
  MUST NOT equal `20`, MUST NOT name an inter-only filter (`23..=26`), and MUST
  name an intra registered Fast-LZ filter admitting `(Rgb, U8)`
  (`{0, 1, 7, 15, 16, 17, 18, 19, 21, 22}`). `expanded_len` is
  `1 + inner_expanded_len`. Decode `inner_body` as `(Rgb, U8)` at `(w, h)` and
  expand every pixel `(c0, c1, c2)` to `(c0, c1, c2, 255)`.

- **Filter `21` (`ZSTD_PALETTE_ROWMIX`):**
  Variable-size `CH_3_4 × S_1B` palette row-mix: `len0: u8 || palette[C * ch]`.
  If `C == 1`, `expanded_len = 1 + ch` and fill every pixel with `palette[0]`.
  If `C > 1`, `expanded_len = 1 + C * ch + ceil(h / 4) + N`, followed by `M2`
  (palette row-mix operators of section 12.2.4, row 0 forbids `1, 3`, zero
  tail bits) and `N` filtered index bytes. Reconstruct mod 256, validate all
  indices `< C`, emit `palette[idx]`.

- **Filter `22` (`SPAN8_SKIP`):**
  Variable-size sequential 8-pixel span / whole-row repeat filter admitting ANY
  `(channels, sample)` in `CH_ALL × S_FAST_LZ` with `bpp ∈ {1, 2, 3, 4}` (zero
  explicit length headers):

  ```text
  span8_body := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], literals[lit_px * bpp]
  ```

  1. **`row_flags`:** `ceil(h / 8)` bytes, 1 bit per row `y = 0..h` LSB-first
     (`bit(y) = (row_flags[y >> 3] >> (y & 7)) & 1`). `bit(0)` MUST be `0` and
     any unused high bits in the final byte (when `h & 7 != 0`) MUST be `0`
     (`Corrupt` otherwise). Let `copied_rows = popcount(row_flags)` and
     `coded_rows = h - copied_rows`.
  2. **`ops`:** Partition each coded row horizontally into `sp_cnt = ceil(w / 8)`
     spans `sx = 0..sp_cnt`, covering pixels `[x .. x + sw)` where `x = sx * 8`
     and `sw = min(8, w - x)` (final span width `last_sw = w - (sp_cnt - 1) * 8`).
     `total_ops = coded_rows * sp_cnt`, packed 2 bits per op LSB-first across
     `ops_len = ceil(total_ops / 4)` bytes in raster order across coded rows
     only. Any unused high bits in the final byte (when `total_ops & 3 != 0`)
     MUST be `0` (`Corrupt` otherwise).

     | Op | Name | Payload consumed | Reconstruction for span `[x .. x + sw)` on row `y` |
     |---|---|---|---|
     | `0` | `SOLID` | `bpp` bytes from `solids` | Repeat that single pixel `sw` times. |
     | `1` | `COPY_UP1` | `0` bytes | Copy `[x .. x + sw)` from row `y - 1`. Forbidden on `y == 0` (`Corrupt`). |
     | `2` | `COPY_LEFT8` | `0` bytes | Copy `[x - 8 .. x - 8 + sw)` from row `y`. Forbidden on `sx == 0` (`Corrupt`). |
     | `3` | `LITERAL` | `sw * bpp` bytes from `literals` | Copy `sw` raw packed pixels verbatim. |

  3. **Exact length check:** Count `solid_cnt` (total `0` ops) and `lit_px`
     (sum of `sw` over all `3` ops). `expanded_len = row_flags_len + ops_len + solid_cnt * bpp + lit_px * bpp`;
     `written != expanded_len` is `Corrupt`.
  4. **Decode order:** For `y = 0..h`, if `bit(y) == 1`, copy row `y - 1` to
     row `y`; otherwise consume `sp_cnt` ops sequentially, reading `solids` and
     `literals` in lockstep.

- **Filter `23` / Tag 1 Kind `11` (`TEMP_SUB`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_ALL × S_FAST_LZ` on both Tag 1 and Tag 2. Exact decompressed body length
  `P = w * h * bpp` bytes in row-major interleaved little-endian byte order,
  storing `delta[i] = (cur[i] - prev[i]) mod 256`. Inverse updates `output`
  directly in place: `output[i] = (output[i] + delta[i]) mod 256` for every byte
  of every row `y = 0..h`.

- **Filter `24` / Tag 1 Kind `12` (`TEMP_SUB_SG_PLANAR`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_3_4 × S_1B`. Exact decompressed body length `P = w * h * ch` bytes,
  organized as `ch` contiguous planes of `N = w * h` bytes:
  `[dG][dR_sg][dB_sg]` (`ch = 3`) or `[dG][dR_sg][dB_sg][dA]` (`ch = 4`), where
  `dC = (cur.C - prev.C) mod 256`, `dR_sg = (dR - dG) mod 256`, and
  `dB_sg = (dB - dG) mod 256`. Inverse computes `dR = (dR_sg + dG) mod 256`,
  `dB = (dB_sg + dG) mod 256`, and adds `(dR, dG, dB [, dA])` mod 256 directly
  in place onto `output` for every pixel.

- **Filter `25` / Tag 1 Kind `13` (`TEMP_SPAN8_UP`, inter-only) and Filter `26` / Tag 1 Kind `14` (`TEMP_SPAN8_DELTA`, inter-only):**
  Require `inter == true` (`Corrupt` if `inter == false`). Admit ANY
  `(channels, sample)` in `CH_ALL × S_FAST_LZ` with `bpp ∈ {1, 2, 3, 4}`.
  Variable-size self-describing in-place temporal span/row filter with
  worst-case bound `temp_span8_len_cap = ceil(h / 8) + ceil(h * ceil(w / 8) / 4) + w * h * bpp`:

  ```text
  temp_span8_up_body    := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], literals[lit_px * bpp]
  temp_span8_delta_body := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], deltas[delta_px * bpp], literals[lit_px * bpp]
  ```

  1. **`row_flags`:** `ceil(h / 8)` bytes, 1 bit per row `y = 0..h` LSB-first
     (`bit(y) = (row_flags[y >> 3] >> (y & 7)) & 1`). Unlike intra `SPAN8_SKIP`,
     **`bit(0)` IS allowed to be `1`** (row 0 unchanged from `prev`). Any unused
     high bits in the final byte (when `h & 7 != 0`) MUST be `0` (`Corrupt`
     otherwise). Let `kept_rows = popcount(row_flags)` and
     `coded_rows = h - kept_rows`. When `coded_rows == 0`, `ops_len = 0` and
     `expanded_len = ceil(h / 8)`.
  2. **`ops`:** Partition each coded row horizontally into `sp_cnt = ceil(w / 8)`
     spans `sx = 0..sp_cnt`, covering pixels `[x .. x + sw)` where `x = sx * 8`
     and `sw = min(8, w - x)`. `total_ops = coded_rows * sp_cnt`, packed 2 bits
     per op LSB-first across `ops_len = ceil(total_ops / 4)` bytes in raster
     order across coded rows only. Any unused high bits in the final byte (when
     `total_ops & 3 != 0`) MUST be `0` (`Corrupt` otherwise).

     | Op | Name | Payload consumed | In-place reconstruction for span `[x .. x + sw)` on row `y` |
     |---|---|---|---|
     | `0` | `KEEP_PREV` | `0` bytes | Leave `output[y][x .. x + sw)` untouched (matches `prev`). |
     | `1` | `SOLID` | `bpp` bytes from `solids` | Overwrite all `sw` pixels with that single pixel. |
     | `2` | `COPY_UP1` (`TempSpan8Up`) | `0` bytes | Copy `[x .. x + sw)` from reconstructed row `y - 1` of `output`. **Forbidden on `y == 0`** (`Corrupt`). |
     | `2` | `DELTA_PREV` (`TempSpan8Delta`) | `sw * bpp` bytes from `deltas` | Add `sw * bpp` wrapping byte deltas mod 256 directly in place onto `output[y][x .. x + sw)`. Allowed on `y == 0`. |
     | `3` | `LITERAL` | `sw * bpp` bytes from `literals` | Overwrite `output[y][x .. x + sw)` with `sw` raw packed pixels. |

  3. **Exact length and row-0 validation (before mutating `output`):**
     For `TempSpan8Up`, if `bit(0) == 0` (row 0 is coded), any op `2`
     (`COPY_UP1`) in row 0's `sp_cnt` ops MUST fail as `Corrupt` before writing
     `output`. Count `solid_cnt` (total `1` ops), `delta_px` (sum of `sw` over
     all `2` ops for `TempSpan8Delta`, `0` for `TempSpan8Up`), and `lit_px`
     (sum of `sw` over all `3` ops).
     `expanded_len = row_flags_len + ops_len + (solid_cnt + delta_px + lit_px) * bpp`;
     decompressed byte length `!= expanded_len` is `Corrupt`.
  4. **Decode order:** For `y = 0..h`, if `bit(y) == 1`, leave row `y` of
     `output` untouched; otherwise consume `sp_cnt` ops sequentially, advancing
     `solids`, `deltas` (for `TempSpan8Delta`), and `literals` in lockstep.

---

### 12.4 Resource Limits, Decoder Admission Order, and Error Classes

A conforming decoder MUST enforce admission in the following order so malformed
or oversized inputs fail before allocating unbounded memory or performing
unadmitted work:

1. **Container, header, feature mask, and profile:** validate container framing,
   outer features (`Unsupported` for unknown/uncompiled features), output pixel
   and dimension limits (`TooLarge`), and any requested `CodingProfile`
   (`Unsupported`).
2. **Setup framing and numeric head:** parse `present` (unknown bits →
   `Unsupported`), verify feature declarations, format compatibility,
   standalone/Quick rules, `lanes`, `stripe_rows`, and `group_cols` (`Corrupt`),
   and run `CodingProfile::check_numeric` (`Unsupported`).
3. **Retained setup objects:** if `H_ZSTD_DICT` is set, check
   `1 <= context_len <= 65,552`, admit `context_len + 128` retained working
   bytes against the session budget (`TooLarge` if exceeded), then eagerly
   validate `SharedZstdContext` (`Corrupt` on bad flags/magic/dictionary). Parse
   any optional section 6.2 `scoped_checks` suffix and verify zero trailing
   setup bytes.
4. **Caller output extent:** before decoding into caller storage, verify
   `stride >= w * bpp` and `output.len() >= (h - 1) * stride + w * bpp`
   (`InvalidInput` otherwise).
5. **Group identity and geometry bounds:** check `unit_id` against the tile
   schedule (`Corrupt`), strip any `GroupPixels` check trailer, and verify that
   at least one enabled coder accepts `(w, h, bpp)` (`TooLarge` if none fits).
6. **Per-group working memory and work-unit admission** (performed before
   reading group coder bytes; failure returns `TooLarge`):
   - **Tag 1 `execution_cost(w, h, bpp)`:**
     - `raw = w * h * bpp`
     - `filtered = min(raw + ceil(raw / 2) + 16 * h, 2,093,056)`
     - `working_bytes = 3 * filtered + 2 * w * bpp + 32,768`
     - `work_units = 12 * filtered + 128 + h`
   - **Tag 2 `execution_cost(w, h, bpp)`:**
     - `pixels = w * h * bpp`, `raw = pixels + h`
     - If `bpp ∈ {1, 2}`: `raw = max(raw, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - If `bpp == 3`: `raw = max(raw, w * h + ceil(h / 4) + 1 + 768, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - If `bpp == 4`: `raw = max(raw, w * h + ceil(h / 4) + 1 + 1024, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - `raw = min(raw, 2,093,056)`
     - `codec_scratch = max(1,150,000, 800,000 + raw)` (covers both `misa77`
       Entropy scratch and `MinLZ` SIMD scratch because `codec` is read after
       admission)
     - `working_bytes = raw + 2 * w * bpp + codec_scratch`
     - `work_units = 8 * raw + h + 64`
   - **Multi-coder hybrid rule (Quick and non-Quick unified):** when multiple
     coders are enabled in setup, a group rectangle is admitted if at least one
     enabled coder accepts its geometry (`TooLarge` if none fits). Admit the
     **sum** of `working_bytes` across all enabled coders whose `group_fits`
     holds (accounting for scratch retained across groups on a worker) and the
     **maximum** of `work_units`. At dispatch, each group independently enforces
     its selected coder's own `group_fits` bound (`TooLarge` if that coder's
     bound is exceeded — for example, a Quick Tag 1 + Tag 2 hybrid accepts a
     group rectangle that fits Tag 2's `h * (w * bpp + 1) <= 2,093,056` bound
     but exceeds Tag 1's `h * (w * bpp + 16) <= 2,093,056` bound when coded with
     Tag 2, and rejects it as `TooLarge` if dispatched to Tag 1). Charge upfront
     + per-row work in a single budget update and trim unused per-row credit on
     early failure.
7. **Reference-group admission:** when `inter == true`, Tag 1 (`H_ZSTD_GROUPS`)
   and Tag 2 (`H_FAST_LZ`) are admitted; Tag 0 adaptive model tables whose
   models do not support inter (`ClusteredRes`, `Nctx`) MUST still be rejected
   as `Unsupported`.
8. **Coder-tag dispatch:** implicit when `coder_count == 1`; explicit 1-byte
   tag `0/1/2` when `coder_count >= 2` (missing, disabled, or `>= 3` →
   `Corrupt`).
9. **Pre-allocation codec envelope check & decompression:**
   - Tag 1: read `kind` + kind header; for `C = 1` palettes, reject trailing
     bytes (`Corrupt`) and fill without frame; otherwise validate full single-
     segment Zstd header, `size == S`, envelope cap, and block walk BEFORE
     allocating `data` + `row_ring`, then decompress exact `frame.len()` → `S`
     bytes.
   - Tag 2: read `filter` + `codec`; reject reserved bit `0x80`, unknown codec
     `>= 2`, unknown/uncompiled filter, or format mismatch (`Corrupt`); compute
     `max_cap = min(raw_len, 2,093,056)`; for `misa77`, verify the 8-byte header
     `decompressed_size` BEFORE allocating `raw`; decompress into fallibly
     reserved `raw`, checking exact `input_consumed == payload.len()` and
     `written == expanded_len`.
10. **Filter validation, row-wise inverse, and pixel checks:** validate all
    selector/index/flag/op invariants (`Corrupt`), run row-wise inverse checking
    cooperative cancellation each row (`Cancelled`), and verify any declared
    `GroupPixels`, `TilePixels`, or `pSUM` digests (`Corrupt` on mismatch).

#### Error classes

| Error class | Trigger conditions |
|---|---|
| `Corrupt` | Malformed wire syntax; truncated fields; trailing bytes; noncanonical/overflowing varints; missing declared feature for an enabled presence bit; `H_ZSTD_DICT` without `H_ZSTD_GROUPS`; `H_QUICK_BITS` or incompatible image format with Tag 1 / Tag 2; invalid `lanes`/`stripe_rows`/`group_cols`; invalid `SharedZstdContext` flags/length/magic/dictionary; invalid or disabled group tag (`>= 3`); invalid Tag 1 kind (`>= 16`), subkind, flags, frame header/envelope/block/dict-ID, or trailing frame bytes; invalid Tag 2 filter (`>= 27`, or `13..=14` without `extended`), codec (`>= 2` or bit `0x80`), format mismatch, decompression error, or size mismatch; inter-only Tag 1 kind (`11..=14`) or Tag 2 filter (`23..=26`) when `inter == false`; invalid row modes, row-0 vertical modes, nonzero padding bits, palette index `>= C`, invalid `Span8Skip` row-0 copy/`COPY_UP1`/`COPY_LEFT8`, or invalid `TempSpan8` tail bits / row-0 `COPY_UP1` / exact body length; checksum mismatch. |
| `Unsupported` | Unknown outer feature bits (`>= 39`) or uncompiled feature (e.g., `extended` samples in baseline build); unknown setup presence bits (`2`, `>= 9`, or `5..=8` in V2/V3); nested numeric definition presence bits `>= 2`; reference-group reconstruction (`inter == true`) on Tag 0 `ClusteredRes`/`Nctx` adaptive models; image outside a requested `CodingProfile`. |
| `TooLarge` | Group geometry outside `group_fits` (`w * h > 524,288`, Tag 1 `h * (w * bpp + 16) > 2,093,056`, or Tag 2 `w * h * bpp + h > 2,093,056`); integer overflow in length calculations; exceeding caller `DecodePolicy` / `Limits` (output, input, working memory, work units, chunks, units) or fallible allocation failure. |
| `InvalidInput` | Caller-supplied output buffer too small or `stride < w * bpp`. |
| `Cancelled` | Cooperative cancellation signal tripped during setup, decompression, or per-row filter inversion. |

---

### 12.5 Conformance Vector Suite (Tags 1 and 2)

Tiny `.imi` conformance vectors (standalone stills and 2-frame `aNIM`/`fRAM`
dependent animations) live under `imij/tests/vectors/v4_byte_filters/`
(`pos/`: 152 files — 112 standalone + 40 inter, max 14,903 B; `neg/`: 120 files
— 104 standalone + 16 inter, max 4,668 B; manifests `MANIFEST_POS.tsv`,
`MANIFEST_NEG.tsv`, `MANIFEST_INTER_POS.tsv`, and `MANIFEST_INTER_NEG.tsv`).
They are embedded via `include_bytes!` and verified in:

- `imij/tests/suite/v4_byte_filter_conformance.rs`: every `archmage` SIMD tier
  permutation (`scalar`, SSE/AVX2/AVX-512, AArch64 NEON, `wasm32-wasip1`
  scalar and `+simd128`), strided sentinel padding, `StreamDecoder`,
  `FrameDecoder`, `CodingProfile`, and `1/2/4/8` worker threads on multi-group
  intra and inter files.
- `imij/tests/v4_byte_filter_spec_oracle/`: an independent clean-room
  decoder implemented strictly from this section (zero shared container, setup,
  framing, or filter code with `imij`), verifying exact pixel XXH3-128 on all
  152 positive vectors (112 standalone + 40 2-frame inter) and exact error-class
  match (`Corrupt`, `Unsupported`, `TooLarge`) on all 120 negative vectors
  (104 standalone + 16 inter).

*Implementer summary — unified MSB-first multi-byte plane ordering across Section 12:*
Every multi-byte byte-split filter in Section 12 places byte planes in
**MSB-first, significance-grouped order** (`byte_{B-1}` down to `byte_0`),
keeping all channels at the same byte significance contiguous:
- Tag 1 kind `10` (`Wide16Split`): `[c0_hi, ..., c_{ch-1}_hi, c0_lo, ..., c_{ch-1}_lo]`, no zigzag.
- Tag 1 kind `15` (`GenericSplit`, `flags ∈ {1, 2}`): `sb * ch` byte planes (`byte_{sb-1}` across `c0..c_{ch-1}` down to `byte_0`), no zigzag.
- Tag 2 filters `4..=6` (`PGD_*16` / `SPLIT16_GRAY`): `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, no zigzag.
- Tag 2 filters `10..=12`, `18` (16-bit planar): `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, with `zigzag16`.
- Tag 2 filters `13..=14` (32/64-bit wide): `B` byte planes (`p = 0` is `byte_{B-1}` MSB, ..., `p = B-1` is `byte_0` LSB) over pixel-interleaved words, with total-order bijection and word-width `zigzag`.

#### Standalone positive vectors (112 files; expected pixel XXH3-128 over little-endian tightly packed raster)

| Vector (`pos/<name>.imi`) | Tag | Coverage | Format | `w×h` | Bytes | Expected pixel XXH3-128 |
|---|---|---|---|---|---|---|
| `t1_k0_rgb8_raw_planes` | T1 | kind 0 RawPlanes | Rgb U8 | 35×11 | 1213 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k1_rgb8_pal_c1` | T1 | kind 1 PalettePacked C=1 (no frame) | Rgb U8 | 19×7 | 49 | `9fa5f846fe243f81b0a421d7c977ced3` |
| `t1_k1_rgb8_pal_c2` | T1 | kind 1 PalettePacked C=2 (1 bpp) | Rgb U8 | 35×9 | 106 | `f517ce0f31ac5f1af00b0ca6bac0e2ac` |
| `t1_k1_rgb8_pal_c3` | T1 | kind 1 PalettePacked C=3 (2 bpp) | Rgb U8 | 35×9 | 145 | `b4863be2a63609817f813f1928e1d33f` |
| `t1_k1_rgb8_pal_c5` | T1 | kind 1 PalettePacked C=5 (4 bpp) | Rgb U8 | 35×9 | 235 | `39e01aee4619dfe682c86c83065ac55b` |
| `t1_k1_rgb8_pal_c256` | T1 | kind 1 PalettePacked C=256 (8 bpp) | Rgb U8 | 19×15 | 1112 | `66dce43d292991dd8083b50e63aaa52c` |
| `t1_k2_rgb8_pal_rowmix_c1` | T1 | kind 2 PaletteRowMix C=1 (no frame) | Rgb U8 | 17×7 | 49 | `29d17f3abc91da8191ef2e04579befa3` |
| `t1_k2_rgb8_pal_rowmix` | T1 | kind 2 PaletteRowMix C=11 all M2 pal ops | Rgb U8 | 35×11 | 365 | `17d00583326cf469598f5fb7c96fb0eb` |
| `t1_k3_rgb8_sg_sub_planes` | T1 | kind 3 SgSubPlanes | Rgb U8 | 35×11 | 1213 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k4_rgb8_sg_rowmix_planes` | T1 | kind 4 SgRowMixPlanes M2 | Rgb U8 | 35×11 | 1216 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k5_rgb8_packed_rowmix_nosg` | T1 | kind 5 PackedRowMix sg=0 | Rgb U8 | 35×11 | 1217 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k5_rgb8_packed_rowmix_sg` | T1 | kind 5 PackedRowMix sg=1 | Rgb U8 | 35×11 | 1217 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k6_rgb8_sg_rowmix6_planes` | T1 | kind 6 SgRowMix6Planes M4 0..=6 | Rgb U8 | 35×11 | 1219 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k7_rgb8_packed_rowmix6_nosg` | T1 | kind 7 PackedRowMix6 sg=0 M4 0..=6 | Rgb U8 | 35×11 | 1189 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k7_rgb8_packed_rowmix6_sg` | T1 | kind 7 PackedRowMix6 sg=1 M4 0..=6 | Rgb U8 | 35×11 | 1189 | `f6f0802e16f728b635f6305969a733e0` |
| `t1_k8_s0_gray8_raw` | T1 | kind 8/0 Gray8 Raw | Gray U8 | 35×11 | 445 | `2fcf6b803fba5d043e01ddb42f62f1ce` |
| `t1_k8_s1_gray8_rowmix` | T1 | kind 8/1 Gray8 RowMix M2 | Gray U8 | 35×11 | 448 | `2fcf6b803fba5d043e01ddb42f62f1ce` |
| `t1_k9_s0_rgba8_opaque_rgb` | T1 | kind 9/0 RGBA8 OpaqueRgb(kind 4) | Rgba U8 | 35×11 | 1219 | `54400765b9a3609f52fb6d8a2d85fe3d` |
| `t1_k9_s0_rgba8_opaque_c1` | T1 | kind 9/0 RGBA8 OpaqueRgb(kind 1 C=1) | Rgba U8 | 17×7 | 52 | `f7a895fb335646744926fb726534bce5` |
| `t1_k9_s1_rgba8_pal_c1` | T1 | kind 9/1 RGBA8 Palette C=1 (no frame) | Rgba U8 | 17×7 | 52 | `3b4b8cee9b9b4d19374ebced9a7b4d16` |
| `t1_k9_s1_rgba8_pal_rowmix` | T1 | kind 9/1 RGBA8 Palette C=9 rowmix | Rgba U8 | 35×11 | 361 | `2e6bf0f9f15f5f6ef05671161b644e9f` |
| `t1_k9_s2_rgba8_4plane_nosg` | T1 | kind 9/2 RGBA8 4PlaneRowMix sg=0 | Rgba U8 | 35×11 | 1604 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t1_k9_s2_rgba8_4plane_sg` | T1 | kind 9/2 RGBA8 4PlaneRowMix sg=1 | Rgba U8 | 35×11 | 1604 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t1_k9_s3_rgba8_packed_nosg` | T1 | kind 9/3 RGBA8 PackedRowMix sg=0 | Rgba U8 | 35×11 | 1604 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t1_k9_s3_rgba8_packed_sg` | T1 | kind 9/3 RGBA8 PackedRowMix sg=1 | Rgba U8 | 35×11 | 1604 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t1_k10_gray16` | T1 | kind 10 Wide16Split sg=0 | Gray U16 | 35×11 | 834 | `f3d3e5ab689a8653295466fa51a6dc84` |
| `t1_k10_rgb16_nosg` | T1 | kind 10 Wide16Split sg=0 | Rgb U16 | 35×11 | 2373 | `2a0cf45e32b3bead109f6e8691a89a26` |
| `t1_k10_rgb16_sg` | T1 | kind 10 Wide16Split sg=1 | Rgb U16 | 35×11 | 2373 | `2a0cf45e32b3bead109f6e8691a89a26` |
| `t1_k10_rgba16_sg` | T1 | kind 10 Wide16Split sg=1 | Rgba U16 | 35×11 | 3144 | `c34b858b7e8a7572f7c064f8ed668c99` |
| `t1_k10_rgba_f16_specials` | T1 | kind 10 Wide16Split sg=1 F16 specials | Rgba F16 | 35×11 | 2094 | `2b5a5d0fc30d21c16acaa2daf7c13f8a` |
| `t1_dict_mixed_frames` | T1 | `H_ZSTD_DICT` dict-ID + no-dict | Rgb U8 | 35×24 | 4667 | `f8c5319ce9776aaee6ce948676b986be` |
| `t1_zstd_blocks_raw_rle_two` | T1 | Zstd raw + RLE + 2-block FCS8 frames | Rgb U8 | 35×24 | 1777 | `80cce043bf13efb588895cd2581c6b00` |
| `t2_f0_raw_rgb8_misa_light` | T2 | filter 0 RAW (`misa77` Light) | Rgb U8 | 35×11 | 1211 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f0_raw_gray16_minlz_lit` | T2 | filter 0 RAW (MinLZ Literal) | Gray U16 | 19×9 | 397 | `c069ff65e8017c92c3f6871413e9e05a` |
| `t2_f0_raw_rgba_f32_misa` | T2 | filter 0 RAW (`extended`) | Rgba F32 | 19×7 | 1448 | `785dce8116a11010ae090bc94d5e0b1a` |
| `t2_f1_pgd_rgb8_misa_heavy` | T2 | filter 1 PGD_RGB8 (`misa77` Heavy) | Rgb U8 | 35×11 | 1223 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f1_pgd_rgb8_minlz_classic` | T2 | filter 1 PGD_RGB8 (MinLZ Classic) | Rgb U8 | 35×11 | 1208 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f2_pgd_rgba8_misa` | T2 | filter 2 PGD_RGBA8 | Rgba U8 | 35×11 | 1608 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t2_f3_vdelta_gray8_misa` | T2 | filter 3 VDELTA_GRAY8 | Gray U8 | 35×11 | 453 | `2fcf6b803fba5d043e01ddb42f62f1ce` |
| `t2_f4_pgd_rgb16_u16` | T2 | filter 4 PGD_RGB16 | Rgb U16 | 35×11 | 2378 | `b985a462c74afbb1518a2a92175319c5` |
| `t2_f4_pgd_rgb16_f16` | T2 | filter 4 PGD_RGB16 F16 (MinLZ Classic) | Rgb F16 | 35×11 | 1975 | `4f823d2e9f1c7b3a51ec2251195fc09a` |
| `t2_f5_pgd_rgba16_u16` | T2 | filter 5 PGD_RGBA16 | Rgba U16 | 35×11 | 3149 | `a2246b4cb87e8cde17d336a1b2beb7a7` |
| `t2_f6_split16_gray_f16` | T2 | filter 6 SPLIT16_GRAY F16 | Gray F16 | 35×11 | 696 | `bc668c31a8a881b14d6b00d6a176eeb1` |
| `t2_f7_planar_rgb8_misa_entropy` | T2 | filter 7 PLANAR_RGB8 (`misa77` Entropy) | Rgb U8 | 35×11 | 1224 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f7_planar_rgb8_minlz_simd` | T2 | filter 7 PLANAR_RGB8 (MinLZ SIMD block) | Rgb U8 | 128×96 | 8507 | `096bc64206b16b977214e4c27af30322` |
| `t2_f8_planar_rgba8` | T2 | filter 8 PLANAR_RGBA8 | Rgba U8 | 35×11 | 1612 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t2_f9_planar_gray8` | T2 | filter 9 PLANAR_GRAY8 | Gray U8 | 35×11 | 449 | `2fcf6b803fba5d043e01ddb42f62f1ce` |
| `t2_f10_planar_rgb16_u16` | T2 | filter 10 PLANAR_RGB16 | Rgb U16 | 35×11 | 2380 | `c9e57aa35382f77a5ea7b3cfb64ab265` |
| `t2_f11_planar_rgba16_f16` | T2 | filter 11 PLANAR_RGBA16 F16 specials | Rgba F16 | 35×11 | 2345 | `da9e8fbe06d4d22915c1ea8b2b46c03f` |
| `t2_f12_planar_gray16_u16` | T2 | filter 12 PLANAR_GRAY16 | Gray U16 | 35×11 | 835 | `27638cd72c170bdf3b36db2998d35211` |
| `t2_f13_ordered_u32_gray` | T2 | filter 13 ORDERED_WIDE (`extended`) | Gray U32 | 35×9 | 1053 | `5e838409dfee09f9599474af07a405be` |
| `t2_f13_ordered_i32_grayalpha` | T2 | filter 13 ORDERED_WIDE (`extended`) | GrayAlpha I32 | 19×9 | 1150 | `aa01a0a0b45acb892df7de0f91c6b8f3` |
| `t2_f13_ordered_f32_rgb` | T2 | filter 13 ORDERED_WIDE (`extended` specials) | Rgb F32 | 19×9 | 1404 | `b1dfab618cc8b5ae044a03622b4fdd1d` |
| `t2_f13_ordered_u64_rgba` | T2 | filter 13 ORDERED_WIDE (`extended`) | Rgba U64 | 11×7 | 1619 | `0e88cb91d92153ad876e07b1d508d22c` |
| `t2_f13_ordered_i64_scalar` | T2 | filter 13 ORDERED_WIDE (`extended`) | Scalar I64 | 19×7 | 788 | `f127bb40b2b72733c63eb23c210bcbc2` |
| `t2_f13_ordered_f64_gray` | T2 | filter 13 ORDERED_WIDE (`extended`) | Gray F64 | 19×7 | 615 | `7f37387f820a30abfdbb43d47845e1e4` |
| `t2_f14_planar_u32_rgba` | T2 | filter 14 PLANAR_WIDE (`extended`) | Rgba U32 | 19×9 | 2234 | `6e781d617365907746df6e1ea25cd1fb` |
| `t2_f14_planar_i32_rgb` | T2 | filter 14 PLANAR_WIDE (`extended`) | Rgb I32 | 19×9 | 1730 | `ac4223c171374341d732a0d4b964ca0d` |
| `t2_f14_planar_f32_grayalpha` | T2 | filter 14 PLANAR_WIDE (`extended` specials) | GrayAlpha F32 | 19×9 | 1051 | `d506f899eed806c5a326ab1550347fd5` |
| `t2_f14_planar_u64_gray` | T2 | filter 14 PLANAR_WIDE (`extended`) | Gray U64 | 19×9 | 1203 | `d09fd18ea42dbd112a4d8dd222a3e77c` |
| `t2_f14_planar_i64_rgb` | T2 | filter 14 PLANAR_WIDE (`extended`) | Rgb I64 | 11×9 | 1986 | `c86b6de9054eefdf98580f8fd68c7914` |
| `t2_f14_planar_f64_rgba` | T2 | filter 14 PLANAR_WIDE (`extended`) | Rgba F64 | 11×9 | 1358 | `85b21f0456de074bbcb7e5a7d0cc515e` |
| `t2_f15_rowmix_rgb8` | T2 | filter 15 ZSTD_ROWMIX | Rgb U8 | 35×11 | 1225 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f15_rowmix_rgba8` | T2 | filter 15 ZSTD_ROWMIX | Rgba U8 | 35×11 | 1611 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t2_f16_rowmix_sg_rgb8` | T2 | filter 16 ZSTD_ROWMIX_SG | Rgb U8 | 35×11 | 1225 | `f6f0802e16f728b635f6305969a733e0` |
| `t2_f16_rowmix_sg_rgba8` | T2 | filter 16 ZSTD_ROWMIX_SG | Rgba U8 | 35×11 | 1611 | `2e7136ddd1f5c664e6b09f05726588aa` |
| `t2_f17_pal_rgb8_c1` | T2 | filter 17 ZSTD_PALETTE C=1 | Rgb U8 | 19×7 | 60 | `9fa5f846fe243f81b0a421d7c977ced3` |
| `t2_f17_pal_rgb8_c2` | T2 | filter 17 ZSTD_PALETTE C=2 | Rgb U8 | 35×9 | 116 | `be40057f9c13e75b2f12964a09da8929` |
| `t2_f17_pal_rgb8_c4` | T2 | filter 17 ZSTD_PALETTE C=4 | Rgb U8 | 35×9 | 159 | `a5ca332e8a0f9c7b983152b62edc6b36` |
| `t2_f17_pal_rgb8_c16` | T2 | filter 17 ZSTD_PALETTE C=16 | Rgb U8 | 35×9 | 278 | `866e4700714e67cf5632aafdfa2016dd` |
| `t2_f17_pal_rgb8_c20` | T2 | filter 17 ZSTD_PALETTE C=20 | Rgb U8 | 35×9 | 443 | `ecf22f0e46e5b64854dd9936043642f1` |
| `t2_f18_planar_plain_ga_u8` | T2 | filter 18 PLANAR_PLAIN | GrayAlpha U8 | 35×11 | 837 | `1ba6b657ad8cc389f9b416bbd2141fcc` |
| `t2_f18_planar_plain_cmyk_u8` | T2 | filter 18 PLANAR_PLAIN | Cmyk U8 | 35×11 | 1612 | `4f667f1bb136421f7bec22d8614d465c` |
| `t2_f18_planar_plain_oklab_u16` | T2 | filter 18 PLANAR_PLAIN | Oklab U16 | 35×11 | 2381 | `7ffe5f73b1793998cceebc64a72d14c6` |
| `t2_f18_planar_plain_oklaba_f16` | T2 | filter 18 PLANAR_PLAIN F16 specials | OklabAlpha F16 | 35×11 | 2443 | `3743809d5273a7468d0732927f0517f3` |
| `t2_f18_planar_plain_scalar_u16` | T2 | filter 18 PLANAR_PLAIN | Scalar U16 | 35×11 | 835 | `1742c9570bdd6cad92cd46d5070c8024` |
| `t2_f18_planar_plain_rgb_i8` | T2 | filter 18 PLANAR_PLAIN (`extended` sign-flip) | Rgb I8 | 35×11 | 1225 | `3403cda4fe033c76917a7782bffe218c` |
| `t2_f18_planar_plain_rgba_i16` | T2 | filter 18 PLANAR_PLAIN (`extended` sign-flip) | Rgba I16 | 35×11 | 3153 | `5772031f1946b2a9d0c7e8dbcf305992` |
| `t2_f19_raw_planes_ga_u8` | T2 | filter 19 ZSTD_RAW_PLANES | GrayAlpha U8 | 35×11 | 838 | `83260d703abb4380e7f18347cb035de0` |
| `t2_f19_raw_planes_rgb_u8` | T2 | filter 19 ZSTD_RAW_PLANES | Rgb U8 | 35×11 | 1222 | `1e259f796319d4ff31ca1e4a49b38924` |
| `t2_f19_raw_planes_cmyk_u8` | T2 | filter 19 ZSTD_RAW_PLANES | Cmyk U8 | 35×11 | 1608 | `4f5430fb4b71e96cd23efe2184a1fc57` |
| `t2_f19_raw_planes_rgba_i8` | T2 | filter 19 ZSTD_RAW_PLANES (`extended`) | Rgba I8 | 35×11 | 1609 | `97a4115515c29390456a69a3974defb0` |
| `t2_f20_opaque_rgba_wrap_planar` | T2 | filter 20 OPAQUE_RGBA_RGB(7) | Rgba U8 | 35×11 | 1233 | `54400765b9a3609f52fb6d8a2d85fe3d` |
| `t2_f20_opaque_rgba_wrap_pal_c1` | T2 | filter 20 OPAQUE_RGBA_RGB(17 C=1) | Rgba U8 | 19×7 | 62 | `f5ad4978e681ff59efa965d0e65ea28a` |
| `t2_f21_pal_rowmix_rgb8_c1` | T2 | filter 21 ZSTD_PALETTE_ROWMIX C=1 | Rgb U8 | 19×7 | 60 | `9fa5f846fe243f81b0a421d7c977ced3` |
| `t2_f21_pal_rowmix_rgb8` | T2 | filter 21 ZSTD_PALETTE_ROWMIX C=12 | Rgb U8 | 35×11 | 492 | `a916acdfe7c344f66c64f3474b9415e5` |
| `t2_f21_pal_rowmix_rgba8_c1` | T2 | filter 21 ZSTD_PALETTE_ROWMIX C=1 | Rgba U8 | 19×7 | 62 | `e459dbc21451ae673d6725cb40768e11` |
| `t2_f21_pal_rowmix_rgba8` | T2 | filter 21 ZSTD_PALETTE_ROWMIX C=12 | Rgba U8 | 35×11 | 505 | `5103bb06cb9cd5060cf8750e8d52eaef` |
| `t2_f22_span8_rgb8` | T2 | filter 22 SPAN8_SKIP (`misa77` Light) | Rgb U8 | 133×13 | 1670 | `6979e0db5ba218f57f4888bfd590b70a` |
| `t2_f22_span8_rgba8` | T2 | filter 22 SPAN8_SKIP (MinLZ Classic) | Rgba U8 | 69×13 | 1135 | `fa469e31400995231b840c08da79c681` |
| `hyb_t1_t2_multigroup` | HYB | Tag 1 + Tag 2 multi-group (8 groups, 4 tiles) | Rgb U8 | 70×48 | 10266 | `e3af53c4a03c9deac51e1c253611c44b` |
| `hyb_t1_t2_single_tag_used` | HYB | Tag 1 + Tag 2 setup using only tag 2 | Rgb U8 | 35×16 | 1771 | `1215fe21303812d956b22d43bdb7333d` |
| `hyb_t1_t2_quick_t2_only_geom` | HYB | Quick Tag 1 + Tag 2 hybrid (fits Tag 2 only) | Rgba U8 | 256×2040 | 66 | `31bf3e4ae219a07f45022590e809261b` |
| `t1_k8_s0_scalar_u8_raw` | T1 | kind 8/0 Scalar U8 Raw | Scalar U8 | 35×11 | 446 | `7c065e96a56ce5e1c1446ad8c91b3c85` |
| `t1_k8_s1_scalar_u8_rowmix` | T1 | kind 8/1 Scalar U8 RowMix M2 | Scalar U8 | 35×11 | 449 | `7c065e96a56ce5e1c1446ad8c91b3c85` |
| `t1_k10_scalar_u16` | T1 | kind 10 Wide16Split Scalar U16 sg=0 | Scalar U16 | 35×11 | 834 | `f32d06ee022763436645ddd46b2c5513` |
| `t1_k15_f0_grayalpha8_raw` | T1 | kind 15 GenericSplit flags=0 raw | GrayAlpha U8 | 35×11 | 686 | `5096db85b03e7948c7e4a4dfd4bb0c11` |
| `t1_k15_f1_grayalpha8_bplanes` | T1 | kind 15 GenericSplit flags=1 byte-planes | GrayAlpha U8 | 35×11 | 691 | `5096db85b03e7948c7e4a4dfd4bb0c11` |
| `t1_k15_f2_grayalpha8_rowmix` | T1 | kind 15 GenericSplit flags=2 byte-planes+rowmix | GrayAlpha U8 | 35×11 | 683 | `5096db85b03e7948c7e4a4dfd4bb0c11` |
| `t1_k15_f1_rgb_f32_bplanes` | T1 | kind 15 GenericSplit flags=1 (`extended`) | Rgb F32 | 19×9 | 2136 | `88fe2c32c826fedf22cf0c9a0ff2a838` |
| `t1_k15_f2_gray_f64_rowmix` | T1 | kind 15 GenericSplit flags=2 (`extended`) | Gray F64 | 19×7 | 1151 | `69de9beba928c9693d3c6246c09d4e98` |
| `t1_k15_f2_cmyk8_rowmix` | T1 | kind 15 GenericSplit flags=2 | Cmyk U8 | 35×11 | 1240 | `d104a68f076eb5d680fcec052683cc45` |
| `t1_k0_perceptual8_raw_planes` | T1 | kind 0 RawPlanes Perceptual U8 | Perceptual U8 | 35×11 | 989 | `967d5bb902177f8bdc31784509c3d037` |
| `t1_k10_grayalpha16` | T1 | kind 10 Wide16Split GrayAlpha U16 sg=0 | GrayAlpha U16 | 35×11 | 1244 | `77c5d40c560e8ad2bb7b3500025adb71` |
| `t1_k10_cmyk_i16` | T1 | kind 10 Wide16Split Cmyk I16 sg=0 (`extended`) | Cmyk I16 | 35×11 | 2267 | `51858bd1aada7927d33cc7eb62679c60` |
| `t2_f3_vdelta_scalar8` | T2 | filter 3 VDELTA_GRAY8 Scalar U8 | Scalar U8 | 35×11 | 477 | `f92c69490c7b50b13a520204d1273d05` |
| `t2_f9_planar_scalar8` | T2 | filter 9 PLANAR_GRAY8 Scalar U8 | Scalar U8 | 35×11 | 455 | `1c33a0cd5e0b209e5948b4c51461b0b8` |
| `t2_f22_span8_gray16` | T2 | filter 22 SPAN8_SKIP Gray U16 (`bpp=2`) | Gray U16 | 69×13 | 1751 | `b6bf5c4957622f46a4d91479c265080f` |
| `t2_f22_span8_grayalpha8` | T2 | filter 22 SPAN8_SKIP GrayAlpha U8 (`bpp=2`) | GrayAlpha U8 | 69×13 | 1750 | `b1d1b031ec1ab43bea7e6587845dce66` |
| `t2_f22_span8_scalar_u32` | T2 | filter 22 SPAN8_SKIP Scalar U32 (`bpp=4`, `extended`) | Scalar U32 | 69×13 | 3377 | `efc72980e95b0156761a76d213c5ecaf` |
| `t2_f22_span8_scalar_f32` | T2 | filter 22 SPAN8_SKIP Scalar F32 (`bpp=4`, `extended`) | Scalar F32 | 69×13 | 3377 | `10a81b204d6f33124035bbe086d2f027` |
| `t2_f19_raw_planes_perceptual8` | T2 | filter 19 ZSTD_RAW_PLANES Perceptual U8 | Perceptual U8 | 35×11 | 1251 | `5a29c268708d389eeb8595bb417a2b6f` |

#### Inter-frame positive vectors (40 2-frame animations; full hashes in `MANIFEST_INTER_POS.tsv`)

| Vector (`pos/<name>.imi`) | Tag | Coverage | Format | `w×h` | Bytes | Frame 1 pixel XXH3-128 |
|---|---|---|---|---|---|---|
| `inter_t1_k11_rgb8_temp_sub` | T1 | kind 11 TempSub (inter) | Rgb U8 | 35×13 | 2040 | `de1a318d24ee816143186a79e6220599` |
| `inter_t1_k11_gray8_temp_sub` | T1 | kind 11 TempSub (inter) | Gray U8 | 35×13 | 811 | `5b695aa2a9e98e83dce246a7c3b72cc5` |
| `inter_t1_k11_scalar_u8_temp_sub` | T1 | kind 11 TempSub (inter) | Scalar U8 | 35×13 | 803 | `cc03750d69970426e1fef7f9d504e9dc` |
| `inter_t1_k11_rgb16_temp_sub` | T1 | kind 11 TempSub (inter) | Rgb U16 | 35×13 | 3873 | `a91d3aedf6b48fdfdd5d0a6ab2058bf8` |
| `inter_t1_k11_scalar_f16_temp_sub` | T1 | kind 11 TempSub (inter) | Scalar F16 | 35×13 | 1441 | `947ee2d20d07a3a28df7595e043ac1f3` |
| `inter_t1_k12_rgb8_sg_planar` | T1 | kind 12 TempSubSgPlanar (inter) | Rgb U8 | 35×13 | 2126 | `330be58936b0686af9cce06991532adf` |
| `inter_t1_k12_rgba8_sg_planar` | T1 | kind 12 TempSubSgPlanar (inter) | Rgba U8 | 35×13 | 2796 | `ca5e0bc756dbed6af2ef5e11cc7fcd61` |
| `inter_t1_k13_gray8_span8_up` | T1 | kind 13 TempSpan8Up (inter, bit0=1) | Gray U8 | 35×13 | 707 | `76bae9d7700415673cd68813212540ec` |
| `inter_t1_k14_gray8_span8_delta` | T1 | kind 14 TempSpan8Delta (inter, y=0 delta) | Gray U8 | 35×13 | 713 | `b4c0e2f78a6f5f415741cbde5828ba0d` |
| `inter_t1_k13_scalar_u8_span8_up` | T1 | kind 13 TempSpan8Up (inter, bit0=1) | Scalar U8 | 35×13 | 707 | `cc5f04d5482dae553533c2155f3eebcf` |
| `inter_t1_k14_scalar_u8_span8_delta` | T1 | kind 14 TempSpan8Delta (inter, y=0 delta) | Scalar U8 | 35×13 | 713 | `638f24ba656e0a5aa41ace3465d76681` |
| `inter_t1_k13_rgb8_span8_up` | T1 | kind 13 TempSpan8Up (inter, bit0=1) | Rgb U8 | 35×13 | 1798 | `5632cecc69e5dad288f66e99ad737c4c` |
| `inter_t1_k14_rgb8_span8_delta` | T1 | kind 14 TempSpan8Delta (inter, y=0 delta) | Rgb U8 | 35×13 | 1744 | `007a011df3b49411e1d238c202814de4` |
| `inter_t1_k13_rgba8_span8_up` | T1 | kind 13 TempSpan8Up (inter, bit0=1) | Rgba U8 | 35×13 | 2342 | `bcc506d2c2a2b00787fd4f3c3c34220a` |
| `inter_t1_k14_rgba8_span8_delta` | T1 | kind 14 TempSpan8Delta (inter, y=0 delta) | Rgba U8 | 35×13 | 2260 | `877986146b0a94b4b3a5ed7d4cc88980` |
| `inter_t2_f23_rgb8_misa` | T2 | filter 23 TempSub (misa77) | Rgb U8 | 35×13 | 2280 | `8cd9038a1544cb895271020851e2252b` |
| `inter_t2_f23_scalar_u8_minlz` | T2 | filter 23 TempSub (MinLZ) | Scalar U8 | 35×13 | 810 | `53a47ac27d5054d73c821e82099dcede` |
| `inter_t2_f23_rgb16_misa` | T2 | filter 23 TempSub (misa77) | Rgb U16 | 35×13 | 4248 | `b73c560b669bc69d50b8fcfe7d6f2c90` |
| `inter_t2_f23_rgba_f32_misa` | T2 | filter 23 TempSub (misa77, ext) | Rgba F32 | 35×13 | 10592 | `bd5abbe5db1b510baa725aeedb477847` |
| `inter_t2_f24_rgb8_misa` | T2 | filter 24 TempSubSgPlanar (misa77) | Rgb U8 | 35×13 | 2582 | `a5b47820d9a2fb231ea69f9f45dff270` |
| `inter_t2_f24_rgba8_minlz` | T2 | filter 24 TempSubSgPlanar (MinLZ) | Rgba U8 | 35×13 | 2960 | `1111d848e79388d469daad34913f31bb` |
| `inter_t2_f25_gray8_misa` | T2 | filter 25 TempSpan8Up (misa77, bit0=1) | Gray U8 | 35×13 | 721 | `a3bf704adbd36ccae38feda6c8661bb9` |
| `inter_t2_f26_gray8_misa` | T2 | filter 26 TempSpan8Delta (misa77, y=0 delta) | Gray U8 | 35×13 | 781 | `43fce36fe3aacb27a18bef3afd5d100e` |
| `inter_t2_f25_scalar_u8_minlz` | T2 | filter 25 TempSpan8Up (MinLZ, bit0=1) | Scalar U8 | 35×13 | 706 | `be30d264e17bc23dbedc03aa80e91979` |
| `inter_t2_f26_scalar_u8_minlz` | T2 | filter 26 TempSpan8Delta (MinLZ, y=0 delta) | Scalar U8 | 35×13 | 721 | `d3581eebfe3b1195b8707993d2ba6582` |
| `inter_t2_f25_rgb8_misa` | T2 | filter 25 TempSpan8Up (misa77, bit0=1) | Rgb U8 | 35×13 | 1824 | `83e60c0fbe7835c9dabe6fe769383df1` |
| `inter_t2_f26_rgb8_misa` | T2 | filter 26 TempSpan8Delta (misa77, y=0 delta) | Rgb U8 | 35×13 | 1915 | `918350537a3f30be5779c428f03aea4a` |
| `inter_t2_f25_rgba8_minlz` | T2 | filter 25 TempSpan8Up (MinLZ, bit0=1) | Rgba U8 | 35×13 | 2361 | `e276d5487f63c6b288933f06a5541617` |
| `inter_t2_f26_rgba8_minlz` | T2 | filter 26 TempSpan8Delta (MinLZ, y=0 delta) | Rgba U8 | 35×13 | 2276 | `01b541a4d6cce5ed0b0494a3b1d673da` |
| `inter_t2_f25_all_kept_rows_scalar_u8` | T2 | filter 25 TempSpan8Up all rows kept (coded_rows=0) | Scalar U8 | 19×11 | 358 | `e6789f6eb4cbee60fc12d7c241744471` |
| `inter_hyb_t1_t2_multigroup_rgb8` | HYB | Tag 1 k11..14 + Tag 2 f23..26 multi-group (8 groups, 4 tiles) | Rgb U8 | 70×48 | 14903 | `f1592d94f9c946610263a13421416f09` |
| `inter_t1_k11_grayalpha8_temp_sub` | T1 | kind 11 TempSub GrayAlpha U8 (inter) | GrayAlpha U8 | 35×13 | 1093 | `92fd1508227d847f746506b270ccd28d` |
| `inter_t1_k11_rgb_f32_temp_sub` | T1 | kind 11 TempSub Rgb F32 (inter, `extended`) | Rgb F32 | 19×11 | 2832 | `51a17eb1ae65a30e5da956f64af7c2c6` |
| `inter_t1_k13_gray16_span8_up` | T1 | kind 13 TempSpan8Up Gray U16 (`bpp=2`) | Gray U16 | 35×13 | 1197 | `fbcf60b8a78d462f8c644a7fea0401fa` |
| `inter_t1_k14_grayalpha8_span8_delta` | T1 | kind 14 TempSpan8Delta GrayAlpha U8 (`bpp=2`) | GrayAlpha U8 | 35×13 | 1142 | `a645be3d6184936cb8d3e198728f9669` |
| `inter_t1_k13_scalar_u32_span8_up` | T1 | kind 13 TempSpan8Up Scalar U32 (`bpp=4`, `extended`) | Scalar U32 | 35×13 | 2090 | `7b3a7d47234040d2ff36d014ef62e575` |
| `inter_t2_f25_grayalpha8_span8_up` | T2 | filter 25 TempSpan8Up GrayAlpha U8 (`bpp=2`) | GrayAlpha U8 | 35×13 | 1408 | `de727ee7809e9023fd6efb19e7396797` |
| `inter_t2_f26_gray16_span8_delta` | T2 | filter 26 TempSpan8Delta Gray U16 (`bpp=2`) | Gray U16 | 35×13 | 1349 | `e846e195f1ac36eb3c5d30e0fb1e2644` |
| `inter_t2_f25_scalar_f32_span8_up` | T2 | filter 25 TempSpan8Up Scalar F32 (`bpp=4`, `extended`) | Scalar F32 | 35×13 | 2380 | `e4865f39aeee70621f7ce92821817817` |
| `inter_t2_f26_scalar_u32_span8_delta` | T2 | filter 26 TempSpan8Delta Scalar U32 (`bpp=4`, `extended`) | Scalar U32 | 35×13 | 2268 | `745e4ec761326c75c26338f5830eb4aa` |

#### Negative vectors (120 files: 104 standalone in `MANIFEST_NEG.tsv` + 16 inter in `MANIFEST_INTER_NEG.tsv`)

| Category | Count | Expected error class | Examples (`neg/<name>.imi`) |
|---|---|---|---|
| Unknown / unassigned IDs, codecs, and tags | 13 | `Corrupt` | `neg_t1_unknown_kind_{16,255}`, `neg_t1_rgba8_opaque_old_block2d_k8`, `neg_t2_unknown_filter_{27,255}`, `neg_t2_unknown_codec_2`, `neg_t2_reserved_codec_bit7_0x80`, `neg_hyb_unknown_group_tag_{3,255}`, `neg_hyb_disabled_group_tag_0`, `neg_hyb_missing_group_tag` |
| Inter-only IDs on intra frames & opaque wrappers | 12 | `Corrupt` | `neg_t1_k{11,12,13,14}_inter_false`, `neg_t1_unknown_kind_11`, `neg_t2_f{23,24,25,26}_inter_false`, `neg_t2_unknown_filter_23`, `neg_t1_k9_s0_opaque_inter_inner`, `neg_t2_f20_opaque_inter_inner` |
| Wrong layout / geometry mismatch | 14 | `Corrupt` | `neg_t1_rgb_kind0_on_{gray8,rgba8}`, `neg_t1_wide16_sg_on_gray16`, `neg_t1_k9_s0_opaque_on_cmyk8`, `neg_t2_f1_rgb8_on_rgba8`, `neg_t2_f13_on_u8`, `neg_t2_f14_on_u8`, `neg_t2_f17_pal_on_rgba8`, `neg_t2_f19_rawplanes_on_gray8`, `neg_t2_f20_opaque_{wrap_rgba_f2,recursive_20,on_cmyk8}`, `neg_t2_f22_span8_on_{rgb16,rgba16}` |
| Setup / feature gating / shared context | 14 | `Corrupt` (12), `Unsupported` (2) | `neg_setup_{t1,t2}_missing_feat{34,36}`, `neg_setup_t1_dict_{without_bit5,missing_feat35}`, `neg_setup_{t1,t2}_with_quick_bits`, `neg_setup_quick_lanes_2`, `neg_setup_unknown_present_bit9` (`Unsupported`), `neg_setup_unknown_feat39` (`Unsupported`), `neg_t1_dict_{flags_0,flags_reserved_0x02,bad_magic,trailing_byte,zero_id_in_shared_context}` |
| Truncated packets & trailing bytes | 15 | `Corrupt` | `neg_t1_{empty_body,truncated_frame,trailing_byte_after_frame,concatenated_second_frame,pal_c1_trailing_byte,rgba_pal_c1_trailing_byte}`, `neg_t2_{empty_body,missing_codec_byte,misa_truncated,misa_trailing_byte,minlz_classic_truncated,minlz_classic_trailing_byte,minlz_simd_truncated,f17_pal_c1_trailing_byte,f21_pal_c1_trailing_byte}` |
| Bad sizes, Zstd frame constraints, & geometry caps | 16 | `Corrupt` (11), `TooLarge` (5) | `neg_t1_{fcs_mismatch,non_single_segment,checksum_flag_set,reserved_block_type_3,dict_id_without_context,dict_id_zero_without_context,dict_id_zero_with_context,wrong_dict_id}`, `neg_t1_geometry_too_large` (`TooLarge`), `neg_t2_geometry_{pixels,bytes}_too_large` (`TooLarge`), `neg_hyb_t1_t2_quick_{t1,both}_geom_too_large` (`TooLarge`), `neg_t2_{misa_oversized_header,misa_wrong_fixed_len,minlz_wrong_fixed_len}` |
| Invalid intra filter internals | 20 | `Corrupt` | `neg_t1_m2_{row0_up,nonzero_tail}`, `neg_t1_m4_{row0_paeth,invalid_mode_7,nonzero_tail}`, `neg_t1_{packed_rowmix,wide16}_bad_flags_2`, `neg_t1_k15_bad_flags_3`, `neg_t1_pal_{packed_nonzero_tail,packed_index_oob,rowmix_row0_xorup,rowmix_index_oob}`, `neg_t2_planar_{row0_north,nonzero_tail}`, `neg_t2_span8_{row0_copy,row_flags_tail,ops_tail,copy_up1_row0,copy_left8_x0,short_solids}` |
| Invalid inter frames (`MANIFEST_INTER_NEG.tsv`) | 16 | `Corrupt` | `neg_inter_{t1_k13,t2_f25}_copy_up1_row0`, `neg_inter_{t1_k13,t2_f25}_row_flags_tail`, `neg_inter_{t1_k14,t2_f26}_ops_tail`, `neg_inter_{t1_k13,t2_f26}_bad_body_len`, `neg_inter_t1_k12_on_{gray8,grayalpha8}`, `neg_inter_t2_f24_on_scalar_u8`, `neg_inter_t1_k13_on_rgb16`, `neg_inter_t2_f25_on_rgba16`, `neg_inter_t2_f26_on_rgb16`, `neg_inter_{t1_k11,t2_f23}_wrong_len` |
