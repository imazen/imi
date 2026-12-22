# IMI format, version 1

[Format guide](SPEC.md)

An IMI image starts with a [header](docs/spec/container.md#10-header). It tells you the
dimensions, sample type and features a reader needs. The [DATA chunk](docs/spec/lossless.md#2-data-chunk)
holds the coded image.

To read a crop in an indexed image, start with the [directory](#6-one-index-schema-including-model-definitions).
Use the image geometry to find the [spatial tiles](#51-spatial-tiles-and-physical-order)
that intersect the crop. The directory gives their byte ranges.
A tile brings nearby bytes together for one read. Within the tile, a decoder
can distribute **groups** of work across threads.

To check the whole image, also validate the objects outside the crop.
[Validation scopes](docs/spec/scopes.md#61-counted-scoped-checks) explain what each check covers.

Version 1 is the frozen wire format (`\x89IMI\r\n\x1a\n`, header version `1`).
Pre-freeze development files used signature `IMIJ\r\n\x87\n` (versions `1`–`4`)
and are rejected as `NotImij`.

### Coding profiles

A coding profile constrains an independently addressed IMI v1 image or native
view. Profiles share v1 framing, tile extents, group identities, directories,
forward publication and integrity rules. A profile adds no wire field. The
catalog identifier `complete-v4` is retained as the stable string token for the
unrestricted profile.

| Profile | Admitted coding |
|---|---|
| `narrow-still` | U8 and U16 Gray/GrayAlpha/RGB/RGBA exact numeric or DCT, and exact F16 in those layouts. Every numeric model, including DC and alpha, uses at most 16-bit slots and exact arithmetic. DCT may use adaptive settings and exact overlays. Keep/reference controls are outside the profile. |
| `fixed-8x8-photo` | RGB8 DCT with exact biased-U16 three-component DC (constant components can omit a slot), control 0, and ordinary 8×8 plans and partition zero after resolving settings. Both AC coders are available. |
| `exact-numeric` | Exact numeric coding, including byte-filtered groups and supported signed, wide and floating-point samples. Typed metadata and plane crop access are available. |
| `complete-v4` | All IMI v1 coding, including bounded numeric arithmetic and sequences. A reader's available feature and integrity implementation still applies. |

The three restricted contracts apply to still payloads. Sequence containers
use `complete-v4`. Independent images extracted from them can be checked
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

## 1. Version boundary and unchanged parts

Read the [signature and header](docs/spec/container.md#10-header) first. The
8-byte signature must equal `89 49 4D 49 0D 0A 1A 0A` (`\x89IMI\r\n\x1a\n`) and
the version byte must equal **1**. Return `NotImij` for any other signature and
`Unsupported` for any other version byte.

Use the [shared rules](SPEC.md) for header fields, record and chunk framing,
metadata, feature checks and checksums unless this document overrides them.
Encode integers introduced here as shortest-form unsigned LEB128 values.
Fixed-width end locators keep their stated widths. Never use an ID as an
allocation size.

For lossy images, both AC coders share the rules for defaults, model
definitions and geometry. The format does not preserve the original bytes
of an input JPEG.

v1 writers use `kVAL` v1 for [typed attributes](docs/spec/metadata.md#image-attributes)
on ordinary images, sequence items and inside `sDEF`. The attribute payload,
limits and merge rules are uniform across all items.

Physical transport splitting is outside the image grammar. A complete image
remains one logical byte stream; offsets and checksums refer to that stream.
Its header carries no physical part size or part count. A transport manifest
must supply the mapping from logical offsets to separately stored objects.
Changing that mapping alone does not change image bytes. Spatial tiles below
are codec access units, not transport parts; a part boundary may cross a tile.
This imposes no advance encoded-length requirement on a streaming writer: its
transport can finalize part count and total length when output completes.

Feature bits `0..=21` are dense with zero gaps; bits 22 and up are unassigned
(`Unsupported`). Declare the [features](docs/spec/primitives.md#01-features)
the image uses, including
[adaptive color stripes](docs/spec/lossless.md#241-adaptive-color-stripes-feature-adaptive_color)
when present. Core framing needs no additional feature bit. For example,
declaring only bit `20` (`parametric_cicp`) encodes as the three-byte feature
mask `80 80 40`.

`samples_32` (**feature bit 8**) declares 32-bit sample coding. U32, I32,
F32 and 64-bit sample declarations imply it, including when the actual
coded width is narrower. Lossy DC storage 1 (I32) requires it even when
the output sample type is narrower. `lossy` (**feature bit 9**) is implied by
`coding` 1 or 2 and must be declared explicitly on a lossless outer header that
contains a lossy frame or page. Enclosing sequences declare the features
required by their contained items under the nesting rules. The reference decoder
requires `extended` for `samples_32`; thus it can reject a file using this
capability before decoding DATA. The baseline reference build decodes U8, U16
and F16.

`near_lossless` (feature bit 4) declares bounded residuals in numeric
models. It is independent of sample width and DCT coding. An exact-model
reader may refuse this feature as Unsupported and still decode ordinary
lossy images with exact numeric DC. The Rust `near-lossless` option
supplies the bounded reconstruction kernels. Exact-model builds also
check this capability when entering nested numeric models or independent
plane tile codestreams. A missing required declaration in the local file
is Corrupt. Native view directory and integrity semantics apply to both
reader configurations.

Header channel layouts **5–10** (`5 CMYK`, `6 Oklab`, `7 OklabAlpha`,
`8 Scalar`, `9 Perceptual`, `10 PerceptualAlpha`) all require `pixel_models`
(feature bit **12**) and numeric coding (header `coding` byte `0`); any value
outside `1..=10` is `Corrupt`.

- **8 (`Scalar`)** has one stored numeric component, zero color components, and
  no alpha, with default CICP `(2, 2, 0, 1)` (unspecified primaries and
  transfer, identity matrix, full range). Scalar slot order is its single
  component (hi then lo word for 64-bit samples). Gray (`1`) remains visual
  luminance with the sRGB default.
- **9 (`Perceptual`)** and **10 (`PerceptualAlpha`)** have three perceptual
  color components (plus alpha for `10`), require default/explicit CICP
  `(2, 2, 0, 1)` and critical header record `31` (`HEADER_PARAMETRIC_CICP`) with
  `perceptual_space` (bit 4) set.
- Alpha modes `2` (opaque) and `3` (undefined padding) require
  `alpha_interpretation` (feature bit **11**) and a packed layout with a final
  alpha/padding slot (`2 GrayAlpha`, `4 RGBA`, `7 OklabAlpha`, or
  `10 PerceptualAlpha`).

Structural and admission failures return directly; they must not trigger
an unadmitted checksum rescan on an error path. For parseable files, supported
container checksums are verified under the request's work/cancellation policy.

**Authoritative CICP.** Specified header CICP (standard `F_CICP`,
including omitted `F_CICP` defaulting to sRGB `1/13/0/1`, or extended with
`HEADER_PARAMETRIC_CICP`) is unconditionally authoritative over `iCCP`. An
`iCCP` chunk defines color only when header CICP is explicitly `(2, 2, 0, 1)`
with no `HEADER_PARAMETRIC_CICP` record; encoders writing ICC-authoritative
RGB/Gray images must explicitly emit `F_CICP = (2, 2, 0, 1)`. The same rule
applies to `PlaneDescriptor` color declarations in plane sets.

#### Parametric CICP

`Feature::ParametricCicp = 20`, `HEADER_PARAMETRIC_CICP = 31`.
Critical header record `31` (gated by feature **20**) extends header CICP to full
`zenpixels 0.6.0` color parity without adding bytes to standard H.273 files:
- `flags: varint` (`0` → `Corrupt`; `flags & !0x1F != 0` → `Unsupported`):
  - bit 0: `custom_primaries` (32 B: eight big-endian `i32` `s15Fixed16Number` `[xR, yR, xG, yG, xB, yB, xw, yw]`, requires `CP == 2`, mutually exclusive with bits 3 and 4, invertible projective RGB→XYZ matrix).
  - bit 1: `custom_gamma` (4 B BE `f32` decoding exponent `0.0 < gamma <= 100.0`, requires `TC == 2`, mutually exclusive with bits 2 and 4).
  - bit 2: `hlg_rendering` (12 B BE `f32` triple `peak_nits > 0`, `0 <= black_nits <= 0.01 * peak_nits` rejecting `-0.0`, `0.5 <= system_gamma <= 3.0`, requires `TC == 18`, mutually exclusive with bits 1 and 4).
  - bit 3: `white_point` (8 B: two BE `i32` `s15Fixed16Number` `[xw, yw]`, physical CIE 1931 `xw > 0, yw > 0, xw + yw < 1`, valid only when `CP == 10` XYZ or achromatic Gray/GrayAlpha/mono planar `Y` with `CP == 2`, mutually exclusive with bits 0 and 4).
  - bit 4: `perceptual_space` (1 B: `0=Oklch, 1=CieLab, 2=CieLch, 3=Jzazbz, 4=Jzczhz, 5=Hsl, 6=Hsv`; `>6` → `Unsupported`; mutually exclusive with bits `0..=3`; valid and required ONLY on `Channels::Perceptual (9)` / `PerceptualAlpha (10)` with `Cicp::UNSPECIFIED` and `Coding::Lossless`).
- Plane sets may attach per-plane parametric CICP via critical directory record `103` (`DIRECTORY_PLANE_PARAMETRIC_CICP`, sorted `(plane_index, len, payload)` entries, bit 4 forbidden) and lift `MC != 0` on `Luma`/`ChromaCb`/`ChromaCr` planes.

#### Metadata resource hint

`HEADER_RESOURCE_HINT = 8`.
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
#### Metadata limits and compression

Use the caller's `SecurityProfile` and `MetadataLimits` to bound expanded
metadata, `sMDT` record counts, `cATG` v1 entries and strings, and `kVAL` v1
attributes and strings. Return `Error::TooLarge` when a limit is exceeded.

Writers can automatically select [method 2](docs/spec/byte-pack.md#zstandard-frame)
for `mCMP`, `sMDT`, `cATG` v1 and [tabular manifests](docs/TABULAR_CONVENTION.md).
Validate the single bounded Zstd frame before allocating output.

| Record | Supported values |
|---|---|
| `cALB` v1 | Calibration for 1–255 planes. Bit 9 preserves 64-bit integer `valid_min` and `valid_max` exactly. Bit 10 preserves the bits of a floating-point nodata value. Validate `mask_plane` for `Feature::Planar`. |
| `cATG` v1 | 1–255 planes, `metadata_pack` compression (raw or Zstd), `SparseSigned`, `SparseUnsigned`, `DenseUnsigned` and `DenseSigned`. Labels may be raw bytes. Strings may be empty or contain `'\0'`. |

## 2. Payload setup

Every DATA payload begins with a canonical uvarint setup byte length followed
by exactly that many immutable setup bytes, then the common directory-placement
prefix of section 6, then framed objects. The image header selects numeric
or lossy setup grammar; readers do not probe both. Placement/reservation bytes
are outside setup so a seekable writer can patch them without changing object
integrity contexts.

Choose [numeric setup](docs/spec/numeric.md) or [lossy setup](docs/spec/settings.md)
from the image coding. For multi-plane images follow the [plane rules](docs/spec/planes.md).

## 4. One model definition and one model ID at use

Critical record **63** is a typed model definition, with the same payload
wherever it appears in DATA.
Definitions may occur before the first unit or between units. There is no
separate catalog encoding, first-use selector, local-ANS sentinel or reference
to a defining record ordinal.

```
plane_role       uvarint   0 DC, 1 AC, 2 alpha, 3 exact
model_id         uvarint   0 is this plane's root
bank_id          uvarint   0 explicit; otherwise a declared immutable bank
definition_len   uvarint
definition       exactly definition_len bytes
```

Each active plane has exactly one root (`model_id = 0`) before the first main
unit. Subsequent model IDs strictly increase **within that plane**, with gaps
allowed. Root 0 cannot be redefined. One high-water ID per plane detects reuse
without a bitmap indexed by ID magnitude. Definitions are immutable and
payload-lifetime: they may be reused by any later unit of the same plane within
this DATA payload. Numeric models use ANS; AC uses the setup's coder. Role,
coder and seed scope are inferred from the plane, not redundantly repeated at
each use.

An AC definition is the coefficient-table blob for the setup's `ac_coder`
([RunLevel tables](docs/spec/transforms.md#282-runlevel-ac-entropy-ac_coder--0) or
[SplitHuf tables](docs/spec/transforms.md#283-splithuf-ac-entropy-ac_coder--1)). An
empty AC blob or one over `65,536` bytes returns `TooLarge`; used bits must fill
exactly `ceil(bits / 8) == definition_len` bytes with zero high padding bits
in the last byte (`Corrupt` otherwise).

A numeric definition contains `present`, channel maps, `models_len, models`, and
the optional head record list in [numeric head order](docs/spec/lossless.md#2-data-chunk),
with **`lanes`, `stripe_rows` and `group_cols` removed**. `present` admits only
palette bit `0` and head-record bit `1`; any bit above `1` is `Unsupported`.
Numeric maps, predictions, table encodings and nested-plane restrictions are
unchanged. Geometry, numeric precision and lane count come from setup (where
`lanes` is a varint in the numeric plane descriptor, unlike the `u8` in a
standalone numeric head). Each model may have its own maps. No definition
contains other model IDs.

**Validation and error classes for record 63:**
- An unknown bank ID declared in setup is `Unsupported` during setup.
- At record 63: `plane_role >= 4` is `Unsupported`; a known role not active in
  this payload (e.g. `2 alpha` on an opaque image, or `3 exact` when
  `block_control != 1`) is `Corrupt`.
- A nonzero `bank_id` not listed in setup's `bank_ids` is `Corrupt`. Using bank
  `1` without `seed_bank_1` (feature bit `0`) in the file's feature set is
  `Corrupt`.
- For a declared nonzero bank on `plane_role == 3` (`exact`), return
  `Unsupported` (after checking role presence and bank declaration).
- Duplicate or non-increasing `model_id`, missing root `0` before the first main
  unit of a plane, malformed body, disallowed geometry fields, or trailing bytes
  are `Corrupt`. Bank meaning never depends on decoder software version.

Every unit names exactly one `model_id`, including zero for the root. Only
definitions physically preceding that unit can be used.

```
definition (AC, 0)                root
definition (AC, 17)               once, before use
AC unit 0: model_id=17            fresh entropy states
AC unit 1: model_id=0             fresh entropy states
AC unit 2: model_id=17            same immutable tables, fresh states
```

There are no forward references, chains, cross-payload references, predictor-row
inheritance or carried entropy states.

**RunLevel AC compact-restart prefix.** A RunLevel AC unit's `entropy_bytes`
always begin with a one-byte restart tag for the unit's
`active = min(block_cols, 16)` active lanes (`1..=16`):
- **Tag `0` (raw):** `active` little-endian `u32` initial states (each `>= 65536`),
  followed directly by an even number of bytes (little-endian `u16` rANS words).
- **Tag `1` (implicit `RANS_L = 65536`):** `ceil(active / 8)` byte LSB-first
  exception bitmap (any unused bit at position `>= active` MUST be `0`, else
  `Corrupt`), then one LE `u32` state (`>= 65536`) per set bit in ascending lane
  order (unset lanes start at `65536`), followed by the even-length LE `u16`
  word body.
- **Tag `2` (shared common state):** one LE `u32` `common` state (`>= 65536`),
  then the same `ceil(active / 8)` exception bitmap (zero tail bits), one LE
  `u32` state (`>= 65536`) per set bit in ascending lane order (unset lanes
  start at `common`), followed by the even-length LE `u16` word body.
- Any tag `>= 3`, truncated states/bitmap, state `< 65536`, or odd word-body
  byte count is `Corrupt`.

SplitHuf and numeric units carry no separate restart selector.

## 5. One authority for DC geometry and unit identity

Setup carries `dc_span`, a single positive uniform span length counted in AC
stripes. Repeat it within each spatial tile's stripe range, clipping its final
span, and apply it to every column group. No span crosses a spatial tile-row
boundary.

There is no nested DC stripe height to reconcile with this declaration. Derive
the maximum DC rectangle from `dc_span`. Numeric tables cannot change geometry.
Counts must fit the AC geometry and enclosing bytes before allocation.

Within each spatial tile traverse its AC stripes, then its column groups.
Emit DC when its span starts,
then alpha when present, AC, then each exact stripe whose first block belongs
to that AC group. Model definitions may
precede any main unit. Existing main record kinds retain their roles: 51 DC,
53 alpha, 55 AC and 57 exact. Standalone numeric uses kind 59. Each main body starts with its **plane-local unit ID**:

- AC and alpha: `stripe * NG + group`.
- DC: `span_start_stripe * NG + group`.
- Exact: packed-stripe ordinal within the current spatial tile; its index
  identity also includes the spatial tile ID.

Walking decoders check this identity against geometry. Indexed decoders check
it when fetching the unit. There is no optional ordinal capability or global
main-record ordinal affected by inserted model definitions.

An AC body is `unit_id, settings_len, settings, model_id, entropy_bytes`.
Numeric DC/alpha bodies are `unit_id, model_id, existing numeric entropy bytes`.
Exact has the same prefix before its existing packed-stripe body. Counts and
packing follow setup.

### 5.1 Spatial tiles and physical order

![IMI v1 spatial tiles, framed objects, and ROI access](docs/diagrams/tiles-and-roi.svg)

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

Critical DATA record **65** (`TILE_BEGIN`) begins a tile; critical record **67**
(`TILE_END`) ends it. Begin contains `tile_id`, followed, only when the exact
role exists (`block_control == 1`), by a length-delimited exact plan: one count
varint per group in the tile, in that tile's group order. There are no
serialized stripe counts or compressed stripe lengths in this plan. Packed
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

End (`TILE_END`, kind 67) contains, in order:
1. `tile_id`, `bytes_before_end`, `child_object_count` (three canonical uvarints),
2. **scope 3** (encoded-tile) check results, if declared in `scoped_checks`,
3. **scope 1** (tile-pixel) check results, if declared in `scoped_checks`,
4. **scope 2** (encoded-object) check results for the `TILE_END` record itself,
   if declared in `scoped_checks`.

A file with only scope 2 declared carries no aggregate tile digest in step 2.
`bytes_before_end` starts at the `TILE_BEGIN` record's first byte and includes
all bytes before `TILE_END`, including child integrity trailers. `child_object_count`
excludes `TILE_BEGIN`/`TILE_END` and includes ignorable child objects. Every
object between a tile's begin and end belongs to that one contiguous tile
extent. A tile index entry covers the complete extent, including both markers,
so one range read obtains all its encoded groups.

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

Dimensions and counts must bound entropy output before expansion. Numeric zero
runs exceeding remaining lane samples, arithmetic overflow, and nonminimal
integers are `Corrupt`; host capacity or caller-budget denial is `TooLarge`.
(In RunLevel lossy AC decoding, a ZRL or run reaching past the block-channel's
EOB instead terminates that channel without writing past EOB; see
[RunLevel schedule](docs/spec/transforms.md#282-runlevel-ac-entropy-ac_coder--0).)
Charge actual model/table expansion, metadata expansion, record/index visits and integrity
work as well as reconstructed samples. A crop's budget includes its complete
DC/exact/model dependency closure and concurrently retained state, not only its
returned pixels. New IDs are keys, never allocation sizes.

No file-level speed hint overrides admission. Cooperative cancellation and
implementation accounting provide operational limits; the wire makes no
hardware-independent elapsed-time promise. Large canvases with bounded requested
work remain valid; implementations may deny them under explicit caller limits.

## 6. One index schema, including model definitions

IMI v1 has one directory body and one common placement prefix, immediately after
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
requires one at the actual file end with the locator described below;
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
kind             uvarint   0 main unit, 1 model definition,
                          2 tile begin, 3 tile end, 4 ignorable object
plane_role       uvarint   0..3; zero for tile/ignorable objects
id               uvarint   unit/model/tile ID; zero-based global ordinal
                          among ignorable objects
record_len       uvarint   complete framed length, including integrity trailer
```

Both placements append `objects_len: u64` (LE) after entries. It counts only the
framed object stream, excluding setup and placement/reservation.

- **Front placement (`2`):** `index_body` ends immediately after `objects_len: u64`,
  with no locator, followed by zero padding filling `capacity`.
- **Tail placement (`1`):** The final chunk of the file is `uIDX`:
  `tag("uIDX") || varint(payload_len + 1) || index_body || chunk_len: u64 LE || "uIDX"`.
  Here `chunk_len` is the total byte length of the **entire `uIDX` chunk** (4-byte
  tag + length varint + `index_body` + 12-byte locator). To locate it from EOF,
  read the final 12 bytes, verify the trailing `"uIDX"`, seek back `chunk_len`
  bytes, verify the opening `"uIDX"` chunk header covers exactly `chunk_len`
  bytes, and strip the trailing 12-byte locator to obtain `index_body` ending in
  `objects_len: u64`. Because the chunk length varint encodes `payload_len + 1`,
  crossing `payload_len = 126` (`126 + 1 = 127` fits in 1 byte; `127 + 1 = 128`
  takes 2 bytes) grows `chunk_len` by one extra framing byte (`chunk_len = 4 +
  varint_len(payload_len + 1) + payload_len`). Placements `0` (`none`) and `2`
  (`front`) MUST reject any `uIDX` chunk (`Corrupt`).

The actual DATA extent must independently agree with its setup/placement plus
`objects_len`.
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

An indexed query validates the complete directory structure, identity and tile
schedule, then the prefixes/integrity of fetched objects and their dependencies.
This is **fetched-object validation**, not validation of unread bodies. Prefix
sums alone do not establish that unread physical prefixes match the directory.
Full structural validation additionally reconciles every physical prefix; full
pixel validation decodes all required entropy. APIs expose that scope.

An ROI can locate `(model, AC, 17)` directly. It reads the definition record,
not an earlier AC unit prefix or entropy. It also verifies the definition
precedes the dependent unit. Checksum coverage can require additional encoded
bytes; that does not make the earlier entropy a decode dependency.

Numeric-only lossless DATA uses the [shared head and stripe arithmetic](docs/spec/lossless.md#2-data-chunk). Its main
records use role 0 and stripe-major plane-local unit IDs; its index uses
this same schema and common placement. Legacy head records 10, 12 and 37
are invalid (`10` and `12` are `Corrupt`; `37` is an unknown odd record,
`Unsupported`); no index control is hidden inside the numeric model head.
A standalone lossless main body is `unit_id` followed by
the selected group coder or stripe bytes; its head supplies the fixed root
model. Standalone lossless does not use record-63 local model switching.

See [group and tile checks](docs/spec/scopes.md) for the integrity suffixes.
For a forward writer, see [directory placement](docs/spec/streaming.md).

## 7. Decoder structure and resource contract

The frozen v1 parser produces checked descriptions: image setup,
numeric interpretations, immutable model handles, and group work. Before a
group's entropy loop, resolve its rectangle, partition/plane plans, quantizer
codes and model handles once. Whole-image, row/feed and ROI drivers use that
description. A live reader does this as each group arrives, not by constructing
an image-wide decoded plan or waiting for the tail index.

Admit serialized bytes, counts, decoded model tables, retained definitions,
current work and output before allocation. A model definition may be kept
compressed and expanded lazily within the same cumulative budget. Sparse IDs
are map keys. Model sharing never authorizes unbounded retained memory.

### Decoder checkpoints

- Verify that each indexed definition starts at an actual record boundary.
  For a complete structural check, walk all headers and lengths or prove
  equivalent coverage. A crop alone cannot establish that unread bytes match.
- Resolve structural declarations first. Decode DC before resolving exact
  blocks and keep controls. Check their interactions
  with the partition and plane plans before decoding AC.
