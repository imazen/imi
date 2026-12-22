# Primitive encodings and registries

[Format guide](../../SPEC.md)

## 0. Primitives, features and profiles

All multi-byte integers are little-endian. `varint` is LEB128 (7 bits per
byte, high bit = continuation), at most 10 bytes. A varint must use the
minimal encoding: a varint of more than one byte whose last byte is zero is
corrupt, so every value has exactly one encoding. Values are unsigned
64-bit; a decoder that cannot hold a length in memory reports a resource
limit, never a truncated value. `f32` is IEEE binary32. Use fixed-width integers where the layout specifies them, for example
in the plane locator and the trailing directory footer. Bit
streams are LSB-first.

The 64-bit cap limits no extension point. The feature mask (1.0), which
gains a bit with every feature, is a bit string of any length. Presence
masks name fixed fields (the header's, the payload heads', `fRAM`'s); new
syntax goes into the record lists, whose ids are 64-bit.

### 0.1 Features

A feature is one critical capability: anything a decoder may lack. A
header's **feature set** is its feature mask (1.0) plus the features its own
fields imply: `lossy` when `coding` is 1 or 2, `samples_32` when `sample` is
3-5 or 8-10 (64-bit samples code two 32-bit words, 2.1). Implied features
cost no mask bit in the header whose fields imply them; a file declares
every other feature it uses in the mask. The outer header's feature set is
the complete admission check: a decoder that implements every feature in it
decodes the file with all its frames and pages, and one that does not fails
with `Unsupported` (naming the feature) right after the header, before
reading any chunk or payload, so files that use nothing new stay readable by
simpler decoders.

| id | name | declared when | gates |
|---|---|---|---|
| 0 | `seed_bank_1` | a table blob uses bank-1 seed selectors | the [bank list](settings.md#22-lossy-setup) and the selector bit in its table blobs |
| 1 | `exact_blocks` | the lossy payload has exact blocks | `block_control = 1`, DC control code 1 |
| 2 | `signed_samples` | `sample` is 6 (i8) or 7 (i16) | those sample types |
| 3 | `wide_samples` | `sample` is 8-10 (u64, i64, f64) | those sample types |
| 4 | `near_lossless` | a lossless payload carries bounds | lossless head record 19 (2.6) |
| 5 | `float_shift` | a coded channel uses map mode 8 | that map mode (2.1) |
| 6 | `offset_map` | a coded channel uses map mode 7 | that map mode (32- and 64-bit samples only) |
| 7 | `superblocks` | the lossy payload uses superblocks | partition settings and merged block reconstruction (2.9) |
| 8 | `samples_32` | implied by `sample` 3-5 and 8-10; declared for an i32 DC image (`dc_storage = 1`) and for frames or pages that need it | 32-bit sample coding: the 32-bit sample maps (2.1), `ctx_shift` (3.1/3.3), the second extra-bits pull (3.1), 32-bit arithmetic |
| 9 | `lossy` | implied by `coding` 1 or 2; declared for frames or pages that are lossy when the outer header's `coding` is 0 | the [lossy setup](settings.md#22-lossy-setup) and [transforms](transforms.md#28-lossy-quantization-and-matrices-0-and-1) |
| 10 | `small_transforms` | the lossy payload codes color planes as four 4x4 transforms | plane plans, joint partition map and 4x4 reconstruction (2.11) |
| 11 | `alpha_interpretation` | alpha mode 2 or 3 | explicit opaque alpha or undefined stored padding (1.0) |
| 12 | `pixel_models` | channel layouts 5–10 | native CMYK, Oklab, Scalar and Perceptual storage and slot order (1.0, 2.2) |
| 13 | `template_palettes` | a lossless payload has template palette stripes (including 1-bit / 2-color binary stripes) | lossless head record 35 and stripe layout bytes 0x81, 0x83, 0x84 (2.14) |
| 14 | `value_tables` | a coded channel uses map mode 9 | that map mode and its table (2.1) |
| 15 | `adaptive_color` | a lossless payload has adaptive pixel-color stripes | stripe layout byte 4 and its per-lane weight bitstream (2.4.1) |
| 16 | `adaptive_models` | a lossless payload uses the unified `AdaptiveModelTable` | lossless head presence bit 5 and `AdaptiveModelTable` for baseline groups |
| 17 | `zstd_groups` | a lossless payload uses bounded single-segment Zstd filter groups | lossless head presence bit 3 and [method 2](filters.md) |
| 18 | `zstd_dict` | a lossless payload carries a shared Zstd context blob | lossless head presence bit 4 and its flagged dictionary blob |
| 19 | `fast_lz` | a lossless payload uses bounded MinLZ or misa77 groups | lossless head presence bit 6 and [methods 3 and 4](filters.md) |
| 20 | `parametric_cicp` | header record 31 or plane directory record 103 carries parametric CICP color parameters | critical header record 31 (`HEADER_PARAMETRIC_CICP`), `gMAP` bit 2, and plane directory record 103 |
| 21 | `planar` | header record 33 declares a native multi-plane image with per-plane `DATA` framing | critical header record 33 (`HEADER_PLANAR`) and per-plane `DATA` framing |

* **Gated syntax requires its feature.** In a file whose feature set lacks
  a feature, its gated syntax is `Corrupt`; a decoder without the feature
  has already failed with `Unsupported` at the header. A decoder checks this
  where it reads the syntax, against its own file's feature set.
* **Unknown feature bits** (ids 22 and up,
  wherever they sit in a mask of any length): `Unsupported` until implemented.
* **Over-declaring is allowed**: a file may declare a feature it does not
  use, an implied one included.
* **Nested files.** Previews, frames, pages, plane tiles and gain-map images
  are complete files with their own feature sets, and each follows these
  rules for its own payload. In a file with frames or pages, the outer
  header's feature set covers every frame's and page's (it may hold more): a
  lossy frame or page under a lossless outer header needs `lossy` in the
  outer mask, a page with 32-bit samples or an i32 DC image `samples_32`. A
  frame or page whose set has a feature the outer set lacks is `Corrupt`;
  readers check every frame's and page's header when they open the file,
  before decoding any of them. Previews, plane tiles and gain-map images are
  optional content outside the primary decode: the outer set does not cover
  them, and each is checked against its own header when it is read.
* **New critical syntax comes with a feature.** A later version that adds
  syntax a decoder may lack (a value of an open field, a critical record id,
  a critical chunk tag, a presence bit that changes decoding) assigns it a
  feature id and gates it, so an older decoder fails at the header. Readers
  keep reporting such unknown syntax as `Unsupported` where they meet it
  (0.3); a file that follows this rule fails at the header first.
* Feature ids are dense (`0..=21`, zero gaps) and frozen in v1; a changed
  meaning gets a new id. Ids 0-6 fit in one mask byte, 7-13 in two, 14-20 in
  three, 21-27 in four; the mask has no length limit (1.0), so ids never run
  out. `samples_32` and `lossy` sit in a mask only for lossy files above quality
  100 and for documents with frames or pages.
* Quantization matrices: IMI v1 defines two normative matrices with no extra
  feature gate: matrix `0` (XYB default) and matrix `1` (QYbr default, with
  jpegli's nonlinear distance law and 7.0 chroma cap, multipliers `1.0, 1.4,
  1.4`).

### 0.2 Profiles

Capability admission is expressed directly through header [`Features`](#01-features)
and the four [coding profiles](../../SPEC_V1.md#coding-profiles)
(`narrow-still`, `fixed-8x8-photo`, `exact-numeric`, `complete-v4`). There is
no separate wire profile enum or `Header::profiles` accessor.

The baseline decoder supports u8, u16 and f16. Decoding signed public samples
(`signed_samples`), 32- or 64-bit public samples (`samples_32`, `wide_samples`),
or lossy images that declare 32-bit DC requires `extended`. Lossless writers,
structural inspection and remux support every sample type without `extended`.

**Implied requirements.** A lossless-only decoder rejects lossy files with
`Unsupported` from the header alone (their feature set has `lossy`). A lossy
file's nested DC image is a lossless image whose samples are 16-bit when every
quantized DC fits, else i32 (`dc_storage = 1`), which needs `samples_32`: a
lossy file whose sample type does not imply it declares it. Encodes at quality
above 100 (near-lossless steps) can need i32 DC; on 2026-10-07 a 64x64
full-range probe needed it at q110–q116 for u8 and u16 sources, and never at
q100 or below. Every 32-bit rule reduces to the 16-bit rule when a channel is
at most 16 bits deep (`ctx_shift = 0`, context terms never clamp, at most 16
extra bits). A decoder that does not implement `samples_32` rejects files whose
feature set includes it: sample types 3-5 and 8-10, lossy files with an i32 DC
image, and documents with such frames or pages. This includes lossy f32 even
when its DC image fits in 16 bits: sample 5 implies `samples_32` for every
coding. The reference decoder implements that feature in `extended` builds.

### 0.3 Unknown values

An enumerated field is **open** when a later version may define more of its
values, and **closed** when this document lists them all. An unknown value
of an open field is `Unsupported`; of a closed field, `Corrupt`. Declared
capabilities (feature bits and open outer-header fields) are admitted at the
header before reading payloads, while open payload/record/profile fields (such
as an unknown odd header or head record, an unknown model bank or role, or an
unsupported adaptive family mix inside a group) return `Unsupported` where
encountered, including when opening or decoding a crop.

| field | kind |
|---|---|
| header `coding`, `sample` (1.0) | open |
| header `channels`, `orientation`, `alpha_mode`, CICP `full_range` (1.0) | closed |
| header `decode_speed` (1.0) | informational: an unknown value reads as fastest |
| presence bits, feature bits, odd record ids of every list | open (even ids are skipped) |
| lossless map mode (2.1) | closed (modes 7 and 8 are gated by features) |
| lossy `entropy`, `matrix` (2.8) | open |
| lossy seed bank id (2.8) | open varint namespace. Unknown IDs are `Unsupported`. |
| lossy channel layout bytes | closed |
| `aNIM` kind (1.3) | open |
| plane directory sample type, role, level coding | open |
| plane directory channels, level source, flags | closed |
| [directory placement](../../SPEC_V1.md#6-one-index-schema-including-model-definitions) | open |
| `cSUM` algorithm (1.4) | ancillary: the chunk is skipped |

## Record lists and identifiers

**Record lists.** One grammar serves the header's records (1.0), the payload
heads (2, 2.8), the frame controls (1.3) and the plane directory
([Planes and ROI](planes.md)):

```
record list   := record*             (closed by an enclosing length)
record        := id varint, len varint, payload (len bytes)
```

* An odd `id` is **critical**: a reader that does not know it fails with
  `Unsupported`. An even `id` is **ignorable**: a reader that does not know
  it skips it, and a skipped record never changes decoded pixels.
* Ids strictly increase within a list (a repeated or out-of-order id is
  `Corrupt`). A record that overruns its list is `Corrupt`.
* Each list is closed by an enclosing length: the header's by `header_len`,
  a payload head's by its `records_len`, a frame's by its record-list
  length, the plane directory by its chunk. Every head stays self-delimiting
  for streaming writers and readers.
* Record ids have one meaning across all lists in frozen v1. Allocate new ids
  from the registry below, including its reservations; never reuse an id for
  another meaning. In the framed `DATA` object stream (`SPEC_V1.md` §6), any
  well-framed even object id is ignorable (its bytes remain counted in tile byte
  counts, child counts, directory lengths, and scoped checks, and it uses the
  global ignorable ordinal; placement follows `numeric.md`). Historical side
  record ids `70–78` are retained in the registry for ID reservation only; no
  specific side-to-main pairing is required. Historical head ids `5`, `9`, `11`,
  `21`, and `23` are similarly retained in the registry and are NOT placed in
  v1 lossy setup.

**Record and tag registry.** Every record list (the outer header, numeric heads,
`DATA` framed objects, the plane directory and frame records) uses one id
space: an id has one meaning everywhere. Each category has its own range, so
related ids stay together and every id is one varint byte: 1-49 header and
payload head records, 50-69 `DATA` framed object records, 70-89 historical side
records, 90-109 plane directory entries, 110-127 frame records. Allocate every
new record or tag id from this registry, in its category's range, without
reusing an assigned value. Ids 1, 3, 15, and 17 remain retired and may not be
reassigned. Feature bit positions have their own namespace (0.1), unique among
themselves. The compile-time registry in `imij/src/registry.rs` checks all
assignments, record parity and the category ranges, and its conformance test
compares this table and the feature table against `imij/src/registry.rs`.
Assignments 99 and 101 define paged record authority and native image views
([Planes and views](planes.md#12-native-image-views)).

| id | lists | meaning | critical or ignorable | feature | constant |
|---|---|---|---|---|---|
| 2 | header | file checksum announcement | ignorable | none | HEADER_CHECKSUM |
| 6 | header | float sample guarantees | ignorable | none | HEADER_FLOAT_GUARANTEES |
| 8 | header | metadata resource hint | ignorable | none | HEADER_RESOURCE_HINT |
| 31 | header | parametric CICP color extension | critical | parametric_cicp | HEADER_PARAMETRIC_CICP |
| 33 | header | planar image layout | critical | planar | HEADER_PLANAR |
| 10 | lossless and lossy heads | unit table hint | ignorable | none | HEAD_UNIT_TABLE |
| 12 | lossless and lossy heads | unit table reservation | ignorable | none | HEAD_UNIT_RESERVE |
| 5 | lossy head | exact blocks declaration | critical | exact_blocks | HEAD_EXACT |
| 9 | lossy head | keep blocks | critical | lossy | HEAD_KEEP |
| 11 | lossy head | i32 DC image | critical | samples_32 | HEAD_DC32 |
| 19 | lossless head | near-lossless bounds | critical | near_lossless | HEAD_NEAR |
| 21 | lossy head | superblocks declaration | critical | superblocks | HEAD_SUPERBLOCKS |
| 23 | lossy head | joint superblock and small-transform map | critical | small_transforms | HEAD_SMALL_TRANSFORMS |
| 35 | lossless head | template palette tables | critical | template_palettes | HEAD_TEMPLATE |
| 111 | frame records | earlier image ordinal and decoded raster hash | critical | none | FRAME_REFERENCE |
| 51 | unit records | DC image stripe | critical | lossy | UNIT_DC |
| 53 | unit records | alpha image stripe | critical | lossy | UNIT_ALPHA |
| 55 | unit records | AC stripe | critical | lossy | UNIT_AC |
| 57 | unit records | exact image stripes | critical | exact_blocks | UNIT_EXACT |
| 59 | unit records | lossless stripe | critical | none | UNIT_STRIPE |
| 63 | DATA only | immutable model definition | critical | none | MODEL_DEFINITION |
| 65 | DATA only | spatial tile begin | critical | none | TILE_BEGIN |
| 67 | DATA only | spatial tile end | critical | none | TILE_END |
| 70 | unit side records | DC side record | ignorable | none | UNIT_DC_SIDE |
| 72 | unit side records | alpha side record | ignorable | none | UNIT_ALPHA_SIDE |
| 74 | unit side records | AC side record | ignorable | none | UNIT_AC_SIDE |
| 76 | unit side records | exact side record | ignorable | none | UNIT_EXACT_SIDE |
| 78 | unit side records | lossless stripe side record | ignorable | none | UNIT_STRIPE_SIDE |
| 91 | plane directory | primary image | critical | none | DIRECTORY_PRIMARY |
| 95 | plane directory | plane descriptions | critical | none | DIRECTORY_PLANES |
| 97 | plane directory | attachments | critical | none | DIRECTORY_ATTACHMENTS |
| 99 | plane directory | paged record authority | critical | none | DIRECTORY_RECORD_PAGES |
| 101 | plane directory | native image views | critical | none | DIRECTORY_IMAGES |
| 103 | plane directory | per-plane parametric CICP | critical | parametric_cicp | DIRECTORY_PLANE_PARAMETRIC_CICP |
