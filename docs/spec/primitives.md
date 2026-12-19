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
| 1 | `exact_blocks` | the lossy payload has exact blocks | `block_control = 2`, block code 1 |
| 2 | `signed_samples` | `sample` is 6 (i8) or 7 (i16) | those sample types |
| 3 | `wide_samples` | `sample` is 8-10 (u64, i64, f64) | those sample types |
| 4 | `near_lossless` | a lossless payload carries bounds | lossless head record 19 (2.6) |
| 5 | `float_shift` | a coded channel uses map mode 8 | that map mode (2.1) |
| 6 | `mixed_pages` | `aNIM` kind 3 | the kind-3 page grammar (1.3) |
| 7 | `dequant_presets` | the lossy matrix id is 3, 4 or 5 | those matrix ids (2.8) |
| 8 | `explicit_tables` | the lossy matrix id is 63 | that id and lossy head record 13 |
| 9 | `recon_bias` | the lossy payload has a reconstruction bias | lossy head record 15 |
| 10 | `color_transform` | the lossy payload has a color transform | lossy head record 17 |
| 11 | `offset_map` | a coded channel uses map mode 7 | that map mode (32- and 64-bit samples only) |
| 12 | `superblocks` | the lossy payload uses superblocks | partition settings and merged block reconstruction (2.9) |
| 13 | `bilevel` | a lossless payload has bilevel stripes | lossless head record 25 and stripe layout bytes 0x81 and 0x82 (2.10) |
| 14 | `channel_layouts` | the lossy payload has channel layouts | [plane plans](settings.md#3-one-settings-grammar) and per-plane sampling |
| 15 | `samples_32` | implied by `sample` 3-5 and 8-10; declared for an i32 DC image (`dc_storage = 1`) and for frames or pages that need it | 32-bit sample coding: the 32-bit sample maps (2.1), `ctx_shift` (3.1/3.3), the second extra-bits pull (3.1), 32-bit arithmetic |
| 16 | `lossy` | implied by `coding` 1 or 2; declared for frames or pages that are lossy when the outer header's `coding` is 0 | the lossy payload (2.8, docs/LOSSY.md) |
| 17 | `small_transforms` | the lossy payload codes color planes as four 4x4 transforms | plane plans, joint partition map and 4x4 reconstruction (2.11) |
| 19 | `sequence_items` | `aNIM` kind 4 | unified per-item metadata and optional earlier-image reference (1.3) |
| 20 | `alpha_interpretation` | alpha mode 2 or 3 | explicit opaque alpha or undefined stored padding (1.0) |
| 21 | `pixel_models` | channel layouts 5–8 | native CMYK/Oklab and Scalar storage and slot order (1.0, 2.2) |
| 22 | `quick_pixels` | lossless head presence bit 3 | exact sample-word packets and raw units (2.13) |
| 23 | `quick_bit_smarts` | lossless head presence bit 4 | exact byte-plane bit packing and optional packets (2.13.1) |
| 24 | `template_palettes` | a lossless payload has template palette stripes | lossless head record 35 and stripe layout byte 0x83 (2.14) |
| 25 | `value_tables` | a coded channel uses map mode 9 | that map mode and its table (2.1) |
| 26 | `unit_ordinals` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 27 | `local_ans_contexts` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 28 | `seed_bank_ids` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 29 | `coding_defaults` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 30 | `model_references` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 31 | `dc_coverage` | Reserved. Must be zero. | Reject as `Corrupt`. |
| 32 | `adaptive_color` | a lossless payload has adaptive pixel-color stripes | stripe layout byte 4 and its per-lane weight bitstream (2.4.1) |
| 33 | `adaptive_models` | a V4 lossless payload uses the unified V4 Adaptive Model Table | V4 lossless head presence bit 7 and `AdaptiveModelTable` for baseline groups |
| 34 | `zstd_groups` | a V4 lossless payload uses bounded single-segment Zstd filter groups | V4 lossless head presence bit 5 and [method 2](filters.md) |
| 35 | `zstd_dict` | a V4 lossless payload carries a shared Zstd context blob | V4 lossless head presence bit 6 and its flagged dictionary blob |
| 36 | `fast_lz` | a V4 lossless payload uses bounded MinLZ or misa77 groups | V4 lossless head presence bit 8 and [methods 3 and 4](filters.md) |
| 37 | `parametric_cicp` | header record 31 or plane directory record 103 carries parametric CICP color parameters | critical header record 31 (`HEADER_PARAMETRIC_CICP`), `gMAP` bit 2, and plane directory record 103 |
| 38 | `planar` | header record 33 declares a native multi-plane V4 image with Option A `DATA` framing | critical header record 33 (`HEADER_PLANAR`) and Option A per-plane `DATA` framing |

* **Gated syntax requires its feature.** In a file whose feature set lacks
  a feature, its gated syntax is `Corrupt`; a decoder without the feature
  has already failed with `Unsupported` at the header. A decoder checks this
  where it reads the syntax, against its own file's feature set.
* **Unknown feature bits** (ids 39 and up,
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
* Feature ids are frozen once shipped; a changed meaning gets a new id. Ids
  0-6 fit in one mask byte, 7-13 in two, 14-20 in three; the mask has no
  length limit (1.0), so ids never run out. `samples_32` and `lossy` sit in
  a mask only for lossy files above quality 100 and for documents with
  frames or pages.
* Lossy 0.4: features 7-10 are implemented (matrix presets 3, 4 and 5 with
  matrix 5's normative procedure in 2.8.1, explicit tables, the
  reconstruction bias and the color transform). The reference encoder's
  YCoCg default is matrix 5 with channel multipliers 1, 2, 2 (maintainer
  decision 2026-10-10; [jpegli](https://github.com/google/jpegli)); Annex K
  (matrix 0) stays a valid option and XYB keeps matrix 2.

* Feature ids 26–31 are reserved (required zero in V4;
  [SPEC_V4 §1](../../SPEC_V4.md#1-version-boundary-and-unchanged-parts)). Bit 18 is
  unassigned.

### 0.2 Profiles

A profile names a set of features, for capability claims, conformance
levels and the public API (`Header::profiles`, `supported_profiles`,
`ProfileVersion::features`). A decoder that advertises a profile version
implements every feature in its set. Versions are cumulative pre-release
versions (`major.minor`, 0.x until the freeze).

Profile membership describes capabilities. Bits 26–31 are always zero on the wire,
even when a profile lists the corresponding names.

Named wire profile membership and feature IDs below are frozen and are
independent of Cargo build capabilities. The baseline decoder supports u8,
u16 and f16. Decoding signed public samples, 32- or 64-bit public samples, or
lossy images that declare 32-bit DC requires `extended`. Lossless writers,
structural inspection and remux support every sample type without `extended`.

| profile | version | features | a header implies |
|---|---|---|---|
| **Lossless** | 0.1 | none: container (section 1), header, chunks, frames and pages, lossless coding of u8, u16 and f16 samples (sections 2-4) | every file needs it |
| | 0.2 | `signed_samples` (i8, i16: the sign-flip order map, 2.1) | |
| | 0.3 | same features as 0.2 | |
| **Extended** | 0.1 | `samples_32` (u32, i32, f32 samples, 32-bit sample maps (2.1), `ctx_shift` (3.1/3.3), the second extra-bits pull (3.1), 32-bit arithmetic), `offset_map` | `samples_32` from a 32- or 64-bit sample type |
| | 0.2 | + `wide_samples`: u64, i64, f64 coded as two 32-bit words (2.1, 2.2, 4) | |
| **Lossy** | 0.1 | `lossy`: the lossy payload (2.8, docs/LOSSY.md) with its nested lossless DC and alpha images (so Lossy needs Lossless), AQ and keep blocks | `lossy` from lossy coding |
| | 0.2 | + `seed_bank_1` | |
| | 0.3 | same features as 0.2 | |
| | 0.4 | + `dequant_presets`, `explicit_tables`, `recon_bias`, `color_transform` | |
| | 0.5 | + `local_ans_contexts` | |
| | 0.6 | + `seed_bank_ids` | |
| | 0.7 | + `coding_defaults`, `model_references`, `dc_coverage` | |
| **Compact** | 0.1 | `exact_blocks` (needs Lossy) | |
| | 0.2 | + `superblocks` | |
| | 0.3 | + `small_transforms` | |
| **Scientific** | 0.1 | `near_lossless`, `float_shift` | |
| | 0.2 | + `value_tables` | |
| **Bilevel** | 0.1 | `bilevel` | |
| | 0.2 | + `template_palettes` | |

`mixed_pages` and `channel_layouts` belong to no profile: the first is a
container capability, and which parts of the second become broadly
available is a separate review.

**Keeping decoders simple.** A new decoder should only need Lossless (plus
Lossy for lossy files) to read typical images. Features that add decoder
work belong to a profile of their own (Compact, Scientific), so a simple
decoder rejects such a file at the header instead of failing midway.
Ignorable data (even record ids, ancillary chunks) needs no feature.

**Implied requirements.** A lossless-only decoder implements Lossless (and
optionally Extended) and rejects lossy files with `Unsupported` from the
header alone (their feature set has `lossy`). A lossy file's nested DC image
is a lossless image whose samples are 16-bit when every quantized DC fits,
else i32 (`dc_storage = 1`), which needs `samples_32`: a lossy file whose
sample type does not imply it declares it. Encodes at quality above 100
(near-lossless steps) can need i32 DC; on 2026-10-07 a 64x64 full-range
probe needed it at q110 (YCoCg) and q116 (XYB) for u8 and u16 sources, and
never at q100 or below. Every Extended rule reduces to the Lossless rule
when a channel is at most 16 bits deep (`ctx_shift = 0`, context terms never
clamp, at most 16 extra bits). A decoder that does not implement `samples_32`
rejects files whose feature set includes it: sample types 3-5 and 8-10,
lossy files with an i32 DC image, and documents with such frames or pages.
This includes lossy f32 even when its DC image fits in 16 bits: sample 5
implies `samples_32` for every coding. The reference decoder implements
that feature in `extended` builds.

### 0.3 Unknown values

An enumerated field is **open** when a later version may define more of its
values, and **closed** when this document lists them all. An unknown value
of an open field is `Unsupported`; of a closed field, `Corrupt`. A reader
decides this where the field is, and every open field sits in the header, a
payload head or a container record that is read before any pixel is
decoded, so `Unsupported` never comes partway through a payload.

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
| [directory placement](../../SPEC_V4.md#6-one-index-schema-including-model-definitions) | open |
| `cSUM` algorithm (1.4) | ancillary: the chunk is skipped |

## Record lists and identifiers

**Record lists.** One grammar serves the header's records (1.0), the payload
heads (2, 2.8), the frame controls (1.3) and the plane directory
([Planes and ROI](../PLANES_AND_ROI.md)):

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
* Record ids have one meaning across all lists in version 3.
  Allocate new ids from the registry below, including its reservations;
  never reuse an id for another meaning. The unit records
  after a payload head (2.7) use the same framing with their own ordering
  rule: only the expected side record is skipped; other even ids are corrupt.

**Record and tag registry.** Every record list (the outer header, payload heads,
V4 `DATA` framed objects, the plane directory and frame records) uses one id
space: an id has one meaning everywhere. Each category has its own range, so
related ids stay together and every id is one varint byte: 1-49 header and
payload head records, 50-69 unit main and V4 `DATA` records, 70-89 unit side
records (a main record's side record is its id plus 19), 90-109 plane directory
entries, 110-127 frame records. Allocate every new record or tag id from this
registry, in its category's range, without reusing an assigned value. Ids 1
and 3 remain retired and may not be reassigned.
Feature bit positions have their own namespace (0.1), unique among themselves.
The compile-time registry in `imij/src/registry.rs` checks all assignments,
record parity and the category ranges, and its conformance test compares this
table and the feature table against `imij/src/registry.rs`. Assignments
99 and 101 define V4 paged record authority and native image views
([SPEC_V4 sections 1.2–1.3](planes.md#12-native-image-views)).

| id | lists | meaning | critical or ignorable | feature | constant |
|---|---|---|---|---|---|
| 2 | header | file checksum announcement | ignorable | none | HEADER_CHECKSUM |
| 4 | header | DATA locator | ignorable | none | HEADER_LOCATOR |
| 6 | header | V4 float sample guarantees | ignorable | none | HEADER_FLOAT_GUARANTEES |
| 8 | header | metadata resource hint | ignorable | none | HEADER_RESOURCE_HINT |
| 31 | header | parametric CICP color extension | critical | parametric_cicp | HEADER_PARAMETRIC_CICP |
| 33 | header | planar image layout | critical | planar | HEADER_PLANAR |
| 10 | lossless and lossy heads | unit table hint | ignorable | none | HEAD_UNIT_TABLE |
| 12 | lossless and lossy heads | unit table reservation | ignorable | none | HEAD_UNIT_RESERVE |
| 5 | lossy head | exact blocks declaration | critical | exact_blocks | HEAD_EXACT |
| 7 | lossy head | AQ block codes | critical | lossy | HEAD_AQ |
| 9 | lossy head | keep blocks | critical | lossy | HEAD_KEEP |
| 11 | lossy head | i32 DC image | critical | samples_32 | HEAD_DC32 |
| 13 | lossy head | explicit quantization tables | critical | explicit_tables | HEAD_EXPLICIT |
| 15 | lossy head | reconstruction bias | critical | recon_bias | HEAD_BIAS |
| 17 | lossy head | color transform | critical | color_transform | HEAD_TRANSFORM |
| 19 | lossless head | near-lossless bounds | critical | near_lossless | HEAD_NEAR |
| 21 | lossy head | superblocks declaration | critical | superblocks | HEAD_SUPERBLOCKS |
| 23 | lossy head | joint superblock and small-transform map | critical | small_transforms | HEAD_SMALL_TRANSFORMS |
| 25 | lossless head | bilevel probability table | critical | bilevel | HEAD_BILEVEL |
| 35 | lossless head | template palette tables | critical | template_palettes | HEAD_TEMPLATE |
| 37 | lossless and lossy heads | unit record ordinals | critical | unit_ordinals | HEAD_UNIT_ORDINALS |
| 39 | lossy head | independent AC unit ANS models | critical | local_ans_contexts | HEAD_LOCAL_ANS |
| 41 | lossy head | scoped coding defaults | critical | coding_defaults | HEAD_CODING_DEFAULTS |
| 43 | lossy head | typed independent DC and AC model references | critical | model_references | HEAD_MODEL_REFERENCES |
| 45 | lossy head | consecutive DC coverage | critical | dc_coverage | HEAD_DC_COVERAGE |
| 27 | lossy head | channel layouts | critical | channel_layouts | HEAD_LAYOUTS |
| 111 | frame records | earlier image ordinal and decoded raster hash | critical | sequence_items | FRAME_REFERENCE |
| 51 | unit records | DC image stripe | critical | lossy | UNIT_DC |
| 53 | unit records | alpha image stripe | critical | lossy | UNIT_ALPHA |
| 55 | unit records | AC stripe | critical | lossy | UNIT_AC |
| 57 | unit records | exact image stripes | critical | exact_blocks | UNIT_EXACT |
| 59 | unit records | lossless stripe | critical | none | UNIT_STRIPE |
| 63 | V4 DATA only | immutable model definition | critical | V4 | MODEL_DEFINITION |
| 65 | V4 DATA only | spatial tile begin | critical | V4 | TILE_BEGIN |
| 67 | V4 DATA only | spatial tile end | critical | V4 | TILE_END |
| 70 | unit side records | DC side record | ignorable | none | UNIT_DC_SIDE |
| 72 | unit side records | alpha side record | ignorable | none | UNIT_ALPHA_SIDE |
| 74 | unit side records | AC side record | ignorable | none | UNIT_AC_SIDE |
| 76 | unit side records | exact side record | ignorable | none | UNIT_EXACT_SIDE |
| 78 | unit side records | lossless stripe side record | ignorable | none | UNIT_STRIPE_SIDE |
| 91 | plane directory | primary image | critical | none | DIRECTORY_PRIMARY |
| 93 | plane directory | tile data | critical | none | DIRECTORY_TILES |
| 95 | plane directory | plane descriptions | critical | none | DIRECTORY_PLANES |
| 97 | plane directory | attachments | critical | none | DIRECTORY_ATTACHMENTS |
| 99 | plane directory | paged record authority | critical | none | DIRECTORY_RECORD_PAGES |
| 101 | plane directory | native image views | critical | none | DIRECTORY_IMAGES |
| 103 | plane directory | per-plane parametric CICP | critical | parametric_cicp | DIRECTORY_PLANE_PARAMETRIC_CICP |
