# Metadata and attachments

[Format guide](../../SPEC.md)

An archive entry has one set of metadata. For example, an entry can say
that a picture is 640 × 480, label it `lake.imi`, give its SSIMULACRA2
score and link to a table of measurements. All four facts fit in the index.
Opening the table is a separate read.

## Choosing a field

| What you need | Representation | Cost during lookup |
|---|---|---|
| Dimensions, channels, sample type, coding, features, color or image count | Standard fields | The index can skip whole branches by dimensions or color. |
| Filename | UTF-8 filename | A branch prefix can exclude a subtree. Confirm the full name at the leaf. |
| A number, label, flag or small binary value | Typed attribute | Read the matching leaf. Searching arbitrary attributes scans leaves. |
| A small structured document | CBOR attribute | Counts against the same entry budget. |
| A large document, thumbnail or other file | Attachment | The index carries a binding. Read the target only when requested. |

Writers keep common fields in compact columns, so width and height cost
two integers without repeating their names. A caller supplies each field
once. The standard fields are cached descriptions. Check the actual image
header before sizing a decode. Changing archive metadata leaves the blob
bytes untouched. Extracting a blob alone leaves the index metadata behind.

### Writing a measured image

In Rust, `BlobMetadata` holds both the image fields and the attributes.
The writer returns a binding for each new blob. This lets a streaming writer
attach a file it has already emitted without rereading it.

```rust
let reference = writer.insert_blob(1, &BlobMetadata::default(), original)?;
let table = writer.insert_blob(2, &BlobMetadata::default(), measurements)?;
let fields = BlobMetadata::default()
    .with_dimensions(640, 480)?
    .with_score("ssim2", 91.72, "scorer/v1", reference)?
    .with_attachment("measurements", table)?;
writer.insert_blob(3, &fields, candidate)?;
```

Use `entry.fields().dimensions()` for a listing. On a selected entry,
`reader.score(&entry, "ssim2")` checks the reference identity, and
`reader.attachment(&entry, "measurements")` looks up the table.
`reader.read_entry_bounded(&table, limit)` reads and verifies the
resolved table within the requested byte limit.

## Typed map

The archive's [leaf column 8](../../imij-set/FORMAT.md#leaf-columns) and
an image's `kVAL` body share this grammar. A zero-byte body has no fields.
For a nonempty body, read the following in order.

```text
filename_present: u8                     0 or 1
if filename_present: filename            length + UTF-8
attribute_count: varint
repeat attribute_count:
    key                                  length + UTF-8
    type: u8
    value                                according to type
```

Lengths are byte counts encoded as shortest unsigned LEB128. Names are
nonempty and contain no NUL. Treat filenames as labels. They grant no
filesystem access. Keys must increase strictly by UTF-8 bytes. Reject
duplicates, invalid UTF-8, unknown types, trailing bytes and invalid lengths.

| Type | Value |
|---|---|
| 0 | Length and UTF-8 text |
| 1 | Length and arbitrary bytes |
| 2 | Unsigned 64-bit integer, little endian |
| 3 | Signed two’s-complement 64-bit integer, little endian |
| 4 | Finite IEEE binary64, little endian |
| 5 | One byte, 0 or 1 |

**Limits.** Archive leaf column 8 omits the version byte and enforces fixed
archive limits: `16,384` bytes per body, `64` attributes, `128` bytes per key,
and `4,096` bytes per filename (validated after any expansion; packed pages also
have their own 65,536-byte limit). Image `kVAL` chunks do **not** impose those
archive caps; see [Image attributes](#image-attributes) below.

## Image attributes

`kVAL` may appear on an ordinary image or a sequence item. A payload starts
with version byte `1`, followed by the typed map. Limits are governed by the
caller's `SecurityProfile` / `MetadataLimits` chunk and string budgets (the
reference image API defaults to 16 MiB including the version byte, with
attribute count bounded by remaining bytes — e.g. a 129-byte key is valid in
an image `kVAL`). Aggregate decode and validation limits still apply. Pixel
readers can ignore the chunk. Attribute readers reject duplicates and malformed
bodies and return `Unsupported` for any version other than `1`.

A positional reader can skip individual values by length or select an
`sMDT` record by schema and instance before reading its packed body.
The walk stops at DATA. A complete validator checks the bodies and the
enclosing integrity policy.

## Named archive attributes

These conventions use ordinary typed values. A generic reader can preserve
them without interpreting them. The following names have meaning in an
archive. Each suffix is nonblank. The entire key must fit the map limits.

| Key | Value |
|---|---|
| `imij.cbor.<schema>` | Bytes containing one complete document in the [image CBOR subset](#smdt-structured-metadata). |
| `imij.link.<name>` | Bytes binding an attachment to its data. |
| `imij.score.<metric>` | Finite binary64 result for this entry. |
| `imij.version.<metric>` | Nonblank text identifying the scorer, version and relevant settings. |
| `imij.reference.<metric>` | Bytes binding the image used as the reference for the score. |

Read all three score fields together. All absent means no score. Reject
a partial triple, wrong types or invalid values. For SSIMULACRA2 a
negative result is valid. A missing score is different from zero.
Use the [IQA catalog](../../imij-set/extensions.md#iqa-browser-catalog-profile)
for multiple references, human ratings or several results for a metric.

## Binding a target

A binding is a digest algorithm ID (one byte), a target key and length
(two little-endian u64 values), then the complete digest in the
[algorithm's wire order](integrity.md#142-digest-algorithms). The length
is the target's byte count. There is no padding or truncation.

Resolve the latest target key in the same snapshot and require an exact
match of length, algorithm and digest. Reject a missing or stale target.
Apply the target's access policy. Resolution checks index identity only.
Verify the blob digest when reading its bytes. Never recursively follow
links during listing. Replacing a target requires updating dependent
bindings when its identity changes.

Compaction preserves the target algorithm for live bindings. If the
required algorithms conflict, preserve the generations instead.
Keep governed measurements inside their [governed scope](../../imij-set/extensions.md#governed-held-out-scopes).

## `sMDT`: structured metadata

```
version      u8       1 (other values: Unsupported)
format       u8       0 UTF-8 text, 1 UTF-8 JSON (RFC 8259), 2 CBOR (RFC 8949)
schema       str      1..=64 bytes of printable ASCII without space (0x21..=0x7E)
instance_key str      0..=64 bytes (empty = unnamed; nonempty uses same byte grammar as schema)
body         a pack record (Mode 0 raw | Mode 2 Zstd;
             bounded by caller SecurityProfile / MetadataLimits before allocation,
             no arbitrary 16 MiB wire cap); valid UTF-8 for text and JSON
```

The schema ID names what the body holds. The optional instance key (empty for
an unnamed record) identifies one body of that schema within its item. Both
precede the packed body and can be read from at most 132 payload bytes. An
unnamed record (`instance_key = ""`) and named records can share a schema. IDs
defined here:

| schema | format | body |
|---|---|---|
| `ome-ngff/0.5` | JSON | the `ome` object of an OME-Zarr 0.5 group's `attributes` |
| `ome-xml` | text | an OME-XML document |
| `cf-1.12` | JSON | an object of the variable's CF attributes (`{"units": "K", ...}`) |
| `fits-header` | text | the FITS header's 80-byte cards through `END`, without block padding |
| `dicom-json` | JSON | a DICOM JSON Model object (PS3.18 F.2) |
| `wkt2` | text | an OGC WKT2 coordinate reference system |

Other ids are application-defined. Decode the body using
[byte pack methods 0 or 2](byte-pack.md) and the caller's metadata
limits. The application interprets the decoded body according to its schema.

### Compressed metadata wrapper (`mCMP`)

An `mCMP` chunk carries a compressed `iCCP`, `eXIf`, or `xMPp` payload with no
inner chunk length or version byte:

```text
original_tag   4 bytes   ASCII "iCCP", "eXIf", or "xMPp" (others Corrupt)
packed_body    rest      one byte-pack record using method 0 (raw) or 2 (Zstd)
```

Singleton uniqueness applies across BOTH raw and `mCMP`-wrapped forms (e.g. a
file with both `iCCP` and `mCMP("iCCP", ...)` is `Corrupt`). Validate the
expanded size and Zstd window against caller `MetadataLimits` before allocating.

The opt-in deterministic CBOR event reader accepts one [RFC 8949 core
deterministic](https://www.rfc-editor.org/rfc/rfc8949.html#section-4.2.1) value.
It accepts definite-length containers, unique UTF-8 map keys in encoded byte
order, integers, shortest-width floats with NaN encoded as half `0x7e00`,
strings, booleans and null. It bounds expanded bytes, depth, item count and
individual strings. Other CBOR bodies can still be carried as opaque bytes.

## Sequence defaults (`sDEF`)

An optional `sDEF` may occur once before DATA in a sequence (`aNIM` v1).
Version 1 is a byte with value 1 followed by bounded chunks with the usual tag
and length framing. It admits `kVAL`, `sMDT`, `aXES`, `cALB` and `cATG`. There
is at most one default for each singleton and at most 64 distinct structured
identities. A default `kVAL` carries attributes with filename flag zero.
The payload is advisory. It defines no pixel, reference, integrity,
coordinate or active color controls.

An item keeps its own values. Missing attributes may come from the default
map. Missing structured records may come from defaults keyed by the
`(schema, instance_key)` pair. The other three tags default independently
and only when the item and primary agree on channels, sample representation
and significant bits. Item zero's ordinary metadata never supplies defaults
to later items. Resolving defaults is independent of the reference graph.

Readers can skip the entire payload during a metadata or pixel browse.
When requested, the defaults resolver admits its selected payload against
a caller byte bound and applies the outer integrity policy. Active rendering
defaults would require explicitly gated, separately specified semantics.
