# Archive extensions and profiles

[Format guide](../SPEC.md)

## Governed held-out scopes

Kind 7 has the eight columns of kind 2. At least one entry in the leaf
declares governed access. Each governed entry carries both reserved attributes
in column eight:

| Attribute | Type | Meaning |
|---|---|---|
| `imij.access-profile` | unsigned | Positive profile ID. ID 1 means a plaintext nested IMIJ-set. |
| `imij.split-policy` | text | Nonblank published policy identifying the dataset, split, revision, and allowed uses. |

An entry with neither attribute uses ordinary access. A single attribute,
wrong type, blank policy, or either attribute in a different leaf kind is
invalid. A reader may list an unknown profile and its public policy. It must
refuse to open or export that blob. Future profiles can define their own
blob framing, including encryption, without changing entry offsets, digests,
the commit footer, or older profile semantics. This version assigns only ID 1.
Earlier readers reject kind 7 when they encounter the leaf.

For profile 1 the blob is exactly the byte stream of an ordinary, independently
indexed IMIJ-set. Preserve normal image, score, label, and side-entry schemas
inside it. Place scores associated with held-out examples under the same
policy as their images, including raw human ratings, derived consensus scores,
and scores produced by models or metrics. Any score pages, thumbnails,
reference/distortion pairs, and associated labels covered by the policy belong
inside the scope. Public catalog metadata, sidecars, and external score
endpoints must avoid duplicating governed values.

The outer reader may list the public entry and policy. Its ordinary whole-entry,
positional, sequence, and export routes refuse the governed blob. To open it in
a cooperating application, resolve the current entry and require all of the
following before opening the nested archive:

1. The application attests to keeping both encoded and decoded image data and,
   separately, human ratings and other associated scores only in memory. This
   covers persistent caches, downloads, scratch files, per-example result
   exports, and diagnostic artifacts. Bound in-memory storage and discard it
   when the approved run closes.
2. An interactive approval binds the operator, reason, run, frozen model or
   code revision, and declared purpose to the exact split policy and scope.
   Training or tuning on held-out data requires an explicit policy override.
   Inspection and overrides are ineligible for clean held-out reporting.
3. An audit sink durably records the decision and approving identity with the
   exact run, scope key, blob digest, archive generation, and policy. The
   reader requires a nonblank acknowledgement for a grant. A failed promise
   or approval records a denial. Journal entries contain no governed values.
   A grant records authorization even if the subsequent archive I/O fails.

The application supplies approval and logging through `HeldOutAccess`.
An HTTP audit sink should acknowledge only after the append is durable and
deduplicate retries for the same authenticated run and scope. One grant covers
the opened scope. No audit round trip or new checksum is added to its individual
range reads. The scoped reader offers in-memory and positional access. Its
ordinary copy-to-sink helper refuses exports.

The plaintext file itself offers no confidentiality. A host requiring audited
delivery controls access at the range origin and checks the grant before
releasing protected bytes. Avoid public whole-archive or coalesced range
responses that include any part of a governed blob. Appending a new policy
leaves earlier generations physically present. Publish a fresh archive when
older generations contain data that must now pass the gate. The library
enforces the callback sequence for cooperating programs. Actual user
interaction, durable storage, and memory-only behavior depend on the host.

## Optional sequence seek blob

An image entry may carry the typed bytes attribute `imij.sequence-index`.
It uses the same compact binary encoding as `BlobRef` (`17 + algo.width()`
bytes): digest algorithm ID (u8), index-entry key (u64), index-blob length
(u64), and the complete index-blob digest (`algo.width()` bytes, no padding
and no separate version tag). Unsupported algorithm IDs fail with
`ErrorKind::Unsupported`. The index is an ordinary blob; it uses no special
archive page, IMIJ record or feature bit. Entries without it keep their
existing bytes. Replacing the index key with different length/digest makes the
old reference fail. Compaction copies both entries and the reference unchanged.

The 96-byte header contains `IMIJSEQ\x05`, image-file length (u64), index
digest algorithm ID (u8), image digest algorithm ID (u8), reference digest
suffix capacity (u8: `0`, `32`, or `96`), five zero bytes, image digest in a
32-byte slot, positive image count (u64), and a 32-byte digest slot for the
preceding 64 bytes. Check the image length and digest slot against the
expected length and complete digest of the bound image entry.

| Suffix capacity (`bytes[18]`) | Reference digest widths covered | Row bytes |
|---:|---|---:|
| 0 | Up to 32 bytes (XXH3-64/128, SHA-256, BLAKE3-256) | 96 |
| 32 | Up to 64 bytes (SHA-512, BLAKE3-512) | 128 |
| 96 | Up to 128 bytes (BLAKE3-1024) | 192 |

The total blob length is exactly `96 + row_bytes * count` with checked
arithmetic. Pre-freeze versions 1–4 (`IMIJSEQ\x01`..`\x04`) are retired and
fail closed; rebuild them with `insert_sequence_index`.

Each record contains:

1. Absolute offset of the `fRAM` tag relative to the outer IMIJ file (`0` for
   the primary image at ordinal 0), or `u64::MAX` for an empty (`F_EMPTY`)
   canvas update (u64).
2. Encoded-image length (the complete outer file length for ordinal 0; `0` only
   for an `F_EMPTY` update) (u64).
3. Earlier reference-image ordinal, or `u64::MAX` for independent reconstruction (u64).
4. Explicit reference-raster digest in a 32-byte slot, zero when absent (the digest of IMI frame record 111, under its own algorithm).
5. Present (u8: 1 when field 4 is present), the reference digest's algorithm id (u8), the prefix length from `fRAM` to the nested image (u32; `0` for ordinal 0 and for `F_EMPTY` updates), then two zero bytes.
6. When `suffix_len > 0`, the bytes of field 4's digest beyond its first 32
   bytes, followed by zero padding up to the header's suffix capacity. The
   entire suffix is zero when the reference digest is absent or fits in field 4.
7. The index algorithm's digest, in a 32-byte slot, of the ordinal as eight
   little-endian bytes followed by all preceding record bytes.

Writers emit `IMIJSEQ\x05` with the smallest suffix capacity (`0`, `32`, or
`96`) that covers every reference digest in the sequence. The primary record
(ordinal 0) starts at offset `0`, covers the entire outer image file, has
prefix length `0`, and is independent (`reference = u64::MAX`). Empty
(`F_EMPTY`) updates also have prefix length `0`, offset `u64::MAX`, length `0`,
and require an earlier reference. Every nonempty nested record has a positive
prefix length, and its nested offset is computed with checked addition within
the outer file. Reference hashes require a reference; every reference ordinal
is strictly smaller than the item's ordinal. These conditions reject cycles but
do not bound traversal length; applications set their own cache and work
budgets. Hashes detect accidental corruption, not authenticity.

Opening reads the header, and a positional lookup reads one record.
Archive lookup additionally checks its ordinary index pages. Partial reads do
not verify the full blob digest; `Reader::copy_to` does. Cached coordinates do
not replace outer IMIJ admission, item metadata, reference/canvas checks or the
native renderer. The ordinary frame decoder takes a complete file. The
`imij-set` selective decoder uses the index to fetch only the primary records
and nested files on one dependency chain, checking each selected `fRAM`
control, nested checksum and reference-raster hash. Its caller must bind the
source to an immutable object identity. It operates on frozen v1 sequences
(`aNIM` version `1`, `flags & 1` for animation), requires a nested span for
selective decoding of any later item (so while `F_EMPTY` updates remain valid
in the v1 sequence grammar and index, selective decoding refuses `F_EMPTY`
targets and unverified later items when outer `cSUM`/`pSUM` is present without
`decode_indexed_item_verified`). This is selective span fetching, not a general
incremental compressed-input parser.

`decode_indexed_item_verified` also accepts declared outer checksums. The
primary, selected fRAM controls, nested bytes and pSUM digest reads use the
same pinned region reader. It checks covering cSUM pieces and compares the
complete reconstructed raster to its pSUM when supported, including every
decoded reference. It fails when the caller disables checksum verification
or a declared cSUM cannot be verified. These checks cover the selected spans
and rasters. Full archive blob digest verification remains a separate operation.
The selected nested file immediately follows its own `fRAM` controls. Their
prefix is capped at 64 KiB by the selective reader. The explicit `fRAM` offset
skips ancillary chunks between items in a single record read without fetching
preceding records. The prefix length ends before the nested file. The reader
can inspect its pre-DATA metadata separately, without fetching its whole head.

## Optional flat pyramid catalog (`IMIJPAT\x01`)

A multi-resolution pyramid stored in one flat archive may record its level
catalog at key `0` (`CATALOG_KEY`) with magic `IMIJPAT` followed by byte 1:

```text
magic        8 bytes   "IMIJPAT\x01"
level_count  varint    1..=64
per level:
  level_id     varint  u32, strictly increasing (0 = finest / original)
  width        varint  u32 (> 0)
  height       varint  u32 (> 0)
  tile_width   varint  u32 (> 0)
  tile_height  varint  u32 (> 0)
  order        u8      0 = row-major (ty * cols + tx), 1 = Morton Z-order (interleaved tx, ty)
  key_base     varint  u64 (> 0); tile keys are key_base + tile_index
```

All integers are shortest-form unsigned LEB128; no trailing bytes are allowed.
Every level's `[key_base, key_base + max_tile_index]` domain is checked for
overflow and non-overlap before admission. Sparse delta-coded leaf keys store
only the existing `cols * rows` tiles of non-power-of-two grids in ascending
Morton order.


## Container upgrade contract

`upgrade_container` rewrites committed generations oldest first using the
current page/footer encodings. It retains the generation chain and each
segment's algorithm, so blob digest identities and typed sequence-index
references are stable. All referenced blobs are read and verified, including
older replacements. Unreferenced gaps and torn tails are not copied; a torn
source must first be opened explicitly with `Reader::recover`.

This operation treats blobs as opaque. Their IMI, nested archive and sequence
index versions do not change. A container rewrite is not an image-format or
sequence-index migration and does not make a previously unsupported blob
readable. It also cannot update application-owned external offsets; callers
must rebuild those from the new archive. The returned snapshot refers to the
new output only. Source/sink aliasing is forbidden. A write or verification
error leaves incomplete output; do not publish it even if an earlier rewritten
generation can be opened. No filesystem rename or durability policy is implied.

Validation includes mixed XXH3-64/128 append chains, snapshot and metadata
preservation, sequence-index bindings, digest and sink failures, and a
64 MiB virtual blob with 64 KiB input/output request caps. The virtual-blob test checks streaming I/O
and exact bytes; it does not measure process RSS.

Compaction differs: it keeps only the latest entry for each key in one segment.
It preflights index metadata, preserving a common source digest algorithm or
selecting the algorithm required by retained sequence bindings. With no such
bindings, mixed sources use the default algorithm. Conflicting requirements
cannot fit one segment without rewriting opaque index blobs and are refused
before output. `upgrade_container` preserves separate algorithms instead.

## IQA browser catalog profile

An archive can expose full-reference still-image pairs, thumbnails and stored
scores through ordinary entries. Generic archives retain their existing key
space. A browser selects this profile only if entry key 0 has the text
attribute `imij.profile = imij.iqa/v1`. A key 0 used for another purpose
continues to be an ordinary entry. The profile uses the archive's existing
index, digest algorithm and append semantics.

The root blob is UTF-8 JSON, at most 65,536 bytes. The top-level object carries
`schema: "imij.iqa/v1"`, `dataset: {id, name, metadata}` and
`pairs: {firstPage, pageCount, pageSize, count}`. Dataset metadata is a string
map, such as citation, license and version. All keys and optional item
ordinals use canonical decimal u64 strings. The first pair-page key is
positive. Page keys are consecutive, with at most 1,000,000 pages of at most
128 pairs each. The final page has the remaining records.

Each page is an ordinary verified blob of at most 1 MiB, with
`{schema: "imij.iqa/v1/page", index, pairs}`. The zero-based index agrees with
the requested page. Each pair has a stable dataset-local `id`,
`reference`, `distorted`, and `scores`. Optional strings `source`,
`distortion`, `level`, and `split` describe dataset-native classifications.

- An asset is `{key, name, mediaType, digest}`, with an optional thumbnail
  entry key. The digest carries `{id, bytes}`, the archive digest algorithm
  ID and lowercase hexadecimal digest bytes in wire order. The key and
  digest bind the pair to the exact blob in the selected snapshot. This
  binding must be checked before returning scoring input. Thumbnails are
  presentation assets with separate keys.
- A locator can declare an `ordinal` for an indexed sequence item. Use its
  sequence-index binding and reconstruct the indicated item and its required
  references. Ordinary assets return the complete verified blob.
- A score is `{kind, name, value, source}`. The kinds `human` and `metric`
  keep the provenance visible. Finite optional `min`, `max` and `std`,
  boolean `higherIsBetter` and text `version` carry source information
  when supplied. Preserve the original numbers and direction. Unknown
  score fields can be ignored.

Keys resolve within the same immutable snapshot. A publisher updating an
asset must also update the associated catalog binding and score provenance.
URLs and the access method for archive ranges are publication metadata.
An application can rebuild its browser view from the archive alone.
