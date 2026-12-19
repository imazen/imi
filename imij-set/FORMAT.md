# IMIJ-set version 2 — experimental, not frozen

An IMIJ-set stores whole images and other byte sequences, called **blobs**.
The index maps numeric keys to blobs. To find one image, start at the end
of the archive.

1. Read the last 136 bytes. The [commit footer](#commit-footer) locates
   the root [index page](#index-pages) of the newest segment.
2. At each [branch](#branch-child-descriptors), choose the first child
   whose maximum key is at least the requested key. For example, with
   maxima 20, 50 and 90, look for key 37 in the second child.
3. Check the [leaf](#leaf-columns) for an exact match. If the segment
   lacks the key, follow the footer chain to the preceding segment.
4. Use the matching entry's offset and length to read just the blob.
   Verify each stored page before unpacking it and check the blob against
   its digest.

This is an outer format. It allocates no IMIJ feature bit or image record ID.
Every current entry is an independent, byte-identical blob. Absolute offsets
are u64; integers below are little-endian unless called unsigned LEB128.
There is no leading header or per-blob framing. Index pages may occur between
blobs. Never concatenate or decode index bytes as part of an image.

The archive is one logical byte stream. Its footer and page/blob offsets do
not describe physical transport splitting; neither a part size nor a part count
is stored in the archive. A separate transport manifest must map logical ranges
to physical objects. Repartitioning identical archive bytes leaves the archive
grammar, offsets and digests unchanged. Part count and total logical length may
be published after a forward writer commits its footer. Loose part files alone
do not provide the mapping required by a random-access reader.

Each append segment has an algorithm for its blobs, index pages, and footer.
The footer names its IMIJ digest algorithm ID (IMIJ SPEC 1.4.2).
IDs 0 and 1 are XXH3-64 and XXH3-128 in upstream xxHash canonical big-endian
wire order (`XXH64_canonicalFromHash` / `XXH128_canonicalFromHash`), with
XXH3-128 as the writer default.
The optional BLAKE3 and SHA-2 implementations enable IDs 2–6. A reader
refuses algorithms its build does not support.

Index branches and leaves store the algorithm's complete digest. A 32-byte
fixed checksum slot stores the first `min(width, 32)` bytes in wire order.
Unused bytes are zero and readers enforce that padding. A slot containing a
prefix verifies those bytes of the declared algorithm's digest. This rule
preserves existing files. Older readers reject segments using the newly
admitted algorithms wider than 32 bytes.

A split can be packaged as a [governed scope](#governed-held-out-scopes).
The outer archive indexes the scope as a blob. The scope has its own
directory for images, scores, and other associated data.

## Commit footer

The last 136 bytes of a complete generation contain:

| Bytes | Field |
|---|---|
| 8 | `IMIJSET` followed by byte 2 |
| 8 | committed end offset, immediately after this footer |
| 8 | previous footer's committed end, or u64::MAX |
| 8 each | root page offset, length |
| 32 | root page digest slot |
| 8 | number of entries in this append segment |
| 8 | root level, 0..15 |
| 8 | generation, starting at 1 |
| 1 + 7 | digest algorithm id, then seven zero bytes |
| 32 | digest slot of the preceding 104 bytes under that algorithm |

The V4 archive runtime contract is the v2 footer with canonical big-endian
XXH3 digest bytes. Historical archives written with little-endian XXH3 fields
require the standalone archive migration tooling before use. The v2 contract
does not guarantee readability of historical v1 footers.

A footer references only earlier bytes. Previous-generation end positions
strictly decrease and generation numbers decrease by exactly one. A snapshot
is valid independently of any later, incomplete append. A reader may find it
by backward scanning with an explicit byte budget; bytes after its end are
uncommitted. Recovery checks the root page, not every descendant. Checksums
provide accidental-corruption detection, not authenticity.

The writer flushes its supplied sink on successful `finish`. Flush passes
bytes to that sink's next layer and provides no durability guarantee. For a
durable file, the caller must sync the file after finishing. To publish a newly
built or replaced archive atomically, stage it on the destination filesystem,
finish and sync it, atomically rename it, then sync the containing directory
where supported. Serialize in-place appenders and sync the resulting file
before acknowledging a durable commit. The footer marks the recovery boundary
and may be torn in a failed write.

## Index pages

A direct page starts with kind u8, level u8, and count u16. A stored page is
either a direct page or a [packed index page](#packed-index-pages).
The parent addresses and verifies the stored page bytes. Branches contain
1..128 children with strictly increasing maximum keys. Leaves are level 0 and contain 0..256 entries. Only the empty segment root may have zero entries.

### Branch child descriptors

Each child starts with maximum key, stored page offset, and stored page
length (three u64 values), then the digest of those bytes at its full
algorithm width. The child level is the parent level minus one. The child
range ends before the parent. Across every child in a page, the kind selects
the same cumulative suffix:

| Kind | Dimension bounds | CICP bounds | Filename bounds | Bytes per child before digest width |
|---|---|---|---|---|
| 1 | — | — | — | 24 |
| 4 | 4 × u32 | — | — | 40 |
| 5 | 4 × u32 | 2 × u32 | — | 48 |
| 6 | 4 × u32 | 2 × u32 | 2 × big-endian u128 | 80 |

Dimension bounds store width min/max, then height min/max, including zero
for opaque/unknown entries. The CICP key is zero when absent, otherwise one
plus the little-endian u32 made from primaries, transfer, matrix and
full-range 0/1 bytes. A filename key is the first 16 bytes of the UTF-8
filename, right-padded with zeros. Absent filenames have key zero. Filenames
contain no NUL. A leaf comparison uses the complete filename even when
prefix keys collide.

New writers use kind 6. Readers support all four kinds. A fetched child
must match the bounds it advertises for its entries or descendants with
matching declarations. A query may skip a disjoint child based on the
branch descriptor. A complete listing validates every page. Writers build
bottom-up with at most 127 pending child descriptors per level.

### Leaf columns

A basic leaf begins with six unsigned LEB128 column lengths, followed by the six
columns. Each column has exactly `count` values, with no trailing bytes:

1. key deltas, unsigned LEB128 (first relative to zero);
2. absolute blob-offset deltas, unsigned LEB128 (first relative to zero);
3. blob lengths, unsigned LEB128;
4. image prefix/head sizes, unsigned LEB128 (zero unknown);
5. blob digests, each at the algorithm's width;
6. summaries: width and height unsigned LEB128 (u32), channels/sample/coding
   each u8, known feature-mask low 64 bits unsigned LEB128.

A metadata leaf (kind 2, level 0) instead has eight column lengths. The first
six columns retain exactly the basic layout, followed by:

7. Per-entry CICP presence byte (0/1), four code-point bytes when present
   (primaries, transfer, matrix, full-range 0/1), then image count unsigned
   LEB128 (zero unknown, otherwise positive).
8. Per-entry unsigned LEB128 metadata byte length followed by those bytes.
   Zero length means no filename or attributes. Nonzero lengths are at most
   16,384. Each payload is: filename presence 0/1; if present, byte length
   unsigned LEB128 plus UTF-8; attribute count unsigned LEB128 (0..64); then
   attributes in strictly increasing UTF-8 key-byte order. Each has a
   length-prefixed UTF-8 key followed by a type byte and value.

Value types: 0 UTF-8 text and 1 arbitrary bytes (both length-prefixed unsigned
LEB128); 2 unsigned u64, 3 two's-complement i64 and 4 finite IEEE binary64
(all eight little-endian bytes); 5 boolean (one byte, exactly 0 or 1). Unknown
types reject this leaf. Names contain no NUL: filenames are 1..4096 UTF-8 bytes,
keys 1..128. Duplicate/out-of-order keys, invalid UTF-8, nonfinite floats,
trailing payload bytes and over-limit lengths are errors. Filename syntax is
otherwise opaque; it does not authorize any filesystem operation.

Writers use basic leaves if all new fields are absent; metadata leaves can
hold entries with absent fields. Page-size limits may close a leaf before
256 entries. Basic and metadata leaves may coexist within a segment and across
appends; old experimental readers reject kind 2 rather than misinterpret it.
All indexed metadata is covered by the page digest. Compaction preserves it.

Keys increase strictly; blobs in a segment are nonoverlapping and in write
order. Each blob ends before its leaf. A zero-length blob is allowed. A prefix
hint cannot exceed its blob. Summaries are caller-supplied cached descriptions,
not permission to bypass an image's header or feature admission. Zero dimensions
represent opaque/unknown content. Future feature bits not expressible in the
summary must be read from the standalone image; this cache is not authoritative.

LEB128 must be shortest-form, at most ten bytes, and fit u64. Checked arithmetic
precedes range conversion/allocation. The page-size, level and count bounds
apply before entry allocation. Full scans verify the segment entry count, key order and cross-leaf blob
order/nonoverlap. Each fetched child page must match its advertised maximum;
point lookup verifies the pages it traverses.

### Packed index pages

A packed page is byte `08` followed by one [byte pack](../docs/BYTE_PACK.md)
using method 3. Its output is a complete direct page of kind 0..7, including
its kind, level and count. Packed pages have no other header or trailer.
Both stored length and decoded length are at most 65,536 bytes. The stored
length includes byte `08`. Recursively packed pages are invalid.

Use the stored range and digest in the parent descriptor or footer. Check
that range and digest before reading the pack header or expanding bytes.
The decoded page must pass the same kind, level, count, bounds and ordering
checks as a direct page. Child offsets and blob offsets remain absolute from
the start of the archive. Each packed page can be fetched and expanded
independently, including at the root and across append generations.

The writer's packed-index option only emits this form when it shrinks the
whole stored page. Direct pages can coexist with packed pages. Readers that
predate kind 8 reject it. Writers default to direct pages.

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

## Appending and scale

An append batch has a new sorted index and footer linked to the prior commit.
Newer entries replace older entries with the same numeric key. Listing merges
sorted segment cursors and filters only after resolving replacements. No
rewritten directory proportional to the archive size is required for append.
Lookup cost grows with segment count; compaction creates one new sorted segment.
The format does not require a footer after every tiny blob: batch commits amortize
footer and index overhead.

Dimension queries walk kind 4/5/6 bounds and scan legacy kind 1 branches. Exact
CICP queries walk kind 5/6 bounds and scan older kind 1/4 branches. Exact filename
queries walk kind 6 prefix bounds and scan older kind 1/4/5 branches; every
candidate checks its full UTF-8 filename. A query for absent CICP uses key zero. Results
are newest-segment first and ascending by key within each segment, not globally
key-sorted. For older candidate entries, point lookup checks the latest
generation before returning them; a newer nonmatching replacement hides an old
match. Bounds filter cached declarations only. An image header remains the
authority for dimensions and other semantics.

Independent leaf requests may be batched. Root and footer usually fit in the
same tail request.

Page placement is the writer's choice; the grammar above holds either way. The
default writer emits each page as soon as it fills, between blobs. A writer may
instead emit a segment's pages after its last blob, in level order: every leaf in
key order, then each branch level in key order, the root last, then the footer.
The branch levels then sit together just before the footer (one tail read), and
the leaves of a key range form one contiguous byte range. An IMIJ entry is fetched through an entry-relative bounded
ReadAt adapter; its own DATA locator/unit index governs region requests. Archive
head-size hints do not alter IMIJ offsets, framing, checksums or interpretation.

Object-store segments can each use this format without append support. A future
manifest API must publish immutable object identities through conditional replace;
it must not emulate append by rewriting a multi-gigabyte object for each entry.

Shared entropy/image seeds are a separate opt-in dependency design, not an
implicit interpretation of these entries. See [ARCHIVE_SEEDS](../docs/ARCHIVE_SEEDS.md).

## Per-leaf string dictionaries

Kind 3 is a metadata leaf with nine columns. Columns 1–7 are unchanged. Column 8
has the same per-entry length prefixes and typed metadata grammar, except each
filename, attribute key and text value replaces its string length with an
unsigned LEB128 token: even `2*n` means `n` following literal UTF-8 bytes; odd
`2*i+1` references dictionary index `i`. Byte values remain length-prefixed raw
bytes. Empty metadata remains a zero-length payload.

Column 9 contains an unsigned LEB128 dictionary count, then length-prefixed UTF-8
strings in strictly increasing byte order. The count is positive, strings are
nonempty and at most 16 KiB, and references must be in range. No recursive or
cross-page references exist. The dictionary borrows from the bounded page.
Expanded metadata is validated by the same shared item-metadata parser, retaining
all name, value, ordering and per-entry limits. The sum of expanded metadata
payload bytes and column 1–7 bytes cannot exceed 64 KiB; a small encoded page
cannot expand into an unbounded leaf. Normal page checksums cover the dictionary.

Writers retain the previous uncompressed leaf budget and choose kind 3 only when
the entire serialized page is smaller. Repeated strings are candidates; unique
strings stay literal. Basic leaves are byte-identical to the previous writer.
Metadata leaves and dictionary leaves can coexist across appends. Older readers
reject kind 3. This adds no image-format record ID, feature bit or blob dependency.

## Optional sequence seek blob

An image entry may carry the typed bytes attribute `imij.sequence-index`.
It contains a version (u8), index-entry key and index-blob length (two u64),
the digest algorithm ID (u8), and the complete index-blob digest. Version 2
stores digests up to 32 bytes in the padded slot and is 50 bytes total.
Version 3 stores wider digests at their exact width, for a total of
`18 + width` bytes. Version 1 is read for migration only. The index
is an ordinary blob; it uses no special archive page, IMIJ record or feature
bit. Entries without it keep their existing bytes.
Replacing the index key with different length/digest makes the old reference
fail. Compaction copies both entries and the reference unchanged.

The 96-byte header contains `IMIJSEQ` and its version byte, image-file
length (u64), index digest algorithm ID (u8), image digest algorithm ID (u8),
reference digest suffix capacity (u8), five zero bytes, image digest in a
32-byte slot, positive image count (u64), and a 32-byte digest slot for the
preceding 64 bytes. Check the image length and digest slot against the
expected length and complete digest of the bound image entry.

| Version | First u64 of each row | Suffix capacity | Row bytes |
|---|---|---:|---:|
| 3 | Nested image offset | 0 | 96 |
| 4 | `fRAM` offset | 0 | 96 |
| 5 | `fRAM` offset | 32 or 96 | 128 or 192 |

The total blob length is exactly `96 + row_bytes * count` with checked
arithmetic. Rebuild obsolete versions 1 and 2 before opening.

Each record contains:

1. Absolute offset of the `fRAM` tag relative to the outer IMIJ file, or u64::MAX for an empty legacy update (u64). Version 3 stores the nested image offset here.
2. Encoded-image length (zero only for an empty update) (u64).
3. Earlier reference-image ordinal, or u64::MAX for independent reconstruction (u64).
4. Explicit reference-raster digest in a 32-byte slot, zero when absent (the digest of IMI frame record 111, under its own algorithm).
5. Present (u8: 1 when field 4 is present), the reference digest's algorithm id (u8), the prefix length from `fRAM` to the nested image (u32), then two zero bytes. Version 3 sets all six bytes after the algorithm ID to zero.
6. In version 5, the bytes of field 4's digest beyond its first 32 bytes,
   followed by zero padding up to the header's suffix capacity. The entire
   suffix is zero when the reference digest is absent or fits in field 4.
7. The index algorithm's digest, in a 32-byte slot, of the ordinal as eight
   little-endian bytes followed by all preceding record bytes.

Writers use version 4 when reference digests fit the 32-byte slot and
version 5 when any reference digest needs a suffix. The primary record covers the entire image file,
has prefix length zero and is independent. Empty legacy updates also have
prefix length zero. A nonempty version 4 or 5 nested record has a positive prefix
length. The nested offset is computed with checked addition. Other
nonempty ranges must lie within that file. Empty records require an earlier
reference and zero length. Reference hashes require a reference; every reference
ordinal is strictly smaller than the item's ordinal. These conditions reject
cycles but do not bound traversal length; applications set their own cache and
work budgets. Hashes detect accidental corruption, not authenticity.

Opening reads the header, and a positional lookup reads one record.
Archive lookup additionally checks its ordinary index pages. Partial reads do
not verify the full blob digest; `Reader::copy_to` does. Cached coordinates do
not replace outer IMIJ admission, item metadata, reference/canvas checks or the
native renderer. The ordinary frame decoder takes a complete file. The
`imij-set` selective decoder uses the index to fetch only the primary records
and nested files on one dependency chain, checking each selected `fRAM`
control, nested checksum and reference-raster hash. Its caller must bind the
source to an immutable object identity. It requires `aNIM` kind 4 and rejects
legacy animations, empty legacy updates and
later items with supported outer pixel or file checksums, whose validation
needs complete-file admission. This is selective span fetching, not a general
incremental compressed-input parser.

`decode_indexed_item_verified` also accepts declared outer checksums. The
primary, selected fRAM controls, nested bytes and pSUM digest reads use the
same pinned region reader. It checks covering cSUM pieces and compares the
complete reconstructed raster to its pSUM when supported, including every
decoded reference. It fails when the caller disables checksum verification
or a declared cSUM cannot be verified. These checks cover the selected spans
and rasters. Full archive blob digest verification remains a separate operation.
The selected nested file immediately follows its own `fRAM` controls. Their
prefix is capped at 64 KiB by the selective reader. In versions 4 and 5 the absolute
offset skips ancillary chunks between items. A version 3 index uses the
previous nested extent's end or the primary end and consequently needs
adjacent items. The prefix length ends before the nested file. The reader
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
