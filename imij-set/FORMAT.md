# IMIJ-set version 2 — experimental, not frozen

[Format guide](../SPEC.md)

An IMIJ-set stores whole images and other byte sequences, called **blobs**.
The index maps numeric keys to blobs. To find one image, start at the end
of the archive.

![IMIJ-Set v2 archive layout, B-tree index, and extensions](../docs/diagrams/imijset-layout.svg)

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
ID `1` (`XXH3-128`, canonical big-endian `XXH128_canonicalFromHash`, writer
default) and ID `2` (`BLAKE3-256`) are built in as Pure safe-Rust.
IDs `3` (`SHA-256`), `4` (`SHA-384`), and `5` (`SHA-512`) are supported via an
application-supplied `HashProvider` (`Writer::with_hash_provider`,
`Reader::open_with_provider`). ID `0` (pre-freeze `XXH3-64`) is retired. A
reader refuses algorithms it has no implementation or provider for.

Index branches and leaves store the algorithm's complete digest. A 32-byte
fixed checksum slot stores the first `min(width, 32)` bytes in wire order.
Unused bytes are zero and readers enforce that padding. A slot containing a
prefix verifies those bytes of the declared algorithm's digest. This rule
preserves existing files. Older readers reject segments using the newly
admitted algorithms wider than 32 bytes.

A split can be packaged as a [governed scope](extensions.md#governed-held-out-scopes).
The outer archive indexes the scope as a blob. The scope has its own
directory for images, scores, and other associated data.

## Metadata for any blob

Each entry has [one set of metadata](../docs/spec/metadata.md). Width and
height, filename, scores, CBOR documents and attachment bindings can all
be read without fetching the blob. The leaf columns below describe how
the writer encodes these fields. See [archive extensions](extensions.md)
for datasets and sequence seeking.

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

The archive runtime contract is the v2 footer (`IMIJSET\x02`, 136 bytes)
with canonical big-endian XXH3 digest bytes. Historical v1 archives (80-byte
`IMIJSET\x01` footers) are retired and fail closed on open and recovery; use
the standalone `imij-migrate` tooling to migrate them.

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
finish and sync it, close the file descriptor before renaming (so NFSv4 executes
close-to-open `COMMIT` before the final path becomes visible), atomically rename
it, then sync the containing directory where supported. `imij-set pack`
implements this sequence internally with 4 MiB buffering (kept CLI-internal for
now; can be promoted to a library API if requested).
Serialize in-place appenders and sync the resulting file before acknowledging a
durable commit. The footer marks the recovery boundary and may be torn in a
failed write.

## Index pages

A direct page starts with kind u8, level u8, and count u16. A stored page is
either a direct page or a [packed index page](#packed-index-pages).
The parent addresses and verifies the stored page bytes. Branches contain
1..128 children with strictly increasing maximum keys. Leaves are level 0 and contain 0..256 entries. Only the empty segment root may have zero entries.

### Branch child descriptors

Branch pages use kind 6 exclusively. Each child starts with maximum key,
stored page offset, and stored page length (three u64 values), then the digest
of those bytes at its full algorithm width, followed by all three pruning
bounds (80 bytes per child before digest width):

| Field | Bytes | Meaning |
|---|---:|---|
| Maximum key, offset, length | 24 | 3 × u64 |
| Child digest | `algo.width()` | Complete digest of stored child bytes |
| Dimension bounds | 16 | 4 × u32 (`width_min`, `width_max`, `height_min`, `height_max`) |
| CICP bounds | 8 | 2 × u32 (`min`, `max`) |
| Filename bounds | 32 | 2 × big-endian u128 (`min`, `max` 16-byte UTF-8 prefix) |

The child level is the parent level minus one. The child range ends before the
parent. Historical branch kinds 1, 4, and 5 are retired and fail closed.

Dimension bounds store width min/max, then height min/max, including zero
for opaque/unknown entries. The CICP key is zero when absent, otherwise one
plus the little-endian u32 made from primaries, transfer, matrix and
full-range 0/1 bytes. A filename key is the first 16 bytes of the UTF-8
filename, right-padded with zeros. Absent filenames have key zero. Filenames
contain no NUL. A leaf comparison uses the complete filename even when
prefix keys collide.

A fetched child must match every bound it advertises for its entries or
descendants. A query may skip a disjoint child based on the branch descriptor.
A complete listing validates every page. Writers build bottom-up with at most
127 pending child descriptors per level.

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
8. One unsigned LEB128 byte length and a [typed map](../docs/spec/metadata.md#typed-map)
   per entry. Zero length means no filename or attributes. The map has no version byte.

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

A packed page is byte `08` followed by one [byte pack](../docs/spec/byte-pack.md)
using method 3. Its output is a complete direct page of kind 0, 2, 6, or 7,
including its kind, level and count. Packed pages have no other header or trailer.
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

## Appending and scale

An append batch has a new sorted index and footer linked to the prior commit.
Newer entries replace older entries with the same numeric key. Listing merges
sorted segment cursors and filters only after resolving replacements. No
rewritten directory proportional to the archive size is required for append.
Lookup cost grows with segment count; compaction creates one new sorted segment.
The format does not require a footer after every tiny blob: batch commits amortize
footer and index overhead.

Dimension, exact CICP, and exact filename queries all prune disjoint kind 6
subtrees using their branch bounds; every filename candidate checks its full
UTF-8 filename at the leaf. A query for absent CICP uses key zero. Results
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

Shared entropy/image seeds are an explicit opt-in dependency ([entropy.md](../docs/spec/entropy.md#seed-tables-2026-10-07)),
not an implicit interpretation of archive entries.

## Retired leaf kind 3

Pre-freeze leaf kind 3 (per-leaf string dictionary) is retired and fails closed.
[Packed index pages](#packed-index-pages) (kind 8, MinLZ) supersede per-leaf
string dictionaries across all page columns with smaller indexes and faster
writes, listings, and point lookups.
