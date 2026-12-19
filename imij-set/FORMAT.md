# IMIJ-set version 2 — experimental, not frozen

[Format guide](../SPEC.md)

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
