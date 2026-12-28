# IMIJ-set version 3 — tamper-evident versioned archive

[Format guide](../SPEC.md)

An IMIJ-set stores whole images and other byte sequences, called **blobs**.
The index maps numeric keys to blobs across append-only, cryptographically
hash-chained generations. To find one image, start at the end of the archive.

![IMIJ-Set v3 archive layout, B-tree index, and extensions](../docs/diagrams/imijset-layout.svg)

1. Read the trailing bytes (`IMIJSET\x03` 16-byte EOF trailer names the exact
   `footer_len`). The [commit footer](#commit-footer) authenticates itself,
   locates the root [index page](#index-pages) of the newest segment, and
   hash-chains the previous generation's footer.
2. At each [branch](#branch-child-descriptors), choose the first child
   whose maximum key is at least the requested key. For example, with
   maxima 20, 50 and 90, look for key 37 in the second child.
3. Check the [leaf](#leaf-columns) for an exact match. A tombstone record
   (leaf kind 9) stops resolution and hides any older entry for that key.
   Otherwise, if the segment lacks the key, follow the hash-chained footer
   pointer to the preceding segment.
4. Use the matching entry's offset and length to read just the blob.
   Verify each stored page before unpacking it and check the blob against
   its full-width digest.

This is an outer format. It allocates no IMIJ feature bit or image record ID.
Every current entry is an independent, byte-identical blob. Absolute offsets
are u64; integers below are little-endian unless called unsigned LEB128.
There is no leading header or per-blob framing. Index pages and optional
`commit_meta` blobs may occur between blobs. Never concatenate or decode index
or commit-metadata bytes as part of an image.

The archive is one logical byte stream. Its footer and page/blob offsets do
not describe physical transport splitting; neither a part size nor a part count
is stored in the archive. A separate transport manifest must map logical ranges
to physical objects. Repartitioning identical archive bytes leaves the archive
grammar, offsets and digests unchanged. Part count and total logical length may
be published after a forward writer commits its footer. Loose part files alone
do not provide the mapping required by a random-access reader.

Each append segment has an algorithm for its blobs, index pages, optional
`commit_meta`, `prev_footer_digest`, and footer using the registered IMI digest
IDs (IMIJ SPEC 1.4.2):

- `1` (`XXH3-128`, 16 B, canonical big-endian `XXH128_canonicalFromHash`,
  default for `Writer::new`) and `2` (`BLAKE3-256`, 32 B) are built in as Pure
  safe-Rust.
- `3` (`SHA-256`, 32 B), `4` (`SHA-384`, 48 B), and `5` (`SHA-512`, 64 B) are
  supported via an application-supplied `HashProvider`
  (`Writer::with_hash_provider`, `OpenOptions::new().hash_provider(...)`).
- ID `0` (pre-freeze `XXH3-64`) is retired; `6..=255` are reserved for future
  registered algorithms.
- `Writer::append` inherits the previous generation's algorithm by default so
  appending onto a cryptographic archive never silently downgrades to `XXH3-128`.
- A reader refuses any algorithm it has no built-in implementation or provider for.

Every `IMIJSET\x03` footer, branch, and leaf stores **complete, untruncated
digests** at full `digest_width` (`16..=64` bytes — including full 48-byte
`SHA-384` and 64-byte `SHA-512`). Retired `IMIJSET\x02` archives (whose
136-byte footers truncated root and footer digests wider than 32 bytes) fail
closed on `Reader` and can be rewritten into `IMIJSET\x03` with
`rewrite_v2_to_v3` or `imij-set upgrade-v2`.

A split can be packaged as a [governed scope](extensions.md#governed-held-out-scopes).
The outer archive indexes the scope as a blob. The scope has its own
directory for images, scores, and other associated data.

## Metadata for any blob

Each entry has [one set of metadata](../docs/spec/metadata.md). Width and
height, filename, scores, CBOR documents, attachment bindings, and four-facet
image identity digests can all be read without fetching the blob.

### Four-facet image digest attributes (`imij.digest.*`)

Writers can index canonical semantic image digests ([SPEC 1.4.3](../docs/spec/integrity.md))
in leaf metadata via `BlobMetadata::with_image_digests(&ImageDigests)`:

| Reserved attribute | Value | Meaning |
|---|---|---|
| `imij.digest.samples` | `Bytes([algo_wire: u8] \|\| digest)` | Decoded pixel raster digest (`pSUM`), optional |
| `imij.digest.interp` | `Bytes([algo_wire: u8] \|\| digest)` | Canonical visual/scientific interpretation digest |
| `imij.digest.meta` | `Bytes([algo_wire: u8] \|\| digest)` | Canonical descriptive metadata digest (`eXIf`/`xMPp`/`sMDT`/ancillary) |

The fourth facet (`raw`) is the entry's own blob checksum (`Entry::checksum()`).
`Reader::diff_generations(from_gen, to_gen)` uses these leaf attributes to
classify per-key changes across generations (added, deleted, recompression-only,
metadata-only, interpretation-only, or sample-changed) in O(delta) time without
reading or decoding any blobs.

The leaf columns below describe how the writer encodes these fields. See
[archive extensions](extensions.md) for datasets and sequence seeking.

## Commit footer

### Version 3 self-describing full-width footer (`IMIJSET\x03`)

Writers emit `IMIJSET\x03` footers. Total footer length is bounded to
`68..=1024` bytes and declared in the fixed 16-byte EOF trailer:

```
[body: variable]
[footer_digest: digest_width bytes]     // H_algo(body || trailer)
[trailer: 16 bytes]                     // "IMIJSET\x03" (8) || footer_len (u32 LE) || flags (u32 LE)
```

Fields of `body` in wire order:

| Bytes | Field | Notes |
|---|---|---|
| 8 | `end` | Committed end offset, immediately after the 16-byte trailer |
| 8 | `previous_end` | Previous footer's committed end, or `u64::MAX` at generation 1 |
| 8 each | `root_offset`, `root_len` | Root index page location (`4..=65536` bytes, `< footer_start`) |
| 8 | `entries` | Entry count in this segment, including replacements and tombstones |
| 8 | `generation` | 1-based generation number (`(generation == 1) == (previous_end == u64::MAX)`) |
| 1 | `level` | Root index page level (`0..=15`) |
| 1 | `algo_id` | Registered IMI digest algorithm ID (`1..=5`; `6..=255` reserved) |
| `digest_width` | `root_page_digest` | Complete, untruncated digest of the root index page |
| `digest_width` *(if `previous_end != u64::MAX`)* | `prev_footer_digest` | Complete digest (under this segment's algorithm) of the preceding footer's exact raw bytes |
| `8 + 8 + digest_width` *(if `flags & 1 != 0`)* | `commit_meta_offset`, `commit_meta_len`, `commit_meta_digest` | Authenticated location of optional `commit_meta` CBOR blob (`1..=1,048,576` bytes, `< footer_start`) |

Trailer flags: bit 0 (`0x01`) = `FLAG_COMMIT_META`. Bits `1..=31` are reserved
and must be zero.

**Tamper-evident hash chaining:** Every generation `G > 1` binds the exact raw
bytes of generation `G - 1`'s footer in `prev_footer_digest` under generation
`G`'s own algorithm. Replacing or altering any earlier generation — even with a
valid self-consistent footer at the same `previous_end` — breaks the chain and
fails closed on traversal, `verify_generation_chain()`, `verify_commit_and_chain()`,
time-travel opens (`OpenOptions::at_generation` / `at_commit`, `into_generation` /
`into_commit`), and `diff_generations()`.

### Optional `commit_meta` CBOR blob and detached DI signatures

When `FLAG_COMMIT_META` is set, the footer points to a deterministic RFC 8949
§4.2.1 CBOR map blob (`<= 1 MiB`) written before the footer and verified against
`commit_meta_digest` before decoding:

| CBOR key | Type | Meaning |
|---|---|---|
| `"v"` | unsigned (`1`) | Required schema version |
| `"ts"` | integer | Optional commit timestamp (Unix epoch milliseconds, `i64`) |
| `"author"` | text | Optional author string (`<= 1024` bytes, no NUL) |
| `"message"` | text | Optional commit message (`<= 64 KiB`, no NUL) |
| `"attrs"` | map | Optional custom typed attributes (`String -> Value`, up to 256 entries) |
| `"signatures"` | array of maps | Optional 1..=16 detached signatures with distinct `(scheme, key_id)` pairs `{ "key_id": text, "scheme": text, "sig": bytes (1..=65536 B) }` |

Each detached signature (produced via `CommitSigner` and verified as a complete
set via `CommitVerifier::verify(payload, signatures)`, zero signature crypto
dependencies in `imij-set`, supporting 64-byte Ed25519 through ~50 KiB
post-quantum `SLH-DSA` and hybrid classical + PQ policies resistant to
single-signature stripping) signs the domain-separated canonical commit statement:

```
"IMIJSET/v3/commit-sig\0"
  || generation (u64 LE)
  || entries (u64 LE)
  || algo_id (u8)
  || root_page_digest (digest_width bytes)
  || prev_footer_digest_len (u8: 0 or digest_width) || prev_footer_digest
  || unsigned_commit_meta_cbor_len (u32 LE) || unsigned_commit_meta_cbor
```

where `unsigned_commit_meta_cbor` is the deterministic CBOR encoding of
`commit_meta` with the `"signatures"` key omitted.

### Retired versions (`IMIJSET\x01` and `IMIJSET\x02`)

`Reader::open` and `Reader::recover` accept `IMIJSET\x03` exclusively and fail
closed on both historical v1 (80-byte `IMIJSET\x01`) and retired v2 (136-byte
`IMIJSET\x02`) footers.

- **Rewriting v2 to v3:** Use the isolated `imij_set::rewrite_v2_to_v3` /
  `rewrite_v2_to_v3_with_stop` helper or the `imij-set upgrade-v2 INPUT OUTPUT`
  CLI subcommand. It verifies every v2 footer, index page, and blob digest while
  streaming blobs unchanged into a pure hash-chained `IMIJSET\x03` archive.
- **Migrating v1:** Use the standalone `imij-migrate` tooling.

A footer references only earlier bytes. Previous-generation end positions
strictly decrease and generation numbers decrease by exactly one. A snapshot
is valid independently of any later, incomplete append. A reader may find it
by backward scanning with an explicit byte budget; bytes after its end are
uncommitted. Recovery checks the root page, not every descendant. Unkeyed checksums alone provide accidental-corruption detection; pair a
cryptographic digest (`BLAKE3-256` or `SHA-256/384/512`) across the full
generation chain with detached `CommitSigner` signatures and
`Reader::verify_commit_and_chain(..., true)` for tamper-evident authenticity.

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
| Child digest | `digest_width` | Complete digest of stored child bytes |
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

A basic leaf (kind 0, level 0) begins with six unsigned LEB128 column lengths,
followed by the six columns. Each column has exactly `count` values, with no
trailing bytes:

1. key deltas, unsigned LEB128 (first relative to zero);
2. absolute blob-offset deltas, unsigned LEB128 (first relative to zero);
3. blob lengths, unsigned LEB128;
4. image prefix/head sizes, unsigned LEB128 (zero unknown);
5. blob digests, each at full `digest_width`;
6. summaries: width and height unsigned LEB128 (u32), channels/sample/coding
   each u8, known feature-mask low 64 bits unsigned LEB128.

A metadata leaf (kind 2, level 0) or governed leaf (kind 7, level 0) instead
has eight column lengths. The first six columns retain exactly the basic layout,
followed by:

7. Per-entry CICP presence byte (0/1), four code-point bytes when present
   (primaries, transfer, matrix, full-range 0/1), then image count unsigned
   LEB128 (zero unknown, otherwise positive).
8. One unsigned LEB128 byte length and a [typed map](../docs/spec/metadata.md#typed-map)
   per entry. Zero length means no filename or attributes. The map has no version byte.

A **tombstone leaf (kind 9, level 0)** has nine column lengths: columns 1–8
identical to kind 2/7, plus:

9. Per-entry tombstone flag byte (`count` bytes: `0` = live entry, `1` = tombstone;
   any other byte fails closed).

Kind 9 must contain at least one tombstone. Every tombstone entry must be
canonical: offset delta 0, length 0, head size 0, all-zero digest, default zero
summary, absent CICP/image count, and empty metadata. Live entries inside a kind
9 leaf may carry governed-scope declarations, which readers enforce identically
to kind 7.

Writers choose the narrowest canonical leaf kind for each leaf (0, 2, 7, or 9).
Page-size limits may close a leaf before 256 entries. Different leaf kinds may
coexist within a segment and across appends. All indexed metadata and tombstones
are covered by the page digest. Compaction removes superseded entries and
tombstones; `upgrade_container` preserves generation history including tombstones.

Keys increase strictly; live blobs in a segment are nonoverlapping and in write
order. Each live blob ends before its leaf. A zero-length blob is allowed. A
prefix hint cannot exceed its blob. Summaries are caller-supplied cached
descriptions, not permission to bypass an image's header or feature admission.
Zero dimensions represent opaque/unknown content. Future feature bits not
expressible in the summary must be read from the standalone image; this cache
is not authoritative.

LEB128 must be shortest-form, at most ten bytes, and fit u64. Checked arithmetic
precedes range conversion/allocation. The page-size, level and count bounds
apply before entry allocation. Full scans verify the segment entry count, key
order and cross-leaf live-blob order/nonoverlap. Each fetched child page must
match its advertised maximum; point lookup verifies the pages it traverses.

### Packed index pages

A packed page is byte `08` followed by one [byte pack](../docs/spec/byte-pack.md)
using method 3. Its output is a complete direct page of kind 0, 2, 6, 7, or 9,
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

## Appending, time-travel, and scale

An append batch has a new sorted index, optional `commit_meta`, and hash-chained
v3 footer linked to the prior commit. Newer entries replace older entries with
the same numeric key; tombstones delete keys from the latest view without
rewriting prior generations. `OpenOptions::at_generation`,
`OpenOptions::at_commit`, `Reader::into_generation`, and `Reader::into_commit`
open any historical generation after verifying the hash chain back to it. Listing merges sorted
segment cursors and resolves replacements and tombstones before emitting live
entries. No rewritten directory proportional to the archive size is required
for append. Lookup cost grows with segment count; compaction creates one new
sorted segment without tombstones. The format does not require a footer after
every tiny blob: batch commits amortize footer and index overhead.

Dimension, exact CICP, and exact filename queries all prune disjoint kind 6
subtrees using their branch bounds; every filename candidate checks its full
UTF-8 filename at the leaf. A query for absent CICP uses key zero. Results
are newest-segment first and ascending by key within each segment, not globally
key-sorted. For older candidate entries, point lookup checks the latest
generation before returning them; a newer replacement or tombstone hides an old
match. Bounds filter cached declarations only. An image header remains the
authority for dimensions and other semantics.

Independent leaf requests may be batched. Root, optional `commit_meta`, and
footer usually fit in the same tail request.

Page placement is the writer's choice; the grammar above holds either way. The
default writer emits each page as soon as it fills, between blobs. A writer may
instead emit a segment's pages after its last blob, in level order: every leaf in
key order, then each branch level in key order, the root last, then optional
`commit_meta` and the footer. The branch levels then sit together just before
the footer (one tail read), and the leaves of a key range form one contiguous
byte range. An IMIJ entry is fetched through an entry-relative bounded ReadAt
adapter; its own DATA locator/unit index governs region requests. Archive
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
