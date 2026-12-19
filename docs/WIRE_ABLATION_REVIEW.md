# Image and archive wire review

This review covers the V4 image grammar and the version 2 IMIJ-set archive.
It uses tests, existing studies and a search of 19 available session
transcripts for reconstruction bias, tile boundaries, branch descriptors and
wide sequence digests. The transcript search recovered the earlier regression
where ordinary 8×8 blocks ignored reconstruction bias. The matching tile
discussion described recomputing End when rewriting group payloads. Branch and
sequence decisions below use the format, implementation and runnable witnesses.

## Image records

| Candidate | Evidence and disposition |
|---|---|
| Lossy setup record 15 | Retain the decoder and keep the encoder default at zero. Declared nonzero bias is part of the pixel contract. The retained sweep found neutral quality for its best forms with 2.5–3.8% more decode time. |
| Tile Begin 65 and End 67 | Retain both. Begin admits the exact-block plan and spatial order. End verifies identity, extent, child count and any aggregate check. The final End terminates open DATA. |
| Potential compact tile form | Evaluate a restricted syntax only if it derives the same boundaries and publication events, with explicit coverage of open versus bounded DATA, exact plans, all integrity modes and positional reads. The current change leaves the tile grammar intact. |

The current bias check supplements the existing scalar/SIMD and decode-route
regressions. Three 512 × 512 CID22 validation photos, at quality 60 and effort
4, were encoded with both RunLevel and SplitHuf, XYB and YCoCg, and a fixed
64/256 bias. Zero bias reproduced the baseline bytes. Fixed nonzero bias
changed 33.2–51.9% of reconstructed channel samples in every paired encode
and added 5–6 bytes per file. Decoding each file at 1/2/4/8 requested
threads reproduced its own output exactly. This is a reconstruction check.
The earlier perceptual sweep remains the quality and timing evidence.
[Bias grammar and existing study](LOSSY.md).

Removing either tile marker from the current multi-tile framing witness
produces a structural refusal with integrity disabled and with object plus
tile integrity enabled. The retained forward-feed test delivers a group
before End, and the tile digest test independently hashes the exact covered
bytes. The candidate overhead is real. In a 64-tile directory with one group
per tile, the two markers contribute 128 of 192 directory entries. A future
implicit form would need to recover the omitted information and preserve
both provisional publication and verified completion.
[Tile and directory contracts](../SPEC_V4.md#51-spatial-tiles-and-physical-order).

## Archive branches and packing

Kind 6 root and branch descriptors carry 96 bytes per child with XXH3-128.
The shared descriptor prefix is 40 bytes with that algorithm. Width/height,
CICP and filename bounds add 16, 8 and 32 bytes respectively. Filename
prefix collisions require a complete filename comparison at the leaf.
Omitting the bounds removes the reader's ability to skip disjoint children.
Current compatibility tests cover historical kinds 1, 4 and 5. Packed kind 6
still prunes and returns the same results with both writer placements.
The AtCommit control has the complete compressed index in the opening tail
and uses zero additional bytes to enumerate it.

The current writer kept every latest-wins entry, blob digest, summary and
typed metadata from each input. Each arm used a single AtCommit generation.
The readback compared every entry and verified original blob bytes while
streaming through the writer. Sizes include the index and 136-byte footer.

| Archive | Entries | Direct → packed bytes |
|---|---:|---:|
| PTC full | 305 | 26,950 → 8,243 |
| KADID | 162 | 12,383 → 5,235 |
| TID | 79 | 6,848 → 2,785 |
| Synthetic | 100,000 | 2,845,797 → 1,634,291 |

The default reader fetches up to the final 64 KiB on open. Three indexes
already fit that tail in both arms. The file savings result does not predict
a reduction in requests, transfer bytes from that read window, or latency.
Use the existing branch grammar and pack the bytes independently. A second
branch shape should earn its place through a measured benefit on top of
packing and equivalent selective reads.
[Branch and packed-page grammar](../imij-set/FORMAT.md#index-pages).

### When a field deserves a column

The [reproducible example](../imij-set/examples/attribute_ranges.rs) writes
16,384 distinct 16-byte blobs, a single segment, 64 leaves and a packed
index at commit. Run `cargo run --locked -p imij-set --example attribute_ranges`.
Sizes include the root and footer and exclude the blobs. A full listing
checks the dimensions in both encodings for every key.

| Dimensions | Standard columns | Named u64 attributes |
|---|---:|---:|
| All 1920 × 1080 | 276,232 B | 269,809 B |
| Varying width and height | 374,693 B | 403,187 B |

The attribute case leaves the mandatory summary fields at zero. This
compares two representations available today. It does not measure a
redesigned archive without those columns. Identical dimensions compress
well either way. With varied dimensions, the standard fields save 28,494
bytes and also provide branch pruning. Keep a single metadata API.

### Would per-leaf bounds help a score query?

The same example assigns synthetic ranks to a floating-point attribute.
Each ordering has the same 819 matches at 95 or higher. We model the
best case where each leaf's maximum is already available and there is
no transfer of skipped bytes. The example checks all results against
a full scan.

| Key order | Leaves required | Stored leaf bytes skipped |
|---|---:|---:|
| Increasing ranks | 4 of 64 | 310,104 |
| Two clusters per page | 8 of 64 | 292,856 |
| Dispersed ranks | 64 of 64 | 0 |

Two binary64 bounds cost 1,024 raw bytes per attribute across these 64
children before names, presence flags or compression. Full listings
skip nothing. Leave arbitrary bounds out of required branch descriptors.
The figures are a page-selection model. They exclude request latency,
coalescing, cached tails and append chains.

## Sequence seek and digest widths

Archive addressability and sequence addressability have different inputs.
Packing changes the stored page extent checked by the archive index. An
`IMIJSEQ` blob remains an ordinary directly addressable archive entry, and a
seek still reads its fixed header and one fixed-stride row for each selected
item. The common version 4 row costs 96 bytes. Version 5 costs 128 or 192
bytes per row to preserve complete 64- or 128-byte native reference digests.
An explicit 32-byte archive footer slot verifies a declared digest prefix.
That slot neither truncates the digest in the sequence metadata binding nor
substitutes for the reconstructed reference hash.

Tests exercise SHA-512, BLAKE3-512 and BLAKE3-1024 reference hashes with the
default archive checksum and matching wide archive checksums. Indexed
reconstruction and upgrades agree with the native pixels. Corrupting the
reference suffix fails the affected record check.

Keep writing version 4 for short digests and version 5 when a wide digest is
required. A separate sparse suffix table could reduce padding across a long
sequence with few wide references. A second dependent range at 80 ms RTT and
25 Mbit/s costs the transfer time of about 250 kB before proxy overhead.
An extra 32 or 96 bytes in one selected row costs about 10 or 31 µs of
transfer. These are arithmetic controls. A new format would need evidence
from whole-index reads or a layout that keeps the suffix in the same range.
[Sequence binding and seek grammar](../imij-set/extensions.md#optional-sequence-seek-blob).
