# Group and tile checks

[Format guide](../../SPEC.md)

### 6.1 Counted scoped checks

All V4 per-object, encoded-tile, decoded-group, and decoded-tile integrity
checks use one unified counted-checks suffix at the end of immutable setup,
after the complete numeric head or lossy parameter-record section. There is no
separate `object_integrity` mode integer in setup. Absence consumes **zero
bytes** and means no scoped checks. A present suffix must enable at least one
scope; an explicit zero flag in this setup tail is noncanonical and Corrupt.

```
scopes          uvarint  bit 0: group pixels
                         bit 1: tile pixels
                         bit 2: encoded objects
                         bit 3: encoded tiles (aggregate tile digest in kind 67)
for each enabled scope in bit order:
    check_count uvarint  positive
    repeat check_count:
        suite_id        uvarint  unified HashAlgorithm id (1.4.2):
                                 0 XXH3-64, 1 XXH3-128, 2 BLAKE3-256,
                                 3 SHA-256, 4 SHA-512, 5 BLAKE3-64B, 6 BLAKE3-128B
        result_bytes    uvarint  positive, exact algorithm width
        parameter_bytes uvarint  0 for built-in unkeyed hash suites
        parameters      exactly parameter_bytes bytes
```

Other scope bits (`bits 4+`) are Unsupported. Descriptors strictly increase by
`(suite_id, parameters)` using lexicographic byte order; duplicates are Corrupt.
Each descriptor is declared once per image. Each protected object stores only
its results in declaration order, with no repeated IDs, counts or lengths.
Aggregate counts, parameter bytes and result widths are admitted before model
retention or pixel allocation. The production default envelope limits are 1,024
descriptors, 128 KiB parameter bytes and 128 KiB result bytes across all scopes;
callers may use tighter envelope limits. IDs do not size allocations.

`suite_id` shares the single [digest algorithm registry](integrity.md#142-digest-algorithms):

| Suite (`HashAlgorithm`) | Meaning | Result bytes | Parameters |
|---|---|---|---|
| 0 | XXH3-64, unseeded/default secret, canonical big-endian (`XXH64_canonicalFromHash`) | 8 | empty |
| 1 | XXH3-128, unseeded/default secret, canonical big-endian (`XXH128_canonicalFromHash`) | 16 | empty |
| 2 | Unkeyed BLAKE3-256, in output order | 32 | empty |
| 3 | SHA-256, in output order | 32 | empty |
| 4 | SHA-512, in output order | 64 | empty |
| 5 | Unkeyed BLAKE3 XOF, first 64 bytes | 64 | empty |
| 6 | Unkeyed BLAKE3 XOF, first 128 bytes | 128 | empty |

Verify supported suites and check framing and bounds for every suite.
Unknown suites (`>= 7`) never report verification. A complete integrity
validator must verify every declared result and reject a suite it cannot
verify. Ordinary decoders may decode with opaque unverified checks.
A writer needs an implementation to generate a result.

**Setup context.** Encoded-object and encoded-tile checks bind every digest to
the canonical immutable image/coding setup prefix (excluding mutable front
reservations, directory offsets, locators, padding, and container metadata like
orientation or ICC):

The canonical stored-sample interpretation prefix consists of uvarints in this
order: width, height, coding (0 numeric, 1 lossy XYB, 2 lossy QYbr), channel code, sample
code, CICP primaries, transfer, matrix, full-range (0/1), alpha interpretation,
and four effective significant-bit depths in memory-channel order (unused
slots zero). Then lossy coding alone appends color code 0 XYB or 1 QYbr.
Append the immutable setup byte length as a uvarint and its bytes (excluding
the `scoped_checks` suffix). For XXH3 suites (0, 1), the 16-byte context is
XXH3-128 of `"IMI/v1/setup\0"` followed by that prefix. For cryptographic
suites (2–6), the 32-byte context is the algorithm's domain-separated setup
digest: BLAKE3 suites (2, 5, 6) use `"IMI/v1/setup-blake3\0"` and SHA-256
suites (3, 4) use `"IMI/v1/setup-sha2\0"`.

**Pixel preimages (scopes 0 and 1).** Group and tile lists independently select
any built-in suites. Hash the exact concatenation:

```
"IMI/v1/pixel-group\0" or "IMI/v1/pixel-tile\0"    ASCII domain, final NUL
image_ordinal, logical_id, x, y, width,
channel_code, sample_storage_code                  canonical uvarints
visible native sample bits                        raster rows, little endian
actual_height, visible_byte_count                  canonical uvarints
```

Each standalone or nested image uses local image ordinal 0. `x,y` are the
logical image coordinates; IDs are geometry-derived group/tile IDs. Pixel bits
are final reconstruction, after reference/exact/alpha assembly, including all
stored channels. Float NaNs, signed zero and infinities are hashed as bits;
there is no float load, normalization, color conversion or stride padding.
Height and byte count close the preimage, permitting a writer to discover
height. Exact visible rows must be supplied, once, in raster order.

A numeric group appends its group results after kind-59 stripe entropy. A lossy
group appends them after kind-55 AC entropy; the DC/alpha/exact records do not
carry duplicate final-color results. In kind 67 (`TILE_END`), scope-3
encoded-tile digests come first, then scope-1 decoded-tile pixel digests, then
scope-2 encoded-object digests for the end marker itself. A tile pixel digest
is its **direct native raster**, not an aggregate of group hashes.

**Encoded-tile preimages (scope 3).** Each scope-3 descriptor hashes every byte
of the tile from its `TILE_BEGIN` (kind 65) record through its final child
object (including all child digests), prefixed by `"IMI/v1/tile-check\0" ||
suite_setup_context` and followed by the canonical `TILE_END` fields
`tile_id, bytes_before_end, child_object_count`. The `TILE_END` record itself
is not recursively included in its aggregate.

**Encoded-object preimages (scope 2).** Every framed object, including
begin/end markers, definitions and ancillary objects, appends its encoded
results at the end of its body. Each built-in encoded check hashes:

```
"IMI/v1/encoded-check\0" || suite_setup_context ||
canonical kind/length prefix || body || applicable pixel/tile results
```

The prefix length includes all appended check results. The object's own
scope-2 encoded results are excluded from its preimage. Directory record
lengths include every appended result byte.

Readers can select any subset of scopes. Disabled scopes retain framing/bounds
validation and do not establish integrity. A selected group is verified after
full group reconstruction even for a cropped ROI. A tile can be verified only
when its complete visible raster (scope 1) or complete encoded extent (scope 3)
is available; partial tiles remain unverified. Unread groups/tiles have no
validation claim. No extra range request or unrelated pixel reconstruction is
required merely to read an ROI. Sequential rows may be delivered provisionally
before tile/file close; a later failed result prevents successful completion.
These checks do not replace outer `cSUM` or whole-image `pSUM` v1.
