# Group and tile checks

[Format guide](../../SPEC.md)

### 6.1 Counted scoped checks

![IMI v1 integrity scopes and domain-separated preimages](../diagrams/integrity-scopes.svg)

All per-object, encoded-tile, decoded-group, and decoded-tile integrity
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
                                 1 XXH3-128, 2 BLAKE3-256,
                                 3 SHA-256, 4 SHA-384, 5 SHA-512
                                 (0 retired; 6..=15 reserved; 16+ extensions)
        result_bytes    uvarint  positive (exact algorithm width for 1..=5)
        parameter_bytes uvarint  MUST be 0 for suite_id 0..=15; opaque allowed only for >= 16
        parameters      exactly parameter_bytes bytes
```

Other scope bits (`bits 4+`) are Unsupported. Descriptors strictly increase by
`(suite_id, parameters)` using lexicographic byte order; duplicates are Corrupt.
For `suite_id` in `0` or `6..=15`, `parameter_bytes` MUST also be `0` (`Corrupt` if
nonzero); only `suite_id >= 16` admits opaque nonempty parameters. Every suite
requires `result_bytes > 0`, and readers retain unknown suites' `result_bytes`
when skipping their trailing digests. Each descriptor is declared once per
image. Each protected object stores only its results in declaration order, with
no repeated IDs, counts or lengths. Aggregate counts, parameter bytes and
result widths are admitted before model retention or pixel allocation. The
production default envelope limits are 1,024 descriptors, 128 KiB parameter
bytes and 128 KiB result bytes across all scopes; callers may use tighter
envelope limits. IDs do not size allocations.

`suite_id` shares the single [digest algorithm registry](integrity.md#142-digest-algorithms):

| Suite (`HashAlgorithm`) | Meaning | Result bytes | Parameters |
|---:|---|---:|---|
| 1 | XXH3-128, unseeded/default secret, canonical big-endian (`XXH128_canonicalFromHash`) | 16 | empty |
| 2 | Unkeyed BLAKE3-256, in output order | 32 | empty |
| 3 | SHA-256, in output order (via `HashProvider`) | 32 | empty |
| 4 | SHA-384, in output order (via `HashProvider`) | 48 | empty |
| 5 | SHA-512, in output order (via `HashProvider`) | 64 | empty |

Verify supported suites (built-in `1`, `2`, or any suite accepted by the
session's `HashProvider`) and check framing and bounds for every suite.
Unknown or unprovided suites (`0`, `6..=15`, unprovided `3..=5`, or unprovided
`>= 16`) never report verification. A complete integrity validator must verify
every declared result and reject a suite it cannot verify. Ordinary decoders
may decode with opaque unverified checks unless the caller requires that suite.
A writer needs an implementation (built-in or `HashProvider`) to generate a result.

**Setup context.** Encoded-object and encoded-tile checks bind every digest to
the canonical immutable image/coding setup prefix (excluding mutable front
reservations, directory placement/offsets, locators, padding, and container
metadata like orientation or ICC):

Build `fields` as canonical uvarints in this exact order (ending with the
length varint of `immutable_setup`; `immutable_setup` itself is appended once
after `fields`, NOT duplicated):
1. `width`, `height`,
2. **`coding` (two-valued enum: `0` for numeric/lossless, `1` for ANY lossy image — BOTH XYB and QYbr use `1` here, NOT header byte `2`!)**,
3. `channel_code`, `sample_code`,
4. `cicp.color_primaries`, `cicp.transfer_characteristics`, `cicp.matrix_coefficients`, `cicp.full_range` (`0` or `1`),
5. `alpha_mode` (`0..=3`),
6. four effective `sig_bits` values in memory-channel order (unused channel slots `0`),
7. **if lossy (`coding == 1`) only:** `color_code` (`0` = XYB, `1` = QYbr),
8. **`immutable_setup.len()`** as a canonical uvarint.

For a dependent lossy sequence item, hash the item's own stored header fields
even when pixel reconstruction inherits canvas color.

Compute the suite-specific setup context over the single concatenation
**`setup_domain || fields || immutable_setup`**, where `immutable_setup` is the
complete setup byte slice inside `setup_len` (including its `scoped_checks`
suffix, excluding outer `setup_len` and directory placement/reservation).

*Minimal example (1×1 Gray U8 sRGB lossless, `immutable_setup = [01, 01, 00, ...]`
of length `S`):* `fields` is the 15 bytes
`01 01  00  01 00  01 0D 00 01  00  08 00 00 00  varint(S)`; the XXH3 setup
context hashes `"IMI/v1/setup\0" || fields || immutable_setup` (13 + 15 + S
bytes total) with XXH3-128.

| Suite ID | Setup domain (NUL-terminated) | Setup context hash & width | Final digest algorithm |
|---|---|---|---|
| `1` (XXH3-128) | `"IMI/v1/setup\0"` | XXH3-128 (16 B canonical BE) | XXH3-128 (16 B) |
| `2` (BLAKE3-256) | `"IMI/v1/setup-blake3\0"` | BLAKE3-256 (**32 B**) | BLAKE3-256 (32 B) |
| `3` (SHA-256) | `"IMI/v1/setup-sha2\0"` | **SHA-256 (32 B)** | SHA-256 (32 B) |
| `4` (SHA-384) | `"IMI/v1/setup-sha2\0"` | **SHA-384 (48 B)** (self-hashed) | SHA-384 (48 B) |
| `5` (SHA-512) | `"IMI/v1/setup-sha2\0"` | **SHA-512 (64 B)** (self-hashed) | SHA-512 (64 B) |
| `16+` (extension) | `"IMI/v1/setup-blake3\0"` | BLAKE3-256 (**32 B**) | extension suite via `HashProvider` |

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
