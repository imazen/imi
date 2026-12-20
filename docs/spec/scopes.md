# Group and tile checks

[Format guide](../../SPEC.md)

### 6.1 Object and spatial-tile integrity

Modes 1 and 2 append exactly 16 XXH3-128 bytes to every framed model, unit,
tile marker and ignorable object. Record length includes the trailer; the hash
covers the encoded tag/length and body, excluding its own trailer. Bytes use
the canonical big-endian XXH3-128 digest representation
(`XXH128_canonicalFromHash`). Mode 0 adds none.

Object hash input is `IMI/v4/object`, a zero byte, the 16-byte setup context,
then the exact encoded prefix/body. The context is XXH3-128 of `IMI/v4/setup`,
a zero byte, and the canonical image interpretation/coding setup. Mutable
front reservations, directory offsets, locators and padding are excluded;
patching them cannot invalidate previously emitted object digests. All routes
use the same production context serializer.

The canonical stored-sample interpretation prefix consists of uvarints in this
order: width, height, coding (0 numeric/Quick, 1 lossy), channel code, sample
code, CICP primaries, transfer, matrix, full-range (0/1), alpha interpretation,
and four effective significant-bit depths in memory-channel order (unused
slots zero). Then lossy coding alone appends color code 0 XYB or 1 YCoCg.
Append the immutable setup byte length as a uvarint and its bytes. Effective
depths normalize an absent/full-width declaration to the same storage width.
The domain-separated setup hash covers that complete prefix and setup. Container
metadata that does not affect stored-sample reconstruction, such as orientation
or an ICC profile, is outside this object context and retains its separate
container-integrity policy.

Mode 2 additionally hashes each tile's bytes from begin through its final child,
including their object digests. The input prefix is `IMI/v4/tile`, a zero byte
and the setup context; append the canonical end fields
`tile_id, bytes_before_end, child_object_count` before finalizing. Store that
aggregate in the end body before the end object's own digest. The end object
is not recursively included in its aggregate.

Both scopes can be computed as groups are published; no upfront checksum list
or final tile byte length is required. Verified output may buffer/spool one
admitted encoded object until its trailer arrives. Earlier rows are provisional
until their required dependencies/scope validate. A tile digest alone cannot
verify a crop without the other tile bytes; local object checks remain available.
Hashing and integrity bytes consume request budgets. XXH3 is corruption detection,
not authentication or a substitute for framing validation. Optional canonical
decoded-group digests are a distinct, separately declared scope.

### 6.2 Counted scoped checks

The immutable setup may end in the following suffix, after the complete numeric
head or lossy parameter-record section. Absence consumes **zero bytes** and
means no scoped checks. A present suffix must enable at least one scope; an
explicit zero flag in this setup tail is noncanonical and Corrupt.

```
scopes          uvarint  bits 0 group pixels, 1 tile pixels, 2 encoded objects
for each enabled scope in bit order:
    check_count uvarint  positive
    repeat check_count:
        suite_id        uvarint
        result_bytes    uvarint  positive, fixed for this descriptor
        parameter_bytes uvarint
        parameters      exactly parameter_bytes bytes
```

Other scope bits are Unsupported. Descriptors strictly increase by
`(suite_id, parameters)` using lexicographic byte order; duplicates are Corrupt.
Each descriptor is declared once per image. Each protected object stores only
its results in declaration order, with no repeated IDs, counts or lengths.
Aggregate counts, parameter bytes and result widths are admitted before model
retention or pixel allocation. The production default envelope limits are 1,024
descriptors, 128 KiB parameter bytes and 128 KiB result bytes across all scopes;
callers may use tighter envelope limits. IDs do not size allocations.

| Suite | Meaning | Result bytes | Parameters |
|---|---|---|---|
| 0 | XXH3-64, unseeded/default secret, canonical big-endian (`XXH64_canonicalFromHash`) | 8 | empty |
| 1 | XXH3-128, unseeded/default secret, canonical big-endian (`XXH128_canonicalFromHash`) | 16 | empty |
| 2 | Unkeyed BLAKE3-256, in output order | 32 | empty |
| 3 | Reserved for keyed BLAKE3 MAC | 32 | opaque |
| 4 | Reserved for Ed25519 signature | 64 | opaque |
| 5 | Unkeyed BLAKE3 XOF from output byte zero | 32, 64 or 128 | empty |

The suite IDs are separate from the [image hash registry](integrity.md#142-digest-algorithms).
Verify supported suites and check framing and bounds for every suite.
Reserved and unknown suites never report verification. A complete integrity
validator must verify every declared result and reject a suite it cannot
verify. Ordinary decoders may decode with opaque unverified checks.
A writer needs an implementation to generate a result. Suites 3 and 4 still
require exact preimages, canonical public parameters, a trusted-key policy
and independent test vectors before writers can emit them.

**Pixel preimages.** Group and tile lists independently select any built-in
suites, including both. Hash the exact concatenation:

```
"IMI/v4/pixel-group\0" or "IMI/v4/pixel-tile\0"    ASCII domain, final NUL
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
carry duplicate final-color results. Tile results follow the existing optional
encoded-tile aggregate in kind 67, before encoded-object results and the legacy
object trailer. A tile pixel digest is its **direct native raster**, not an
aggregate of group hashes. Group boundaries, scheduling and physical tile order
do not determine raster traversal.

**Encoded-object preimages.** Every framed object, including begin/end markers,
definitions and ancillary objects, appends its encoded results before its legacy
object trailer. Each built-in encoded check hashes:

```
"IMI/v4/encoded-check\0" || suite_setup_context ||
canonical kind/length prefix || body || applicable pixel results
```

The prefix length includes all results and the legacy trailer. The check's own
encoded results and legacy trailer are excluded. Existing object/tile XXH3-128
modes retain their grammar: their encoded-byte preimages include the newly
inserted result bytes. For suites 0 and 1, `suite_setup_context` is the
section-6.1 16-byte context. For suites 2 and 5 it is the first 32 bytes of
unkeyed BLAKE3 over ASCII `IMI/v4/setup-blake3\0` followed by the canonical
immutable image/coding declaration used in section 6.1. A trusted expected
value is required to use an unkeyed digest as an authenticity check.
Directory record lengths include every result byte and trailer.

Readers can select group checks, tile checks or both. Disabled scopes retain
framing/bounds validation and do not establish pixel integrity. A selected group
is verified after full group reconstruction even for a cropped ROI. A tile can
be verified only when its complete visible raster is available; partial tiles
remain unverified. Unread groups/tiles have no pixel-validation claim. No extra
range request or unrelated pixel reconstruction is required merely to read an
ROI. Sequential rows may be delivered provisionally before tile/file close;
a later failed result prevents successful completion. These checks do not
replace outer `cSUM` or whole-image `pSUM` v1.
