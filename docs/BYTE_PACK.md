# Bounded byte packing

A pack occupies one externally delimited record. Integers are unsigned unless
stated otherwise. After the method byte and any method-specific prefix comes
the exact decoded length as shortest-form u64 ULEB128, then one byte payload
consuming the rest of the record.

| Method | Bytes before decoded length | Payload |
|---|---|---|
| 0 | `00` | Exactly that many raw bytes |
| 1 | `01 01` | One seeded LZ4 block |
| 2 | `02` | One bounded Zstandard frame |
| 3 | `03` | One independent MinLZ block |

The enclosing record defines which methods it accepts and bounds both the
stored and decoded lengths. Reject methods outside that list, unknown seeds,
overlong or overflowing integers, length mismatches, invalid streams, and
trailing bytes. Validate the decoded length against caller limits before
allocating output. A pack has no intrinsic checksum or recursive framing.
When the enclosing format checks a stored digest, verify it over the exact
stored bytes before expansion.

| Enclosing record | Admitted methods |
|---|---|
| `mCMP`, `sMDT`, catalog values, packed table metadata, plane directory packing | 0, 1, 2 |
| [IMIJ-set page kind 8](../imij-set/FORMAT.md#packed-index-pages) | 3 |

[V4 pixel groups](spec/filters.md) use the same method numbers 2 and 3
and add method 4 for [misa77](#misa77-stream). Only groups use the upper
five bits for a [filter](spec/byte-filters.md). They derive bounds from
geometry and consume the stream directly. In a byte pack, the upper bits
must be zero and the decoded length is explicit.

## LZ4 block with seed 1

The block follows the [LZ4 block format](https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md).
The immutable 1,163-byte seed is `SEED` in
[metadata_pack.rs](../imij/src/metadata_pack.rs), with historical SHA-256
`3136211e1ae05153d1b854e5bed190c95d0cadf7a2d56504e35b889a3a4c3dde`.
Its bytes precede decoded output as external history. Offsets are 1..65,535.
Matches can overlap and cross from seed to already produced output.
The final sequence contains only literals and has a zero match nibble. It has
at least five literals except for a sole short sequence. The last match starts
at least twelve decoded bytes before EOF.

## Zstandard frame

A payload is one [RFC 8878 Zstandard frame](https://www.rfc-editor.org/rfc/rfc8878.html).
The magic is `28 b5 2f fd`. The unused and reserved header bits and the
content-checksum flag are zero. The frame declares an explicit content size,
and its final block ends exactly at the end of the enclosing payload.
Each block has a valid type and a size of at most 128 KiB.

In a byte pack, method 2 uses no dictionary ID, and frame content size equals the pack's
decoded length. It admits explicit windows within the enclosing decoder's
window budget (at most 128 MiB in the reference implementation).
[A Zstd pixel group](spec/zstd.md)
requires a single segment and defines its own size and dictionary rules.

## MinLZ block

The payload is a single Literal, Classic, or SIMD block beginning with its
`00` block marker. Its own decoded length must agree with the enclosing
length contract. The block starts with empty history. Stream identifiers,
chunk framing, checksums, indexes and search tables are absent. Use MinLZ v1.1
[block grammar](https://github.com/minio/minlz/blob/abe94029793af949bd3e2ca2e22ea0d7efe61aa1/SPEC.md)
and [SIMD grammar](https://github.com/minio/minlz/blob/abe94029793af949bd3e2ca2e22ea0d7efe61aa1/SPEC_SIMD.md).

## misa77 stream

The V4 Fast-LZ group admits one complete misa77 v0.9.0 stream in Light
(`00`), Heavy (`01` or `05`), or Entropy (`02`) mode. Its eight-byte
header declares decompressed size. The group checks that size against filter
geometry before allocating, consumes exactly the stream extent, and requires
exact output size. Use the pinned
[misa77 stream grammar](https://github.com/welcome-to-the-sunny-side/misa77/blob/8d437fe4222ea83d3cccfd14067d209139ceb679/docs/format.md).
