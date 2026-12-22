# Bounded byte packing

A pack occupies one externally delimited record. Integers are unsigned unless
stated otherwise. After the method byte and any method-specific prefix comes
the exact decoded length as shortest-form u64 ULEB128, then one byte payload
consuming the rest of the record.

| Method | Bytes before decoded length | Payload |
|---|---|---|
| 0 | `00` | Exactly that many raw bytes |
| 2 | `02` | One bounded Zstandard frame |
| 3 | `03` | One independent MinLZ block |

The enclosing record defines which methods it accepts and bounds both the
stored and decoded lengths. Reject methods outside that list,
overlong or overflowing integers, length mismatches, invalid streams, and
trailing bytes. Validate the decoded length against caller limits before
allocating output. A pack has no intrinsic checksum or recursive framing.
When the enclosing format checks a stored digest, verify it over the exact
stored bytes before expansion.

| Enclosing record | Admitted methods |
|---|---|
| `mCMP`, `sMDT`, `cATG`, catalog values, packed table metadata, plane directory packing | 0, 2 |
| [IMIJ-set page kind 8](../../imij-set/FORMAT.md#packed-index-pages) | 3 |

[Pixel groups](filters.md) use the same method numbers 2 and 3
and add method 4 for [misa77](#misa77-stream). Only groups use the upper
five bits for a [filter](byte-filters.md). They derive bounds from
geometry and consume the stream directly. In a byte pack, the upper bits
must be zero and the decoded length is explicit.

## Zstandard frame

A payload is one [RFC 8878 Zstandard frame](https://www.rfc-editor.org/rfc/rfc8878.html).
The magic is `28 b5 2f fd`. The unused and reserved header bits and the
content-checksum flag are zero. The frame declares an explicit content size,
and its final block ends exactly at the end of the enclosing payload.
Each block has a valid type and a size of at most 128 KiB.

In a byte pack, method 2 uses no dictionary ID, and frame content size equals the pack's
decoded length. It admits explicit windows within the enclosing decoder's
window budget (at most 128 MiB in the reference implementation).
[A Zstd pixel group](zstd.md)
requires a single segment and defines its own size and dictionary rules.

## MinLZ block

The payload is a single Literal, Classic, or SIMD block (MinLZ v1.1, max
decoded size `8 MiB`). Stream identifiers, chunk framing, checksums, indexes,
and search tables are absent; every block starts with empty history and must
consume the entire payload and match the enclosing decoded-length contract.

**Block header dispatch:**
- **Empty block:** single byte `0x00` → `0` decoded bytes. Any other 1-byte
  payload is `Corrupt`.
- **Non-empty block:** byte `0` MUST be `0x00` (Snappy/S2 streams are
  rejected). Read unsigned LEB128 `v` starting at byte `1` (max 10 bytes, fit
  `u64`):
  - If `v == 0`: **Literal block** — all remaining bytes after the varint are
    raw uncompressed output bytes (must be nonempty).
  - If `1 <= v < 2^24` (`v <= 8 MiB`): **Classic block** — `dlen = v`; the
    remaining bytes `body` must be nonempty with `body.len() <= dlen`, decoded
    by the Classic opcode stream below.
  - If `v >= 2^24`: **SIMD block** — requires `v <= u32::MAX`, `v >> 24 == 1`
    (other block types `Unsupported` at the standalone MinLZ layer; inside an
    IMI pixel group, any unadmitted internal block type or decompression error
    maps to `Corrupt` per [filters.md](filters.md#121-setup-and-group-boundaries)),
    `size = v & 0xFF_FFFF` (`<= 8 MiB`),
    flags byte `f` immediately after `v` with `(f & 0xE0) == 0` and `(f & 7) <= 6`,
    and `(src.len() - 1) + 64 <= size`. Chunk limit is `min(1024 << (f & 7), 65536)`.
    Reverse-varint trailers locate the literal section and per-chunk PivCo-Huffman
    streams (`TOK`, `LL`, `OFFC`, `ESC`, raw offset bits, `LITS`); see MinLZ v1.1
    [block grammar](https://github.com/minio/minlz/blob/abe94029793af949bd3e2ca2e22ea0d7efe61aa1/SPEC.md)
    and [SIMD grammar](https://github.com/minio/minlz/blob/abe94029793af949bd3e2ca2e22ea0d7efe61aa1/SPEC_SIMD.md)
    (any conforming MinLZ v1.1 block decoder, such as Go's `github.com/minio/minlz`,
    is wire-exact).

**Unified MinLZ preflight procedure (before allocating output):**
1. Reject empty input; if `src == [0x00]`, `dlen = 0` (exact match required with
   enclosing contract; pixel groups have `w * h >= 1` so `dlen = 0` is `Corrupt`).
2. Require `src[0] == 0x00`, decode canonical varint `v` at `src[1..]`:
   - `v == 0` (Literal): `dlen = src.len() - varint_end` (must be `>= 1`).
   - `1 <= v < 2^24` (Classic): `dlen = v`; require `dlen <= 8 MiB` and `1 <= src.len() - varint_end <= dlen`.
   - `v >= 2^24` (SIMD): require `v <= u32::MAX`, `v >> 24 == 1`, `dlen = v & 0xFF_FFFF <= 8 MiB`.
3. Check `dlen` against the enclosing limit: in a byte pack, `dlen == explicit_decoded_len`;
   in a pixel group, `dlen <= min(filter_max_len, 2_093_056)` (and `dlen == filter_fixed_len`
   for fixed-length filters).
4. Decode the block, requiring exact consumption of all input bytes and exact
   `output.len() == dlen`. Inside pixel groups, every block-header, block-type,
   length, or decompression failure returns `Corrupt`.

**Classic block opcodes** (initial `offset = 1`, `MIN_COPY2_OFFSET = 64`,
`MIN_COPY3_OFFSET = 65536`; matches copy overlapping bytes forward from
`dst[d - offset ..]`):
- `tag & 3 == 0`: let `x = tag >> 3`. Length is `x + 1` (`x < 29`), `30 + u8`
  (`x == 29`), `30 + u16 LE` (`x == 30`), or `30 + u24 LE` (`x == 31`). If
  `tag & 4 == 0`, copy `length` literal bytes from `body`; else repeat-copy
  `length` bytes using the previous `offset`.
- `tag & 3 == 1` (Copy-1): read `lo16 = u16 LE` at `s`; `len_field = (lo16 >> 2) & 15`,
  `offset = (lo16 >> 6) + 1`. If `len_field == 15`, `length = body[s + 2] + 18`
  (3-byte op), else `length = len_field + 4` (2-byte op).
- `tag & 3 == 2` (Copy-2): `raw = tag >> 2`, `offset = u16_le(s + 1) + 64`.
  `length` is `raw + 4` (`raw <= 60`, 3 B), `u8 + 64` (`raw == 61`, 4 B),
  `u16 LE + 64` (`raw == 62`, 5 B), or `u24 LE + 64` (`raw == 63`, 6 B).
- `tag & 3 == 3`: read `val` (`u24` if `tag & 4 == 0`, else `u32`).
  - `tag & 4 == 0` (Fused literal + Copy-2): `lit_len = ((tag >> 3) & 3) + 1`,
    `length = 4 + ((tag >> 5) & 7)`, `offset = u16_le(s + 1) + 64`; copy
    `lit_len` literals immediately following byte `s + 2`, then copy match.
  - `tag & 4 != 0` (Fused literal + Copy-3): `lit_len = (val >> 3) & 3`,
    `l_tmp = (val >> 5) & 63`, `offset = (val >> 11) + 65536`; `length` follows
    the same `<= 60 / 61 / 62 / 63` rule after the 4-byte op header; copy
    `lit_len` literals (if any), then copy match.

Exact consumption of `body` and exact output `d == dlen` are required.

## misa77 stream

The Fast-LZ pixel group (method 4) admits one complete misa77 v0.9.0 stream.
Its 8-byte little-endian outer header `h: u64` packs:
- `decompressed_size = h & 0x00FF_FFFF_FFFF_FFFF` (low 56 bits, `<= 10^15`),
- `tag = (h >> 56) as u8` (byte `7`): `0x00` = **Light** (pure LZ), `0x01` or
  `0x05` = **Heavy** (codebook LZ with repeat offsets and 1/2/3-byte distances),
  `0x02` = **Entropy** (LZ + 12-lane Huffman + optional SUB/DELTA). Any other
  tag is `Corrupt`.

Before allocating output, the group MUST check `decompressed_size` against the
selected filter's maximum body length (capped at `L = 2,093,056` bytes), then
decode the stream consuming **exact** input bytes (`input_consumed == body.len()`)
and producing **exact** `decompressed_size` output bytes (exact fixed or
prefix-derived filter length). The complete self-contained wire grammar and
verbatim codebooks for Light (`0x00`), Heavy (`0x01`/`0x05`), and Entropy
(`0x02`, including 12-lane canonical Huffman) are specified in
[misa77 v0.9.0 stream grammar](misa77.md).
