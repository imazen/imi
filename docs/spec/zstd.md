# Zstd frames

[Format guide](../../SPEC.md) · [Group selector](filters.md) · [Byte packs](../BYTE_PACK.md)

### 12.2 Zstd frames

Method 2 carries one [Zstandard frame](../BYTE_PACK.md#zstandard-frame).
Apply the [same byte filters](byte-filters.md) as MinLZ and misa77.

#### 12.2.1 Shared Zstd context (`H_ZSTD_DICT`)

When presence bit 6 (`H_ZSTD_DICT`) is set, the setup field is:

```text
zstd_shared_field := context_len: uvarint, context: bytes[context_len]
context           := flags: u8, dict_len: uvarint, dict: bytes[dict_len]
```

Constraints (any violation is `Corrupt`):

- `1 <= context_len <= 65,552` (`64 KiB + 16`).
- The only valid `flags` byte is `0x01`.
- `8 <= dict_len <= 65,536` (`64 KiB`).
- `dict` ends at the exact end of `context` (zero trailing bytes).
- `dict[0..4]` equals the [RFC 8878 §5](https://www.rfc-editor.org/rfc/rfc8878.html#section-5)
  formatted-dictionary magic `37 a4 30 ec`.
- `dict` MUST parse eagerly during setup as a valid RFC 8878 §5 formatted
  dictionary (4-byte magic, 4-byte LE `Dictionary_ID`, literal Huffman table,
  FSE tables for offset/match-length/literal-length codes, three 4-byte LE
  repeat offsets, and dictionary content).
- `Dictionary_ID` (bytes `4..8` of `dict`, little-endian `u32`) MUST be
  nonzero (`0` is `Corrupt`).

A shared context may be referenced by any subset of Zstd groups. Groups in the
same file may also omit the dictionary (`dict_id_flag == 0`).

#### 12.2.2 Single-segment Zstd frame constraints (`frame(S)`)

The frame declares the expanded body length `S`. Reject violations as `Corrupt`.

1. **Magic:** 4 bytes `28 b5 2f fd` (`0xfd2fb528` LE).
2. **Frame Header Descriptor (`d: u8`):** `(d & 0x3c) == 0x20`.
   `Single_Segment_flag` (bit 5) MUST be `1`; `Unused_bit` (bit 4),
   `Reserved_bit` (bit 3), and `Content_Checksum_flag` (bit 2) MUST be `0`.
   Accordingly, there is no `Window_Descriptor` byte and no 4-byte trailing
   checksum.
3. **Dictionary ID (`dict_id_flag = d & 3`):** selects a little-endian
   unsigned integer field of `0, 1, 2, 4` bytes for codes `0, 1, 2, 3`:
   - If `dict_id_flag == 0` (no `Dictionary_ID` field): decompress **without**
     any dictionary (valid both with and without `SharedZstdContext`).
   - If `dict_id_flag != 0`: the decoded `dict_id` MUST be nonzero, setup MUST
     carry a `SharedZstdContext`, and `dict_id` MUST equal that shared
     dictionary's nonzero 32-bit LE `Dictionary_ID` (bytes `4..8` of `dict`);
     decompress using that dictionary. Any violation — including an explicit
     `dict_id == 0` with or without `SharedZstdContext`, a missing shared
     context, or a mismatched ID — is `Corrupt`. Encoders MUST NOT emit
     `dict_id_flag != 0` with `dict_id == 0`.
4. **Frame content size** uses `d >> 6`. Codes 0, 1, 2 and 3 select
   a u8, u16 plus 256, u32 or u64 respectively, all little-endian.
   Apply the [group limits](filters.md#decoder-limits) and
   [filter length](byte-filters.md) before expanding the frame.
5. **Encoded envelope cap:** `frame.len() <= size + floor(size / 256) + 96`.
6. **Block framing:** walk at least one block. Each block begins with a 3-byte
   LE header `v`: `last = v & 1`, `block_type = (v >> 1) & 3`,
   `block_size = v >> 3`.
   - `block_size <= min(size, 131,072)`.
   - `block_type == 3` (Reserved) is `Corrupt`.
   - Skip `block_size` bytes for `block_type ∈ {0 (Raw), 2 (Compressed)}` or
     `1` byte for `block_type == 1 (RLE)`.
   - Stop after the first block with `last == 1`. The cursor MUST reach the
     exact end of the coder body: trailing bytes or a concatenated second frame
     are `Corrupt`.
7. **Decompression:** RFC 8878 decompression MUST consume exact `frame.len()`
   bytes and produce exact `S` output bytes.
