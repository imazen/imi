# misa77 v0.9.0 stream grammar

[Format guide](../../SPEC.md) · [Byte codecs](byte-pack.md) · [Byte-filtered groups](filters.md)

This chapter is a complete, self-contained wire specification of the
**misa77 v0.9.0** stream formats admitted by IMI v1 pixel-group method `4`
(`selector = (filter << 3) | 4`). It matches upstream misa77 v0.9.0
(`8d437fe4`) and the reference `misa77` v0.1.3 Rust implementation byte for
byte. All multi-byte integers are little-endian unsigned integers unless noted
otherwise. Every malformed stream, out-of-range offset, incomplete output, or
unconsumed trailing byte is **`Corrupt`**.

## M.1 Outer 8-byte header

Every misa77 stream starts with an 8-byte little-endian `u64` header `h`:

```text
raw                 u64 LE
decompressed_size = raw & 0x00FF_FFFF_FFFF_FFFF   (low 56 bits; MUST be <= 10^15)
tag               = (raw >> 56) as u8             (byte 7)
```

| `tag` | Format | Max match distance | Minimum distance |
|---|---|---|---|
| `0x00` | [Light](#m2-light-stream) | `65,568` (`u16 + 33`) | `33` |
| `0x01` | [Heavy (`CODEBOOK_A`)](#m3-heavy-stream) | `16,777,248` (`u24 + 33`) | `33` |
| `0x05` | [Heavy (`CODEBOOK_S`)](#m3-heavy-stream) | `65,568` (`u16 + 33`) | `33` |
| `0x02` | [Entropy](#m4-entropy-stream) | `16,777,247` (`u24 + 32`) | `32` |

Any other `tag` value, an input shorter than 8 bytes, or `decompressed_size > 10^15`
is `Corrupt`. In an IMI v1 pixel group, verify `decompressed_size` against the
selected filter's maximum expanded body length (capped at `L = 2,093,056`)
**before** allocating output, and require the decoder to consume every byte of
the group payload (`input_consumed == payload.len()`) and produce exactly
`decompressed_size` bytes.

## M.2 Light stream

Tag `0x00`. Constants: `LIGHT_SMALL_LIM = 32`, `LIGHT_LITERAL_SUFFIX = 32`, `MIN_DIS = 33`,
`MIN_MATCH = 4`, `MAX_MATCH = 32`.

1. **Small mode (`decompressed_size <= 32`):** Bytes `8..` MUST have length
   equal to `decompressed_size` and are copied verbatim to `dst[0..decompressed_size]`.
2. **Normal mode (`decompressed_size > 32`):**
   - Read `literal_suffix_cnt: u64 LE` from bytes `8..16`.
   - Require `literal_suffix_cnt >= 32`, `literal_suffix_cnt <= input.len() - 16`,
     and `literal_suffix_cnt <= decompressed_size`.
   - Let `suffix_start = input.len() - literal_suffix_cnt` and
     `token_output_end = decompressed_size - literal_suffix_cnt`.
   - Two cursors meet in `input[16..suffix_start]`:
     - `control` starts at `16` and advances **forward**.
     - `literals` starts at `suffix_start` and moves **backward** (each token's
       literals sit immediately *below* the current `literals` cursor, in
       forward byte order `input[literals - lit_len .. literals]`).
     - Output cursor `out` starts at `0`.
   - Repeat while `control < literals`:
     1. Require `literals - control >= 3`. Read `[token, d0, d1] = input[control..control + 3]`; `control += 3`.
     2. `lit_len = token >> 5` (`0..=7`). If `lit_len == 7`, read a base-255
        extension sequence from `input[control..]`: loop reading byte `b`
        (requiring `control < literals`), adding `b` to `lit_len` (checked),
        and stopping when `b != 255`.
     3. `m_code = token & 31`. Require `1 <= m_code <= 29` (`m_code == 0`, `30`,
        or `31` is `Corrupt`). Set `match_len = m_code + 3` (`4..=32`).
     4. `dis = u16_le(d0, d1) + 33` (`33..=65,568`).
     5. Require `lit_len <= literals - control`, `out + lit_len + match_len <= token_output_end`,
        and `dis <= out + lit_len`.
     6. `literals -= lit_len`; copy `input[literals .. literals + lit_len]` to
        `dst[out .. out + lit_len]`; `out += lit_len`.
     7. Copy `match_len` bytes from `dst[out - dis .. out - dis + match_len]`
        to `dst[out .. out + match_len]` (since `dis >= 33 > 32 >= match_len`,
        source and destination never overlap); `out += match_len`.
   - After the loop, require `control == literals` and `out == token_output_end`.
   - Copy the final `literal_suffix_cnt` bytes `input[suffix_start..]` verbatim
     to `dst[token_output_end..decompressed_size]`.

**Worked minimal example (Light, `decompressed_size = 4`):**
`04 00 00 00 00 00 00 00  41 42 43 44` → small mode (`4 <= 32`), outputs `"ABCD"`.

## M.3 Heavy stream

Tag `0x01` (`CODEBOOK_A`, 1/2/3-byte offsets) or `0x05` (`CODEBOOK_S`, 1/2-byte
offsets only). Constants: `HEAVY_SMALL_LIM = 32`, `HEAVY_LITERAL_SUFFIX = 32`, `MIN_DIS = 33`.

1. **Small mode (`decompressed_size <= 32`):** Bytes `8..` MUST have length
   equal to `decompressed_size` and are copied verbatim to `dst`.
2. **Normal mode (`decompressed_size > 32`):**
   - Let `out_lim = decompressed_size - 32`, `block = 8`, `out = 0`,
     `has_repeat = false`, `repeat_v = 0` (`repeat_v` and `has_repeat` persist
     across blocks within the stream).
   - Repeat while `out < decompressed_size`:
     1. Require `input.len() - block >= 9`. Read three 24-bit unsigned LE
        counts: `tok_cnt = u24_le(block)`, `off_cnt = u24_le(block + 3)`,
        `lit_cnt = u24_le(block + 6)`.
     2. Require `tok_cnt + off_cnt + lit_cnt <= input.len() - (block + 9)`.
     3. Partition the block payload into three contiguous slices:
        - `commands = input[block + 9 .. cp_end]` (`tok_cnt` bytes),
        - `offsets  = input[cp_end .. op_end]` (`off_cnt` bytes),
        - `literals = input[op_end .. lp_end]` (`lit_cnt` bytes).
     4. Initialize `cp = 0`, `op = 0`, `lp = 0`. For each command byte
        `c = commands[cp]` (`cp = 0..tok_cnt`), look up `(kind, lit, len)` in
        the active codebook (`CODEBOOK_A` or `CODEBOOK_S`), where offset byte
        width `ob` is `0` for `L`/`R`, `1` for `S`, `2` for `N`, `3` for `F`:
        - Require `lit <= lit_cnt - lp`, `ob <= off_cnt - op`, and
          `out + lit + len <= out_lim` (commands NEVER write into the final 32
          output bytes).
        - If `lit > 0`: copy `literals[lp .. lp + lit]` to `dst[out .. out + lit]`;
          `lp += lit`; `out += lit`.
        - If `ob > 0`: read `ob` little-endian bytes from `offsets[op .. op + ob]`
          into `repeat_v` (`0..2^(8*ob)`), `op += ob`, `has_repeat = true`.
        - If `len > 0`: require `has_repeat == true`, set
          `dis = repeat_v + 33`, require `dis <= out`. Copy `len` bytes from
          `dst[out - dis ..]` to `dst[out ..]` **in ascending byte order** (note
          that `R` entries have `len` up to `65,536`, which CAN exceed `dis` and
          therefore performs overlapping forward LZ copy `for i in 0..len { dst[out+i] = dst[out-dis+i] }`); `out += len`.
     5. After all `tok_cnt` commands in the block, require `op == off_cnt` and
        `lp <= lit_cnt`. Any remaining literal bytes `left = lit_cnt - lp` MUST
        satisfy `left <= decompressed_size - out` and are copied verbatim to
        `dst[out .. out + left]` (this is how the final 32 output bytes are
        emitted); `out += left`.
     6. Advance `block = lp_end`.
   - After the block loop (`out == decompressed_size`), require
     `block == input.len()` (no trailing bytes).

**`CODEBOOK_A` (`tag == 0x01`, entries `0..=255` as `Kind(lit, len)`):**

```text
    0..=  7: L(1,0), L(2,0), L(4,0), L(8,0), L(16,0), L(32,0), L(64,0), L(128,0)
    8..= 15: L(256,0), L(512,0), L(1024,0), L(2048,0), L(4096,0), L(8192,0), L(16384,0), L(32768,0)
   16..= 23: R(0,16), R(0,32), R(0,64), R(0,128), R(0,256), R(0,512), R(0,1024), R(0,2048)
   24..= 31: R(0,4096), R(0,8192), R(0,16384), R(0,32768), R(0,65536), R(1,3), N(0,8), N(0,9)
   32..= 39: N(0,32), N(0,7), N(0,6), R(1,6), N(0,10), F(0,11), F(0,10), N(1,5)
   40..= 47: F(0,9), F(0,12), N(0,11), R(1,7), R(1,15), F(0,8), N(0,5), F(1,7)
   48..= 55: N(0,12), F(0,32), F(0,13), N(1,7), N(3,5), F(0,7), R(1,11), S(0,32)
   56..= 63: N(0,13), F(1,11), N(1,6), R(1,4), F(0,14), F(1,9), R(1,19), N(2,6)
   64..= 71: R(2,5), R(2,6), S(0,7), R(1,5), N(0,14), N(1,9), N(1,8), S(0,6)
   72..= 79: S(0,5), N(0,15), F(0,6), R(2,14), F(0,15), R(2,3), N(2,5), S(0,8)
   80..= 87: R(2,10), R(1,16), N(2,7), N(1,11), F(3,7), N(0,16), F(1,8), R(1,14)
   88..= 95: R(2,4), F(1,10), N(1,10), F(0,16), N(5,5), R(4,3), N(2,8), F(2,6)
   96..=103: S(0,4), S(0,9), N(3,7), F(1,12), N(2,10), N(0,17), N(3,6), S(0,10)
  104..=111: F(1,6), S(1,7), N(15,5), R(1,23), R(1,17), N(0,18), F(0,17), R(1,8)
  112..=119: F(1,15), N(7,5), N(2,9), S(1,6), F(1,13), N(0,19), R(3,5), F(2,8)
  120..=127: F(3,9), S(0,11), R(1,13), S(1,5), F(2,9), F(2,7), N(0,20), R(1,10)
  128..=135: R(2,7), F(2,10), N(3,8), F(0,18), S(1,11), N(3,9), N(4,5), F(5,7)
  136..=143: S(0,12), N(4,6), N(1,12), N(0,21), F(3,8), R(1,9), S(1,4), R(5,3)
  144..=151: R(3,4), S(0,13), N(0,22), N(13,5), F(0,19), N(2,11), R(3,3), F(2,11)
  152..=159: S(2,6), S(10,14), R(1,12), R(2,8), N(1,13), N(11,5), N(1,15), F(1,14)
  160..=167: N(0,24), N(4,7), F(15,5), N(0,23), F(3,10), F(0,20), S(3,5), N(9,5)
  168..=175: F(2,12), S(0,14), R(2,9), N(4,8), N(5,7), N(2,14), F(3,6), R(6,10)
  176..=183: R(3,6), S(1,8), F(3,11), N(14,5), S(0,15), N(0,25), N(0,26), N(2,12)
  184..=191: N(3,10), F(2,14), F(0,21), N(0,27), R(2,13), S(0,16), N(0,28), R(2,11)
  192..=199: R(5,11), F(4,8), N(1,14), S(1,15), N(3,13), F(0,22), N(4,12), N(2,13)
  200..=207: N(5,6), F(2,13), F(3,13), S(2,5), S(2,7), N(3,11), R(2,15), F(1,5)
  208..=215: F(4,7), F(0,23), R(1,18), R(14,2), R(2,12), F(3,12), S(2,4), N(6,5)
  216..=223: F(4,9), F(4,6), N(0,29), N(4,9), N(0,31), F(13,5), N(0,30), N(6,6)
  224..=231: N(14,4), N(3,12), S(0,17), F(4,10), R(2,16), F(0,24), F(3,5), S(1,9)
  232..=239: F(1,16), F(11,5), R(1,31), N(1,32), R(4,4), F(7,7), R(7,1), F(0,26)
  240..=247: F(0,25), N(4,10), S(2,10), S(3,7), S(0,18), R(3,8), N(12,4), R(3,7)
  248..=255: N(1,16), R(3,9), R(9,3), F(0,27), S(0,19), N(2,15), R(0,31), F(5,9)
```

**`CODEBOOK_S` (`tag == 0x05`, entries `0..=255` as `Kind(lit, len)`):**

```text
    0..=  7: L(1,0), L(2,0), L(4,0), L(8,0), L(16,0), L(32,0), L(64,0), L(128,0)
    8..= 15: L(256,0), L(512,0), L(1024,0), L(2048,0), L(4096,0), L(8192,0), L(16384,0), L(32768,0)
   16..= 23: R(0,16), R(0,32), R(0,64), R(0,128), R(0,256), R(0,512), R(0,1024), R(0,2048)
   24..= 31: R(0,4096), R(0,8192), R(0,16384), R(0,32768), R(0,65536), R(1,3), N(0,7), N(0,8)
   32..= 39: N(0,6), N(1,5), N(0,9), N(1,7), N(0,32), N(0,5), R(1,6), N(0,10)
   40..= 47: N(3,5), R(1,7), N(1,6), N(0,11), N(2,6), N(1,8), N(2,5), N(1,9)
   48..= 55: S(0,5), N(0,12), R(1,4), R(1,11), N(2,7), S(0,6), R(1,15), N(3,6)
   56..= 63: S(0,7), N(3,7), S(0,32), R(1,5), N(5,5), S(0,4), R(2,5), N(2,8)
   64..= 71: N(0,13), R(2,6), R(2,3), N(4,5), R(1,19), N(0,14), N(1,11), N(4,6)
   72..= 79: N(2,10), S(0,8), R(2,10), N(1,10), N(0,15), N(2,9), N(7,5), S(1,7)
   80..= 87: N(3,8), R(2,14), R(2,4), N(4,7), S(1,5), N(15,5), S(1,6), N(3,9)
   88..= 95: N(0,16), S(1,4), R(4,3), S(0,9), N(4,8), N(5,7), N(5,6), N(6,5)
   96..=103: S(0,10), R(1,16), N(0,17), R(1,14), R(1,8), N(0,18), N(9,5), N(6,6)
  104..=111: S(3,5), N(0,19), S(2,6), R(5,3), N(11,5), N(2,11), S(0,11), N(1,12)
  112..=119: S(2,4), R(1,23), N(3,10), N(0,20), S(1,11), R(1,10), N(4,9), R(2,7)
  120..=127: S(2,5), R(3,5), N(13,5), S(0,12), N(1,13), N(7,6), R(1,9), N(9,6)
  128..=135: S(3,4), N(8,5), N(0,21), R(3,3), R(1,13), N(2,12), N(1,15), N(4,12)
  136..=143: N(3,11), N(6,7), S(4,4), R(1,17), S(1,8), N(2,14), N(5,8), S(0,13)
  144..=151: N(9,7), N(0,22), N(4,10), S(2,7), R(6,10), R(14,2), N(7,7), S(10,14)
  152..=159: R(2,8), N(1,14), N(8,6), R(2,9), N(2,13), N(0,24), S(0,14), N(0,4)
  160..=167: R(1,12), N(3,13), N(16,5), N(14,5), N(0,23), S(0,15), S(3,7), N(3,12)
  168..=175: N(14,6), R(2,13), R(2,15), S(3,6), N(10,5), R(3,4), N(5,9), S(1,15)
  176..=183: N(6,8), N(0,26), N(1,4), S(1,3), N(4,4), N(14,4), N(0,25), R(3,6)
  184..=191: N(4,11), N(12,20), S(15,3), S(0,16), S(4,6), N(10,6), N(8,7), S(4,5)
  192..=199: N(0,27), N(12,4), S(1,9), N(16,4), R(2,11), N(12,5), R(2,12), R(2,16)
  200..=207: R(4,4), N(2,4), S(5,5), S(5,4), S(2,8), N(6,10), S(2,10), N(3,4)
  208..=215: N(0,28), R(9,3), S(5,7), N(7,8), R(5,11), N(1,16), N(6,9), N(2,15)
  216..=223: R(15,1), S(6,4), S(0,17), R(1,18), S(13,3), N(1,19), N(15,4), S(1,10)
  224..=231: N(15,6), N(13,6), S(5,3), N(0,29), R(7,1), S(7,5), N(8,8), N(5,10)
  232..=239: R(5,7), N(0,30), N(0,31), N(1,17), R(6,2), S(3,8), S(0,18), R(1,21)
  240..=247: S(2,14), N(11,6), S(4,7), S(11,3), R(2,17), R(11,3), R(1,31), N(16,6)
  248..=255: N(12,6), N(15,3), N(4,13), N(8,4), S(2,9), S(0,19), N(13,4), N(5,11)
```

## M.4 Entropy stream

Tag `0x02`. Constants: `SMALL = 128`, `PREFIX = 32`, `SUFFIX = 48`, `BLOCK = 262,144`
(`1 << 18`), `CELL = 4,096` (`1 << 12`), `STREAMS = 10`, `MIN_NEW_MATCH = 3`,
`FIRST_NEW = 131`.

### M.4.1 Stream layout and block loop

1. **Small mode (`decompressed_size <= 128`):** Bytes `8..` MUST have length
   equal to `decompressed_size` and are copied verbatim to `dst`.
2. **Normal mode (`decompressed_size > 128`):**
   - Require `input.len() >= 8 + PREFIX + SUFFIX` (`>= 88` bytes).
   - The final `80` bytes (`raw = input[input.len() - 80 ..]`) hold the raw
     32-byte prefix (`raw[0..32]`) and 48-byte suffix (`raw[32..80]`).
   - Copy `raw[0..32]` into `dst[0..32]`.
   - Let `end = decompressed_size - 48`, `block_input = input[8 .. input.len() - 80]`,
     `start = 32`, `repeat = 32` (`repeat` persists across blocks).
   - While `start < end`:
     - `stop_at = min(((start / 262144) + 1) * 262144, end)`.
       (The first block covers `[32 .. min(262144, end))`; subsequent blocks are
       aligned to `262,144`-byte boundaries `[k*262144 .. min((k+1)*262144, end))`.)
     - Read `mode: u8` from `block_input`:
       - `mode == 4` (stored): read `stop_at - start` raw bytes from
         `block_input` and copy into `dst[start..stop_at]`. (`repeat` unchanged.)
       - `mode ∈ {0, 1, 2, 3}` (coded block): bit `0` (`mode & 1`) enables
         **SUB** literal prediction; bit `1` (`mode & 2`) enables per-cell
         **DELTA** post-filter. Decode per [§M.4.2](#m42-coded-entropy-block).
       - `mode >= 5`: `Corrupt`.
     - `start = stop_at`.
   - Require exact consumption of `block_input` (0 remaining bytes).
   - Copy `raw[32..80]` into `dst[end .. decompressed_size]`.

### M.4.2 Coded Entropy block

Used when `mode ∈ 0..=3`. Let `len = stop_at - start`. Read from `block_input`:

```text
cmd      u24 LE    command count (1 <= cmd <= len)
lit      u24 LE    literal count (lit <= len)
o1       u24 LE    1-byte offset count
o2       u24 LE    2-byte offset count
o3       u24 LE    3-byte offset count
coded    u16 LE    10-bit bitmask of Huffman-coded sub-streams (coded >> 10 == 0)
```

Let `offsets = o1 + o2 + o3` and `wide = o2 + o3`. Require `offsets <= cmd` and
`lit + 3 * offsets <= len`.

If `mode & 2 != 0`, read `n_cells = ceil(stop_at / 4096) - floor(start / 4096)`
stride bytes `strides[0..n_cells]`; every stride MUST satisfy `stride <= 32`
(`Corrupt` otherwise).

The 10 sub-streams have decoded byte lengths:

```text
sizes = [
  0: cmd,                # commands
  1: lit,                # literals
  2: o1,                 # low1  (1-byte offsets)
  3: o2,                 # low2  (2-byte offsets, low byte)
  4: o2,                 # high2 (2-byte offsets, high byte)
  5: o3,                 # low3  (3-byte offsets, byte 0)
  6: o3,                 # mid3  (3-byte offsets, byte 1)
  7: o3,                 # high3 (3-byte offsets, byte 2)
  8: ceil(offsets / 8),  # f1    (0 = 1-byte offset, 1 = wide 2/3-byte offset)
  9: ceil(wide / 8),     # f2    (among wide offsets: 0 = 2-byte, 1 = 3-byte)
]
```

1. **Wire lengths:** For `i = 0..10` in ascending order, if `(coded & (1 << i)) != 0`,
   require `sizes[i] > 0` and read `wire_sizes[i]: u24 LE`; otherwise
   `wire_sizes[i] = sizes[i]`.
2. **Sub-stream decode:** For `i = 0..10`, slice `wire_sizes[i]` bytes from
   `block_input`. If `(coded & (1 << i)) == 0`, use it verbatim; otherwise
   decode it into `sizes[i]` bytes using the [12-lane canonical Huffman decoder](#m43-12-lane-canonical-huffman-sub-stream).
3. **Flag validation:** Verify `f1` has `offsets` bits with zero unused high
   padding bits in its last byte and popcount `== wide`; verify `f2` has `wide`
   bits with zero unused high padding bits in its last byte and popcount `== o3`.
   Verify the number of bytes `c >= 131` (`FIRST_NEW`) in `commands` equals
   `offsets`.
4. **Offset merging:** Produce `offsets` distances `dist[0..offsets]` by
   walking `idx = 0..offsets` with cursors `i1 = 0, w = 0, i2 = 0, i3 = 0`:
   - `b1 = (f1[idx >> 3] >> (idx & 7)) & 1`.
   - If `b1 == 0`: `val = low1[i1]`; `i1 += 1`.
   - Else: `b2 = (f2[w >> 3] >> (w & 7)) & 1`; `w += 1`.
     - If `b2 == 0`: `val = low2[i2] | (high2[i2] << 8)`; `i2 += 1`.
     - Else: `val = low3[i3] | (mid3[i3] << 8) | (high3[i3] << 16)`; `i3 += 1`.
   - `dist[idx] = val + 32` (`+ PREFIX`).
5. **Command replay:** Let `at = start`, `lp = 0`, `op = 0`, `distance = repeat`.
   For each byte `code` in `commands`:
   - Look up `entry = COMMANDS[code]`:
     `lit_len = entry >> 8` (`0..=15`), `match_len = entry & 0x7F` (`0..=32`),
     `is_new = (code >= 131)` (equivalently `(entry & 0x80) != 0`).
   - Require `lp + lit_len <= lit` and `at + lit_len + match_len <= stop_at`.
   - Emit `lit_len` literals:
     - If `mode & 1 == 0`: copy `literals[lp .. lp + lit_len]` to `dst[at .. at + lit_len]`.
     - If `mode & 1 != 0` (**SUB**): require `distance <= at`; for `j = 0..lit_len`,
       `dst[at + j] = (dst[at - distance + j] + literals[lp + j]) mod 256`
       (using the *current* `distance` before any `is_new` update on this command).
     - `lp += lit_len`; `at += lit_len`.
   - If `is_new`: `distance = dist[op]`; `op += 1`.
   - Require `distance <= at` and `distance >= 32` (non-overlapping match:
     `at - distance + 32 <= at` and `at + 32 <= decompressed_size`, guaranteed by
     `SUFFIX = 48 >= 32` and `dist >= 32`). Note: commands with `match_len == 0`
     (codes `0..=14`) still require `distance <= at`! Copy `match_len` bytes from
     `dst[at - distance .. at - distance + match_len]` to `dst[at .. at + match_len]`;
     `at += match_len`.
   - After all commands, require `at == stop_at`, `lp == lit`, and `op == offsets`.
     Save `repeat = distance`.
6. **DELTA restore (`mode & 2 != 0`):** Walk cells starting at `c_at = start`:
   for each `stride` in `strides`:
   - `c_end = min(((c_at / 4096) + 1) * 4096, stop_at)`.
   - If `stride != 0`: for `i = c_at .. c_end` in ascending order,
     `dst[i] = (dst[i] + dst[i - stride]) mod 256` (safe since `c_at >= 32 >= stride`).
   - `c_at = c_end`.

**`COMMANDS[256]` (hex `u16`: high byte = `lit_len`, bit 7 = `is_new`, low 7 bits = `match_len`):**

```text
    0..= 15: 0100 0200 0300 0400 0500 0600 0700 0800 0900 0a00 0b00 0c00 0d00 0e00 0f00 0001
   16..= 31: 0101 0201 0301 0401 0501 0601 0701 0801 0901 0b01 0c01 0d01 0f01 0002 0102 0202
   32..= 47: 0302 0402 0602 0a02 0003 0103 0203 0303 0503 0903 0004 0104 0204 0304 0404 0804
   48..= 63: 0c04 0005 0105 0205 0305 0705 0b05 0006 0106 0206 0306 0406 0007 0107 0207 0507
   64..= 79: 0008 0108 0408 0808 0009 0109 0309 000a 010a 020a 000b 010b 0f0b 000c 010c 040c
   80..= 95: 0f0c 000d 010d 020d 030d 000e 010e 020e 000f 010f 0010 0011 0111 0012 0112 0212
   96..=111: 0013 0113 0213 0014 0114 0214 0015 0115 0215 0315 0016 0216 0316 0416 0017 0117
  112..=127: 0317 0018 0218 0418 0019 0319 001a 021a 001b 011b 001c 001d 001e 011e 021e 001f
  128..=143: 011f 0020 0420 0083 0183 0283 0383 0483 0583 0683 0783 0883 0983 0a83 0b83 0c83
  144..=159: 0d83 0e83 0f83 0084 0184 0284 0384 0484 0584 0684 0784 0884 0984 0a84 0b84 0c84
  160..=175: 0d84 0085 0185 0285 0385 0485 0585 0785 0b85 0c85 0086 0186 0286 0386 0486 0686
  176..=191: 0a86 0087 0187 0287 0387 0487 0587 0088 0188 0288 0388 0488 0888 0089 0189 0289
  192..=207: 0389 008a 018a 028a 038a 048a 008b 018b 028b 038b 008c 018c 028c 038c 048c 008d
  208..=223: 018d 028d 038d 008e 018e 028e 008f 018f 028f 0090 0190 0490 0890 0091 0191 0391
  224..=239: 0092 0093 0193 0094 0a94 0b94 0c94 0095 0195 0395 0096 0496 0097 0197 0098 0298
  240..=255: 0498 0099 0199 0399 009a 029a 009b 019b 009c 009d 009e 029e 019f 00a0 01a0 04a0
```

### M.4.3 12-lane canonical Huffman sub-stream

Each Huffman-coded sub-stream decodes into an externally known `out_len > 0`
bytes:

1. **Code lengths (`lengths[0..256]`):** Read format byte `fmt = stream[0]`:
   - `fmt == 0` (dense, 129 bytes): next 128 bytes hold 256 4-bit nibbles,
     low nibble first (`lengths[2*i] = b & 15`, `lengths[2*i + 1] = b >> 4`).
   - `fmt == 1` (sparse, `33 + ceil(count / 2)` bytes): next 32 bytes hold a
     256-bit presence bitmap (LSB-first: bit `s & 7` of byte `s >> 3`). Let
     `count` be its popcount. Next `ceil(count / 2)` bytes hold `count` 4-bit
     nibbles (low nibble first) for the present symbols in ascending symbol
     order; every present symbol MUST have `len != 0` (`Corrupt` otherwise).
     (An odd `count` leaves the unused high nibble of the last nibble byte ignored.)
   - Any other `fmt` is `Corrupt`.
2. **Canonical code validation & LUT (`MAX_BITS = 11`):**
   - Every code length MUST satisfy `len <= 11`.
   - Let `used = sum_{len > 0} (2048 >> len)` and `total = count(len > 0)`.
   - Either `used == 2048` (a **complete** prefix tree), OR `total == 1` with
     that single symbol having `len == 1` (**singleton** code, assigned single
     bit `0`; bit `1` is invalid and MUST return `Corrupt`). Any other Kraft
     sum is `Corrupt`.
   - Assign canonical MSB-first codes in ascending `(len, symbol)` order
     (`code` starts at `0`, left-shifts by `1` at each length step `1..=11`,
     increments per symbol), then **bit-reverse** the `len`-bit code so the
     decoder reads LSB-first (`rev = reverse_bits_u16(code) >> (16 - len)`).
3. **12-lane bit streams (reverse output order):**
   - The remaining bytes after the code-length header end with `22` bytes
     (`11 × u16 LE`) giving the explicit byte lengths for lanes `0` through `10`
     (`lane_len[0..=10]`). Require `sum(lane_len[0..=10]) <= remaining.len() - 22`;
     infer lane `11` as the remaining payload bytes before those 22 size bytes.
   - Each lane `k ∈ 0..12` reads bits LSB-first from its own byte slice
     `lane_buf[k][0..lane_len[k]]` (bit 0 of byte 0 first).
   - Symbols are written into `output` in **reverse order**, round-robin across
     lanes `0..12`: for `j = 0 .. out_len`, decode one symbol from lane `j % 12`
     and store it at **`output[out_len - 1 - j]`**!
   - If any lane attempts to read a code wider than the remaining bits in its
     byte slice (`lane_len[k] * 8 - bits_consumed`), or encounters bit `1` in a
     singleton code, return `Corrupt`.
   - After all `out_len` symbols are decoded, **every lane `0..12`** MUST have
     consumed its entire byte slice up to the final partial byte:
     `ceil(bits_consumed[k] / 8) == lane_len[k]` (at most 7 unused high padding
     bits in the final byte; unused whole bytes or overread are `Corrupt`).
