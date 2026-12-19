# Zstd filters

[Format guide](../../SPEC.md)

### 12.2 Tag 1: Zstd Filter Groups (`zstd_groups`, `zstd_dict`)

#### 12.2.1 Admitted formats and geometry bounds

Tag 1 admits `CH_ALL × S_FAST_LZ` (all 10 channel layouts × `{U8, U16, F16}` in
baseline builds, or all 11 sample types under `extended`). Let `w, h` be the clipped
group dimensions in pixels, `P = w * h`, `ch ∈ {1, 2, 3, 4}`, `sb ∈ {1, 2, 4, 8}`,
and `bpp = ch * sb`. Every Tag 1 group MUST satisfy (with overflow-checked integer
arithmetic):

- `w >= 1` and `h >= 1`
- `w * h <= 524,288`
- `h * (w * bpp + 16) <= 2,093,056` (`2 MiB - 4 KiB`)

Any group rectangle violating these bounds is `TooLarge`. The bounds apply to
the image's full declared `bpp`, including `RGBA_SUB_OPAQUE_RGB` (`bpp = 4`).

#### 12.2.2 Shared Zstd context (`H_ZSTD_DICT`)

When presence bit 6 (`H_ZSTD_DICT`) is set, the setup field is:

```text
zstd_shared_field := context_len: uvarint, context: bytes[context_len]
context           := flags: u8, dict_len: uvarint, dict: bytes[dict_len]
```

Constraints (any violation is `Corrupt`):

- `1 <= context_len <= 65,552` (`64 KiB + 16`).
- `flags == 0x01`. `flags == 0x00`, bit 1 (`0x02`, reserved for a future global
  palette extension), and bits `2..=7` are `Corrupt`.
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

A shared context may be referenced by any subset of Tag 1 groups. Groups in the
same file may also omit the dictionary (`dict_id_flag == 0`).

#### 12.2.3 Single-segment Zstd frame constraints (`frame(S)`)

Except for single-entry palettes (`C = 1`), every Tag 1 group carries exactly
one [Zstandard frame](../BYTE_PACK.md#zstandard-frame), denoted `frame(S)`, where `S` is the exact filtered byte count required by the
group's kind and dimensions. Every frame MUST satisfy all of the following
constraints (any violation is `Corrupt`):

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
4. **Frame Content Size (`fcs_flag = d >> 6`):** selects `1` byte (`size = u8`),
   `2` bytes LE (`size = u16 + 256`), `4` bytes LE (`size = u32`), or `8` bytes
   LE (`size = u64`) for codes `0, 1, 2, 3`. For fixed-size kinds (`0..=12, 15`),
   `size` MUST equal `S`; for variable-size self-describing inter kinds
   (`13..=14`), `ceil(h / 8) <= size <= min(temp_span8_len_cap, 2,093,056)`
   MUST hold and `size` MUST equal the exact parsed `expanded_len` after
   decompression. `size` MUST NOT exceed `2,093,056`.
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

#### 12.2.4 Row operators (`M2`, `M4`), predictors, and SubGreen

- **`M2` selector prefix:** `ceil(h / 4)` bytes, 2 bits per row `y = 0..h`,
  LSB-first: `mode(y) = (M2[y >> 2] >> ((y & 3) * 2)) & 3`. If `h & 3 != 0`,
  unused high bits `(2 * (h & 3))..=7` of the final byte MUST be `0` (`Corrupt`
  otherwise).
- **`M4` selector prefix:** `ceil(h / 2)` bytes, 4 bits per row `y = 0..h`,
  LSB-first: `mode(y) = (M4[y >> 1] >> ((y & 1) * 4)) & 0x0f`. Values `7..=15`
  are `Corrupt`. If `h & 1 != 0`, bits `4..=7` of the final byte MUST be `0`
  (`Corrupt` otherwise).

For standard pixel row filters, a single `mode(y)` governs all planes or byte
lanes of row `y`. Row `y == 0` allows ONLY modes `0` and `1`; any mode in
`2..=6` on row `0` is `Corrupt`. Within each component stream, let `W`, `N`,
and `NW` be the previously reconstructed **coded** (pre-SubGreen-inverse)
values at `(x - 1, y)`, `(x, y - 1)`, and `(x - 1, y - 1)` respectively, with
`W = 0` and `NW = 0` at `x = 0`. In packed data with `ch` bytes per pixel,
`W` is byte `(x - 1) * ch + c` (the previous pixel's matching component).

| Mode | Name | Forward residual `r` (mod 256) | Inverse `v` (mod 256) | Allowed in |
|---|---|---|---|---|
| `0` | `None` | `v` | `r` | `M2`, `M4`, row 0 |
| `1` | `Sub` | `v - W` | `r + W` (left-to-right prefix sum) | `M2`, `M4`, row 0 |
| `2` | `Up` | `v - N` | `r + N` | `M2`, `M4`, `y > 0` |
| `3` | `Grad` | `(v - N) - (W - NW)` | `prefix_sum(r) + N` (`= r + W + N - NW`) | `M2`, `M4`, `y > 0` |
| `4` | `Paeth` | `v - paeth_u8(W, N, NW)` | `r + paeth_u8(W, N, NW)` | `M4`, `y > 0` |
| `5` | `MED` | `v - med_u8(W, N, NW)` | `r + med_u8(W, N, NW)` | `M4`, `y > 0` |
| `6` | `Avg` | `v - avg_u8(W, N)` | `r + avg_u8(W, N)` | `M4`, `y > 0` |

Exact helper definitions (in signed/unsigned integer arithmetic without overflow):

- **`paeth_u8(w, n, nw)`:** let `p = i32(w) + i32(n) - i32(nw)`,
  `pa = |p - i32(w)|`, `pb = |p - i32(n)|`, `pc = |p - i32(nw)|`. Return `w` if
  `pa <= pb && pa <= pc`; else `n` if `pb <= pc`; else `nw`.
- **`med_u8(w, n, nw)`:** let `lo = min(w, n)`, `hi = max(w, n)`. Return `lo`
  if `nw >= hi`; else `hi` if `nw <= lo`; else `(w + n - nw) mod 256`.
- **`avg_u8(w, n)`:** `((u16(w) + u16(n)) >> 1) as u8` (`floor((w + n) / 2)`).

**8-bit SubGreen:**
- *Planar layout* (kinds `3, 4, 6`, and kind `9 / 2` with `flags = 1`): coded
  planes are `[G, dR, dB]` (plus `[A]` for RGBA), where `dR = (R - G) mod 256`
  and `dB = (B - G) mod 256`. Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.
- *Packed layout* (kinds `5, 7`, and kind `9 / 3` with `flags = 1`): coded
  tuples are `(dR, G, dB [, A])` (byte 0 is `dR`, byte 1 is `G`, byte 2 is
  `dB`). Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.
- When `flags = 0`, coded components are already in output channel order
  `(R, G, B [, A])`. Every explicit `flags: u8` byte accepts ONLY `0` or `1`
  (`flags & !1 != 0` is `Corrupt`).

**Palette row-mix `M2` operators** (used by Tag 1 kind `2`, kind `9 / 1`, and
Tag 2 filter `21`):

| Mode | Name | Forward residual `r[x]` | Inverse index `idx[x]` | Allowed on row 0? |
|---|---|---|---|---|
| `0` | `PAL_NONE` | `idx[x]` | `r[x]` | Yes |
| `1` | `PAL_XOR_UP` | `idx[x] ^ prev[x]` | `r[x] ^ prev[x]` | No (`Corrupt`) |
| `2` | `PAL_SUB` | `(idx[x] - idx[x-1]) mod 256` | `(r[x] + idx[x-1]) mod 256` (`idx[-1] = 0`) | Yes |
| `3` | `PAL_UP` | `(idx[x] - prev[x]) mod 256` | `(r[x] + prev[x]) mod 256` | No (`Corrupt`) |

Standard `M2` zero-padding rules apply. After row reconstruction, every
reconstructed index MUST satisfy `idx < C` (`Corrupt` otherwise).

#### 12.2.5 Tag 1 filter kind registry (`0..=15`)

A Tag 1 coder body begins with `kind: u8`, followed by uncompressed
kind-specific header bytes and (except for `C = 1` palettes) `frame(S)`.
Any `kind >= 16`, any `kind` whose admitted geometry does not match the image's
`(channels, sample)`, any inter-only kind (`11..=14`) when `inter == false`, or
any unknown subkind or invalid flags byte is `Corrupt`.

In the table below, `S_1B = {U8[, I8]}`, `S_2B = {U16, F16[, I16]}`,
`CH_1 = {Gray, Scalar}`, `CH_3 = {Rgb, Oklab, Perceptual}`,
`CH_4 = {Rgba, Cmyk, OklabAlpha, PerceptualAlpha}`,
`CH_4_ALPHA = {Rgba, OklabAlpha, PerceptualAlpha}`, and `CH_3_4 = CH_3 ∪ CH_4`.

| Kind | Admitted format | Uncompressed header after `kind` | Frame `frame(S)` & reconstruction |
|---|---|---|---|
| `0` | `CH_3 × S_1B` | *(none)* | `frame(3P)`: planes `[c0][c1][c2]`. Interleave directly. |
| `1` | `CH_3 × S_1B` | `len0: u8`, `C*3` 3-byte entries (`C = len0 + 1`) | If `C = 1`: **no frame** (trailing bytes `Corrupt`); fill `palette[0]`. Else `frame(h * packed_row_bytes(w, bpp))`: LSB-first packed indices (below). |
| `2` | `CH_3 × S_1B` | `len0: u8`, `C*3` 3-byte entries (`C = len0 + 1`) | If `C = 1`: **no frame** (trailing bytes `Corrupt`); fill `palette[0]`. Else `frame(ceil(h/4) + P)`: `M2` palette row-mix + `P` filtered indices; validate `< C`; map through `palette`. |
| `3` | `CH_3 × S_1B` | *(none)* | `frame(3P)`: planes `[G][dR][dB]`, every row filtered with `Sub` (`1`); invert `Sub` per plane row, then SubGreen inverse. |
| `4` | `CH_3 × S_1B` | *(none)* | `frame(ceil(h/4) + 3P)`: `M2` + planes `[G][dR][dB]`; invert row modes, then SubGreen inverse. |
| `5` | `CH_3 × S_1B` | `flags: u8` (`0` or `1` = SubGreen) | `frame(ceil(h/4) + 3P)`: `M2` + packed triples (`[dR,G,dB]` if `flags=1`, `[c0,c1,c2]` if `flags=0`). |
| `6` | `CH_3 × S_1B` | *(none)* | `frame(ceil(h/2) + 3P)`: `M4` + planes `[G][dR][dB]`; invert modes `0..=6`, then SubGreen inverse. |
| `7` | `CH_3 × S_1B` | `flags: u8` (`0` or `1` = SubGreen) | `frame(ceil(h/2) + 3P)`: `M4` + packed triples (`[dR,G,dB]` if `flags=1`, `[c0,c1,c2]` if `flags=0`). |
| `8` | `CH_1 × S_1B` | `subkind: u8` (`0` or `1`; `>= 2` `Corrupt`) | `subkind = 0`: `frame(P)` raw 1-channel bytes. `subkind = 1`: `frame(ceil(h/4) + P)` `M2` + filtered 1-channel plane. |
| `9` | `CH_4 × S_1B` (`subkind 0`: `CH_4_ALPHA × U8`) | `subkind: u8` (`0..=3`; `>= 4` `Corrupt`) + subkind header | See 4-channel subkinds below. |
| `10` | `CH_ALL × S_2B` | `flags: u8` (`0` or `1`; `1` forbidden when `ch < 3`) | `frame(ceil(h/4) + 2*ch*P)`: `M2` + `2*ch` byte planes (see Wide16Split below). |
| `11` | `CH_ALL × S_FAST_LZ` (**inter-only**) | *(none)* | `frame(P * bpp)`: `TempSub` — byte-wise wrapping `cur - prev`; add in place onto `output` (identical body layout to Tag 2 filter `23`, section 12.3.4). |
| `12` | `CH_3_4 × S_1B` (**inter-only**) | *(none)* | `frame(P * ch)`: `TempSubSgPlanar` — planar temporal SubGreen `[dG][dR-dG][dB-dG]([dA])`; invert SubGreen and add in place onto `output` (identical to Tag 2 filter `24`, section 12.3.4). |
| `13` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` (**inter-only**) | *(none)* | Variable `frame(expanded_len)`: `TempSpan8Up` — self-describing `[row_flags][ops][solids][literals]` in-place temporal span/row skip + `COPY_UP1` (identical to Tag 2 filter `25`, section 12.3.4). |
| `14` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` (**inter-only**) | *(none)* | Variable `frame(expanded_len)`: `TempSpan8Delta` — self-describing `[row_flags][ops][solids][deltas][literals]` in-place temporal span/row skip + `DELTA_PREV` (identical to Tag 2 filter `26`, section 12.3.4). |
| `15` | `CH_ALL × S_FAST_LZ` | `flags: u8` (`0`, `1`, or `2`; `>= 3` `Corrupt`) | `GenericSplit` — universal raw / MSB-first byte-planes / byte-planes + `M2` rowmix (below). |

**Packed palette bit widths (Tag 1 kind `1` and Tag 2 filter `17`):**
For palette length `C = len0 + 1` (`1..=256`):

| `C` | `bpp` (bits/index) | `packed_row_bytes(w, bpp)` |
|---|---|---|
| `1` | `0` | `0` (no index payload) |
| `2` | `1` | `ceil(w / 8)` |
| `3..=4` | `2` | `ceil(w / 4)` |
| `5..=16` | `4` | `ceil(w / 2)` |
| `17..=256` | `8` | `w` |

Each row starts on a byte boundary with indices packed LSB-first. For
`bpp ∈ {1, 2, 4}`, any unused high bits in the final byte of a row MUST be `0`,
and every unpacked index MUST satisfy `idx < C` (`Corrupt` otherwise). Palette
entries need not be unique or sorted.

**4-channel 1-byte subkinds (`kind == 9`):**
- `subkind = 0` (`OpaqueRgb`): admitted ONLY on `CH_4_ALPHA × U8` (rejected as
  `Corrupt` on alpha-less `Cmyk` or signed `I8`). Read `rgb_kind: u8` (`0..=7`;
  `>= 8` is `Corrupt`), decode the complete 3-channel body at `(w, h)` using the
  same `SharedZstdContext` (including frame-free `C = 1` palettes), then expand
  each pixel `(c0, c1, c2)` to `(c0, c1, c2, 255)`.
- `subkind = 1` (`Palette`): `CH_4 × S_1B`. `len0: u8`, `C * 4` 4-byte entries.
  If `C == 1`, no frame follows (trailing bytes `Corrupt`) and every pixel is
  filled with `palette[0]`. Otherwise `frame(ceil(h/4) + P)` holds `M2` palette
  row-mix + `P` filtered indices; validate `< C` and look up `palette[idx]`.
- `subkind = 2` (`FourPlaneRowMix`): `CH_4 × S_1B`. `flags: u8` (`0` or `1`),
  then `frame(ceil(h/4) + 4P)` holding `M2` + 4 planes (`[G, dR, dB, A]` if
  `flags = 1`, `[c0, c1, c2, c3]` if `flags = 0`).
- `subkind = 3` (`PackedRowMix`): `CH_4 × S_1B`. `flags: u8` (`0` or `1`),
  then `frame(ceil(h/4) + 4P)` holding `M2` + packed quadruples (`[dR, G, dB, A]`
  if `flags = 1`, `[c0, c1, c2, c3]` if `flags = 0`).

**Wide16Split (`kind == 10`):**
Admits `CH_ALL × S_2B` (`{U16, F16[, I16]}`). Reads `flags: u8`; `flags & !1 != 0`
or (`flags == 1 && ch < 3`) is `Corrupt`. Let `sg16 = (flags == 1)` and
`nplanes = 2 * ch`. `frame(ceil(h/4) + nplanes * P)` holds `M2` followed by
`2 * ch` byte planes of length `P` each, grouped by byte significance in
MSB-first order — ALL high-byte planes first, then ALL low-byte planes:
`[c0_hi, ..., c_{ch-1}_hi, c0_lo, ..., c_{ch-1}_lo]`, where
`hi = (word >> 8) as u8` and `lo = (word & 0xff) as u8`:
- If `sg16 == false`: channels are `[c0, ..., c_{ch-1}]` (`ch ∈ {1, 2, 3, 4}`).
- If `sg16 == true`: channels are `[G, dR, dB]` (`ch = 3`) or
  `[G, dR, dB, A]` (`ch = 4`), where `dR = (R - G) mod 65536` and
  `dB = (B - G) mod 65536`.

Invert each of the `2 * ch` byte planes independently using the shared row
mode `M2[y]`, reassemble each 16-bit word `(hi << 8) | lo`, apply word-level
`R = (dR + G) mod 65536` and `B = (dB + G) mod 65536` when `sg16 == true`, and
write interleaved little-endian 16-bit words. All 16 bits of every `F16` sample
are preserved verbatim.

**GenericSplit (`kind == 15`):**
Admits ALL `CH_ALL × S_FAST_LZ`. Reads `flags: u8` (`0`, `1`, or `2`; `>= 3` is
`Corrupt`), followed by `frame(S)` (using `SharedZstdContext` if present):
- `flags == 0` (`GENERIC_RAW`): `frame(P * bpp)` holds raw row-major,
  channel-interleaved, little-endian pixel bytes directly.
- `flags == 1` (`GENERIC_BYTE_PLANES`): `frame(P * bpp)` holds `nplanes = bpp`
  contiguous byte planes of `P = w * h` bytes each, ordered **MSB-first by byte
  significance across channels**: for byte lane `b = sb - 1` down to `0` (where
  `b = 0` is the LSB of each little-endian sample word and `b = sb - 1` is the
  MSB), for channel `c = 0..ch`, plane `(sb - 1 - b) * ch + c` holds byte `b`
  of channel `c` for all `P` pixels in row-major order. (When `sb == 1`, this is
  channel-planar `[c0]..[c_{ch-1}]`; when `sb ∈ {2, 4, 8}`, all MSB planes sit
  first down to all LSB planes.)
- `flags == 2` (`GENERIC_BYTE_PLANES_ROWMIX`): `frame(ceil(h / 4) + P * bpp)`
  holds `M2` row-predictor modes (validated with standard row-0 and zero-tail
  rules) followed by the exact same `bpp` MSB-first byte planes as `flags == 1`;
  invert each byte plane independently row-by-row with `M2[y]`, then reassemble
  little-endian interleaved pixels. Zero float canonicalization or sign-flips
  are performed; all sample bits are preserved verbatim.

---
