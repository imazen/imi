# Shared byte filters

[Format guide](../../SPEC.md) · [Group selector and limits](filters.md)

### 12.3 Shared byte filters

The [selector](filters.md) identifies one transform. Use the same inverse
for Zstd, MinLZ and misa77. Let `w` and `h` be the clipped group dimensions,
`ch` the channel count, `sb` the bytes per sample, `bpp = ch*sb`,
`N = w*h` and `P = N*bpp`. All multi-byte samples preserve their original
bits, including floating-point NaNs and signed zeros.

#### Filter registry

Filter IDs `0..=24` are dense. **Every unassigned ID (`25..=255`), IDs `12..=13`
in builds without `extended`, any inter-only ID (`21..=24`) when `inter == false`,
and any ID whose admitted `(channels, sample)` set does not contain the image
format MUST fail closed as `Corrupt`.**

In the table below, `CH_1 = {Gray, Scalar}`, `CH_3 = {Rgb, Oklab, Perceptual}`,
`CH_4_ALPHA = {Rgba, OklabAlpha, PerceptualAlpha}`,
`CH_4 = CH_4_ALPHA ∪ {Cmyk}`, `CH_3_4 = CH_3 ∪ CH_4`,
`CH_MULTI = {GrayAlpha} ∪ CH_3_4`, `CH_ALL = CH_1 ∪ CH_MULTI`,
`S_1B = {U8[, I8]}`, `S_2B = {U16, F16[, I16]}`, `S_NARROW = S_1B ∪ S_2B`,
`S_WIDE = {U32, I32, F32, U64, I64, F64}` (`extended`), and
`S_FAST_LZ = S_NARROW ∪ S_WIDE`.

| ID | Transform | Channels × sample | Body length or maximum |
|---|---|---|---|
| 0 | Raw | All | `P` |
| 1 | Vertical delta | 1, 3 or 4 × 1 byte | `P` |
| 2 | Vertical delta | 1, 3 or 4 × 2 bytes | `P` |
| 3 | Planar prediction | 1, 3 or 4 × 1 byte | `ceil(ch*h/4) + P` |
| 4 | Planar prediction | 1, 3 or 4 × 2 bytes | `ceil(ch*h/4) + P` |
| 5 | SubGreen planes with Sub | 3 × 1 byte | `P` |
| 6 | SubGreen planes with [basic rows](#row-prediction) | 3 or 4 × 1 byte | `ceil(h/4) + P` |
| 7 | SubGreen planes with [edge rows](#row-prediction) | 3 × 1 byte | `ceil(h/4) + P` |
| 8 | Packed SubGreen with [edge rows](#row-prediction) | 3 × 1 byte | `ceil(h/4) + P` |
| 9 | Byte planes | All, `sb > 1` | `P` |
| 10 | Byte planes with M2 | All | `ceil(h/4) + P` |
| `11` | `BYTE_PLANES_SMART` | `CH_ALL × S_FAST_LZ` | Variable: `<= bpp * (N + 131)` |
| `12` | `ORDERED_WIDE` | `CH_ALL × S_WIDE` | Fixed: `P` |
| `13` | `PLANAR_WIDE` | `CH_ALL × S_WIDE` | Fixed: `ceil(h / 4) + P` |
| `14` | `ROWMIX_SG` | `CH_3_4 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `15` | `PALETTE` | `CH_3 × S_1B` | Variable: `<= 1 + 768 + w*h` |
| `16` | `PLANAR_PLAIN` | `CH_ALL × S_NARROW` | Fixed: `ceil(ch*h / 4) + P` |
| `17` | `RAW_PLANES` | `CH_MULTI × S_1B` | Fixed: `P` |
| `18` | `OPAQUE_RGBA_RGB` | `CH_4_ALPHA × U8` | Variable: `<= 1 + max(planar_rgb8, pal_rowmix_rgb8, span8_rgb8, smart_planes_rgb8)` |
| `19` | `PALETTE_ROWMIX` | `CH_3_4 × S_1B` | Variable: `<= 1 + 256*ch + ceil(h/4) + w*h` |
| `20` | `SPAN8_SKIP` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `21` | `TEMP_SUB` | `CH_ALL × S_FAST_LZ` | Fixed: `P` |
| `22` | `TEMP_SUB_SG_PLANAR` | `CH_3_4 × S_1B` | Fixed: `P` |
| `23` | `TEMP_SPAN8_UP` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `24` | `TEMP_SPAN8_DELTA` | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |

Only filters 21–24 require a previous frame. Filter 18 uses the largest
of the lengths for filters 3, 11, 19 and 20 at three channels and one byte
per sample, plus one byte for the inner ID.

#### Quick-reference summary of prefix-bearing filter families

| Family / IDs | Prefix order & size | Packing reset & tail rule | Forbidden on row `y == 0` | Exact body size |
|---|---|---|---|---|
| **Shared M2** (`6, 7, 8, 10, 13, 14`) | `M2[ceil(h/4)]` (1 code/row, shared across planes) | Continuous across rows; unused high bits `0` | Codes `2, 3` (`Up`, `Grad`/`MED`) | `ceil(h/4) + P` |
| **Plane-major M2** (`3, 4, 16`) | `M2[ceil(ch*h/4)]` (`c = 0..ch` outer, `y = 0..h` inner) | Continuous across planes & rows (`idx = c*h + y`); unused high bits `0` | Codes `2, 3` on `y == 0` of **every** plane `c` | `ceil(ch*h/4) + P` |
| **Palette row-mix** (`19`) | `len0:u8`, `pal[C*ch]`, then if `C > 1`: `M2[ceil(h/4)]` | Continuous across rows; unused high bits `0` | Codes `1, 3` (`XOR_UP`, `UP`) | `1 + ch` (`C=1`) else `1 + C*ch + ceil(h/4) + N` |
| **Packed palette** (`15`) | `len0:u8`, `pal[C*3]`, packed rows (`bpp ∈ {0,1,2,4,8}`) | **Resets every row** (`ceil(w*bpp/8)` B/row); row-tail high bits `0` | None | `4` (`C=1`) else `1 + 3*C + h*ceil(w*bpp/8)` |
| **Smart byte planes** (`11`) | Per byte plane `p = 0..bpp`: `[mode][plane_hdr][data]` | Packing resets per plane; unused high bits `0` | None (`SubN` row 0 literal) | Sum of `bpp` plane sizes (`<= bpp*(N + 131)`) |
| **Opaque wrapper** (`18`) | `inner_id:u8`, then inner `(Rgb, U8)` body | Per `inner_id` (`18` and `21..=24` forbidden) | Per `inner_id` | `1 + inner_expanded_len` |
| **Span8** (`20, 23, 24`) | `row_flags[ceil(h/8)]`, `ops[ceil(coded_rows*ceil(w/8)/4)]` | Continuous across coded rows; unused high bits `0` in both | `20`: `row_flags[0]=1`, `COPY_UP1`; `23`: `COPY_UP1`; `24`: none | `ceil(h/8) + ceil(total_ops/4) + data_px*bpp` |

#### Row prediction

**M2** packs four row codes into one byte, starting with the low two bits.
The prefix takes `ceil(h / 4)` bytes. Read row `y` with
`(M2[y >> 2] >> (2 * (y & 3))) & 3`. Reject nonzero unused high bits
in the final byte as `Corrupt`.

For [shared byte planes](#shared-modes-and-byte-planes) and
[packed rows](#packed-rows-palettes-and-opaque-alpha), the
[filter ID](#filter-registry) selects the table. One code applies to every
component in the row. Reject codes 2 and 3 on row zero as `Corrupt`.
[Palette indices](#palette-rows) have their own table and first-row rule.

| Code | Basic rows (6, 10, 14) | Edge rows (7, 8) |
|---|---|---|
| 0 | None, predict zero | None, predict zero |
| 1 | Sub, predict `W` | Sub, predict `W` |
| 2 | Up, predict `N` | Up, predict `N` |
| 3 | Gradient, predict `W + N − NW` | MED |

For example, `0xE4` encodes rows `0, 1, 2, 3` in that order. With filter 8
those rows use None, Sub, Up and MED. With filter 14 the last row uses
Gradient. A fifth row starts another byte.

Subtract the prediction to encode a byte and add it to decode, modulo 256.
Use reconstructed bytes **before** undoing SubGreen. For the same component,
`W` is the byte to the left, `N` is above and `NW` is above left. At the
left edge set `W = NW = 0`. In packed rows the left neighbor is one pixel
back, so the distance in bytes is `ch`.

Compute the gradient `g = W + N − NW` as a signed integer without wrapping.
**MED** (median edge detector) clamps `g` to the inclusive interval from
`min(W, N)` to `max(W, N)`. For example, if `W = 30`, `N = 50` and `NW = 10`,
Gradient predicts 70 and MED predicts 50.

**8-bit SubGreen:**
- *Planar layout* (filters 1, 3 and 5–7): coded
  planes are `[G, dR, dB]` (plus `[A]` for RGBA), where `dR = (R - G) mod 256`
  and `dB = (B - G) mod 256`. Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.
- *Packed layout* (filters 8 and 14): coded
  tuples are `(dR, G, dB [, A])` (byte 0 is `dR`, byte 1 is `G`, byte 2 is
  `dB`). Inverse outputs `((dR + G) mod 256, G, (dB + G) mod 256 [, A])`.

#### Palette rows

Filter 19 uses these M2 operators for indices.

| Mode | Name | Forward residual `r[x]` | Inverse index `idx[x]` | Allowed on row 0? |
|---|---|---|---|---|
| `0` | `PAL_NONE` | `idx[x]` | `r[x]` | Yes |
| `1` | `PAL_XOR_UP` | `idx[x] ^ prev[x]` | `r[x] ^ prev[x]` | No (`Corrupt`) |
| `2` | `PAL_SUB` | `(idx[x] - idx[x-1]) mod 256` | `(r[x] + idx[x-1]) mod 256` (`idx[-1] = 0`) | Yes |
| `3` | `PAL_UP` | `(idx[x] - prev[x]) mod 256` | `(r[x] + prev[x]) mod 256` | No (`Corrupt`) |

Standard `M2` zero-padding rules apply. After row reconstruction, every
reconstructed index MUST satisfy `idx < C` (`Corrupt` otherwise).


**Packed indices for filter 15**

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

#### Raw and planar filters

- **0** stores packed pixels in row-major order with little-endian words.
- **1 and 2** use `[Y]` for one channel and `[G, R−G, B−G, A]` for color,
  omitting A with three channels. Read each plane in row order.
  Filter 1 stores one byte per delta. Filter 2 stores every plane's high
  bytes first, then every plane's low bytes, with no zigzag transform.
  Accumulate down each column from zero, wrapping at the sample width.
  Add G back to the two differences before emitting the pixels.

- **3 and 4** use the same channel transform.
  Begins with `ceil(ch * h / 4)` bytes packing `ch * h` two-bit predictor IDs
  LSB-first in **plane-major** order (plane `p`, row `y` sits at index
  `i = p * h + y`, `mode = (packed[i >> 2] >> ((i & 3) * 2)) & 3`). Validation
  (any failure is `Corrupt`): for every `p ∈ 0..ch`, `mode(p, 0) ∈ {0, 1}`; if
  `(ch * h) & 3 != 0`, unused high bits of the final prefix byte MUST be `0`.

  Per plane row `y` with mode `m`, row above `n[x]`, and `v[-1] = n[-1] = 0`:

  | `m` | Name | Prediction of `v[x]` | Inverse (wrapping mod `2^B`) |
  |---|---|---|---|
  | `0` | `None` | `0` | `v[x] = r[x]` |
  | `1` | `W` | `v[x-1]` | `v[x] = prefix_sum(r)[x]` |
  | `2` | `N` | `n[x]` | `v[x] = r[x] + n[x]` |
  | `3` | `Grad` | `v[x-1] + n[x] - n[x-1]` | `v[x] = prefix_sum(r)[x] + n[x]` |

  - *8-bit (`3`):* prefix is followed by `ch` residual planes (`[G, dR, dB (, A)]`
    or `[Y]`) of `N` bytes each. Invert each plane row mod 256, then apply 8-bit
    SubGreen inverse for color.
  - *16-bit (`4`):* 16-bit signed residuals `r` are zigzag-coded as
    `z = ((r as i16) << 1) ^ ((r as i16) >> 15)` (as `u16`), with exact inverse
    `r = (z >> 1) ^ 0u16.wrapping_sub(z & 1)`. Prefix is followed by ALL `ch`
    high-byte planes `(z >> 8) as u8` in plane order, then ALL `ch` low-byte
    planes `(z & 0xff) as u8` in plane order (`[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`).
    Unzigzag `r = unzigzag16((hi << 8) | lo)`, invert each plane row mod 65536,
    apply 16-bit SubGreen inverse for color, emit little-endian 16-bit
    words.

#### Shared modes and byte planes

For filters 5–10, a mode governs all components in its row. Where present,
the mode prefix comes before the entire residual array. Decode the bytes
using the [row operators](#row-prediction) before undoing SubGreen.

- **5–7** use the planar SubGreen order. Each plane contains `N` bytes.
  Filter 5 always uses Sub (mode 1) with no prefix. Filter 6 uses basic rows
  and filter 7 uses edge rows.
- **8** uses edge rows with packed SubGreen pixels.
- **9–10** store byte planes of `N` bytes. Visit byte positions from most
  to least significant, then channels in order within each position.
  Filter 9 stores the bytes directly. Filter 10 predicts each byte
  plane using basic rows.
- **Filter `11` (`BYTE_PLANES_SMART`):**
  Variable-size self-describing little-endian byte-plane filter admitting
  `CH_ALL × S_FAST_LZ`. Splits pixels into `bpp = ch * sb` (`1..=32`)
  consecutive plane records `p = 0..bpp` in stored component order,
  least-significant byte first within each sample (`p = c * sb + b_le`), with
  no outer length table. Each plane record starts with a 1-byte mode:
  - `0` (`Raw`): `0 || bytes[N]` (`1 + N` bytes).
  - `1` (`Constant`): `1 || val: u8` (`2` bytes; fills the plane with `val`).
  - `2` (`Copy`): `2 || src: u8` (`2` bytes; `src < p`, repeats plane `src`).
  - `3` (`MaskPack`): `3 || base: u8 || mask: u8 || packed[ceil(N * bits / 8)]`
    where `bits = popcount(mask) ∈ 1..=7`, `base & mask == 0`, codes are packed
    LSB-first expanding bit `i` into the `i`-th set bit of `mask`, and unused
    high bits of the final byte MUST be `0`.
  - `4` (`DictPack`): `4 || (n - 1): u8 || vals[n] || packed[ceil(N * bits / 8)]`
    where `2 <= n <= 128`, `vals` are strictly ascending, `bits = ceil(log2(n)) ∈ 1..=7`,
    unused high bits of the final byte MUST be `0`, and every unpacked code `< n`.
  - `5` (`SubN`): `5 || bytes[N]` (`1 + N` bytes; row `0` literal, row `y > 0`
    adds previous row modulo 256).
  - Any other mode, out-of-range `src`/`n`/`code`, invalid mask/padding, or
    trailing/truncated byte is `Corrupt`.

#### Wide words

- **Filters `12` (`ORDERED_WIDE`) and `13` (`PLANAR_WIDE`) (`extended`):**
  Let word bit-width `W = 32` (`B = 4` bytes) for `{U32, I32, F32}` or `W = 64`
  (`B = 8` bytes) for `{U64, I64, F64}`, `MSB = 1 << (W - 1)`, and
  `nwords = w * h * ch`.

  1. *Total-order word bijection:*
     - `U32`/`U64`: `ordered(u) = u`, `unordered(v) = v`.
     - `I32`/`I64`: `ordered(u) = u ^ MSB`, `unordered(v) = v ^ MSB`.
     - `F32`/`F64`:
       - Forward: `ordered(u) = if (u & MSB) != 0 { !u } else { u | MSB }`.
       - Inverse: `unordered(v) = if (v & MSB) != 0 { v ^ MSB } else { !v }`.
  2. *Word-width zigzag:* `zigzag(r) = ((r as iW) << 1) ^ ((r as iW) >> (W - 1))`
     as `uW`; inverse `unzigzag(z) = (z >> 1) ^ 0uW.wrapping_sub(z & 1)`.
  3. *MSB-first byte-shuffled layout:* Words are indexed in native
     pixel-interleaved order `idx(y, x, c) = (y * w + x) * ch + c`
     (`0 <= idx < nwords`). The shuffled body of `nwords * B` bytes holds `B`
     contiguous byte planes `p = 0..B` in **MSB-first** order (`p = 0` is
     `byte_{B-1}` MSB, ..., `p = B - 1` is `byte_0` LSB):
     `plane[p][idx] = ((z[idx] >> (8 * (B - 1 - p))) & 0xff) as u8`, and
     `z[idx] = sum_{p=0..B} (uW(plane[p][idx]) << (8 * (B - 1 - p)))`.
  4. *Filter `12` (`ORDERED_WIDE`):* No predictor prefix; body is the shuffled
     `nwords * B` bytes directly. For each `(y, x, c)` in raster order:
     - `pred = if x > 0 { ord(y, x - 1, c) } else if y > 0 { ord(y - 1, 0, c) } else { 0 }`.
     - `ord(y, x, c) = (pred + unzigzag(z[idx])) mod 2^W`.
     - Emit `unordered(ord(y, x, c))` as `B` little-endian bytes.
  5. *Filter `13` (`PLANAR_WIDE`):* Begins with `ceil(h / 4)` bytes packing
     **one** 2-bit predictor ID per pixel row (`1 * h` IDs, LSB-first, zero
     unused high bits, row `0` forbids `2, 3`), shared by all `ch` channels on
     row `y`, followed by the `nwords * B` shuffled bytes. For each row `y` and
     channel `c`, reconstruct `ord(y, x, c)` with the planar predictor table
     above (`0=None, 1=W, 2=N, 3=Grad` using each channel's own west/north
     history in the ordered domain, `v[-1] = n[-1] = 0`), update the previous
     row's ordered values, and emit `unordered(ord(y, x, c))` as `B`
     little-endian bytes.


#### Packed rows, palettes and opaque alpha

- **14 (`ROWMIX_SG`)** uses [basic rows](#row-prediction) followed by packed
  SubGreen residual bytes.

- **Filter `15` (`PALETTE`):**
  Variable-size self-describing `CH_3 × S_1B` packed palette:
  `len0: u8 || palette[C * 3] || packed_indices[h * packed_row_bytes(w, bpp)]`,
  where `C = len0 + 1` and `bpp` follows the [packed index table](#palette-rows). When `C == 1`, `bpp = 0`
  and `expanded_len = 4` (no index bytes). Exact length, zero row-tail padding
  bits, and `idx < C` are validated before writing pixels.

- **Filter `16` (`PLANAR_PLAIN`):**
  Format-polymorphic per-plane planar predictor for `CH_ALL × S_NARROW`
  (`R = ceil(ch * h / 4) + P`). Uses the exact same prefix and 8-bit/16-bit
  plane layout as filters `3` and `4`, **without** SubGreen (planes are in native
  channel order `[c0, ..., c_{ch-1}]`). For signed sample types `I8` and `I16`,
  XOR every sample with the sign bit (`xor_mask = 0x80` for `I8`, `0x8000` for
  `I16`) before forward prediction and XOR again when emitting decoded output.
  For `U8`, `U16`, and `F16`, `xor_mask = 0`.

- **Filter `17` (`RAW_PLANES`):**
  `CH_MULTI × S_1B`, `R = P`. `ch` contiguous raw channel planes
  `[c0][c1]...` of `N` bytes each; interleave directly with zero color
  transform and zero sign-flip.

- **Filter `18` (`OPAQUE_RGBA_RGB`):**
  Variable-size `CH_4_ALPHA × U8` wrapper: `inner_id: u8 || inner_body`. `inner_id`
  MUST NOT equal `18`, MUST NOT name an inter-only filter (`21..=24`), and MUST
  name an intra registered filter admitting `(Rgb, U8)`
  (`{0, 1, 3, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 19, 20}`). `expanded_len` is
  `1 + inner_expanded_len`. Decode `inner_body` as `(Rgb, U8)` at `(w, h)` and
  expand every pixel `(c0, c1, c2)` to `(c0, c1, c2, 255)`.

- **Filter `19` (`PALETTE_ROWMIX`):**
  Variable-size `CH_3_4 × S_1B` palette row-mix: `len0: u8 || palette[C * ch]`.
  If `C == 1`, `expanded_len = 1 + ch` and fill every pixel with `palette[0]`.
  If `C > 1`, `expanded_len = 1 + C * ch + ceil(h / 4) + N`, followed by `M2`
  (palette row-mix operators in [palette rows](#palette-rows), row 0 forbids `1, 3`, zero
  tail bits) and `N` filtered index bytes. Reconstruct mod 256, validate all
  indices `< C`, emit `palette[idx]`.

#### Eight-pixel spans

- **Filter `20` (`SPAN8_SKIP`)**

  Variable-size sequential 8-pixel span / whole-row repeat filter admitting ANY
  `(channels, sample)` in `CH_ALL × S_FAST_LZ` with `bpp ∈ {1, 2, 3, 4}` (zero
  explicit length headers):

  ```text
  span8_body := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], literals[lit_px * bpp]
  ```

  1. **`row_flags`:** `ceil(h / 8)` bytes, 1 bit per row `y = 0..h` LSB-first
     (`bit(y) = (row_flags[y >> 3] >> (y & 7)) & 1`). `bit(0)` MUST be `0` and
     any unused high bits in the final byte (when `h & 7 != 0`) MUST be `0`
     (`Corrupt` otherwise). Let `copied_rows = popcount(row_flags)` and
     `coded_rows = h - copied_rows`.
  2. **`ops`:** Partition each coded row horizontally into `sp_cnt = ceil(w / 8)`
     spans `sx = 0..sp_cnt`, covering pixels `[x .. x + sw)` where `x = sx * 8`
     and `sw = min(8, w - x)` (final span width `last_sw = w - (sp_cnt - 1) * 8`).
     `total_ops = coded_rows * sp_cnt`, packed 2 bits per op LSB-first across
     `ops_len = ceil(total_ops / 4)` bytes in raster order across coded rows
     only. Any unused high bits in the final byte (when `total_ops & 3 != 0`)
     MUST be `0` (`Corrupt` otherwise).

     | Op | Name | Payload consumed | Reconstruction for span `[x .. x + sw)` on row `y` |
     |---|---|---|---|
     | `0` | `SOLID` | `bpp` bytes from `solids` | Repeat that single pixel `sw` times. |
     | `1` | `COPY_UP1` | `0` bytes | Copy `[x .. x + sw)` from row `y - 1`. Forbidden on `y == 0` (`Corrupt`). |
     | `2` | `COPY_LEFT8` | `0` bytes | Copy `[x - 8 .. x - 8 + sw)` from row `y`. Forbidden on `sx == 0` (`Corrupt`). |
     | `3` | `LITERAL` | `sw * bpp` bytes from `literals` | Copy `sw` raw packed pixels verbatim. |

  3. **Exact length check:** Count `solid_cnt` (total `0` ops) and `lit_px`
     (sum of `sw` over all `3` ops). `expanded_len = row_flags_len + ops_len + solid_cnt * bpp + lit_px * bpp`;
     `written != expanded_len` is `Corrupt`.
  4. **Decode order:** For `y = 0..h`, if `bit(y) == 1`, copy row `y - 1` to
     row `y`; otherwise consume `sp_cnt` ops sequentially, reading `solids` and
     `literals` in lockstep.


#### Reference filters

- **Filter `21` (`TEMP_SUB`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_ALL × S_FAST_LZ`. Exact decompressed body length
  `P = w * h * bpp` bytes in row-major interleaved little-endian byte order,
  storing `delta[i] = (cur[i] - prev[i]) mod 256`. Inverse updates `output`
  directly in place: `output[i] = (output[i] + delta[i]) mod 256` for every byte
  of every row `y = 0..h`.

- **Filter `22` (`TEMP_SUB_SG_PLANAR`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_3_4 × S_1B`. Exact decompressed body length `P = w * h * ch` bytes,
  organized as `ch` contiguous planes of `N = w * h` bytes:
  `[dG][dR_sg][dB_sg]` (`ch = 3`) or `[dG][dR_sg][dB_sg][dA]` (`ch = 4`), where
  `dC = (cur.C - prev.C) mod 256`, `dR_sg = (dR - dG) mod 256`, and
  `dB_sg = (dB - dG) mod 256`. Inverse computes `dR = (dR_sg + dG) mod 256`,
  `dB = (dB_sg + dG) mod 256`, and adds `(dR, dG, dB [, dA])` mod 256 directly
  in place onto `output` for every pixel.

- **Filter `23` (`TEMP_SPAN8_UP`, inter-only) and Filter `24` (`TEMP_SPAN8_DELTA`, inter-only):**
  Require `inter == true` (`Corrupt` if `inter == false`). Admit ANY
  `(channels, sample)` in `CH_ALL × S_FAST_LZ` with `bpp ∈ {1, 2, 3, 4}`.
  Variable-size self-describing in-place temporal span/row filter with
  worst-case bound `temp_span8_len_cap = ceil(h / 8) + ceil(h * ceil(w / 8) / 4) + w * h * bpp`:

  ```text
  temp_span8_up_body    := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], literals[lit_px * bpp]
  temp_span8_delta_body := row_flags[ceil(h / 8)], ops[ceil(total_ops / 4)], solids[solid_cnt * bpp], deltas[delta_px * bpp], literals[lit_px * bpp]
  ```

  1. **`row_flags`:** `ceil(h / 8)` bytes, 1 bit per row `y = 0..h` LSB-first
     (`bit(y) = (row_flags[y >> 3] >> (y & 7)) & 1`). Unlike intra `SPAN8_SKIP`,
     **`bit(0)` IS allowed to be `1`** (row 0 unchanged from `prev`). Any unused
     high bits in the final byte (when `h & 7 != 0`) MUST be `0` (`Corrupt`
     otherwise). Let `kept_rows = popcount(row_flags)` and
     `coded_rows = h - kept_rows`. When `coded_rows == 0`, `ops_len = 0` and
     `expanded_len = ceil(h / 8)`.
  2. **`ops`:** Partition each coded row horizontally into `sp_cnt = ceil(w / 8)`
     spans `sx = 0..sp_cnt`, covering pixels `[x .. x + sw)` where `x = sx * 8`
     and `sw = min(8, w - x)`. `total_ops = coded_rows * sp_cnt`, packed 2 bits
     per op LSB-first across `ops_len = ceil(total_ops / 4)` bytes in raster
     order across coded rows only. Any unused high bits in the final byte (when
     `total_ops & 3 != 0`) MUST be `0` (`Corrupt` otherwise).

     | Op | Name | Payload consumed | In-place reconstruction for span `[x .. x + sw)` on row `y` |
     |---|---|---|---|
     | `0` | `KEEP_PREV` | `0` bytes | Leave `output[y][x .. x + sw)` untouched (matches `prev`). |
     | `1` | `SOLID` | `bpp` bytes from `solids` | Overwrite all `sw` pixels with that single pixel. |
     | `2` | `COPY_UP1` (`TempSpan8Up`) | `0` bytes | Copy `[x .. x + sw)` from reconstructed row `y - 1` of `output`. **Forbidden on `y == 0`** (`Corrupt`). |
     | `2` | `DELTA_PREV` (`TempSpan8Delta`) | `sw * bpp` bytes from `deltas` | Add `sw * bpp` wrapping byte deltas mod 256 directly in place onto `output[y][x .. x + sw)`. Allowed on `y == 0`. |
     | `3` | `LITERAL` | `sw * bpp` bytes from `literals` | Overwrite `output[y][x .. x + sw)` with `sw` raw packed pixels. |

  3. **Exact length and row-0 validation (before mutating `output`):**
     For `TempSpan8Up`, if `bit(0) == 0` (row 0 is coded), any op `2`
     (`COPY_UP1`) in row 0's `sp_cnt` ops MUST fail as `Corrupt` before writing
     `output`. Count `solid_cnt` (total `1` ops), `delta_px` (sum of `sw` over
     all `2` ops for `TempSpan8Delta`, `0` for `TempSpan8Up`), and `lit_px`
     (sum of `sw` over all `3` ops).
     `expanded_len = row_flags_len + ops_len + (solid_cnt + delta_px + lit_px) * bpp`;
     decompressed byte length `!= expanded_len` is `Corrupt`.
  4. **Decode order:** For `y = 0..h`, if `bit(y) == 1`, leave row `y` of
     `output` untouched; otherwise consume `sp_cnt` ops sequentially, advancing
     `solids`, `deltas` (for `TempSpan8Delta`), and `literals` in lockstep.
