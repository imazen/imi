# Fast-LZ filters

[Format guide](../../SPEC.md)

### 12.3 Tag 2: Fast-LZ Groups (`fast_lz`)

#### 12.3.1 Admitted formats and geometry bounds

Tag 2 admits all image layouts in `CH_ALL × S_FAST_LZ`:
- **Baseline builds:** `channels ∈ {Gray, GrayAlpha, Rgb, Rgba, Cmyk, Oklab, OklabAlpha, Scalar, Perceptual, PerceptualAlpha}` (`CH_ALL`) × `sample ∈ {U8, U16, F16}`.
- **Extended builds (`samples_32` / `extended`):** additionally admits `sample ∈ {I8, I16, U32, I32, F32, U64, I64, F64}`.

Let `w, h` be the clipped group dimensions, `ch = channels.count()`,
`sb = sample.bytes()`, `bpp = ch * sb`, and `P = w * h * bpp`. Every Tag 2
group MUST satisfy (with overflow-checked arithmetic):

- `w >= 1` and `h >= 1`
- `w * h <= 524,288`
- `P + h <= 2,093,056` (`2 MiB - 4 KiB`)

Violation is `TooLarge`.

#### 12.3.2 Group header and byte codecs

```text
fast_lz_group := filter: u8, codec: u8, payload: bytes[rest of group]
```

A group body shorter than 2 bytes is `Corrupt`. Bit 7 of `codec` (`0x80`,
`CODEC_OPTIONS_BIT`) is reserved for future per-group codec options and MUST be
`0` (`Corrupt` if set). Only codec IDs `0` and `1` are assigned; `2..=255` are
`Corrupt`:

| `codec` | Payload |
|---|---|
| `0` | One [misa77 stream](../BYTE_PACK.md#misa77-stream) |
| `1` | One [MinLZ block](../BYTE_PACK.md#minlz-block) |

**Decompressed size and trailing-byte validation:**
Let `max_cap = min(raw_len(w, h, ch, sample), 2,093,056)` from the filter
registry below.
- For `codec == 0` (`misa77`): parse the 8-byte `misa77` stream header's
  `decompressed_size` BEFORE allocating the raw buffer. For fixed-size filters,
  `decompressed_size` MUST equal `max_cap`; for variable-size filters,
  `decompressed_size <= max_cap` MUST hold. Decompression MUST consume exact
  `payload.len()` bytes (zero trailing bytes) and write exact
  `decompressed_size` bytes.
- For `codec == 1` (`MinLZ`): decode exactly one MinLZ v1.1 block whose decoded
  size is at most `max_cap`. All MinLZ header/stream/size errors map to
  `Corrupt`; trailing bytes after the block are `Corrupt`.
- For variable-size filters (`17, 20, 21, 22, 25, 26`), compute the exact `expanded_len`
  from the self-describing decoded prefix; `written` MUST equal `expanded_len`
  (`Corrupt` otherwise). For fixed-size filters, `written` MUST equal `max_cap`.

#### 12.3.3 Filter registry (`0..=26`)

Filter IDs `0..=26` are dense. **Every unassigned ID (`27..=255`), IDs `13..=14`
in builds without `extended`, any inter-only ID (`23..=26`) when `inter == false`,
and any ID whose admitted `(channels, sample)` set does not contain the image
format MUST fail closed as `Corrupt`.**

In the table below, `CH_1 = {Gray, Scalar}`, `CH_3 = {Rgb, Oklab, Perceptual}`,
`CH_4_ALPHA = {Rgba, OklabAlpha, PerceptualAlpha}`,
`CH_4 = CH_4_ALPHA ∪ {Cmyk}`, `CH_3_4 = CH_3 ∪ CH_4`,
`CH_MULTI = {GrayAlpha} ∪ CH_3_4`, `CH_ALL = CH_1 ∪ CH_MULTI`,
`S_1B = {U8[, I8]}`, `S_2B = {U16, F16[, I16]}`, `S_NARROW = S_1B ∪ S_2B`,
`S_WIDE = {U32, I32, F32, U64, I64, F64}` (`extended`), and
`S_FAST_LZ = S_NARROW ∪ S_WIDE`.

| ID | Name | Status | Admitted `channels × sample` | Decompressed length `R` (`max_cap` for variable) |
|---|---|---|---|---|
| `0` | `RAW` | Production | `CH_ALL × S_FAST_LZ` | Fixed: `P` |
| `1` | `PGD_RGB8` | Production | `CH_3 × S_1B` | Fixed: `P` |
| `2` | `PGD_RGBA8` | Production | `CH_4 × S_1B` | Fixed: `P` |
| `3` | `VDELTA_GRAY8` | Production | `CH_1 × S_1B` | Fixed: `P` |
| `4` | `PGD_RGB16` | Production | `CH_3 × S_2B` | Fixed: `P` |
| `5` | `PGD_RGBA16` | Production | `CH_4 × S_2B` | Fixed: `P` |
| `6` | `SPLIT16_GRAY` | Production | `CH_1 × S_2B` | Fixed: `P` |
| `7` | `PLANAR_RGB8` | Production | `CH_3 × S_1B` | Fixed: `ceil(3h / 4) + P` |
| `8` | `PLANAR_RGBA8` | Production | `CH_4 × S_1B` | Fixed: `ceil(4h / 4) + P` |
| `9` | `PLANAR_GRAY8` | Production | `CH_1 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `10` | `PLANAR_RGB16` | Production | `CH_3 × S_2B` | Fixed: `ceil(3h / 4) + P` |
| `11` | `PLANAR_RGBA16` | Production | `CH_4 × S_2B` | Fixed: `ceil(4h / 4) + P` |
| `12` | `PLANAR_GRAY16` | Production | `CH_1 × S_2B` | Fixed: `ceil(h / 4) + P` |
| `13` | `ORDERED_WIDE` | Production (`extended`) | `CH_ALL × S_WIDE` | Fixed: `P` |
| `14` | `PLANAR_WIDE` | Production (`extended`) | `CH_ALL × S_WIDE` | Fixed: `ceil(h / 4) + P` |
| `15` | `ZSTD_ROWMIX` | Production | `CH_3_4 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `16` | `ZSTD_ROWMIX_SG` | Production | `CH_3_4 × S_1B` | Fixed: `ceil(h / 4) + P` |
| `17` | `ZSTD_PALETTE` | Production | `CH_3 × S_1B` | Variable: `<= 1 + 768 + w*h` |
| `18` | `PLANAR_PLAIN` | Production | `CH_ALL × S_NARROW` | Fixed: `ceil(ch*h / 4) + P` |
| `19` | `ZSTD_RAW_PLANES` | Production | `CH_MULTI × S_1B` | Fixed: `P` |
| `20` | `ZSTD_OPAQUE_RGBA_RGB` | Production | `CH_4_ALPHA × U8` | Variable: `<= 1 + max(planar_rgb8, pal_rowmix_rgb8, span8_rgb8)` |
| `21` | `ZSTD_PALETTE_ROWMIX` | Production | `CH_3_4 × S_1B` | Variable: `<= 1 + 256*ch + ceil(h/4) + w*h` |
| `22` | `SPAN8_SKIP` | Production | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `23` | `TEMP_SUB` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ` | Fixed: `P` |
| `24` | `TEMP_SUB_SG_PLANAR` | Production (**inter-only**) | `CH_3_4 × S_1B` | Fixed: `P` |
| `25` | `TEMP_SPAN8_UP` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |
| `26` | `TEMP_SPAN8_DELTA` | Production (**inter-only**) | `CH_ALL × S_FAST_LZ`, `bpp ∈ 1..=4` | Variable: `<= ceil(h/8) + ceil(h*ceil(w/8)/4) + P` |

#### 12.3.4 Exact filter wire layouts and inverse arithmetic

Let `N = w * h` be pixel count.

- **Filter `0` (`RAW`):** `P` bytes in row-major, channel-interleaved,
  little-endian pixel order. Copy each row of `w * bpp` bytes directly to output.

- **Filters `1..=3` (`PGD_RGB8`, `PGD_RGBA8`, `VDELTA_GRAY8`):** `ch` planes of
  `N` bytes each: `[G, dR, dB]` (`1`), `[G, dR, dB, A]` (`2`), or `[Y]` (`3`).
  Each plane stores vertical N-deltas mod 256 (`r[y][x] = (v[y][x] - v[y-1][x]) mod 256`,
  with `v[-1][x] = 0`). Inverse: accumulate `v[y][x] = (v[y-1][x] + r[y][x]) mod 256`
  per plane; for `1` and `2`, emit `R = (dR + G) mod 256`, `G`,
  `B = (dB + G) mod 256` (and `A` for `2`).

- **Filters `4..=6` (`PGD_RGB16`, `PGD_RGBA16`, `SPLIT16_GRAY`):** 16-bit
  SubGreen (`4, 5`: `[G, dR, dB (, A)]` with `dR = (R - G) mod 65536`,
  `dB = (B - G) mod 65536`) or `[Y]` (`6`), then 16-bit vertical N-delta
  `d[y][x] = (v[y][x] - v[y-1][x]) mod 65536` (`v[-1][x] = 0`), **without**
  zigzag. Byte layout places ALL high-byte planes first, then ALL low-byte
  planes: `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, each plane `N`
  bytes. Inverse: form `d = (hi << 8) | lo`, accumulate `v[y][x] = (v[y-1][x] + d) mod 65536`,
  apply 16-bit SubGreen inverse for `4` and `5`, emit little-endian 16-bit words.

- **Filters `7..=12` (`PLANAR_{RGB,RGBA,GRAY}{8,16}`):**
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

  - *8-bit (`7..=9`):* prefix is followed by `ch` residual planes (`[G, dR, dB (, A)]`
    or `[Y]`) of `N` bytes each. Invert each plane row mod 256, then apply 8-bit
    SubGreen inverse for `7` and `8`.
  - *16-bit (`10..=12`):* 16-bit signed residuals `r` are zigzag-coded as
    `z = ((r as i16) << 1) ^ ((r as i16) >> 15)` (as `u16`), with exact inverse
    `r = (z >> 1) ^ 0u16.wrapping_sub(z & 1)`. Prefix is followed by ALL `ch`
    high-byte planes `(z >> 8) as u8` in plane order, then ALL `ch` low-byte
    planes `(z & 0xff) as u8` in plane order (`[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`).
    Unzigzag `r = unzigzag16((hi << 8) | lo)`, invert each plane row mod 65536,
    apply 16-bit SubGreen inverse for `10` and `11`, emit little-endian 16-bit
    words.

- **Filters `13` (`ORDERED_WIDE`) and `14` (`PLANAR_WIDE`) (`extended`):**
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
  4. *Filter `13` (`ORDERED_WIDE`):* No predictor prefix; body is the shuffled
     `nwords * B` bytes directly. For each `(y, x, c)` in raster order:
     - `pred = if x > 0 { ord(y, x - 1, c) } else if y > 0 { ord(y - 1, 0, c) } else { 0 }`.
     - `ord(y, x, c) = (pred + unzigzag(z[idx])) mod 2^W`.
     - Emit `unordered(ord(y, x, c))` as `B` little-endian bytes.
  5. *Filter `14` (`PLANAR_WIDE`):* Begins with `ceil(h / 4)` bytes packing
     **one** 2-bit predictor ID per pixel row (`1 * h` IDs, LSB-first, zero
     unused high bits, row `0` forbids `2, 3`), shared by all `ch` channels on
     row `y`, followed by the `nwords * B` shuffled bytes. For each row `y` and
     channel `c`, reconstruct `ord(y, x, c)` with the planar predictor table
     above (`0=None, 1=W, 2=N, 3=Grad` using each channel's own west/north
     history in the ordered domain, `v[-1] = n[-1] = 0`), update the previous
     row's ordered values, and emit `unordered(ord(y, x, c))` as `B`
     little-endian bytes.

- **Filters `15` (`ZSTD_ROWMIX`) and `16` (`ZSTD_ROWMIX_SG`):**
  Self-contained `M2` + packed `1`-byte pixels (`CH_3_4 × S_1B`), `R = ceil(h / 4) + P`.
  No flags byte. Identical to Tag 1 kind `5` / kind `9 / 3` decompressed body
  with `sg = false` for `15` and `sg = true` for `16`.

- **Filter `17` (`ZSTD_PALETTE`):**
  Variable-size self-describing `CH_3 × S_1B` packed palette:
  `len0: u8 || palette[C * 3] || packed_indices[h * packed_row_bytes(w, bpp)]`,
  where `C = len0 + 1` and `bpp` follows section 12.2.5. When `C == 1`, `bpp = 0`
  and `expanded_len = 4` (no index bytes). Exact length, zero row-tail padding
  bits, and `idx < C` are validated before writing pixels.

- **Filter `18` (`PLANAR_PLAIN`):**
  Format-polymorphic per-plane planar predictor for `CH_ALL × S_NARROW`
  (`R = ceil(ch * h / 4) + P`). Uses the exact same prefix and 8-bit/16-bit
  plane layout as filters `7..=12`, **without** SubGreen (planes are in native
  channel order `[c0, ..., c_{ch-1}]`). For signed sample types `I8` and `I16`,
  XOR every sample with the sign bit (`xor_mask = 0x80` for `I8`, `0x8000` for
  `I16`) before forward prediction and XOR again when emitting decoded output.
  For `U8`, `U16`, and `F16`, `xor_mask = 0`.

- **Filter `19` (`ZSTD_RAW_PLANES`):**
  `CH_MULTI × S_1B`, `R = P`. `ch` contiguous raw channel planes
  `[c0][c1]...` of `N` bytes each; interleave directly with zero color
  transform and zero sign-flip.

- **Filter `20` (`ZSTD_OPAQUE_RGBA_RGB`):**
  Variable-size `CH_4_ALPHA × U8` wrapper: `inner_id: u8 || inner_body`. `inner_id`
  MUST NOT equal `20`, MUST NOT name an inter-only filter (`23..=26`), and MUST
  name an intra registered Fast-LZ filter admitting `(Rgb, U8)`
  (`{0, 1, 7, 15, 16, 17, 18, 19, 21, 22}`). `expanded_len` is
  `1 + inner_expanded_len`. Decode `inner_body` as `(Rgb, U8)` at `(w, h)` and
  expand every pixel `(c0, c1, c2)` to `(c0, c1, c2, 255)`.

- **Filter `21` (`ZSTD_PALETTE_ROWMIX`):**
  Variable-size `CH_3_4 × S_1B` palette row-mix: `len0: u8 || palette[C * ch]`.
  If `C == 1`, `expanded_len = 1 + ch` and fill every pixel with `palette[0]`.
  If `C > 1`, `expanded_len = 1 + C * ch + ceil(h / 4) + N`, followed by `M2`
  (palette row-mix operators of section 12.2.4, row 0 forbids `1, 3`, zero
  tail bits) and `N` filtered index bytes. Reconstruct mod 256, validate all
  indices `< C`, emit `palette[idx]`.

- **Filter `22` (`SPAN8_SKIP`):**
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

- **Filter `23` / Tag 1 Kind `11` (`TEMP_SUB`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_ALL × S_FAST_LZ` on both Tag 1 and Tag 2. Exact decompressed body length
  `P = w * h * bpp` bytes in row-major interleaved little-endian byte order,
  storing `delta[i] = (cur[i] - prev[i]) mod 256`. Inverse updates `output`
  directly in place: `output[i] = (output[i] + delta[i]) mod 256` for every byte
  of every row `y = 0..h`.

- **Filter `24` / Tag 1 Kind `12` (`TEMP_SUB_SG_PLANAR`, inter-only):**
  Requires `inter == true` (`Corrupt` if `inter == false`). Admits
  `CH_3_4 × S_1B`. Exact decompressed body length `P = w * h * ch` bytes,
  organized as `ch` contiguous planes of `N = w * h` bytes:
  `[dG][dR_sg][dB_sg]` (`ch = 3`) or `[dG][dR_sg][dB_sg][dA]` (`ch = 4`), where
  `dC = (cur.C - prev.C) mod 256`, `dR_sg = (dR - dG) mod 256`, and
  `dB_sg = (dB - dG) mod 256`. Inverse computes `dR = (dR_sg + dG) mod 256`,
  `dB = (dB_sg + dG) mod 256`, and adds `(dR, dG, dB [, dA])` mod 256 directly
  in place onto `output` for every pixel.

- **Filter `25` / Tag 1 Kind `13` (`TEMP_SPAN8_UP`, inter-only) and Filter `26` / Tag 1 Kind `14` (`TEMP_SPAN8_DELTA`, inter-only):**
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

---
