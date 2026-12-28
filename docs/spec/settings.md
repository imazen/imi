# Lossy setup and settings

[Format guide](../../SPEC.md)

### 2.2 Lossy setup

![IMI v1 lossy decode pipeline for XYB and QYbr](../diagrams/lossy-pipeline.svg)

The lossy setup contains this sequence:

| Field | Meaning |
|---|---|
| `ac_rows` | Positive AC stripe height, in 8×8 parent rows. |
| `group_cols` | Zero for full width, otherwise a positive multiple of 8 below image width. |
| `tile_cols, tile_rows, tile_order` | Positive spatial tile dimensions in coding-group columns and AC stripes; order 0 tile-raster or 1 compact Morton, section 5.1. Edge tiles are clipped. |
| `ac_coder` | 0 run-level ANS, 1 split-Huffman, or 2 ternary-Huffman. Other values are Unsupported. |
| `quantizer_len, quantizer` | Image quantizer parameters below. |
| `block_control` | 0 ordinary, 1 exact (8-bit RGB/RGBA), 2 keep (all lossy channel layouts); other values Unsupported. Both 1 and 2 use a 4th DC control channel with unified polarity `0 = coded, 1 = bypass` (`Corrupt` otherwise). |
| `dc_storage` | 0 biased U16 or 1 I32, with existing precision admission. |
| `settings_len, settings` | Image delta, section 3. |
| `dc_span` | Positive uniform DC stripe span in AC stripes, section 5. |
| `bank_count, bank_ids` | Strictly increasing nonzero immutable bank IDs allowed by definitions in this payload. |
| `numeric_plane_count, numeric_planes` | Descriptors below, in role order. |
| `scoped_checks` | Optional final counted integrity suffix, section 6.1. |

The outer setup length is a uvarint byte count. Every inner length must fit
inside it; bytes after the optional integrity suffix are Corrupt. Unknown required fields/versions are
Unsupported, not guessed from remaining bytes. Unknown declared banks are
Unsupported before any pixels. A later definition may only name bank 0 or a
bank in this declaration; bank 0 means explicitly serialized unseeded tables.

`quantizer` contains `present`, `quant_scale:f32`, then present fields in bit
order: bit 0 matrix:uvarint (`0` XYB default or `1` QYbr default; `>= 2`
Unsupported), bit 1 three nonzero DC multipliers: 3 raw `u8` bytes (`1..=255`),
bit 2 floor:f32, bit 3 three channel multipliers:f32.
Bit 4 (`1 << 4`) carries explicit `QYbr` parameters (`g1, g2, k0, k2, alpha`: five
little-endian `f32`, 20 bytes) and is valid only for `coding == 2` (`QYbr`);
when bit 4 is clear on `QYbr`, the default sRGB/BT.709 parameter set applies.
Defaults, bounds, matrix code points and operation order follow
[the quantization rules](transforms.md#28-lossy-quantization-and-matrices-0-and-1).
Higher presence bits (bit 5 and up) are Unsupported.
Color scales are always derived from the color space and sample type. There is
no setup extension-record blob, packed seed field, global restart field,
separate AQ map, or AC-table blob in this setup.

#### Unified Lossy Color Space Matrix

Both lossy color spaces share the same DCT, quantization, superblock,
small-transform, entropy, and alpha pipeline; they differ only in the header
`coding` byte, default quantizer parameters, and the color-to-sample stage:

| Property | `Xyb` (`coding = 1`) | `QYbr` (`coding = 2`) |
|---|---|---|
| Domain | Linear-light cube-root opsin `(Y, X, B−Y)` | Quadratic CL opponent `(Y_cl, By, Rg)` |
| Admitted samples | `U8`, `U16`, `U32`, `F16`, `F32` (full & custom sig-bits) | `U8`, `U16`, `U32` (full & custom sig-bits) |
| Transfer requirement (integers) | Known CICP transfer (`tc` 1/4/5/6/8/13/14/15/16/18 or `ParametricCicp::Gamma`), `full_range = 1`, `MC = 0` | None on full-depth U8/U16; `full_range = 1, MC = 0` for U32 or custom `sig_bits` |
| Default wire matrix (bit 0 clear) | `0` (jpegli XYB, half-strength distance law) | `1` (chroma-capped jpegli distance law) |
| Default DC step codes (`dc / 64`) | `[48, 48, 48]` | `[32, 32, 32]` |
| Default channel multipliers | `[1.0, 1.15, 1.6]` | `[1.0, 1.4, 1.4]` |
| Fixed color scales (U8 / U16) | `[300, 2400, 300]` / same | `[1, 0.5389094, 0.5]` / `÷ 257` |
| Quantizer bit 4 (`1 << 4`) | Reserved (must be 0) | Explicit 20 B `QYbrParams` (omitted when `SRGB`) |
| Decoder transfer LUT RAM | `0 B` (`sRGB`/`Linear`), else `22.5 KiB` | `0 B` |
| Effort 9–10 AC trellis + DC RDO | Enabled | Enabled |
| Default `DecodeSpeed` tier | `Compact`, `Balanced`, `Fast` (+ float `Fastest`) | `Fastest` (unsigned integers) and `Auto` on unknown-transfer integers |

#### Color admission, XYB reconstruction, and transfer functions

**Color admission (checked during setup before decoding pixels; return `Corrupt` on violation):**
- **XYB (`coding == 1`)** admits `U8`, `U16`, `U32`, `F16`, and `F32`.
  - Float samples (`F16`, `F32`) output linear light directly with no transfer
    table and no CICP transfer restriction.
  - Packed unsigned integer XYB (`U8`, `U16`, `U32`, full or custom `sig_bits`)
    MUST declare a known CICP transfer (`tc ∈ {1, 4, 5, 6, 8, 13, 14, 15, 16, 18}`,
    or `tc == 2` with `ParametricCicp::custom_gamma`), **`full_range == 1`**,
    AND **`matrix_coefficients == 0`**. Any other range, matrix, or unknown
    transfer is `Corrupt`.
- **QYbr (`coding == 2`)** admits `U8`, `U16`, and `U32` only (`F16`/`F32` are
  `Corrupt`). No known CICP transfer is required.
- **Custom significant bits or `U32`** on EITHER `XYB` or `QYbr` require
  `full_range == 1` AND `matrix_coefficients == 0` (`Corrupt` otherwise).
- **Planar lossy subplanes** apply the above checks against the derived subplane
  synthetic CICP ([planes.md](planes.md#planar-images)).

**XYB transfer dispatch (unsigned integer XYB):**
- **`SrgbPower` (`0 B` table):** `tc == 13` (no `ParametricCicp::custom_gamma`),
  any `color_primaries` (including sRGB/BT.709, Display P3, BT.2020, Unspecified,
  or custom primaries). `Transfer::Srgb` **never** allocates a lookup table.
- **`Linear` (`0 B` table):** `tc == 8` (no `ParametricCicp::custom_gamma`).
- **Table-backed (`22.5 KiB` LUT):** `Bt709` (`tc ∈ {1, 6, 14, 15}`),
  `Gamma22` (`tc == 4`), `Gamma28` (`tc == 5`), `Pq` (`tc == 16`),
  `Hlg` (`tc == 18`), and `ParametricCicp::Gamma(g)` (`tc == 2`).

**Factored XYB opsin inverse (shared by `SrgbPower`, `Linear`, table-backed, `F16`, and `F32`):**
Use the following binary32 operations for each output pixel. Decimal constants
round to nearest binary32. Round each arithmetic operation to nearest-even
(including `sqrt`) with NO fused multiply-add contraction. `Y`, `X`, `Z` are
the reconstructed `Y`, `X`, `B−Y` planes in coded units, and `iy = 1/300`,
`ix = 1/2400`, `iz = 1/300` are their binary32 reciprocal scales (`1.0 / scale[c]`).

```text
cube(t) = (clamp(t, -64, 64) * clamp(t, -64, 64)) * clamp(t, -64, 64)
base = (Y * iy) + 0.1559542
x = X * ix
m = cube(base - x)
u = cube(base + x) - m
v = cube(base + (Z * iz)) - m
q = m - 0.0037930733
rg = q - (0.164623 * v)
r = rg + (11.031567 * u)
g = rg - (3.2541473 * u)
b = (q + (1.9459282 * v)) - (3.6588512 * u)
```

- **Float outputs (`F32`, `F16`):** do NOT clamp `(r, g, b)`. `F32` writes the
  raw binary32 bits little-endian; `F16` converts each component via
  round-to-nearest-even (`f32_to_f16_rne`: `exp == 0xFF` → `sign | 0x7C00 | (0x200 if man != 0 else 0)`;
  unbiased `e = exp - 127 + 15 >= 31` → `sign | 0x7C00`; `e < -10` → `sign`;
  `-10 <= e <= 0` → shift `(man | 0x80_0000)` right by `14 - e` with RNE;
  normal → `(e << 10) | (man >> 13)` with RNE on low 13 bits `man & 0x1FFF`).
- **`Linear` integer outputs (`tc == 8`):** clamp each `c` to `[0.0, 1.0]`.
  For full or custom `U8`/`U16` with channel maximum `max_c`, compute
  `rne_pos(clamp(c * max_c, 0.0, max_c))` where `rne_pos(v) = (v + 8388608.0) - 8388608.0`
  in binary32. For `U32`, compute `unit_to_u32(f64(c), max_c)` (clamp `unit` to
  `[0.0, 1.0]`, returning `0` on NaN; multiply `value = unit * f64(max_c)`,
  round to nearest `u32` ties-to-even).
- **`SrgbPower` (`tc == 13`):** for each component `c`, let `a = clamp(c, 0, 1)`:

For U8 samples (`u8_dsqrt_d4`), if `a < 0.0031308` the code value is
`a * 3294.6`. Otherwise, evaluate this degree-4 Estrin polynomial in
`t = sqrt(sqrt(a))` approximating `255 * (1.055 * a^(5/12) - 0.055)`:

```text
s = sqrt(a)
t = sqrt(s)
p01 = -16.476618 + (50.019123 * t)
p23 = 286.274 + (-85.544365 * t)
code = (p01 + (p23 * s)) + (20.736712 * a)
```

Round `code` with `rne_pos(clamp(code, 0.0, 255.0))` to `u8`.

For U16 samples (`u16_dsqrt_d6`), if `a < 0.0031308` the code value is
`a * 846712.2`. Otherwise, evaluate this degree-6 Estrin polynomial in
`t = sqrt(sqrt(a))` approximating `65535 * (1.055 * a^(5/12) - 0.055)`:

```text
s = sqrt(a)
t = sqrt(s)
p01 = -3902.434 + (9149.475 * t)
p23 = 89513.41 + (-55893.758 * t)
p45 = 43063.316 + (-20864.195 * t)
p03 = p01 + (p23 * s)
p46 = p45 + (4469.2793 * s)
code = p03 + (p46 * a)
```

Round `code` with `rne_pos(clamp(code, 0.0, 65535.0))` to `u16`.

For custom significant-bit U8/U16 and U32 samples using `SrgbPower`, evaluate
`u16_dsqrt_d6` without rounding or clamping `code` to an integer:
- For custom significant-bit U8/U16 with channel maximum `max_c`, compute the
  binary32 factor `f_c = f32(max_c) / 65535.0`, multiply `code * f_c` in
  binary32, clamp to `[0, f32(max_c)]`, and round once with `rne_pos`.
- For U32 with channel maximum `max_c`, widen `code` to binary64 and apply
  `unit_to_u32(f64(code) / 65535.0, max_c)`.

**Table-backed XYB transfers (`Bt709`, `Gamma22`, `Gamma28`, `Gamma(g)`, `Pq`, `Hlg`):**
Evaluate the linear-to-code OETF `encode(l)` in IEEE binary64 using the
deterministic `ln`/`exp`/`pow` program of [transforms.md](transforms.md#281-matrix-0-and-matrix-1-deterministic-distance-dependent-tables)
and IEEE binary64 `sqrt`, clamping `l` to `[0.0, linear_max]` first and
clamping the output to `[0.0, 1.0]`:

| Transfer | `linear_max` | `encode(l)` in IEEE `f64` (`l` clamped to `[0, linear_max]`) |
|---|---|---|
| `Bt709` (`tc` 1/6/14/15) | `1.0` | `4.5 * l` if `l < 0.018053968510807`, else `1.09929682680944 * pow(l, 0.45) - (1.09929682680944 - 1.0)` |
| `Gamma22` (`tc` 4) | `1.0` | `pow(l, 1.0 / 2.2)` |
| `Gamma28` (`tc` 5) | `1.0` | `pow(l, 1.0 / 2.8)` |
| `Gamma(g)` (`tc` 2 + param) | `1.0` | `pow(l, 1.0 / f64(g))` |
| `Pq` (`tc` 16) | `49.25` | `y = l * (10000.0 / 49.25) / 10000.0`; if `y <= 0` return `pow(c1, m2)`, else `yp = pow(y, m1)`, `pow((c1 + c2*yp) / (1.0 + c3*yp), m2)` with `m1 = 0.1593017578125`, `m2 = 78.84375`, `c1 = 0.8359375`, `c2 = 18.8515625`, `c3 = 18.6875` |
| `Hlg` (`tc` 18) | `3.78125` | `e = l / 3.78125`; if `e <= 1.0 / 12.0` return `sqrt(3.0 * e)`, else `0.17883277 * ln(12.0 * e - 0.28466892) + 0.55991073` |

Notice `49.25` (PQ) and `3.78125` (HLG) are fixed codec constants independent
of display metadata (`dWHI`/`mDCv`/`cLLI`).

*Normative 5,633-entry lookup table:* For `i = 0..=5632` (`TABLE_BASE = (127 - 38) << 7 = 11392`,
`TABLE_N = 44 << 7 = 5632`), let `x = f32::from_bits(((TABLE_BASE + i) as u32) << 16) as f64`.
For `i == 0` on pure-gamma transfers (`Gamma22`, `Gamma28`, `Gamma(g)`), force
`table[0] = 0.0f32`; otherwise `table[i] = (encode(x) * 65535.0) as f32`. The
XXH3-128 hashes of the PQ and HLG tables are pinned in [bundle.md](bundle.md).

*Normative lookup & quantization:* For linear binary32 component `l`:
```text
b    = clamp(l, 0.0, f32(linear_max)).to_bits() as i32
idx  = clamp((b >> 16) - 11392, 0, 5631)
frac = f32(b & 0xFFFF) * (1.0 / 65536.0)
u16f = table[idx] + (table[idx + 1] - table[idx]) * frac    // binary32, no FMA
```
- Full `U16`: `rne_pos(clamp(u16f, 0.0, 65535.0)) as u16`.
- `U8` (or custom `sig_bits` `U8`/`U16` with channel max `max_c`):
  `rne_pos(clamp(u16f * (f32(max_c) / 65535.0), 0.0, f32(max_c)))`.
- `U32`: `unit_to_u32(f64(u16f) / 65535.0, max_c)`.

**Gray & Alpha packing (both XYB and QYbr):** Every lossy image (including
`Gray` and `GrayAlpha`) reconstructs all three `(R, G, B)` components at the
target sample type. `Gray` and `GrayAlpha` select the **green (`G`, index 1)**
component and discard `R` and `B`. If the header layout includes alpha
(`GrayAlpha` or `RGBA`), interleave the separately decoded lossless alpha
sample after the color sample(s) verbatim.

#### `QYbr` quadratic constant-luminance opponent color (`coding == 2`)

`coding == 2` selects `QYbr`, valid for unsigned integer samples (U8, U16, or
U32) across any CICP primaries, transfer characteristics, and `ParametricCicp`
declarations, including planar `HEADER_PLANAR` images; float samples (`F16`,
`F32`) are Corrupt.

Defaults when their quantizer presence bits are clear:

| Parameter | Default for `QYbr` |
|---|---|
| Base matrix (bit 0) | Matrix 1 (core, no extra feature bit) |
| DC step multipliers (bit 1) | `[32, 32, 32]` (`dc / 64 = 0.5` on all planes) |
| Quantizer floor (bit 2) | `1.0` |
| Channel multipliers (bit 3) | `[1.0, 1.4, 1.4]` |
| `QYbrParams` (bit 4) | `SRGB`: `g1 = 0.22914636`, `g2 = 0.07781849`, `k0 = 0.447567`, `k2 = 0.265320`, `alpha = 0.9` |

Color scales are fixed by sample type: U8 / U32 use `[1.0, 0.5389094, 0.5]`;
U16 uses `[1.0 / 257.0, 0.5389094 / 257.0, 0.5 / 257.0]`.

When quantizer bit 4 is set on `QYbr`, read five little-endian binary32 floats
`(g1, g2, k0, k2, alpha)` in order. Reject non-finite values or values outside
`g1, g2 in [0, 1]`, `k0, k2 in [0, 4]`, `alpha in [0, 2]` as Corrupt. Setting
bit 4 on any coding other than `QYbr` is Corrupt. Encoders derive `(g1, g2)`
from the declared primaries (including `ParametricCicp` custom primaries) and
`(k0, k2, alpha)` analytically via 27-point RGB-cube least squares for custom
`ParametricCicp` gamma or `tc = 5` (Gamma 2.8) when not using a preset.

For each reconstructed pixel `(p0, p1, p2)` with reciprocal plane scales
`(i0, i1, i2)` and `full = 255.0` (U8 and U32) or `65535.0` (U16), evaluate the
following non-FMA IEEE binary32 graph (nearest-even rounding, no contraction):

```text
s_cl  = clamp(p0 * i0, 0, full * 1.2)
by    = clamp(p1 * i1, -full * 2.0, full * 2.0)
rg    = clamp(p2 * i2, -full * 2.0, full * 2.0)
q     = (k0 / full) * (rg * rg) + (k2 / full) * (by * by)
s_gam = s_cl - q * (1.0 - (alpha / full) * s_cl)
g_raw = (s_gam - g1 * rg) - g2 * by
b     = clamp(s_gam + by, 0, full)
g     = clamp(g_raw, 0, full)
r     = clamp(g_raw + rg, 0, full)
```

For full-precision U8 and U16, round `(r, g, b)` to nearest-even and saturate
to `0..=255` or `0..=65535`. For custom significant-bit U8/U16, scale each
unrounded component by `max_c / full`, clamp to `[0, max_c]`, and round once
with `rne_pos`. For U32, divide by `255.0` in binary64 and round once to the
declared U32 channel maximum (ties to even). The normative source file is
`imij/src/lossy/qybr.rs` in the [normative bundle](bundle.md).

Exact blocks and alpha retain their existing reconstruction. Checks over
decoded pixels use the selected reconstruction.

**Numeric plane descriptors & synthetic `ImageInfo`:**
Plane roles are `0 DC`, `1 AC`, `2 alpha`, `3 exact`. Setup lists numeric
descriptors in strictly increasing role order (`0`, optional `2` when the image
has alpha, optional `3` when `block_control == 1`). Each descriptor contains
`role: uvarint`, `lanes: uvarint` (`1..=16`; note `lanes` is a varint here,
unlike the `u8` in a standalone numeric head), plus for `role == 3` (`exact`)
positive `packed_block_width: uvarint` and `exact_rows: uvarint` (a positive
multiple of 8). Their synthetic `ImageInfo` for decoding numeric definitions
(record 63) and units is:

| Role | Dimensions | Channels | Sample type | Notes |
|---|---|---|---|---|
| `0 DC` | `ceil(w/8) × ceil(h/8)` (per unit: clipped tile-local `dc_span` block rows × group block cols) | `RGB` (`block_control == 0`) or `RGBA` (`block_control ∈ {1, 2}`) | `U16` (`dc_storage == 0`) or `I32` (`dc_storage == 1`) | Numeric coding uses RGB(A) slot order `[G, R, B (, control)]`, then channel reconstruction writes native RGB(A) order `[ch0, ch1, ch2 (, control)]` which feeds natural coefficient planes `[plane 0 (Y), plane 1 (X or Cb), plane 2 (B−Y or Cr)]`. For `U16`, subtract `32768` from the 3 color channels only (NOT from the 4th control channel). Clamp all 3 color DCs to `[-2^22, 2^22]`. Read the 4th control channel unmodified (`0 = coded`, `1 = bypass`; any other value is `Corrupt`). |
| `2 alpha` | Same `w × h` as image (per unit: clipped AC group pixel rect) | `Gray` | Source `sample` | Inherits source last-channel `sig_bits`. |
| `3 exact` | Per tile: `(8 * packed_block_width) × (8 * ceil(sum(counts) / packed_block_width))` | `RGB` | `U8` | Per-group block counts come from `TILE_BEGIN` (kind 65); packed stripes have height `exact_rows` (clipped at bottom of tile's packed image). Shared within the tile only. |

No nested full-image header follows these declarations. Numeric model
definitions (record 63) carry maps and tables without repeating geometry.

## 3. One settings grammar

`settings` contains the image `delta`. A delta is a field mask (bits `0..=1`;
higher bits are `Unsupported`) followed by fields in bit order:

| Bit | Field | Representation |
|---|---|---|
| 0 | Partition | [2×2-parent pattern](transforms.md#292-the-partition-map), 0..7. |
| 1 | Plane plans | A 12-bit edit mask, then one plan per set bit, parent-major then color-plane order. |

The built-in state is partition 0 and twelve plane plans 0. Absent fields
inherit. Plane-plan edits affect only their named positions. Plane plans are:

- 0: the ordinary full-resolution 8×8 path.
- 1: the [four 4×4 transforms](transforms.md#211-small-transforms-feature-small_transforms).

Unrecognized plan codes (`>= 2`) are Unsupported. Existing capability
requirements still apply. A merged parent must have plan 0 on its affected
color planes; merging missing edge parents, or selecting an incompatible plan,
is Corrupt. Plane plans for absent edge parents create no samples; only present
parents are reconstructed.

An AC unit's `settings` is empty to inherit the image throughout. The
nonempty forms are:

```
sparse  = group_selection, override_count, overrides...
range   = 3, group_selection, partition_byte_count, partition_bytes,
          override_count, overrides...
joint   = 4, joint_range_bytes
override = position_gap, cell_selection
```

A selection is 0 inherit or 1 inline delta (`>= 2` is Unsupported).
Markers 3 and 4 are single bytes and occur only at the beginning of
their respective forms. Counts and positions are varints. Read positions in raster order. Start `next` at zero. For each override,
compute `position = next + position_gap` using checked arithmetic.
Reject a position outside the group. Apply the override at that position
and set `next = position + 1`. For example, gaps 2, 0 and 3 select cells
2, 3 and 7.

After resolving the group selection, the range form replaces its
partition field with the decoded partition at each transform cell. Any sparse
override then applies to that cell's state. Plane plans inherit from the group
and can still be overridden. Every transform cell resolves independently. Each
**transform cell** covers 16×16 pixels. A spatial tile is the larger disk
layout unit of section 5.1. These forms are the V4 partition and plane-plan
prefixes.

The range form uses the probability model, raster traversal, symbols,
neighbor classes and range arithmetic of the [partition map](transforms.md#292-the-partition-map). The coder and all contexts
start fresh for each AC group. An odd bottom-right singleton cell has
partition zero and consumes no bits. Every coded symbol must fit its cell's
available parents before sparse overrides. The range form requires
`Superblocks` and at least one nonzero map symbol.

The map uses strict termination. The encoder emits the lower endpoint of the
final interval with the existing five-byte carry flush, discards the leading
carry byte, and retains all remaining bytes including terminal zero bytes.
The decoder takes four initial bytes and one additional byte per
renormalization. It must consume exactly `partition_byte_count` bytes and
finish with `code = 0`. Missing bytes, unread bytes, an invalid symbol, or a
nonzero final code are Corrupt. The length must be between 4 and
`4 * cell_count + 4` inclusive. Range state never crosses an AC group
boundary. Group and spatial-tile index entries and publication order follow
the existing framing.

Exact and keep decisions are evaluated first; settings never turn bypassed
parents into transformed parents.

Examples, bytes excluding the enclosing length:

```
image settings: 01 01     # image delta mask=1, partition=16×16
uniform AC unit: 00       # settings_len=0; no tile selectors

range body:     03 00 04 7f ff f8 00 00
                # inherit group, one fully present cell with partition 1,
                # no sparse overrides (uniform would be smaller here)
```

### 3.1 Joint partition and 4×4 range form

The joint form requires the built-in image defaults and the SmallTransforms
capability. Each group starts a new range stream. Bits use the same 32-bit
range, 12-bit probabilities, adaptation by 1/32 and byte renormalization as
the partition range form. Every probability starts at 2048.

1. Read one bit with a fresh probability. A zero gives partition 0 for
   every cell. A one requires Superblocks and codes the partition symbols
   with the same model and cell raster traversal as the partition range
   form. At least one cell must then be merged. Every footprint must fit
   inside the group.
2. Continue the same range stream over present unmerged 8×8 parents in
   parent raster order. Read a bit under one of four probabilities indexed
   by `2 * (left_mask != 0) + (upper_mask != 0)`. Zero gives mask 0.
   Outside the group and in merged parents, neighboring masks are zero.
3. For a nonzero mask, read flags in color-plane order. The plane probability
   index is `8 * plane + 4 * left_flag + 2 * upper_flag + luma_flag`.
   The luma term is zero for plane 0 and otherwise this parent's plane 0
   flag. If the first two flags are zero, infer one for plane 2 and
   consume no bit for it. Each set flag gives plane plan 1. Other
   present planes use plan 0.

At least one plane flag must be set. The joint form has no group delta,
override list or nested stream length. Its one range endpoint consumes exactly the bytes after
marker 4 and leaves a zero decoder remainder. The stream has at least four
bytes and at most `4 * (cells + parents) + 5` bytes, using the whole group
geometry. Readers validate the map before delivering resolved settings.
Group and tile boundaries, model references and coefficient syntax follow
the same rules for all settings forms.

A one-parent group with an ordinary partition and only plane 0 using four
4×4 transforms has settings bytes `04 5f ff f8 00`.

### Uniform AC scaling (encoder guidance)

For an image-wide factor `a`, multiply each channel multiplier by `a` and
divide its DC multiplier by `a`. Admit the request only when the compensated
DC codes are exact integers 1..255, all existing step bounds hold, DC step
bits are unchanged and every AC step equals the original multiplied by `a`
in the specified f32 order. Refuse unrepresentable compensation; do not clamp
or round it. V4 stores the resulting ordinary quantizer values, not `a`.
