# Lossy setup and settings

[Format guide](../../SPEC.md)

### 2.2 Lossy setup

The lossy setup contains this sequence:

| Field | Meaning |
|---|---|
| `ac_rows` | Positive AC stripe height, in 8×8 parent rows. |
| `group_cols` | Zero for full width, otherwise a positive multiple of 8 below image width. |
| `tile_cols, tile_rows, tile_order` | Positive spatial tile dimensions in coding-group columns and AC stripes; order 0 tile-raster or 1 compact Morton, section 5.1. Edge tiles are clipped. |
| `object_integrity` | 0 absent, 1 XXH3-128 per encoded object, or 2 per object plus aggregate spatial-tile digest, section 6.1. Unknown modes are Unsupported before pixels. |
| `ac_coder` | 0 run-level ANS or 3 split-Huffman. Other values are Unsupported. |
| `quantizer_len, quantizer` | Image quantizer parameters below. |
| `block_control` | 0 ordinary, 1 AQ, 2 exact (8-bit RGB/RGBA), 3 keep (all lossy channel layouts), 4 AQ+keep (all lossy channel layouts); other values Unsupported. |
| `dc_storage` | 0 biased U16 or 1 I32, with existing precision admission. |
| `settings_len, settings` | Image delta and reusable settings sets, section 3. |
| `coverage_len, coverage` | Complete DC coverage declaration, section 5. |
| `bank_count, bank_ids` | Strictly increasing nonzero immutable bank IDs allowed by definitions in this payload. |
| `numeric_plane_count, numeric_planes` | Descriptors below, in role order. |
| `records_len, records` | Sorted extension records. Use only the meanings defined for this setup. |
| `scoped_checks` | Optional final counted integrity suffix, section 6.2. |

The outer setup length is a uvarint byte count. Every inner length must fit
inside it; bytes after the optional integrity suffix are Corrupt. Unknown required fields/versions are
Unsupported, not guessed from remaining bytes. Unknown declared banks are
Unsupported before any pixels. A later definition may only name bank 0 or a
bank in this declaration; bank 0 means explicitly serialized unseeded tables.

`quantizer` contains `present`, `quant_scale:f32`, then present fields in bit
order: bit 0 matrix:uvarint, bit 1 three nonzero DC multipliers:uvarint,
bit 2 floor:f32, bit 3 three color scales:f32, bit 4 three channel multipliers:f32.
Bit 5 carries explicit `QYbr` parameters (`g1, g2, k0, k2, alpha`: five
little-endian `f32`, 20 bytes) and is valid only for `coding == 2` (`QYbr`);
when bit 5 is clear on `QYbr`, the default sRGB/BT.709 parameter set applies.
Defaults, bounds, matrix code points and operation order follow [the quantization rules](transforms.md#28-lossy-quantization-and-matrix-5)
and [LOSSY.md](../LOSSY.md). DC multipliers remain 1..255. Higher presence
bits (bit 6 and up) are Unsupported. Extension record 13 retains explicit
tables; records 15 (`recon_bias`) and 17 (`color_transform`) are retired
pre-freeze and fail closed with `Unsupported`. There is no packed
seed field, global restart field or AC-table blob in this setup.

#### Unified Lossy Color Space Matrix

Both lossy color spaces share the same DCT, quantization, superblock,
small-transform, entropy, and alpha pipeline; they differ only in the header
`coding` byte, default quantizer parameters, and the color-to-sample stage:

| Property | `Xyb` (`coding = 1`) | `QYbr` (`coding = 2`) |
|---|---|---|
| Domain | Linear-light cube-root opsin `(Y, X, B−Y)` | Quadratic CL opponent `(Y_cl, By, Rg)` |
| Admitted samples | `U8`, `U16`, `U32`, `F16`, `F32` (full & custom sig-bits) | `U8`, `U16`, `U32` (full & custom sig-bits) |
| Transfer requirement (integers) | Known CICP transfer (`tc` 1/4/5/6/8/13/14/15/16/18 or `ParametricCicp::Gamma`) | None (works on code values for any CICP / `UNSPECIFIED`) |
| Default wire matrix (bit 0 clear) | `2` (jpegli XYB) | `6` (chroma-capped jpegli distance law) |
| Default DC step codes (`dc / 64`) | `[48, 48, 48]` | `[32, 32, 32]` |
| Default channel multipliers | `[1.0, 1.0, 1.4]` (`[1, 1, 1]` on matrix `1`) | `[1.0, 1.4, 1.4]` |
| Default color scales (U8 / U16) | `[300, 2400, 300]` / same | `[1, 0.5389094, 0.5]` / `÷ 257` |
| Quantizer bit 5 (`1 << 5`) | Reserved (must be 0) | Explicit 20 B `QYbrParams` (omitted when `SRGB`) |
| Decoder transfer LUT RAM | `0 B` (`sRGB`/`Linear`), else `22.5 KiB` | `0 B` |
| Effort 9–10 AC trellis + DC RDO | Enabled | Enabled |
| Default `DecodeSpeed` tier | `Compact`, `Balanced`, `Fast` (+ float `Fastest`) | `Fastest` (unsigned integers) and `Auto` on unknown-transfer integers |

#### sRGB XYB power reconstruction

For XYB (`coding == 1`) with unsigned integer samples (U8, U16, or U32, full or
custom significant bits), decoders require a known CICP transfer (unknown
transfer is Corrupt; `Auto` encoders select `QYbr` instead, and explicit `Xyb`
returns `Unsupported`):
- Full-range RGB sRGB transfer (`transfer_characteristics == 13`,
  `matrix_coefficients == 0`, `full_range == 1`, any `color_primaries`
  including sRGB/BT.709, Display P3, BT.2020, Unspecified, or
  `ParametricCicp` custom primaries with no custom gamma override) **unconditionally**
  uses the table-free `SrgbPower` reconstruction below (`0 B` transfer table).
- Linear-light (`transfer_characteristics == 8`) uses the direct table-free
  linear inverse (`0 B` transfer table).
- BT.709 (`tc = 1/6/14/15`), Gamma 2.2 (`tc = 4`), Gamma 2.8 (`tc = 5`),
  PQ (`tc = 16`), HLG (`tc = 18`), `ParametricCicp::Gamma` (`tc = 2`), and
  limited-range or non-identity-matrix sRGB use the `Transfer` table in
  `imij/src/lossy/transfer.rs` (`22.5 KiB`).

For `SrgbPower`, use the following binary32 operations for each output pixel.
Decimal constants round to binary32. Round each arithmetic operation to
nearest-even, including square root, and do not contract multiply and add.
`Y`, `X`, `Z` are the reconstructed Y, X, B−Y planes in coded units.
`iy`, `ix`, `iz` are their reciprocal scales.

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

For each linear component `c`, let `a = clamp(c, 0, 1)`.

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

Round `code` to nearest-even and saturate to 0 through 255.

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

Round `code` to nearest-even and saturate to 0 through 65535.

For custom significant-bit U8/U16 and U32 samples using `SrgbPower`, evaluate
`u16_dsqrt_d6` without rounding or clamping `code` to an integer.
- For custom significant-bit U8/U16 with channel maximum `max_c`, compute the
  binary32 factor `f_c = f32(max_c) / 65535.0`, multiply `code * f_c` in
  binary32, clamp to `[0, f32(max_c)]`, and round once with `rne_pos`.
- For U32 with channel maximum `max_c`, widen `code` to binary64, compute
  `u = clamp(f64(code) / 65535.0, 0.0, 1.0)`, multiply by `f64(max_c)`, and
  round once half-to-even (`unit_to_u32`). The normative source file is
  `imij/src/lossy/xyb_power.rs` in the [normative bundle](bundle.md).

#### `QYbr` quadratic constant-luminance opponent color (`coding == 2`)

`coding == 2` selects `QYbr`, valid for unsigned integer samples (U8, U16, or
U32) across any CICP primaries, transfer characteristics, and `ParametricCicp`
declarations; float samples (`F16`, `F32`) and `HEADER_PLANAR` are Corrupt.

Defaults when their quantizer presence bits are clear:

| Parameter | Default for `QYbr` |
|---|---|
| Base matrix (bit 0) | Matrix 6 (requires feature `dequant_presets`) |
| DC step multipliers (bit 1) | `[32, 32, 32]` (`dc / 64 = 0.5` on all planes) |
| Quantizer floor (bit 2) | `1.0` |
| Color scales (bit 3) | U8 / U32: `[1.0, 0.5389094, 0.5]`; U16: `[1.0 / 257.0, 0.5389094 / 257.0, 0.5 / 257.0]` |
| Channel multipliers (bit 4) | `[1.0, 1.4, 1.4]` |
| `QYbrParams` (bit 5) | `SRGB`: `g1 = 0.22914636`, `g2 = 0.07781849`, `k0 = 0.447567`, `k2 = 0.265320`, `alpha = 0.9` |

When quantizer bit 5 is set on `QYbr`, read five little-endian binary32 floats
`(g1, g2, k0, k2, alpha)` in order. Reject non-finite values or values outside
`g1, g2 in [0, 1]`, `k0, k2 in [0, 4]`, `alpha in [0, 2]` as Corrupt. Setting
bit 5 on any coding other than `QYbr` is Corrupt. Encoders derive `(g1, g2)`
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

Plane roles are 0 DC, 1 AC, 2 alpha, 3 exact. Numeric descriptors exist for DC,
for alpha when the image has alpha, and for exact when selected. Each contains
`role, lanes`, with lanes 1..16; its sample/channel interpretation is derived
from the image and block-control declaration. DC has three color channels plus
the existing control channel when required. Alpha retains source sample bits.
The exact descriptor additionally contains positive `packed_block_width` and
`exact_rows`, with `exact_rows` a multiple of eight pixels. Per-group block
counts occur in each spatial tile's begin declaration; each packed stripe has
its own framed unit and optional directory entry.
Packing is shared within that tile, not across tiles. No nested full-image
header follows these declarations.

This setup has no nested DC stripe height, DC column width or repeated image
dimensions. Numeric model definitions contain interpretation and probabilities,
not another geometry declaration. Alpha rectangles follow AC units; exact
rectangles follow their tile's packing declaration; DC rectangles follow coverage.

## 3. One settings grammar

`settings` contains `set_count`, sorted pairs `(nonzero set_id, delta)`, then
the image `delta`. A delta is a field mask followed by fields in bit order:

| Bit | Field | Representation |
|---|---|---|
| 0 | Partition | [2×2-parent pattern](transforms.md#292-the-partition-map), 0..7. |
| 1 | Plane plans | A 12-bit edit mask, then one plan per set bit, parent-major then color-plane order. |
| 2 | AC multiplier | 0 ordinary numeric AQ, 1..255 an explicit a/64, or 256 followed by four parent codes 0..255. |

The built-in state is partition 0, twelve plane plans 0, and AC multiplier 0.
Absent fields inherit. Plane-plan edits affect only their named positions.
Sets contain deltas, never references to other sets. No recursive resolution
exists. Plane plans are:

- 0: the existing ordinary full-resolution 8×8 path.
- 1: the [four 4×4 transforms](transforms.md#211-small-transforms-feature-small_transforms).
- `2 + layout`: the existing channel-layout algorithm and byte code from
  [subblock.rs](../../imij/src/lossy/subblock.rs). The valid layout bytes are 0..11,
  except 8: full 8×8 is represented only by plan 0. The arithmetic and
  coefficient arrangement of the selected path remain distinct and unchanged.

Unrecognized plan codes are Unsupported. Existing capability requirements
still apply. A merged parent must have plan 0 on its affected color planes;
merging missing edge parents, or selecting an incompatible plan, is Corrupt.
Plane plans for absent edge parents create no samples; only present parents
are reconstructed. No new transform, sampling scheme or rounding rule is introduced.

An AC unit's `settings` is empty to inherit the image throughout. The
nonempty forms are:

```
sparse  = group_selection, override_count, overrides...
range   = 3, group_selection, partition_byte_count, partition_bytes,
          override_count, overrides...
joint   = 4, joint_range_bytes
override = position_gap, cell_selection
```

A selection is 0 inherit, 1 inline delta, or 2 followed by a defined set ID.
Markers 3 and 4 are single bytes and occur only at the beginning of
their respective forms. Counts and positions are varints. Read positions in raster order. Start `next` at zero. For each override,
compute `position = next + position_gap` using checked arithmetic.
Reject a position outside the group. Apply the override at that position
and set `next = position + 1`. For example, gaps 2, 0 and 3 select cells
2, 3 and 7.

After resolving the group selection, the range form replaces its
partition field with the decoded partition at each transform cell. Any sparse
override then applies to that cell's state. Plane plans and AC scales inherit
from the group and can still be overridden. Every transform cell resolves
independently. Each **transform cell** covers 16×16 pixels. A spatial tile is the larger disk
layout unit of section 5.1. These forms are the V4 partition and plane-plan prefixes.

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

For a transformed parent, AC code 0 restores ordinary numeric AQ, or 64 when
AQ is absent. A positive code replaces that multiplier. It does not multiply
an already applied AQ value. Exact and keep decisions are evaluated first;
settings never turn bypassed parents into transformed parents. DC steps stay
unchanged. The a/64 multiply uses the existing operation order.

Examples, bytes excluding the enclosing length:

```
image settings: 00 01 01   # no sets; image delta mask=1, partition=16×16
uniform AC unit: 00       # settings_len=0; no tile selectors

group settings: 01 04 20 00
                │  │  │  └─ zero tile overrides
                │  │  └──── AC code 32 = 0.5
                │  └─────── delta mask bit 2
                └────────── inline group delta
AC prefix:      04 01 04 20 00  # settings_len=4, then those settings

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

At least one plane flag must be set. AC multipliers inherit numeric AQ
throughout. The joint form has no group delta, override list or nested
stream length. Its one range endpoint consumes exactly the bytes after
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

For group settings, apply the multiplier in `a/64` order to the resolved
image quantizer. Folding it into the image multiplier can change rounding.
An omitted field inherits the image setting. Codes 16, 32 and 128 mean
0.25, 0.5 and 2 respectively. Never approximate 4 by 255/64.
