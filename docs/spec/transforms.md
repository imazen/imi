# Transform arithmetic

[Format guide](../../SPEC.md)

### 2.8 Lossy quantization and Matrix 5

V4 lossy payload setup, settings inheritance, model definitions, and unit
framing are specified in [SPEC_V4 §§2.2–6](settings.md#22-lossy-setup).
The shared lossy semantics below apply to V4 lossy payloads:

- **Entropy modes:** `0` = run-level, `3` = split-Huffman (`1` and `2` are retired/Unsupported).
- **Base matrices:** `0` = Annex K, `1`/`2` = jpegli XYB, `3`/`4`/`5`/`6` = presets (`dequant_presets`; `5` is §2.8.1 and `6` is §2.8.2 below), `63` = explicit tables (`explicit_tables`).
- **AQ block codes:** the fourth raw DC-image sample, without the DC offset, clamped to `0..255` before computing `a/64`. It multiplies AC dequantization steps (`1..63`), not the DC step.
- **DC value clamping:** a block's DC value (`u16 - 32768`, or `i32` for 32-bit DC) is clamped to `[-2^22, 2^22]` before dequantization in 8x8 and merged blocks alike.

#### 2.8.1 Matrix 5: jpegli's distance-dependent tables

Matrix id 5 (feature `dequant_presets`) computes its base tables from the
file's own `quant_scale`, following jpegli's nonlinear distance law
([jpegli](https://github.com/google/jpegli); the constants are jpegli's
`kBaseQuantMatrixYCbCr` and `kFrequencyExponent`, the same values as
zenjpeg's `BASE_QUANT_MATRIX_YCBCR` and `FREQUENCY_EXPONENT`). Every
implementation must produce the same f32 values; this section fixes the
constants and the operation order.

All arithmetic is IEEE: f32 operations and f64 operations each rounded to
nearest, ties to even, one operation at a time in the order written (no
fused multiply-add, no reassociation). `B_c[i]`, `F` and `e[i]` are the f32
values nearest the decimals listed below (`F = 8.6983005` is `0x410B2C3D`,
`e = 0.51` is `0x3F028F5C`). With `s` the file's `quant_scale` (f32), the
channel's base table `t_c` (raster order) is:

```
d = max(5 * s, 0.1)            f32 multiply; 0.1 is the f32 0x3DCCCCCD
t_c[0] = 16 (Y) or 17 (Cb, Cr) Annex K's DC entry
for i in 1..=63:
  b = B_c[i] * F               f32 multiply
  r = dts(d, i)                f32 (below)
  q = r / d                    f32 divide (exactly 1 when d < 1.5)
  t_c[i] = b * q               f32 multiply
```

and the distance-to-scale `dts` of raster frequency `i` is, with `D` the
f32 `d` and `E` the f32 `e[i]` both widened exactly to f64:

```
dts(d, i) = d                                when D < 1.5
          = f32(max(0.5 * D, P1 * P2))       otherwise, where
            P1 = pow(1.5, 1 - E)             f64 (1 - E an f64 subtract)
            P2 = pow(D, E)                   f64
            0.5 * D and P1 * P2 are f64 multiplies, max an f64 max,
            f32(x) the one rounding to f32
```

Grouping matters: `(b * r) / d` is a different f32 program and gives other
bits (vectors below). At scale 0.2, `t_c` is jpegli's table at distance 1.0.

The steps then follow 2.8, in f32: `step_c[i] = max(t_c[i] * s, floor) *
mul_c` (multiply, max, multiply), with `step_c[0]` then multiplied by
`dc_c / 64` (an exact f32 quotient) and floored at 1/64. The step bound of
2.8 applies; with `mul` 2 the chroma steps exceed 65536 at `s >= 32.78`
(quality at or below 1.52), where the reference encoder writes Annex K
(matrix 0) instead.

`ln`, `exp` and `pow` are pure f64 arithmetic (no platform libm), each
operation rounded as above; `ln2` is the f64 `0x3FE62E42FEFA39EF` and
`sqrt(2)` the f64 `0x3FF6A09E667F3BCD`. `pow(x, y) = exp(y * ln(x))` for
`x > 0`.

- `ln(x)`, `x > 0`: normalize `x = m * 2^e` with `m` in `[1, 2)` (its f64
  exponent and mantissa fields; a subnormal input is first multiplied by
  2^54, and `54 * ln2` subtracted from its `ln`); if `m > sqrt(2)` then
  `m = m * 0.5`, `e = e + 1`. With `t = (m - 1) / (m + 1)` and `t2 = t * t`,
  evaluate `s = 1 / 25`; `s = s * t2 + 1 / k` for `k = 23, 21, ..., 3`
  (`1 / k` an f64 divide); then `ln(x) = e * ln2 + (2 * t) * (s * t2 + 1)`.
- `exp(x)`: for `x < -700` return 0, for `x > 700` return infinity; else
  with `kf = x / ln2`, `k = trunc(kf + 0.5)` when `kf >= 0`, else
  `trunc(kf - 0.5)` (the f64 add rounds first), and `r = x - k * ln2`;
  evaluate `s = 1`; `s = 1 + (s * r) / n` for `n = 20, 19, ..., 1`; then
  `exp(x) = s * 2^k` (`2^k` exact: the f64 with exponent field `k + 1023`).

Base tables `B_c` (raster order; Y, Cb, Cr):

```
1.239_740_9, 1.722_711_5, 2.921_216_7, 2.812_737_4, 3.339_819_7, 3.463_603_8, 3.840_915_2, 3.869_56,
1.722_711_5, 2.092_889_4, 2.845_676, 2.704_506_8, 3.440_767_4, 3.166_232_4, 4.025_208_7, 4.035_324_5,
2.921_216_7, 2.845_676, 2.958_740_4, 3.386_295, 3.619_523_8, 3.904_628, 3.757_835_8, 4.237_447_5,
2.812_737_4, 2.704_506_8, 3.386_295, 3.380_058_8, 4.167_986_7, 4.805_510_6, 4.784_259, 4.605_934,
3.339_819_7, 3.440_767_4, 3.619_523_8, 4.167_986_7, 4.579_851_3, 4.923_237, 5.574_107, 5.485_333_4,
3.463_603_8, 3.166_232_4, 3.904_628, 4.805_510_6, 4.923_237, 5.439_36, 5.093_895_7, 6.087_225_4,
3.840_915_2, 4.025_208_7, 3.757_835_8, 4.784_259, 5.574_107, 5.093_895_7, 5.438_461, 5.403_736,
3.869_56, 4.035_324_5, 4.237_447_5, 4.605_934, 5.485_333_4, 6.087_225_4, 5.403_736, 4.377_871,
2.823_619_8, 6.495_639_4, 9.310_489, 10.647_479, 11.074_191, 17.146_39, 18.463_982, 29.087_002,
6.495_639_4, 8.890_104, 8.976_895_8, 13.666_27, 16.547_072, 16.638_714, 26.778_397, 21.330_343,
9.310_489, 8.976_895_8, 11.087_377, 18.205_482, 19.752_482, 23.985_66, 102.645_74, 24.450_989,
10.647_479, 13.666_27, 18.205_482, 18.628_012, 16.042_51, 25.049_183, 25.017_14, 35.797_89,
11.074_191, 16.547_072, 19.752_482, 16.042_51, 19.373_483, 14.677_53, 19.946_96, 51.094_112,
17.146_39, 16.638_714, 23.985_66, 25.049_183, 14.677_53, 31.320_412, 46.357_234, 67.481_11,
18.463_982, 26.778_397, 102.645_74, 25.017_14, 19.946_96, 46.357_234, 61.315_765, 88.346_65,
29.087_002, 21.330_343, 24.450_989, 35.797_89, 51.094_112, 67.481_11, 88.346_65, 112.160_99,
2.921_725_5, 4.497_681, 7.356_344_5, 6.583_891_5, 8.535_608_7, 8.799_434_4, 9.188_341_5, 9.482_7,
4.497_681, 6.309_548_9, 7.024_609, 7.156_445_3, 8.049_059_2, 7.012_429, 6.711_923_2, 8.380_308,
7.356_344_5, 7.024_609, 6.892_101_2, 6.882_82, 8.782_226, 6.877_475, 7.885_817_6, 8.679_09,
6.583_891_5, 7.156_445_3, 6.882_82, 7.003_073, 7.722_346_5, 7.955_425_7, 7.473_411, 8.362_933,
8.535_608_7, 8.049_059_2, 8.782_226, 7.722_346_5, 6.778_005_9, 9.484_922_7, 9.043_702_7, 8.053_178_2,
8.799_434_4, 7.012_429, 6.877_475, 7.955_425_7, 9.484_922_7, 8.607_606_5, 9.922_697_4, 64.251_35,
9.188_341_5, 6.711_923_2, 7.885_817_6, 7.473_411, 9.043_702_7, 9.922_697_4, 63.184_937, 83.352_94,
9.482_7, 8.380_308, 8.679_09, 8.362_933, 8.053_178_2, 64.251_35, 83.352_94, 114.892_02,
```

Exponents `e[]` (raster order):

```
1.00, 0.51, 0.67, 0.74, 1.00, 1.00, 1.00, 1.00,
0.51, 0.66, 0.69, 0.87, 1.00, 1.00, 1.00, 1.00,
0.67, 0.69, 0.84, 0.83, 0.96, 1.00, 1.00, 1.00,
0.74, 0.87, 0.83, 1.00, 1.00, 0.91, 0.91, 1.00,
1.00, 1.00, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00,
1.00, 1.00, 1.00, 0.91, 1.00, 1.00, 1.00, 1.00,
1.00, 1.00, 1.00, 0.91, 1.00, 1.00, 1.00, 1.00,
1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
```

Conformance vectors (the f32 bit patterns of `t_c[i]` and of the steps at
`mul` 1, `floor` 1, `dc` 64; `0x41800000` is 16.0, `0x41880000` is 17.0):

| scale (quality) | channel | `t[0]` | `t[1]` | `t[8]` | `t[63]` | step `[0][0]` | step `[0][1]` | step `[1][1]` | step `[2][63]` |
|---|---|---|---|---|---|---|---|---|---|
| 0.2 (q90) | Y | 41800000 | 416fc12c | 416fc12c | 421851f5 | 3f4ccccd | 403fcdbd | 41b4cda3 | 43c7df81 |
| 0.2 (q90) | Cb | 41880000 | 4262010c | 4262010c | 4473e70a | | | | |
| 0.2 (q90) | Cr | 41880000 | 421c7d1d | 421c7d1d | 4479d761 | | | | |
| 1.0 (q50) | Y | 41800000 | 4104e8db | 4104e8db | 421851f5 | 40800000 | 4104e8db | 427a92e7 | 44f9d761 |
| 1.0 (q50) | Cb | 41880000 | 41fa92e7 | 41fa92e7 | 4473e70a | | | | |
| 1.0 (q50) | Cr | 41880000 | 41ad804f | 41ad804f | 4479d761 | | | | |
| 5.0 (q10) | Y | 41800000 | 40efc12c | 40efc12c | 421851f5 | 41a00000 | 4215d8bc | 438d40a8 | 461c269d |
| 5.0 (q10) | Cb | 41880000 | 41e2010c | 41e2010c | 4473e70a | | | | |
| 5.0 (q10) | Cr | 41880000 | 419c7d1d | 419c7d1d | 4479d761 | | | | |

Operation-order vectors: entries where the grouping `(b * r) / d` would
round differently (and the step at `mul` 1, `floor` 1 where the grouping
changes it too; at scale 0.04 `d` is below 1.5 and `q` is exactly 1, so
`t[i]` is `b` itself):

| scale (quality) | channel | `i` | `t[i]` | `(b * r) / d` instead | step `[c][i]` | instead |
|---|---|---|---|---|---|---|
| 0.04 (q98) | Y | 5 | 41f1050d | 41f1050c | 3f9a40ac | 3f9a40ab |
| 1.0 (q50) | Cb | 1 | 41fa92e7 | 41fa92e6 | | |
| 5.0 (q10) | Y | 2 | 414b46e7 | 414b46e6 | | |

`imij/src/lossy/tests.rs::matrix_5_conformance_vectors` and
`matrix_5_operation_order` pin these values.

#### 2.8.2 Matrix 6: chroma-capped distance-dependent tables (4:4:4 `QYbr` default)

Matrix id 6 (feature `dequant_presets`) uses the exact same constants,
deterministic `dts(d, i)` function, and non-FMA IEEE binary32 operation order
as Matrix 5 (§2.8.1), except that chroma base entries (`c > 0`) are clamped to
`7.0` (`0x40E00000`) before multiplying by `F`:

```
for i in 1..=63:
  v = B_c[i] if c == 0 else min(B_c[i], 7.0)   // 7.0 is 0x40E00000
  b = v * F                                     // f32 multiply (60.888103 = 0x42738d6b when capped)
  r = dts(d, i)                                 // f32 (§2.8.1)
  q = r / d                                     // f32 divide
  t_c[i] = b * q                                // f32 multiply
```

Channel 0 (`Y`), DC entries (`t_c[0]`), and uncapped chroma entries (`B_c[i] <= 7.0`,
including `t_1[1]`, `t_1[8]`, `t_2[1]`, `t_2[8]`) are bit-identical to Matrix 5.
All capped high-frequency chroma entries with `e[i] == 1.0` (including `t_1[63]`
and `t_2[63]`) equal `0x42738d6b` across all scales; with `QYbr`'s default
`mul = [1.0, 1.4, 1.4]`, `step[2][63]` is `0x418863ad` at `s = 0.2` (q90),
`0x42aa7c98` at `s = 1.0` (q50), and `0x43d51bbe` at `s = 5.0` (q10), remaining
below the 65536 step bound down to q1.
`imij/src/lossy/tests.rs::matrix_6_follows_the_scale` and
`matrix_6_conformance_vectors` pin these values.

### 2.9 Superblocks (feature `superblocks`)

A lossy payload may code some aligned groups of 8x8 blocks as one larger
DCT: 16x16 (2x2 blocks), 16x8 (two blocks side by side: 16 wide, 8 tall) or
8x16 (two stacked blocks). The 8x8 blocks of a merged block are its
*parents*. Entropy coding, lanes, contexts and the DC image are unchanged:
a merged block's coefficients travel in its parents' 64-slot units and
DCs. The reference encoder uses superblocks in the Compact tier
(docs/LOSSY.md "Superblocks").

A merged block requires feature 12 (`superblocks`). Reject a merge without
that feature as `Corrupt`. Both run-level and split-Huffman coding support
merges. Use the [resolved partition and plane plans](settings.md#3-one-settings-grammar)
to determine which parents merge.

#### 2.9.1 Units and transform cells

A *unit* is the region of one lossy unit record
(2.7): `R` block rows (its stripe's) by `C` block columns (its column
group's; the whole width without column groups), with unit-local block
coordinates (row, column). Its *cells* are the aligned 2x2 parent squares
at even (row, column), in raster order; a cell's parents are top-left
(TL), top-right (TR, present when column + 1 < C), bottom-left (BL, row + 1
< R) and bottom-right (BR, both). A cell whose only parent is TL (the
bottom-right corner of a unit with odd R and C) has no symbol and never
merges. A merge never crosses a unit, so units stay independent and every
stripe, column group and region can be decoded separately.

Each cell has one partition symbol:

| symbol | partition | merged blocks (top-left parent) |
|---|---|---|
| 0 | none | none |
| 1 | 16x16 | TL |
| 2 | top 16x8 | TL |
| 3 | bottom 16x8 | BL |
| 4 | both 16x8 | TL, BL |
| 5 | left 8x16 | TL |
| 6 | right 8x16 | TR |
| 7 | both 8x16 | TL, TR |

A symbol whose blocks need an absent parent is `Corrupt`.

#### 2.9.2 The partition map

The [range form](settings.md#3-one-settings-grammar) supplies the byte count
and the partition bytes. Each aligned square of up to four parent blocks
is one transform cell.

A non-empty map codes every cell's symbol in raster order with an
adaptive binary range coder (LZMA's). State: `range` (u32), `code` (u32),
probabilities (u16, 12 bits) all starting at 2048: `any[9]` and
`tree[8][9]` (nodes 1..=7 used). The decoder sets `range = 0xFFFFFFFF`,
then `code = (code << 8) | next()` four times; `next()` returns the map's
next byte. Reject a read past the supplied bytes. Decode one bit with
probability `p` (a reference to one of the probabilities) as follows.

```
bound = (range >> 12) * p
if code < bound: bit = 0; range = bound; p += (4096 - p) >> 5
else:            bit = 1; code -= bound; range -= bound; p -= p >> 5
while range < 2^24: range <<= 8; code = (code << 8) | next()
```

(u32 arithmetic; `bound` never overflows.) The context of a cell is `ctx
= 3 class(left) + class(up)`, where `left` is the cell two parent columns to the
left and `up` the cell two parent rows up in the same unit, and class is 0 when
that cell is absent, has no symbol or has symbol 0, 1 for symbol 1, 2 for
any other symbol. Per cell: `merged = bit(any[ctx])`; if 0 the symbol is
0; else `node = 1`, three times `node = 2 node + bit(tree[node][ctx])`, and
the symbol is `node - 7` (node 15, tree value 7, is `Corrupt`). For the
partition-only range form, require at least one merge. Apply the
[termination and byte-count rules](settings.md#3-one-settings-grammar).
In the [joint form](settings.md#31-joint-partition-and-44-range-form),
continue with the split flags in the same range stream.

**2.9.3 Block codes.** With a fourth DC channel for exact blocks or AQ, every
parent of a merged block must have the same block multiplier (the AQ
multiplier `min(max(a, 0), 255) / 64`; with exact blocks 1 for code 0), and
with exact blocks none may be an exact block (code 1); anything else is
`Corrupt`. A merged block's AC multiplier is its parents' (1 without AQ);
DCs are never scaled.

**2.9.4 Coefficients.** A merged block of `W` x `H` pixels (`pw = W / 8`,
`ph = H / 8` parents across and down) has coefficients `X[v][u]`, `v < H`,
`u < W` (row = vertical frequency), filled per color plane `c` as follows,
in f32 (each operation one IEEE single-precision operation, rounded to
nearest even, in the order written):

* *Steps.* `T` is the plane's 8x8 step table of 2.8 (raster, row = vertical
  frequency; the DC entry includes the DC multiplier). Along a 16-point axis
  index `k` falls on entry `k / 2` when even, and between entries `a = (k -
  1) / 2` and `b = min(a + 1, 7)` when odd; along an 8-point axis index `k`
  is entry `k`. A row value is `T[y][x]` on an entry and `T[y][a] * 0.5 +
  T[y][b] * 0.5` between two; the step `S[v][u]` is the row value of the
  vertical entry, or between two vertical entries `ra * 0.5 + rb * 0.5` of
  their row values. (This is bilinear interpolation of `T` at the
  coefficient's physical frequency.)
* *Input scale.* `SV[v]` and `SH[u]` are `SC16` (a 16-point axis) or `SC8`
  (an 8-point axis) below; `SC[v][u] = SV[v] * SH[u]` and the dequantization
  factor `D[v][u] = S[v][u] * SC[v][u]`.
* *LLF.* The parents' DCs come from the DC image (`dc[py][px]` of parent
  (py, px): its DC value of 2.8, an i32 clamped to [-2^22, 2^22]):
  `d[py][px] = dc[py][px] * T[0][0]`. With `K = 1 /
  sqrt 2` (0x3F3504F3) and `R = 1 / (8 sqrt 2 sin(pi / 32))` (0x3F66DA05),
  first along a 16-point vertical axis, per column `x < pw`: `a = (d[0][x] +
  d[1][x]) * K`, `b = (d[0][x] - d[1][x]) * K`, `d[0][x] = a`, `d[1][x] = b *
  R`; then along a 16-point horizontal axis, per row `y < ph`: `a = (d[y][0] +
  d[y][1]) * K`, `b = (d[y][0] - d[y][1]) * K`, `d[y][0] = a`, `d[y][1] = b *
  R`. Then `X[v][u] = d[v][u] * SC[v][u]` for `v < ph`, `u < pw`.
* *AC.* Parent (py, px) is unit `p = py pw + px`. Every other coefficient
  `(v, u)` is `X[v][u] = q * (D[v][u] * m)` with `m` the block's AC
  multiplier, where the quantized value `q` (an i32, exact in f32) is unit
  `(v / 8) pw + u / 8`'s raster slot `8 (v % 8) + u % 8`, except that the quadrant origins `(8 py, 8 px)` of units `p > 0`
  take unit 0's raster slot `8 py + px` (unit `p`'s slot 0 holds its DC).
  Every AC slot of every parent is used exactly once. (`m = 1` leaves `D`
  as it is.)

The reference encoder computes the orthonormal 2D DCT of the merged block
and quantizes coefficient (v, u) with step `S[v][u]` times the multiplier;
its LLF coefficients map to the parents' DCs by the inverse of the LLF
step, so a block whose parents are flat gives each parent its own mean.

**2.9.5 Inverse transform.** Separable: first a vertical pass down every
column `u < W` over `X[0..H][u]`, then a horizontal pass along every row `y
< H` over the vertical pass's outputs; each pass is the 8-point or the
16-point pass below for an axis of 8 or 16, on f32 values in place, single
IEEE operations in the order written, no fused multiply-add. Pass output
`x[n]` is sample `n` of the axis; after both passes `X[y][x]` is the pixel
at row `y`, column `x` of the merged block, written to the plane where its
parents' 8x8 inverse outputs would go; color conversion, clamping and output
are unchanged.

The 8-point pass is the 8x8 transform's AAN pass, on `v[0..8]`, with
`R2 = 0x3FB504F3`, `C1 = 0x3FEC835E`, `C2 = 0x3F8A8BD4`, `C3 = 0x40273D75`:

```
t10 = v0 + v4      t11 = v0 - v4      t13 = v2 + v6
t12 = (v2 - v6) * R2 - t13
e0 = t10 + t13     e3 = t10 - t13     e1 = t11 + t12    e2 = t11 - t12
z13 = v5 + v3      z10 = v5 - v3      z11 = v1 + v7     z12 = v1 - v7
t7 = z11 + z13     t11' = (z11 - z13) * R2
z5 = (z10 + z12) * C1
t10' = z5 - z12 * C2                  t12' = z5 - z10 * C3
t6 = t12' - t7     t5 = t11' - t6     t4 = t10' - t5
x0 = e0 + t7  x7 = e0 - t7  x1 = e1 + t6  x6 = e1 - t6
x2 = e2 + t5  x5 = e2 - t5  x3 = e3 + t4  x4 = e3 - t4
```

The 16-point pass on `v[0..16]`, with `C1m = cos((2m + 1) pi / 32)`, `S1m =
sin((2m + 1) pi / 32)` (m < 4), `C2m = cos((2m + 1) pi / 16)`, `S2m =
sin((2m + 1) pi / 16)` (m < 2), `CA = cos(pi / 8)`, `SA = sin(pi / 8)`, each
rounded to f32:

```
e[m] = v[2m]  (m < 8), through the 8-point pass: e[0..8]
g[m] = v[2m + 1]  (m < 8)
a[m] = g[m] * C1m - g[7 - m] * S1m      (m < 4)
b[m] = g[m] * S1m + g[7 - m] * C1m      (m < 4)
c = IIV4(a0, a1, a2, a3);  d = IIV4(b0, -b1, b2, -b3)
o[2t] = c[t] + d[3 - t];   o[2t + 1] = c[t] - d[3 - t]      (t < 4)
x[n] = e[n] + o[n];        x[15 - n] = e[n] - o[n]          (n < 8)

IIV4(p0, p1, p2, p3):
  a0 = p0 * C20 - p3 * S20      b0 = p0 * S20 + p3 * C20
  a1 = p1 * C21 - p2 * S21      b1 = p1 * S21 + p2 * C21
  c0 = a0 * CA + a1 * SA        c1 = a0 * SA - a1 * CA
  d0 = b0 * CA - b1 * SA        d1 = b0 * SA + b1 * CA
  -> (c0 + d1, c0 - d1, c1 + d0, c1 - d0)
```

The negations `-b1` and `-b3` flip the sign bit (they are not `0 - x`, which
gives `+0` for `+0`).

| constant | f32 bits | constant | f32 bits |
|---|---|---|---|
| C10 | 0x3F7EC46D | S10 | 0x3DC8BD36 |
| C11 | 0x3F74FA0B | S11 | 0x3E94A031 |
| C12 | 0x3F61C598 | S12 | 0x3EF15AEA |
| C13 | 0x3F45E403 | S13 | 0x3F226799 |
| C20 | 0x3F7B14BE | S20 | 0x3E47C5C2 |
| C21 | 0x3F54DB31 | S21 | 0x3F0E39DA |
| CA | 0x3F6C835E | SA | 0x3EC3EF15 |

`SC16[2m] = AAN[m] * 0.25` and `SC16[2m + 1] = K * 0.5`; `SC8[k] = AAN[k] *
(K * 0.5)`, with the AAN factors of the 8x8 dequantization (`AAN = 1,
0x3FB18A85, 0x3FA73D75, 0x3F968317, 1, 0x3F49234E, 0x3F0A8BD4, 0x3E8D42AF`):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| SC16[2k] | 0x3E800000 | 0x3EB18A85 | 0x3EA73D75 | 0x3E968317 | 0x3E800000 | 0x3E49234E | 0x3E0A8BD4 | 0x3D8D42AF |
| SC16[2k + 1] | 0x3EB504F3 | (all odd: same) | | | | | | |
| SC8[k] | 0x3EB504F3 | 0x3EFB14BD | 0x3EEC835F | 0x3ED4DB30 | 0x3EB504F3 | 0x3E8E39DA | 0x3E43EF15 | 0x3DC7C5C2 |

With these scales the passes compute the orthonormal inverse DCT of the
coefficients up to f32 rounding. A decoder may skip operations whose result
is known from zero inputs (a pass over all-zero inputs outputs zeros; a
pass whose only nonzero input is `v0` outputs `v0` everywhere; `x + 0`,
`x - 0` and `0 * c` leave `x` or zero): the outputs differ at most in the
sign of a zero, which no later stage observes. The reference code is
`imij/src/lossy/superblock/kernel.rs` (`inverse_ref`), and every SIMD tier
computes the same operations lane by lane.

**2.9.6 Conformance.** The parity generator (`imij/examples/parity.rs
generate-superblocks`) writes merged files of every shape and of the
combinations above (both entropy coders, both color modes, alpha, gray,
column groups, AQ, exact blocks, 16-bit and float samples) with their
expected pixels; docs/DECODE_PARITY.md lists the checks.

### 2.11 Small transforms (feature `small_transforms`)

A lossy payload may code a color plane of an 8x8 block (its *parent*, as in
2.9) as four 4x4 DCTs instead of one 8x8 DCT, chosen per parent and plane. The
same partition map carries superblock merges (2.9), so one payload combines
both. Entropy coding, lanes, contexts and the DC image are unchanged: a 4x4
plane's coefficients travel in the parent's 64-slot unit and DC.

Splitting a plane into four 4×4 transforms requires feature 17
(`small_transforms`). Reject a split without that feature as `Corrupt`.
Both entropy coders support splits.

**2.11.1 The joint partition map.** Resolve the
[plane plan](settings.md#3-one-settings-grammar) for each parent and color
plane. Plan 1 selects four 4×4 transforms. The
[joint range form](settings.md#31-joint-partition-and-44-range-form)
codes merges and split flags in one stream. A merged parent cannot split.

**2.11.2 Coefficients of a 4x4 plane.** The plane's pixels form four tiles,
tile (ty, tx) (ty, tx in {0, 1}) covering rows `4 ty..4 ty + 4` and columns
`4 tx..4 tx + 4` of the parent. Tile (ty, tx)'s orthonormal 4x4 DCT
coefficient (fv, fu) (row = vertical frequency) is in raster slot `(2 fv +
ty, 2 fu + tx)` of the plane's unit, `8 (2 fv + ty) + 2 fu + tx`, except for fv
= fu = 0: the four tile DCs take a 2x2 orthonormal Haar transform, whose LL
is the parent's DC (slot 0, the DC image's value of 2.8, clamped as there),
and whose details sit in slots 1 (horizontal: left tiles minus right), 8
(vertical: top minus bottom) and 9 (diagonal). Every slot of the unit is used.
For the same pixels the LL equals the 8x8 block's DC, so the DC image is the
same whatever the planes' split.

**2.11.3 Dequantization.** In f32, each operation one IEEE single-precision
operation rounded to nearest even, in the order written. With `T` the plane's
8x8 step table of 2.8 (raster; its DC entry includes the DC multiplier),
slot `i = 8 v + u` has the step `S[i] = T[p(i)]`, `p(i) = i` for the Haar slots
(v < 2 and u < 2) and `p(i) = 8 (v & 6) + (u & 6)` otherwise (the 8x8 step of
the slot's physical frequency), and the factor `F[i] = S[i] * P[i]` with

| slots | P | f32 bits |
|---|---|---|
| 0, 1, 8, 9 (Haar) | 1/8 | 0x3E000000 |
| `v >> 1` and `u >> 1` both even | 1/4 | 0x3E800000 |
| one of them odd | `cos(pi/8) / (2 sqrt 2)` | 0x3EA73D75 |
| both odd | `cos^2(pi/8) / 2` | 0x3EDA827A |

(`v >> 1` and `u >> 1` are the tile frequencies; P folds the 4-point pass's
input scales, 1/2 for even and `cos(pi/8) / sqrt 2` for odd frequencies, and
the Haar's 1/2.) With an AC multiplier `m` (2.9.3's block multiplier; 1
without AQ) the factor of every slot but 0 is `F[i] * m`. The dequantized
coefficient is `X[i] = q[i] * F'[i]`, `q[i]` the quantized value (exact in
f32) and `F'` the factor after the multiplier. `F[0]` equals the 8x8 block's DC factor
`T[0] * (AAN[0] * AAN[0] * 0.125)`.

**2.11.4 Inverse transform.** On `X[0..64]`:

```
a = X0 + X8     b = X0 - X8     c = X1 + X9     d = X1 - X9
X0 = a + c      X1 = a - c      X8 = b + d      X9 = b - d
columns: for u = 0..8, ty = 0..2:
  (Y[(4 ty) 8 + u], .., Y[(4 ty + 3) 8 + u]) = P4(X[ty 8 + u], X[(2 + ty) 8 + u],
                                                  X[(4 + ty) 8 + u], X[(6 + ty) 8 + u])
rows: for y = 0..8, tx = 0..2:
  (Z[8 y + 4 tx], .., Z[8 y + 4 tx + 3]) = P4(Y[8 y + tx], Y[8 y + 2 + tx],
                                               Y[8 y + 4 + tx], Y[8 y + 6 + tx])
P4(v0, v1, v2, v3):
  e0 = v0 + v2      e1 = v0 - v2
  o0 = v1 + v3 * T  o1 = v1 * T - v3
  -> (e0 + o0, e1 + o1, e1 - o1, e0 - o0)
```

with `T = tan(pi / 8)` = 0x3ED413CD, no fused multiply-add. `Z[8 y + x]` is the
plane's pixel at row y, column x of the parent, written where the 8x8 inverse
would write it; color conversion, clamping and output are unchanged. With
these scales the passes compute the orthonormal inverse up to f32 rounding. A
plane whose slots other than 0 are all zero decodes to `X0` at every pixel,
the 8x8 flat value (a decoder may use its 8x8 flat path; at most the sign of a
zero differs, which no later stage observes). The reference code is
`imij/src/lossy/small.rs` (`inverse_ref`); every SIMD tier computes the same
operations lane by lane.

**2.11.5 Conformance.** The parity generator (`imij/examples/parity.rs
generate-small`) writes files with 4x4 planes in every combination above
(forced and priced splits, merges with splits, both entropy coders, both color
modes, alpha, gray, column groups, AQ, exact blocks, 16-bit and float samples)
with their expected pixels; docs/DECODE_PARITY.md lists the checks.

## Opt-in subblocks and compact envelopes (2026-10-04)

The lossy payload head (2.8) is specified in
[Subblocks and compact streams](../SUBBLOCKS_AND_COMPACT_STREAMS.md) and
[LOSSY.md](../LOSSY.md): per-color-channel transforms/sampling,
hierarchical DC coefficients, borrowed transform selector maps, exact default
parameters, and compact rANS restart states. It changes neither metadata
chunk semantics nor the nested lossless alpha representation. Since the
2026-10-04 fast defaults (`docs/EVAL_FAST_DEFAULT_2026-10-04.md`)
`with_compact_streams(false)` keeps full rANS restart states (otherwise the
encoder compacts them when that is smaller). Every parameter either takes
its default (its presence bit clear) or is written explicitly.

## Exact blocks in lossy files (2026-10-07)

For 8-bit RGB and RGBA, `block_control = 2` lets an encoder preserve selected
8×8 blocks exactly. Declare `exact_blocks` (Compact 0.1) in each file that
uses it. A missing declaration is `Corrupt`. A reader without the declared
feature returns `Unsupported`.

Block code 1 in the fourth DC channel marks an exact block. Its AC sequence
ends immediately. Recover its RGB samples from the lossless exact plane.
Use the [exact descriptor](settings.md#22-lossy-setup) for packing geometry
and the [tile plan](../../SPEC_V4.md#51-spatial-tiles-and-physical-order) for the
counts and stripe locations. Each exact stripe follows the AC record of the
group containing its first block.
