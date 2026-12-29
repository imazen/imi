# Transform arithmetic

[Format guide](../../SPEC.md)

### 2.8 Lossy quantization and matrices 0 and 1

Lossy payload setup, settings inheritance, model definitions, and unit framing
are specified in [Lossy setup and settings](settings.md#22-lossy-setup) and
[SPEC_V1.md](../../SPEC_V1.md#4-one-model-definition-and-one-model-id-at-use).
The shared lossy semantics below apply to all IMI v1 lossy payloads:

- **Entropy modes (`ac_coder`):** `0` = RunLevel rANS (§2.8.2 below), `1` = SplitHuf (§2.8.3 below), `2` = TernaryHuf (§2.8.4 below). Other values are `Unsupported`.
- **Base matrices:** `0` = jpegli XYB with half-strength nonlinear distance law (`XYB` default, §2.8.1 below), `1` = chroma-capped jpegli YCbCr with full nonlinear distance law (`QYbr` default, §2.8.1 below). Other values are `Unsupported`. Matrix ID and color space (`XYB`/`QYbr`) may be combined independently; default channel multipliers and DC step multipliers depend on the color space (`settings.md`), not on `matrix`.
- **Quantizer parameter validity (reject violations as `Corrupt`):**
  - `scale` finite in `[0.0, 65536.0)` (`scale == 0.0` is valid and floors every base step at `floor * mul[c]`).
  - `floor` finite in `[1.0 / 64.0, 65536.0)` (default `1.0` when quantizer bit 2 is clear).
  - `mul[0..3]` each finite in `(0.0, 65536.0)` (defaults `[1.0, 1.15, 1.6]` for XYB, `[1.0, 1.4, 1.4]` for QYbr).
  - `dc[0..3]` each nonzero `1..=255` (defaults `[48, 48, 48]` for XYB, `[32, 32, 32]` for QYbr).
  - Every `base_step[c][i] <= 65536.0` (checked BEFORE the DC multiplier `dc[c] / 64.0` is applied).
  - No separate AQ map is read in IMI v1.
- **DC value clamping:** a block's DC value (`u16 - 32768`, or `i32` for 32-bit DC) is clamped to `[-2^22, 2^22]` before dequantization in 8x8, 4x4, and merged blocks alike.
- **Ordinary 8×8 dequantization and IDCT (plan 0, unmerged):** For raster index
  `i = v * 8 + u` (`0..64`), compute the binary32 dequantization factor
  `dq[i] = step[c][i] * ((AAN[u] * AAN[v]) * 0.125)` (multiply `AAN[u] * AAN[v]`,
  multiply by `0.125`, then multiply by `step[c][i]`; no FMA), where
  `AAN = [1.0, 1.3870398, 1.306563, 1.1758756, 1.0, 0.78569496, 0.5411961, 0.27589938]`
  (binary32 bits `0x3F800000, 0x3FB18A85, 0x3FA73D75, 0x3F968317, 0x3F800000, 0x3F49234E, 0x3F0A8BD4, 0x3E8D42AF`).
  Multiply each quantized coefficient `X[i] = f32(q[i]) * dq[i]`, then apply
  the 8-point AAN inverse pass of §2.9.5 to all 8 **columns** first (`u = 0..8`,
  stride 8), then to all 8 **rows** (`v = 0..8`, stride 1). Plans `0` (8×8),
  `1` (four 4×4, §2.11), and superblock merges (§2.9) exhaust all spatial
  transforms; no 8×4 or 4×8 plan exists.

#### 2.8.1 Matrix 0 and Matrix 1: deterministic distance-dependent tables

Both normative matrices (`0` = `Xyb` default, `1` = `QYbr` default; core, no
extra feature bit) compute their base tables from the file's own `quant_scale`
using jpegli's nonlinear distance law
([jpegli](https://github.com/google/jpegli); the constants are jpegli's
`kBaseQuantMatrixXYB`, `kBaseQuantMatrixYCbCr`, and `kFrequencyExponent`, the
same values as zenjpeg's `BASE_QUANT_MATRIX_XYB`, `BASE_QUANT_MATRIX_YCBCR`,
and `FREQUENCY_EXPONENT`). Every implementation must produce the same f32
values; this section fixes the constants and the operation order.

All arithmetic is IEEE: f32 operations and f64 operations each rounded to
nearest, ties to even, one operation at a time in the order written (no
fused multiply-add, no reassociation). `B_c[i]`, `F` and `e[i]` are the f32
values nearest the decimals listed below (`F = 8.6983005` is `0x410B2C3D`,
`e = 0.51` is `0x3F028F5C`). With `s` the file's `quant_scale` (f32), let
`d = max(5 * s, 0.1)` (`f32` multiply; `0.1` is `0x3DCCCCCD`).

For **Matrix 0 (`Xyb` default)**, each channel's `JPEGLI_XYB[c]` table is first
anchored so `t_c[1] = first_ac` (`11.0` for `c == 0`, `18.0` for `c > 0`,
`f = first_ac / JPEGLI_XYB[c][1]`), then reshaped with half-strength exponents
(`half = true`, `E' = 0.5 + 0.5 * E`):

```
t_c[0] = JPEGLI_XYB[c][0] * f                    f32 multiply
for i in 1..=63:
  b = JPEGLI_XYB[c][i] * f                       f32 multiply
  r = dts(d, i, true)                            f32 (below)
  q = r / d                                      f32 divide (exactly 1 when d < 1.5)
  t_c[i] = b * q                                 f32 multiply
```

For **Matrix 1 (`QYbr` default)**, chroma base entries (`c > 0`) are capped at
`7.0` (`0x40E00000`) before multiplying by `F`, then reshaped with full
exponents (`half = false`, `E' = E`):

```
t_c[0] = 16 (Y) or 17 (Cb, Cr)                   Annex K's DC entry
for i in 1..=63:
  v = B_c[i] if c == 0 else min(B_c[i], 7.0)     7.0 is 0x40E00000
  b = v * F                                      f32 multiply (0x42738d6b when capped)
  r = dts(d, i, false)                           f32 (below)
  q = r / d                                      f32 divide (exactly 1 when d < 1.5)
  t_c[i] = b * q                                 f32 multiply
```

and the distance-to-scale `dts` of raster frequency `i` is, with `D` the
f32 `d` and `E` the f32 `e[i]` both widened exactly to f64, and
`E' = 0.5 + 0.5 * E` (f64) when `half` is true else `E`:

```
dts(d, i, half) = d                                when D < 1.5
                = f32(max(0.5 * D, P1 * P2))       otherwise, where
                  P1 = pow(1.5, 1 - E')            f64 (1 - E' an f64 subtract)
                  P2 = pow(D, E')                  f64
                  0.5 * D and P1 * P2 are f64 multiplies, max an f64 max,
                  f32(x) the one rounding to f32
```

Grouping matters: `(b * r) / d` is a different f32 program and gives other
bits (vectors below). At scale 0.2, `t_c` is jpegli's table at distance 1.0.

The steps then follow 2.8, in f32: `base_step_c[i] = max(t_c[i] * s, floor) *
mul_c` (multiply, max, multiply; each `<= 65536.0`), with `step_c[0] =
max(base_step_c[0] * (f32(dc_c) / 64.0), 1.0 / 64.0)` and `step_c[i] =
base_step_c[i]` for `i >= 1`. Matrix 0 is the anchored XYB table above (never
an Annex K fallback).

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

Base tables `JPEGLI_XYB[c]` for **Matrix 0** (raster order; Y, X, B−Y; decimal literals rounded to nearest binary32):

```text
1.626_200_1, 3.219_924_2, 3.490_378, 3.914_835_9, 4.833_721_2, 4.910_884_4, 5.313_712, 6.167_679_3,
3.219_924_2, 3.454_789_9, 3.603_683, 4.265_283_6, 4.836_838_7, 4.822_622_3, 5.612_051_5, 6.343_147_3,
3.490_378, 3.603_683, 3.904_456, 4.337_439_5, 4.843_509_7, 5.405_798, 5.606_636, 6.107_513_4,
3.914_835_9, 4.265_283_6, 4.337_439_5, 4.606_483_5, 5.175_147_5, 5.401_392_5, 6.039_981, 6.782_523,
4.833_721_2, 4.836_838_7, 4.843_509_7, 5.175_147_5, 5.374_805, 6.141_083_7, 7.652_930_7, 7.523_521_4,
4.910_884_4, 4.822_622_3, 5.405_798, 5.401_392_5, 6.141_083_7, 6.343_147_3, 7.108_305, 7.600_83,
5.313_712, 5.612_051_5, 5.606_636, 6.039_981, 7.652_930_7, 7.108_305, 7.094_315_5, 7.047_836_3,
6.167_679_3, 6.343_147_3, 6.107_513_4, 6.782_523, 7.523_521_4, 7.600_83, 7.047_836_3, 6.918_614_4,

7.562_993_5, 19.824_781, 22.572_495, 20.670_67, 22.686_459, 23.569_628, 25.812_908, 36.330_757,
19.824_781, 21.550_318, 19.937_223, 20.542_421, 21.864_55, 23.904_139, 28.284_407, 32.660_976,
22.572_495, 19.937_223, 21.901_726, 19.122_345, 21.751_581, 24.672_47, 25.424_965, 32.665_382,
20.670_67, 20.542_421, 19.122_345, 20.161_022, 25.371_969, 25.966_89, 30.980_495, 31.340_601,
22.686_459, 21.864_55, 21.751_581, 25.371_969, 26.243_185, 40.599_22, 43.262_463, 63.301_094,
23.569_628, 23.904_139, 24.672_47, 25.966_89, 40.599_22, 48.302_677, 34.096_436, 61.985_214,
25.812_908, 28.284_407, 25.424_965, 30.980_495, 43.262_463, 34.096_436, 34.493_744, 66.970_276,
36.330_757, 32.660_976, 32.665_382, 31.340_601, 63.301_094, 61.985_214, 66.970_276, 39.965_27,

3.303_847_3, 10.068_926, 12.278_522, 14.604_117, 16.210_732, 19.231_453, 28.012_955, 55.668_29,
10.068_926, 11.408_502, 11.387_135, 15.493_417, 16.536_493, 14.915_342, 26.374_872, 40.861_443,
12.278_522, 11.387_135, 17.088_688, 13.950_035, 16.000_322, 28.566_063, 26.212_42, 30.126_013,
14.604_117, 15.493_417, 13.950_035, 21.123_503, 26.157_978, 25.557_922, 40.685_936, 33.805_634,
16.210_732, 16.536_493, 16.000_322, 26.157_978, 26.804_283, 26.158_772, 35.734_398, 43.685_703,
19.231_453, 14.915_342, 28.566_063, 25.557_922, 26.158_772, 34.541_813, 41.319_794, 48.786_766,
28.012_955, 26.374_872, 26.212_42, 40.685_936, 35.734_398, 41.319_794, 47.632_946, 55.349_846,
55.668_29, 40.861_443, 30.126_013, 33.805_634, 43.685_703, 48.786_766, 55.349_846, 63.606_56,
```

Base tables `B_c` for **Matrix 1** (raster order; Y, Cb, Cr):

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

Conformance vectors — **Matrix 0** (the f32 bit patterns of `t_c[i]` and of
`step[2][63]` with `Xyb` default `mul = [1.0, 1.15, 1.6]`, `floor = 1`,
`dc = [48, 48, 48]`):

| scale (quality) | channel | `t[0]` | `t[1]` | `t[8]` | `t[63]` | `step[2][63]` |
|---|---|---|---|---|---|---|
| 0.2 (q90) | Y | 40b1c66f | 41300000 | 41300000 | 41bd15a8 | 42118bdc |
| 0.2 (q90) | X | 40dbbd45 | 41900000 | 41900000 | 42112587 | |
| 0.2 (q90) | B−Y | 40bcffb9 | 41900000 | 41900000 | 42e36a87 | |
| 1.0 (q50) | Y | 40b1c66f | 41030a82 | 41030a82 | 41bd15a8 | 4335eed3 |
| 1.0 (q50) | X | 40dbbd45 | 41566e4a | 41566e4a | 42112587 | |
| 1.0 (q50) | B−Y | 40bcffb9 | 41566e4a | 41566e4a | 42e36a87 | |
| 5.0 (q10) | Y | 40b1c66f | 40b0ae53 | 40b0ae53 | 41bd15a8 | 44636a87 |
| 5.0 (q10) | X | 40dbbd45 | 41108ea1 | 41108ea1 | 42112587 | |
| 5.0 (q10) | B−Y | 40bcffb9 | 41108ea1 | 41108ea1 | 42e36a87 | |

`imij/src/lossy/tests.rs::matrix_0_follows_the_scale_and_matches_base_steps`
and `matrix_0_conformance_vectors` pin these values.

Conformance vectors — **Matrix 1** (the f32 bit patterns of `t_c[i]` and of
`step[2][63]` with `QYbr` default `mul = [1.0, 1.4, 1.4]`, `floor = 1`,
`dc = [32, 32, 32]`; `0x41800000` is 16.0, `0x41880000` is 17.0):

| scale (quality) | channel | `t[0]` | `t[1]` | `t[8]` | `t[63]` | `step[2][63]` |
|---|---|---|---|---|---|---|
| 0.2 (q90) | Y | 41800000 | 416fc12c | 416fc12c | 421851f5 | 418863ad |
| 0.2 (q90) | Cb | 41880000 | 4262010c | 4262010c | 42738d6b | |
| 0.2 (q90) | Cr | 41880000 | 421c7d1d | 421c7d1d | 42738d6b | |
| 1.0 (q50) | Y | 41800000 | 4104e8db | 4104e8db | 421851f5 | 42aa7c98 |
| 1.0 (q50) | Cb | 41880000 | 41fa92e7 | 41fa92e7 | 42738d6b | |
| 1.0 (q50) | Cr | 41880000 | 41ad804f | 41ad804f | 42738d6b | |
| 5.0 (q10) | Y | 41800000 | 40efc12c | 40efc12c | 421851f5 | 43d51bbe |
| 5.0 (q10) | Cb | 41880000 | 41e2010c | 41e2010c | 42738d6b | |
| 5.0 (q10) | Cr | 41880000 | 419c7d1d | 419c7d1d | 42738d6b | |

`imij/src/lossy/tests.rs::matrix_1_follows_the_scale` and
`matrix_1_conformance_vectors` pin these values.

#### 2.8.2 RunLevel AC entropy (`ac_coder = 0`)

Both AC coders map zigzag indices `0..64` to 8×8 raster positions using:

```text
ZIGZAG[64] = [
   0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
  12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
  58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]
```

**Model definition blob (record 63, `plane_role = 1`):**
LSB-first bit stream (`1..=65,536` bytes; empty or `> 65,536` returns `TooLarge`;
exact `ceil(bits / 8) == definition_len` and zero unused high bits in the final
byte, else `Corrupt`):

```text
n_eob         8 bits   >= 1
n_ac          8 bits   >= 1; n = n_eob + n_ac <= 32
ctx_map       repeat until 1,158 raw contexts filled:
                t_id: 8 bits, run: gamma(v) (>= 1, total <= 1,158)
              entries 0..24 must satisfy t_id < n_eob (EOB contexts);
              entries 24..1158 must satisfy n_eob <= t_id < n (AC contexts)
tables[0..n]  for each table t in 0..n (alphabet size = 128, M = 1024):
                if bank_id != 0: 1-bit seed selector + optional seed index
                  (bank kind 0 for t < n_eob, kind 1 for t >= n_eob; key [0,0,0])
                else (or selector == 0): quantized weights (entropy.md §3.3)
              validation: every nonzero weight in t < n_eob must have symbol
              in 0..=63 (an EOB zigzag index, inclusive); every nonzero weight
              in t >= n_eob must have symbol == 127 (ZRL) or
              ((s >> 5) <= 3 && (s & 31) < 27). Normalize to M = 1024.
```

**Context derivation (`NRAW = 1,158`):**
- EOB context (`0..24`): `eob_ctx(ch, ref_eob) = 8 * ch + bit_length(ref_eob)`,
  where `bit_length(0) = 0` and `bit_length(v) = floor(log2(v)) + 1` for `v > 0`.
  `ref_eob` is the lane's previous luma EOB when `ch == 0` (starting at `0`),
  or the current block's luma EOB when `ch ∈ {1, 2}`.
- AC context (`24..1158`) at next zigzag position `k ∈ 1..=eob`:
  `ac_ctx(ch, k, eob) = 24 + (63 * ch + (k - 1)) * 6 + min(5, floor(log2(eob - k + 1)))`.

**Unit entropy schedule (kind 55 `entropy_bytes`):**
Let `bw` = group width in 8×8 parent columns, `nby` = group height in 8×8
parent rows, `active = min(bw, 16)`. Parse the compact-restart prefix
([SPEC_V1.md §4](../../SPEC_V1.md#4-one-model-definition-and-one-model-id-at-use))
to obtain initial states `x[0..active]` (each `>= 65536`) and LE `u16` `words`.
Initialize lane `l ∈ 0..active` at block row `r = 0`, block col `bx = l`,
`ch = 0`, `k = 0`, `luma = 0`, `done = (nby == 0)`. All 64 coefficient slots
of every block-channel start at `0`.

Repeat steps while any lane has `!done`:
1. **Token phase** (ascending `l = 0..active` where `!done`): select
   `raw = eob_ctx(ch, luma)` if `k == 0` else `ac_ctx(ch, k, eob)`;
   `t = ctx_map[raw]`; decode `sym[l]` from rANS table `t` (`M = 1024`,
   `x[l] = freq * (x[l] >> 10) + (x[l] & 1023) - cum`, renormalize if
   `< 65536` by consuming the next LE `u16` word). Compute extra bit count
   `nb[l] = 0` if `k == 0` or `sym[l] == 127`, else `1 + max(0, (sym[l] & 31) - 5)`.
2. **Low extra-bits phase** (ascending `l = 0..active` where live and `nb[l] > 0`):
   `n1 = min(nb[l], 16)`, `extra[l] = x[l] & ((1 << n1) - 1)`, `x[l] >>= n1`, renormalize.
3. **High extra-bits phase** (ascending `l = 0..active` where live and `nb[l] > 16`):
   `n2 = nb[l] - 16`, `extra[l] |= (x[l] & ((1 << n2) - 1)) << 16`, `x[l] >>= n2`, renormalize.
4. **Apply** (ascending `l` where live):
   - If `k == 0`: `eob = sym[l]` (zigzag index in `0..=63`). If `ch == 0`, set
     `luma = eob`. If `eob == 0`, advance channel; else set `k = 1`.
   - Else if `sym[l] == 127` (`ZRL`): `k += 4`; if `k > eob`, advance channel
     (intentionally branchless channel termination — unlike numeric zero-runs,
     passing `eob` is NOT an error so SIMD and scalar decoders stay identical).
   - Else: `run = sym[l] >> 5`, `c = sym[l] & 31`, `pos = k + run`. Compute
     `mag = c + 1` if `c < 4`, `5` if `c == 4`, else `5 + (1 << (c - 5)) + (extra[l] >> 1)`;
     `val = -mag` if `(extra[l] & 1) != 0` else `mag`. If `pos <= eob`, write
     `q[r * bw + bx][ch][ZIGZAG[pos]] = val` (if `pos > eob`, discard the write
     without erroring). If `pos >= eob`, advance channel; else set `k = pos + 1`.
   - Advancing channel resets `k = 0`, increments `ch`; at `ch == 3` resets
     `ch = 0` and sets `bx += 16`; at `bx >= bw` resets `bx = l` and increments
     `r`; at `r == nby` sets `done = true`.

If total words consumed exceeds `words.len()`, return `Corrupt` (unused trailing
words after all lanes finish are ignored).

#### 2.8.3 SplitHuf AC entropy (`ac_coder = 1`)

**Model definition blob (record 63, `plane_role = 1`):**
LSB-first bit stream (`1..=65,536` bytes; exact `ceil(bits / 8) == definition_len`,
zero trailing padding bits):

```text
n_cnt         8 bits       1..=8 count tables
n_wid         8 bits       1..=24 width tables
cnt_tables    n_cnt tables, each 17 symbols (0..=16):
                if bank_id != 0: 1-bit seed selector + optional seed index (bank kind 4)
                else (or selector == 0): 17 x 4-bit code lengths (0..=9)
wid_tables    n_wid tables, each 23 symbols (0..=22):
                if bank_id != 0: 1-bit seed selector + optional seed index (bank kind 5)
                else (or selector == 0): 23 x 4-bit code lengths (0..=9)
luma_map      6  x 5 bits  each < n_cnt
chroma_map    12 x 5 bits  each < n_cnt (6 entries for ch 1, then 6 for ch 2)
wid_map       108 x 5 bits each < n_wid (global table index is entry + n_cnt)
```

*Canonical Huffman table construction (`LOG = 9`, `TSIZE = 512`):*
Every table's code lengths `l[s]` must satisfy `l[s] <= 9` and
`1 <= sum_{l[s] > 0} (512 >> l[s]) <= 512` (`Corrupt` otherwise; incomplete
Kraft sums `< 512` are valid). Assign canonical codes in ascending length
`len = 1..=max_len`, then ascending symbol `s`: shift `c <<= len - prev_len`,
bit-reverse the low `len` bits (`rev = reverse_bits_32(c) >> (32 - len)`), and
increment `c += 1`. Initialize the 512-entry LUT with `(sym = 0, len = 9)` for
every slot (so any unreached hole in an incomplete code decodes symbol `0` and
consumes `9` bits), then for each symbol with `l > 0`, fill every slot
`rev | (k << l)` (`0 <= k < (1 << (9 - l))`) with `(sym = s, len = l)`.

**Unit entropy payload (kind 55 `entropy_bytes`):**

```text
sec0_len: varint, sec0: bytes[sec0_len]     # luma counts (nblocks symbols)
sec1_len: varint, sec1: bytes[sec1_len]     # chroma counts (2 * nblocks symbols: ch1, ch2 per block)
sec2_len: varint, sec2: bytes[sec2_len]     # group widths (sum of all counts symbols)
mag_len:  varint, mag:  bytes[mag_len]      # LSB-first coefficient magnitudes
sgn:      remaining bytes                   # LSB-first sign bits (1 = negative)
```

Each of the three Huffman sections (`sec0`, `sec1`, `sec2`) begins with three
varints `len0, len1, len2` giving the byte lengths of streams `0..=2` (the
first three streams), followed by all 4 streams concatenated so stream `3`
consumes the remaining bytes of the section (`len3 = section_len - prefix_len - len0 - len1 - len2`).
A section of `N` symbols divides into 4 contiguous slices of
`slice_len = max(1, ceil(N / 4))` symbols (the trailing slice(s) may be shorter
or empty). For example, when `N = 2` (`slice_len = 1`), stream 0 decodes
symbol 0, stream 1 decodes symbol 1, and streams 2 and 3 decode 0 symbols
(`len2 = 0` and 0 trailing bytes for stream 3). Each stream is read LSB-first,
looking up the low 9 bits in the active table's LUT and shifting right by the
entry's length; consuming more bits than `stream.len() * 8` is `Corrupt`
(unread trailing bits are ignored).

1. **`sec0` (luma counts, `N = nblocks` in block raster order):** each of the 4
   slices runs an independent chain starting at `prev = 0`; each symbol uses
   table `luma_map[bit_length(prev)]` (`bit_length(0) = 0`, `<= 5`) and sets
   `prev = sym`.
2. **`sec1` (chroma counts, `N = 2 * nblocks`):** for block `b`, symbol `2*b`
   (ch 1) uses `chroma_map[bit_length(luma[b])]`, and symbol `2*b + 1` (ch 2)
   uses `chroma_map[6 + bit_length(luma[b])]`.
3. **`sec2` (widths, `N = sum(counts)` in order `block -> ch (0..3) -> group gi (0..count)`):**
   for block `b`, channel `ch`, group `gi`, let `L = counts[b][0]` (luma count
   for chroma, own count for luma). Table index is
   `wid_map[(ch * 6 + PK_BAND[gi]) * 6 + min(5, max(0, L - gi))]`, where
   `PK_BAND = [0, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]`.
4. **Magnitudes and signs:** Walk `(block, ch, gi = 0..count)` in order with
   independent bit cursors `om = 0` in `mag` and `os = 0` in `sgn`:
   - Group `gi ∈ 0..15` covers `len = 4` zigzag positions (`1 + 4*gi .. 1 + 4*gi + 4`);
     group `15` covers `len = 3` positions (`61, 62, 63`).
   - If `w = width[gi] == 0`, consume `0` bits (all positions remain `0`).
   - Otherwise read `len` consecutive `w`-bit unsigned integers `m[0..len]`
     LSB-first from `mag` at bit offset `om` (`om += len * w`). For each
     `j = 0..len` where `m[j] != 0`, read 1 sign bit `s` from `sgn` at `os`
     (`os += 1`), set `val = -i32(m[j])` if `s == 1` else `i32(m[j])`, and write
     `q[b][ch][ZIGZAG[1 + 4*gi + j]] = val`.
   - Reject `om > mag.len() * 8` or `os > sgn.len() * 8` as `Corrupt`.

#### 2.8.4 TernaryHuf AC entropy (`ac_coder = 2`, `QSH-144`)

**Model definition blob (record 63, `plane_role = 1`):**
LSB-first bit stream (`1..=65,536` bytes; exact `ceil(bits / 8) == definition_len`,
zero trailing padding bits):

```text
n_cnt         8 bits       1..=8  count tables (17 symbols, LOG = 9)
n_sym         8 bits       1..=16 group symbol tables (144 symbols, LOG = 9)
cnt_tables    n_cnt tables, each 17 symbols (0..=16):
                if bank_id != 0: 1-bit seed selector + optional seed index (bank kind 4)
                else (or selector == 0): 17 x 4-bit code lengths (0..=9)
sym_tables    n_sym tables, each 144 x 4-bit code lengths (0..=9, explicit)
luma_map      6   x 4 bits each < n_cnt
chroma_map    12  x 4 bits each < n_cnt (6 entries for ch 1, then 6 for ch 2)
sym_map       108 x 4 bits each < n_sym
```

Canonical table construction follows §2.8.3 with `LOG = 9` (`TSIZE = 512`) for
both `cnt_tables` and `sym_tables` (unreached holes decode `(sym = 0, len = 9)`).

**Unit entropy payload (kind 55 `entropy_bytes`):**

```text
sec0_len: varint, sec0: bytes[sec0_len]     # luma counts (nblocks symbols, 9-bit Huf4)
sec1_len: varint, sec1: bytes[sec1_len]     # chroma counts (2 * nblocks symbols, 9-bit Huf4)
sec2_len: varint, sec2: bytes[sec2_len]     # group symbols s ∈ 0..144 (sum(counts) symbols, 9-bit Huf4)
mag_len:  varint, mag:  bytes[mag_len]      # LSB-first raw magnitudes/masks (fixed bit-length per symbol)
sgn:      remaining bytes                   # LSB-first sign bits (1 = negative, one per nonzero lane)
```

Sections `sec0` and `sec1` use the exact same 4-stream framing and contexts as
§2.8.3. Section `sec2` codes one single-pass group symbol `s ∈ 0..144` per coded
group using the same 108 contexts as §2.8.3
(`sym_map[(ch * 6 + PK_BAND[gi]) * 6 + min(5, max(0, L - gi))]`). Every symbol
determines its exact bit consumption in `mag` without reading `mag`:

- **`s ∈ 0..81` (Quinary `{0, ±1, ±2}`, `0` `mag` bits):**
  Base-3 digits `d_j = (s / 3^j) % 3 ∈ {0, 1, 2}` give `|v_j| = d_j` for
  `j = 0..len` (`len = 3` for `gi == 15`, else `4`). For `gi == 15` and
  `27 <= s < 81`, lane 3 is normatively forced to `0` (`s = s % 27`).
- **`s ∈ 81..102` (Dense `SplitHuf`, `w = (s - 81) + 2 ∈ 2..=22`, `len * w` `mag` bits):**
  Read `len` consecutive `w`-bit unsigned integers `|v_j|` LSB-first from `mag`
  (`om += len * w`), identical to §2.8.3.
- **`s ∈ 102..123` (Sparse-1, `w = (s - 102) + 2 ∈ 2..=22`, `2 + w` `mag` bits):**
  Read 2-bit unsigned lane index `j` and `w`-bit unsigned `rem` LSB-first from
  `mag` (`om += 2 + w`). If `j < len`, lane `j` has `|v_j| = rem + 1` (all other
  lanes `0`); on `gi == 15` with `j == 3`, all lanes remain `0` and `0` sign
  bits are consumed.
- **`s ∈ 123..144` (Sparse-2, `w = (s - 123) + 2 ∈ 2..=22`, `len + 2 * w` `mag` bits):**
  Read `len`-bit mask `nz4` followed by two `w`-bit unsigned values `rem0, rem1`
  LSB-first from `mag` (`om += len + 2 * w`). If `popcount(nz4) == 2` with set
  bit indices `j0 < j1 < len`, set `|v_{j0}| = rem0 + 1` and `|v_{j1}| = rem1 + 1`;
  for any other `nz4` (corrupt stream), all lanes remain `0` and `0` sign bits
  are consumed.

**Magnitudes and signs:** Walk `(block, ch, gi = 0..count)` in order with
independent bit cursors `om = 0` in `mag` and `os = 0` in `sgn`. Decode
`|v_0..len|` as above (clamping any out-of-range symbol to `143`). For each lane
`j = 0..len` in order with `|v_j| != 0`, read 1 sign bit `neg` from `sgn`
(`os += 1`) and write `q[b][ch][ZIGZAG[1 + 4*gi + j]] = -i32(|v_j|)` if
`neg == 1` else `i32(|v_j|)`. Reject `om > mag.len() * 8` or `os > sgn.len() * 8`
as `Corrupt`.

### 2.9 Superblocks (feature `superblocks`)

A lossy payload may code some aligned groups of 8x8 blocks as one larger
DCT: 16x16 (2x2 blocks), 16x8 (two blocks side by side: 16 wide, 8 tall) or
8x16 (two stacked blocks). The 8x8 blocks of a merged block are its
*parents*. Entropy coding, lanes, contexts and the DC image are unchanged:
a merged block's coefficients travel in its parents' 64-slot units and
DCs. The reference encoder uses superblocks in the Compact tier.

A merged block requires feature 7 (`superblocks`). Reject a merge without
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

**2.9.3 Block codes.** With a fourth DC channel (`block_control` 1 exact or 2
keep), none of a merged block's parents may be bypassed (code 1); anything
else is `Corrupt`.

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
  `(v, u)` is `X[v][u] = q * D[v][u]`, where the quantized value `q` (an i32,
  exact in f32) is unit `(v / 8) pw + u / 8`'s raster slot `8 (v % 8) + u % 8`,
  except that the quadrant origins `(8 py, 8 px)` of units `p > 0`
  take unit 0's raster slot `8 py + px` (unit `p`'s slot 0 holds its DC).
  Every AC slot of every parent is used exactly once.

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
sign of a zero, which no later stage observes. Every SIMD tier computes the
same operations lane by lane.

### 2.11 Small transforms (feature `small_transforms`)

A lossy payload may code a color plane of an 8x8 block (its *parent*, as in
2.9) as four 4x4 DCTs instead of one 8x8 DCT, chosen per parent and plane. The
same partition map carries superblock merges (2.9), so one payload combines
both. Entropy coding, lanes, contexts and the DC image are unchanged: a 4x4
plane's coefficients travel in the parent's 64-slot unit and DC.

Splitting a plane into four 4×4 transforms requires **feature 10**
(`small_transforms`; feature 7 gates superblock merges, and feature 11 gates
only `alpha_interpretation`). Reject a split without feature 10 as `Corrupt`.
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
the Haar's 1/2.) The dequantized coefficient is `X[i] = q[i] * F[i]`, `q[i]`
the quantized value (exact in f32). `F[0]` equals the 8x8 block's DC factor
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
zero differs, which no later stage observes). Every SIMD tier computes the same
operations lane by lane.

## Exact blocks in lossy files

Lossy setup's `block_control` field selects bypassed 8×8 parent blocks via the
fourth DC channel (`0 = coded`, `1 = bypass`; any other value is `Corrupt`, and
no merged superblock parent may have code `1`):

- **`block_control = 1` (Exact):** requires `RGB` or `RGBA` with `U8` samples,
  declared feature `1` (`exact_blocks`), and a role-3 exact descriptor in setup
  ([settings.md](settings.md#22-lossy-setup)).
- **`block_control = 2` (Keep):** valid on any lossy layout; whenever any
  block in a group has control `1`, reference pixels (from `F_PREVIOUS` or
  `FRAME_REFERENCE`) MUST be supplied (`Corrupt` otherwise).

**Complete assembly algorithm:**
1. **AC stream consumption:** A decoder still decodes the AC group's coefficient
   stream in full (emitting zero AC for bypassed blocks is a writer optimization,
   not a stream-skip rule).
2. **Exact placement (`block_control = 1`):** Inside each spatial tile,
   `TILE_BEGIN` (kind 65) gives one `count` per group in tile-local group order.
   For each group, verify that the number of DC blocks with control `1` equals
   its declared `count` (`Corrupt` otherwise). Accumulate `tile_base` = sum of
   counts of earlier groups in the tile. Decode the tile's packed `RGB U8` exact
   stripes (width `8 * packed_block_width`, height
   `8 * ceil(sum(counts) / packed_block_width)`). For the `i`-th bypassed parent
   block in parent raster order within the group (`k = tile_base + i`), copy the
   8×8 RGB block at packed block coordinates
   `(row = k / packed_block_width, col = k % packed_block_width)` directly into
   that parent's output pixels (clipped to the group's right/bottom edge) and
   interleave the separately decoded alpha plane if `RGBA`.
3. **Keep placement (`block_control = 2`):** After ordinary color/alpha
   reconstruction, for every parent block with control `1`, overwrite **all**
   stored channels of that parent's clipped rectangle directly from the
   reference image at the matching canvas coordinates.
