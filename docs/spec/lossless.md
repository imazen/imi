# Lossless and bounded numeric coding

[Format guide](../../SPEC.md)

## 2. DATA chunk

A `DATA` payload always uses the framed layout in [SPEC_V1.md](../../SPEC_V1.md#2-payload-setup):
`setup_len`, immutable setup (`numeric_setup` or `lossy_setup` + optional
`scoped_checks`), directory placement prefix (`0 none` / `1 tail` / `2 front`),
and then framed spatial tiles (`TILE_BEGIN` 65, framed unit objects 51/53/55/57/59,
model definitions 63, ignorable even objects, `TILE_END` 67). Tile traversal order
can visit multiple rows inside one tile column before advancing to the next tile
column (`SPEC_V1.md` §5.1).

The subgrammar below defines the **`numeric_head`** embedded inside standalone
[numeric setup](numeric.md#21-numeric-setup) (and, with `lanes`, `stripe_rows`,
and `group_cols` omitted and `present` restricted to bits `0..=1`, inside nested
lossy numeric model definitions of record `63`):

```
present      varint    bit 0: palette stripes may occur (2.5);
                       bit 1: a head record list follows the models;
                       bit 2: H_NO_RANS (standalone only; requires bit 3 or 6,
                              lanes = 1; omits maps, models_len and models);
                       bit 3: H_ZSTD_GROUPS (standalone only, filters.md);
                       bit 4: H_ZSTD_DICT (standalone only, zstd.md);
                       bit 5: H_ADAPTIVE_MODELS (standalone only, numeric.md);
                       bit 6: H_FAST_LZ (standalone only, filters.md);
                       other bits: Unsupported
lanes        u8        L, 1..=16 (standalone only; omitted in record 63)
stripe_rows  varint    H > 0 (standalone only; omitted in record 63)
group_cols   varint    G: 0 = no column groups, else 1..width-1 (standalone only)
channel maps [unless H_NO_RANS] per coded channel (2.1): mode u8, bits u8,
             value (u16 for 8- and 16-bit samples, u32 for 32- and 64-bit
             samples), then for map mode 9 its value table (varints)
models_len   varint    [unless H_NO_RANS, or H_ADAPTIVE_MODELS with bit 0 clear]
                       bytes of the models bit stream
models       [when models_len present] bit stream: one model per slot
             (section 3; omitted when H_ADAPTIVE_MODELS is set), then, when
             present bit 0 is set, the palette index model (depth 8, no cross
             context); writers pad the last byte with zero bits, decoders
             ignore what follows the last model (3.3)
records_len  varint    (present bit 1) bytes of the head record list
records      (present bit 1) the head record list (section 1):
               id 19  (critical) near-lossless bounds (2.6; feature
                      near_lossless; forbidden under H_NO_RANS or nested)
               id 35  (critical) template palette tables (2.14; feature
                      template_palettes; forbidden under H_NO_RANS or nested)
               legacy ids 10 and 12: Corrupt; legacy id 37 / other odd ids:
               Unsupported; other even ids: skipped
```

In standalone numeric setup, `adaptive_table` (bit 5) and `zstd_shared_field`
(bit 4) immediately follow `records` (in that order), followed by optional
`scoped_checks`. The framed kind-59 stripe objects then follow the directory
placement prefix in spatial-tile order (`SPEC_V1.md` §§5.1–6).

### 2.1 Channel maps

The *coded channels* are the image's channels, except that a 64-bit sample
type (Extended 0.2) codes each channel as two 32-bit words: with `C`
channels, coded channel `c` is the hi word of channel `c` and coded channel
`C + c` its lo word. The DATA head has one map per coded channel, in coded
channel order. Each coded channel is coded with `bits` significant bits
(0..=container depth `D`, where `D` = 8 for u8/i8, 16 for u16/f16/i16 and 32
for u32/i32/f32 and for the words of u64/i64/f64). The decoder expands a
coded value `s` to the container sample (or word) `x`:

| mode | name      | expansion                                         |
|------|-----------|---------------------------------------------------|
| 0    | Lsb       | `x = s`                                           |
| 1    | Shift     | `x = s << (D - bits)`                             |
| 2    | Replicate | `s` bit-replicated to `D` bits (`s<<(D-n) \| s>>(2n-D) ...`) |
| 3    | Scale     | `x = (s * (2^D - 1) + (2^bits - 1) / 2) / (2^bits - 1)` |
| 4    | Const     | `x = value`, an order-domain value like every expansion here (step 4 of section 4 maps it back); the channel is not coded (alpha, and the lo word of a 64-bit channel) |
| 5    | F16InF32  | f32 only, bits = 16: `s` is an ordered f16; `x` = that half value widened exactly to f32 (NaN payload shifted up 13 bits) |
| 6    | UnormF32  | f32 only, bits 1..=16: `x` = f32 bits of `s as f32 / (2^bits - 1) as f32` (IEEE single division) |
| 7    | Offset    | 32- and 64-bit samples only, feature `offset_map`: `x = (value + s) mod 2^32` |
| 8    | FloatShift | feature `float_shift`; f16 or f32 only, bits 1..=D-1: `x = order_D(order_n(s) << (D - n))` with `n = bits` (below) |
| 9    | Table     | feature `value_tables`; any sample type: `x = T[min(s, value)]`, `T` the channel's value table of `value + 1` entries (below) |

For 32-bit coded words, Replicate and Scale are allowed with `bits <= 16`
(e.g. 8-bit data stored as `v * 0x01010101`). Any other mode is `Corrupt`
(closed, 0.3).

**Validity.** `bits <= D` for every map, and per mode (anything else is
`Corrupt`): Lsb any `bits`; Shift `bits >= 1`; Replicate and Scale
`bits >= 1` (and `<= 16` for 32-bit words); Const only for alpha and the
lo word of a 64-bit channel; F16InF32 only for f32 samples, `bits = 16`;
UnormF32 only for f32 samples, `bits` 1..=16; Offset only for 32- and 64-bit
samples; FloatShift only for f16 and f32 samples, `bits` 1..=`D - 1`.
`value` is read for every map and used by **Const** (order-domain constant),
**Offset** (base offset), and **Table** (`value = entry_count - 1`, followed by
the delta-coded table `T` below); writers write `0` for all other modes.

**Const values are order-domain values.** The expansions above produce the
order-mapped sample `o` (below), and Const's `value` is such an `o`: a
decoder applies the order map inverse to it as to any expanded value. For
an f16 channel, `value = 0x3C00` outputs 1.0 (non-negative halves map to
themselves) and `value = 0x8000` outputs the half `0xFFFF`.

This is how 10- and 12-bit content in 16-bit containers costs no more than
its real precision whether it is MSB-aligned (Shift), bit-replicated
(Replicate), range-scaled (Scale) or LSB-aligned (Lsb with bits < 16), and
how 0/max alpha codes as a 1-bit channel. The encoder picks the smallest
`bits` whose mapping reproduces every sample exactly.

**Const vs depth-0 `Lsb` slots:** `MapMode::Const` (mode `4`, valid only for
alpha or 64-bit lo words) omits the channel from the slot list completely (so
an RGBA image with `Const` alpha has **3** coded slots and **3** models, never
4). By contrast, an ordinary `MapMode::Lsb` (mode `0`) with `bits = 0` IS a
present coded slot in the slot list and carries a model whose hybrid-integer
value alphabet has `2^0 = 1` value symbol (symbol `0`) followed by its run
tokens (`k = 0, m = 0`).

Samples are first mapped to order-preserving unsigned integers (each an
involution); maps apply to the result `o`:

* f16: `o = v ^ ((v >> 15) * 0x7FFF)`
* f32: `o = v ^ ((v >> 31) * 0x7FFF_FFFF)` (float maps 5 and 6 are defined on
  the float and then mapped)
* i8: `o = v ^ 0x80`; i16: `o = v ^ 0x8000`; i32: `o = v ^ 0x8000_0000`
* u8, u16, u32: `o = v`
* u64, i64, f64: the sample `v` splits into its hi word `h = v >> 32` and
  lo word `l = v mod 2^32`. The hi word maps like a 32-bit sample of the same
  kind (u64: `h`; i64: `h ^ 0x8000_0000`; f64: the f32 map on `h`); the lo
  word is coded as is (`o = l`). Float maps 5 and 6 do not apply to either
  word.

> **Baseline vs wide byte-filter float order maps (do not confuse!):**
> Baseline rANS (`lossless.md`) flips only the low `D - 1` bits of negatives
> (an involution that keeps the sign bit); wide byte filters 12–13
> ([byte-filters.md](byte-filters.md#wide-words)) flip all bits of negatives
> and flip the sign bit of non-negatives (`!v` vs `v ^ MSB`, monotone total
> order). Compare on IEEE binary32:
>
> | Value | Raw `u32` | Baseline rANS `o` | Wide filter 12/13 `ord` |
> |---|---|---|---|
> | `-NaN` | `0xFFFF_FFFF` | `0x8000_0000` | `0x0000_0000` |
> | `-1.0` | `0xBF80_0000` | `0xC07F_FFFF` | `0x407F_FFFF` |
> | `-0.0` | `0x8000_0000` | `0xFFFF_FFFF` | `0x7FFF_FFFF` |
> | `+0.0` | `0x0000_0000` | `0x0000_0000` | `0x8000_0000` |
> | `+1.0` | `0x3F80_0000` | `0x3F80_0000` | `0xBF80_0000` |

The lo word is not order-mapped so that zero low bits stay zero whatever the
sign: f64 samples widened from f32 code a 3-bit lo word under a Shift map
for negative samples too. Prediction treats the two words as independent
32-bit channels ([Sample types](numeric.md) discusses and
measures the cost).

**FloatShift** (map 8) codes floats whose low `D - n` raw bits are zero in
every sample (BitRound, GDAL DISCARD_LSB) at `n` bits whatever their signs.
`order_D` is the float order map above (f16 for `D` = 16, f32 for 32) and
`order_n(t) = t ^ ((t >> (n - 1)) * (2^(n-1) - 1))` is the same map on an
`n`-bit sign-magnitude pattern; both are involutions. So `s` is the top `n`
raw bits ordered as an `n`-bit float, the decoder's sample (after the order
map inverse of step 4) is exactly `order_n(s) << (D - n)`, and NaN payloads,
signed zeros, infinities and subnormals round-trip bit for bit. Shift on
ordered values cannot do this for negative samples: the order map turns
their zero low bits into ones. Prediction, contexts and tokens see `s` as
any `n`-bit slot (residuals modulo `2^n`, so `-0` sits next to `+0`). Map 8
is gated syntax of feature `float_shift` (0.1): in a file that does not
declare it, map 8 is corrupt. Map 7 likewise needs `offset_map`.

**Value tables** (map 9) code a channel that uses few of its container's
values, whatever their pattern: each sample codes the index of its value
among the values the channel uses. The map's `value` is the table's entry
count minus one; the table `T` follows the map's value field in the head:

```
T[0]         varint    t0: T[0] = t0
T[i], i > 0  varint    ti: T[i] = T[i-1] + 1 + ti
```

so the entries are strictly increasing ordered values `o`. A table has
`1..=65536` entries and no more than `2^D`; each entry is below `2^D` (else
`Corrupt`), and `bits` is the fewest bits that index every entry,
`ceil(log2(value + 1))` (0 for one entry; any other `bits` is `Corrupt`).
A coded value `s` expands to `T[min(s, value)]`: indices past the last
entry expand to the last entry, so every coded value has a sample. As for
the other maps, the order map inverse then gives the sample (64-bit
samples: per word, as above). The reduction an inter frame applies to its
reference (`reduce`, section 4) is the index of the greatest entry at most
`o`, or 0 when `o < T[0]`: exact for every value in the table and defined
for every other. Map 9 is gated syntax of feature `value_tables` (0.1).
Near-lossless bounds do not apply to it (2.6), and the nested heads of a
lossy payload do not have it (2.8).

Value tables generalize the regular maps: Shift, Replicate, Scale and
FloatShift each describe one regular sparse set of values, a table any.
Half floats from tone-mapping inverses and network outputs, and single
floats decoded from Radiance RGBE files, use a few hundred to a few
thousand distinct values per channel; their indices predict like a smooth
image (historical 2026-10-15 value-table study).

### 2.2 Slots

The coded channels form slots in this order:

* Gray, GrayAlpha: `[Y]` then alpha unless its map is Const.
* RGB, RGBA: `[G, R, B]` then alpha unless its map is Const.
* CMYK: `[C, M, Y, K]`, all four ordinary color slots.
* Oklab, OklabAlpha: `[L, a, b]` then alpha unless its map is Const.
* Perceptual, PerceptualAlpha: `[C0, C1, C2]` (native component order) then alpha unless its map is Const.
* Scalar: one numeric component with no color transform or alpha.
* 64-bit samples: the slots of the hi words in the order above, then those
  of the lo words in the same order, each unless its map is Const (at most
  eight slots). The color slots are the hi words: RGB decorrelation (2.4)
  uses their first three slots; cross context (3.1) uses each model's color
  slots (`1 <= s < color_slots`) and never alpha, lo words, or palette indices.

Slot `s` has depth `n_s = bits` of its channel. Color decorrelation (2.4) is
allowed only for RGB/RGBA when the three color slots have equal depth. CMYK,
Oklab, and Perceptual use decorrelation mode 0; the cross context may still
reference slot 0 from any later color slot (`1 <= s < color_slots`, including
CMYK K and Perceptual components 1–2).

### 2.3 Stripes and lanes

Rows are split into stripes of `H` rows (the last may be shorter). Stripes
share nothing but the models: no prediction, context or entropy state
crosses a stripe boundary, so stripes decode in parallel.

With `G > 0` each stripe is further split into `NG = ceil(width / G)`
column groups: group `g` covers columns `[g*G, min((g+1)*G, width))`. A
group is coded exactly like a stripe of an image as wide as the group (its
own decorrelation mode, row predictors, lanes and streams); groups share
only the models. Nothing crosses a group boundary, so the groups of a stripe
decode in parallel, and a column range needs only its groups. With `G = 0`
there is one group, the whole width.

Each group is split into `L` lanes of columns. With group width `gw`, lane
width `lw = ceil(gw / L)`; lane `l` covers the group's columns
`[l*lw, min((l+1)*lw, gw))` and may be empty. Active lanes are the non-empty prefix. Within a lane, positions are
visited in *lane order*: row by row, left to right. A *step* is the pair
(row, lane-local column x); all lanes advance through steps together.

Neighbors and contexts are lane-local: the left neighbor of lane column 0 is
not the previous lane's last column.

Nested lossless images inside a lossy file (DC, alpha) use the column
groups the [lossy setup](settings.md#22-lossy-setup) prescribes: none without
lossy column groups, else `G / 8` (DC image) and `G` (alpha image).

### 2.4 Stripe layout

```text
ordinary baseline stripe:
  decor        u8        0..=3 (0 unless RGB/RGBA equal-depth color slots),
                         4 (adaptive color stripe, 2.4.1; feature 15)
  weights      [decor=4] LSB-first per-lane weight bitstream (2.4.1)
  predictors   ceil(rows / 2) bytes, 4 bits per row (low nibble first; unused
               high nibble on odd rows is ignored by baseline, zero in writers):
               0..=6 (or 0..=9 in eligible inter frames, section 4);
               row 0 must be 0 (W), or 7 in eligible inter frames
  stream_lens  num_slots x varint   ALL slot lengths precede ALL streams;
                                    each length counts bytes including states
  streams      num_slots streams    each stream = active x LE32 initial states
                                    (>= 65536), then remaining bytes as LE16
                                    words (even remainder; odd is Corrupt)
```

For palette stripes (`decor = 0x80`, §2.5), one `stream_len` varint precedes
the single palette-index stream. For template palette stripes (`decor ∈ {0x81,
0x83, 0x84}`, [special.md](special.md)), there is NO `stream_len` varint: the
entire remainder of the unit body after the entries/typical-row bitmap is the
single rANS stream (empty when every row is typical).

**Baseline vs adaptive terminal checks.** In baseline rANS (and nested DC/alpha
stripes), reading past a stream's available words or ending with a nonzero
remaining zero-run count is `Corrupt`; trailing unread words at the end of a
valid stream are ignored. (Adaptive rANS models in [numeric.md](numeric.md)
enforce the stricter exact-word and final-state `== 65536` check.)

### 2.4.1 Adaptive color stripes (feature `adaptive_color`)

An adaptive color stripe (`decor = 4`) applies a reversible per-lane integer
lifting transform to the three 8-bit color slots `(G, R, B)` in pixel space
before spatial prediction, instead of fixed residual decorrelation (`1..=3`).

**Eligibility.** A stripe with `decor = 4` is valid only when:

* the file's header declares feature 15 (`adaptive_color`, 0.1),
* the payload is a standalone lossless image (not a nested DC, alpha or
  exact-block head of a lossy payload),
* the channel layout is RGB or RGBA with three 8-bit color slots `[G, R, B]`
  (`slot_bits[0..3] = [8, 8, 8]`),
* the payload carries no near-lossless bounds (2.6), and
* every row predictor in the stripe is intra (`0..=6`; inter predictors
  `7..=9` are `Corrupt`).

Any violation is `Corrupt`.

**Weight bitstream.** Immediately after `decor = 4` and before `predictors`
sits an LSB-first bitstream encoding `3 * active` signed integer weights in
`-127..=127`, where `active` (`1..=L`) is the number of non-empty lanes in
the stripe (or column group, 2.3), in order: `gr[0..active]`,
`gb[0..active]`, `rb[0..active]`.

Each sequence predicts lane `0` from its default (`32` for `gr`, `16` for
`gb`, `16` for `rb`) and lane `l > 0` from `w[l - 1]`:

* `flag` (1 bit) = `0`: followed by 4-bit unsigned `u`; `w = pred + (u - 8)`.
  If `w` is outside `-127..=127`, the stripe is `Corrupt`.
* `flag` (1 bit) = `1`: followed by 8-bit two's-complement `raw` (`i8`);
  if `raw == -128`, the stripe is `Corrupt`.

The final byte is padded to a byte boundary with zero bits; any non-zero
trailing padding bit is `Corrupt`. Unused lanes `l >= active` take weight `0`.

**Reconstruction.** Entropy decoding and spatial prediction (sections 3 and 4)
run with residual decorrelation `0` in the transformed domain `(G, R', B')`,
so every spatial predictor reads reconstructed transformed values `(G, R', B')`
for slots `0..3` (and unchanged values for any later slots such as alpha or
64-bit low words). Before channel-map expansion (step 4 of section 4), each
pixel in lane `l` recovers `(G, R, B)` in `0..=255` via exact arithmetic:

```
gs = G - 128
R  = (R' + ((gr[l] * gs) >> 5)) & 0xFF
rs = R - 128
B  = (B' + ((gb[l] * gs + rb[l] * rs) >> 5)) & 0xFF
```

where `>> 5` is arithmetic right shift (floor division by 32). Because
`|w| <= 127` and `gs, rs in -128..=127`, `|gb * gs + rb * rs| <= 32512 <= 32767`,
so signed 16-bit arithmetic never overflows.

### 2.5 Palette stripes

A stripe with at most 256 distinct slot tuples may code an index plane
instead of its slots. Allowed only when head present bit 0 is set and every
slot has depth <= 16.

```
decor        u8        0x80
count        u8        n - 1 (n = 1..=256 entries)
entries      n entries; per entry, per slot in slot order: the coded value
             (u8 if the slot depth <= 8, else u16 LE), < 2^n_s
predictors   as in 2.4
stream len   varint
stream       one stream (section 3) coded with the palette index model
```

The index plane is one 8-bit slot (Lsb map, no decorrelation) and is
decoded and reconstructed like any slot (sections 3 and 4) with depth 8.
Each reconstructed index `i` selects entry `i` (entry 0 when `i >= n`), whose
slot values then go through the channel maps (step 4 of section 4) like
decoded coded values.

### 2.6 Near-lossless images (feature `near_lossless`)

A payload whose head carries record 19 codes some channels
**near-lossless**: closed-loop residual quantization in the predictive path
above, as in [JPEG-LS](../REFERENCES.md#standards-and-format-specifications) NEAR. The record is gated syntax of feature
`near_lossless` (0.1): in a file that does not declare it, it is corrupt.
Its payload is one varint bound `δ` per channel (container channel order),
in coded units of that channel, and nothing else. Bounds are defined for
u8, u16, u32 and i32 samples only; with any other sample type (floats, i8,
i16, 64-bit) the record is corrupt.

* `δ = 0`: the channel is coded exactly (sections 3-4 unchanged).
* `δ > 0` requires a coded channel whose map is neither Const nor Table
  (map 9: its indices have no uniform step) and `δ <= 2^(n-1) - 1` for its coded depth `n`
  (so channels of at most 1 bit are exact). At least one channel has
  `δ > 0`. Anything else is corrupt. A slot has the bound of its channel.
* Payloads with bounds never use predictors 7..=9 (section 4); a frame may
  still keep the previous canvas outside its rectangle.
* Palette stripes (2.5) code exact values; bounds do not apply to them.
* Nested DC, alpha and exact-block images of lossy payloads carry neither
  record 19 nor maps 8 and 9 (a decoder rejects any there as corrupt, 2.8).

**Decoding.** Entropy decoding and decorrelation (section 4 steps 1 and 2,
modulo `2^n`) are unchanged. In step 3, a slot with `δ > 0` reads its
residual `d` as the quantized residual `q = sext_n(d)` (`d` as an `n`-bit
two's-complement value) and reconstructs

```
v = clamp(pred + q * (2δ + 1), 0, 2^n - 1)
```

in exact integer arithmetic instead of `(pred + d) mod 2^n`; prediction
reads reconstructed values as always. 64-bit signed arithmetic suffices
(`|q| <= 2^(n-1)`, `2δ + 1 < 2^n`). Because `0 <= pred <= 2^n - 1`, any
product of magnitude at least `2^n` clamps to an end of the range, so a
SIMD decoder may saturate `|q| (2δ + 1)` at `2^n` (or at its lane maximum)
without changing the result. Step 4 (channel maps) is unchanged.

**Bound.** An encoder that predicts from the values a decoder reconstructs,
and codes `q = sign(e) * floor((|e| + δ) / (2δ + 1))` for `e = x - pred` (`x`
the source coded value), gets `|v - x| <= δ` for every sample: `q` is `e /
(2δ + 1)` rounded to nearest (an odd step has no ties), and the clamp only
moves `v` toward `[0, 2^n - 1]`, which contains `x`. For `δ >= 1`, `|q| <
2^(n-1)`, so `q mod 2^n` round-trips through `sext_n`. A file with bounds
from such an encoder therefore states, per channel, the largest coded error
of every sample (the format cannot check this; a decoder reconstructs
whatever residuals it is given).

**Sample units.** The coded bound becomes a bound in sample units through
the channel map: Lsb and Offset maps and the i32 order map preserve
differences; a Shift map multiplies them by `2^(D - n)`; Replicate and Scale
by at most the largest expansion step of `δ` coded steps. The reference
encoder takes a bound in sample units and writes the largest coded `δ`
whose expansion stays within it (5. Encoder notes). Float channels (f16,
f32) are always exact: their coded values are order-mapped bit patterns,
where an integer step has no physical meaning. Error-bounded floats go
through a declared integer quantization: store the quantized integers as
u16/u32/i32 samples and describe the dequantization (scale, offset) as
metadata.

**Parallelism and SIMD.** The quantization loop runs inside each stripe and
column group, which still share nothing, and the 16 lanes stay independent;
the change to a vector decoder is a sign extension, a multiply and a clamp
after the prediction.

### 2.7 Unit records (V4 `DATA` framing)

Use the `DATA` framing in [SPEC_V1 §§4–6](../../SPEC_V1.md#4-one-model-definition-and-one-model-id-at-use).
The framed object kind IDs in `DATA` remain assigned from the canonical registry
above: `51` (`UNIT_DC`), `53` (`UNIT_ALPHA`), `55` (`UNIT_AC`), `57`
(`UNIT_EXACT`), `59` (`UNIT_STRIPE`), `63` (`MODEL_DEFINITION`), `65`
(`TILE_BEGIN`), and `67` (`TILE_END`).

Inside a lossless stripe record (`UNIT_STRIPE`, including nested DC and alpha
stripes) or compact rANS lossy AC record, trailing unread words at the end of a
valid entropy stream are ignored so region decodes that stop early agree with
full decodes; writers emit none. A compact rANS payload is still a whole number
of 16-bit words, and an exact record must end where its record ends; otherwise
the file is `Corrupt`.

For template palettes (including 1-bit bilevel scans) see
[template palette coding](special.md).

## 4. Reconstruction

Per stripe row, per active lane, per lane column `x`:

1. `d_s = unzigzag(u_s) mod 2^n_s` for each slot, where
   `unzigzag(u) = (u >> 1) ^ -(u & 1)`.
2. Undo decorrelation on (G, R, B) residuals (mode from the stripe):
   * 1: `R += G; B += G`
   * 2: `R += G; B += R` (new R)
   * 3: `R += G; B += floor((sext(R) + sext(G)) / 2)` (new R; `sext` = signed
     `n`-bit value)
   all modulo `2^n`.
3. For each slot, predict from lane-local neighbors of the reconstructed
   coded values and add: `v = (pred + d) mod 2^n`; near-lossless slots
   (2.6) instead reconstruct `v = clamp(pred + sext_n(d) (2δ + 1), 0, 2^n - 1)`.

Neighbors: `N` above, `W` left, `NW`, `NE`. On stripe row 0, the predictor
is W (or 7 in inter frames) with `W = 0` at `x = 0`. Otherwise at `x = 0`: `W = NW = N`; at
the lane's last column: `NE = N`.

| id | predictor                                                   |
|----|-------------------------------------------------------------|
| 0  | W                                                           |
| 1  | N                                                           |
| 2  | floor((W + N) / 2)                                          |
| 3  | MED (LOCO-I): `min(W,N)` if `NW >= max(W,N)`, `max(W,N)` if `NW <= min(W,N)`, else `W + N - NW` |
| 4  | `(W + N - NW) mod 2^n`                                      |
| 5  | Paeth (PNG), ties prefer W, then N                          |
| 6  | floor((W + NE) / 2)                                         |
| 7  | inter frames only: `R` (the reference)                      |
| 8  | inter frames only: `(W + R - RW) mod 2^n`                   |
| 9  | inter frames only: `(N + R - RN) mod 2^n`                   |

4. Expand each coded value through its channel map (2.1) and apply the
   order map inverse (f16, f32, i8, i16, i32, and the hi word of 64-bit
   samples). Const channels output their value. A 64-bit sample is
   `(hi << 32) | lo`.

Inter frames (an `fRAM` frame with presence bit 0, section 1.3): predictors
7..=9 predict from the reference `R`, the previous frame's pixel at the same
position (the decoder's canvas under the frame's rectangle), as a coded
value of this image: `R = reduce(o) mod 2^n` with this slot's channel map
(2.1) and depth `n`, where `v` is the canvas sample of the slot's channel
(its raw bits; every frame has the canvas's sample type) and `o` its
order-mapped value (2.1). The map is this frame's: a frame's maps need not
match the previous frame's, and `reduce` takes whatever the canvas holds.
With `D` the container depth (8, 16 or 32) and integer arithmetic exact:

| map | `reduce(o)` |
|---|---|
| Lsb | `o` |
| Shift, Replicate | `o >> (D - n)`: the top `n` bits (Replicate does not round) |
| Scale | `floor((o * (2^n - 1) + floor((2^D - 1) / 2)) / (2^D - 1))` (64-bit integers) |
| F16InF32 | if `v` is the F16InF32 widening (2.1) of a half `h` (any half: subnormals, signed zeros, infinities, NaNs whose payload's low 13 bits are zero), `order16(h)` (the f16 order map, 2.1); otherwise 0 |
| UnormF32 | with `f` the f32 whose bits are `v` and `c = 2^n - 1` as an f32 (exact), `t = f * c + 0.5` in f32 (a multiply then an add, each rounded); 0 unless `t >= 0` (NaN fails it), else `t` truncated toward zero to an unsigned 32-bit integer, saturating at `2^32 - 1` (+infinity included) |
| Offset | `(o - value) mod 2^32` |
| FloatShift | `order_n(v >> (D - n))`: the top `n` raw bits, ordered as an `n`-bit float (2.1) |
| Const | (a Const channel is not a slot) |

Values a map cannot represent reduce as written: Lsb keeps the low bits
(through the final `mod 2^n`), Shift and Replicate drop the low bits, Scale
rounds to the nearest step, Offset wraps, F16InF32 gives 0 and UnormF32
rounds and saturates. Under every other map a float's NaN payloads,
infinities and signed zeros are bit patterns like any other: their
order-mapped bits reduce. `RW` is the reference left of the pixel and `RN`
the one above, with the edge rules of `W` and `N` (lane-local; at a lane's first
column `RW = RN`; on stripe row 0 `RN = R`). On stripe row 0, predictor `0` (`W`)
is always allowed, and predictor `7` (`Ref`) is also allowed on eligible inter
stripes; all other predictors on row 0 are `Corrupt`. A decoder writing in place
into the canvas reads a row's reference before overwriting the row (and keeps it
for the next row's 8 or 9). Predictors `7..=9` are forbidden (`Corrupt`) outside
inter frames, and are ALSO forbidden on palette stripes (`0x80`), template
palette stripes, adaptive color stripes (`decor = 4`), near-lossless bounded
stripes (record 19), and 64-bit sample images (`u64`/`i64`/`f64`). 32-bit
frames may use them as specified (the reference encoder writes them only for
samples of at most 16 bits).
