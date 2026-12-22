# Entropy coding and seed tables

[Format guide](../../SPEC.md)

## 3. Entropy coding: interleaved rANS

Per stripe and slot there is one stream:

```
initial states   u32 per active lane, each >= 2^16
words            u16 sequence
```

Each active lane `l` holds a state `x_l` in `[2^16, 2^32)`. Tables have
`M = 2^10` slots (adaptive models in [numeric.md](numeric.md) may use `M = 2^9`).
In baseline rANS, `P_NSUM_STD`, and `P_CRES_L9`, inactive lanes and positions
past a lane's width decode nothing. (`P_NCTX_U8` and `P_NCTX_U16` explicitly
override this: all 16 lanes decode every padded step, and `P_NCTX_U8` adds raw
wrapping 8-bit residuals without unzigzagging; see [numeric.md](numeric.md#unified-canonical-predictor-numbering-clusteredres--northonly-contexts).)

### 3.1 Decoding one step

For every step, first the *token phase* runs over lanes in ascending order,
then the *extra-bits phase* runs over lanes in ascending order. Whenever a
state drops below `2^16`, it is renormalized with the next word of the
stream: `x = (x << 16) | word`. Words are therefore consumed in order
(step, phase, lane). At most one word is read per lane per phase.

A lane that is inside a zero run skips the step (decrement its run counter,
output 0) and takes part in neither phase.

Token phase for lane `l` at lane column `x`, stripe row `r`:

```
T(v) = min(v >> ctx_shift, 2^16)        # baseline: T(v) = v
uw = (x > 0) ? T(u[r][x-1]) : 0       # this slot, this lane
un = (r > 0) ? T(u[r-1][x]) : 0
sum = (x>0 && r>0) ? uw + un
    : (x>0)        ? 2*uw
    : (r>0)        ? 2*un
    :                0
if cross: sum += T(u0[r][x])           # slot 0 residual, same position
class = min(bit_length(sum), 15)
ctx   = ctx_map[class]                 # 0..=3
slot  = x_l mod M
(sym, freq, cum) from the table of ctx: cum[sym] <= slot < cum[sym] + freq
x_l   = freq * (x_l >> 10) + slot - cum[sym]
renormalize
```

Extra-bits phase: `n1 = min(nb, 16)` extra bits of the token (3.2) are
taken from the state: `e = x_l mod 2^n1; x_l >>= n1; renormalize`.

High extra-bits phase (extended tier only; empty when `nb <= 16`):
`n2 = nb - 16; e |= (x_l mod 2^n2) << 16; x_l >>= n2; renormalize`.

Words are consumed in order (step, phase, lane) over the token, extra and
high-extra phases.

`u` values are zigzag residuals (section 5). A value token yields
`u = base + e`. A run token yields `len - 1 = base + e`: the current position
and the next `len - 1` positions *of this lane* (in lane order, skipping
positions past the lane width, continuing across rows) are 0.

**Lane geometry & phase trace comparison across all three entropy families:**

| Family | Lane layout | Clipped / hidden positions | Zero runs | Phases per step |
|---|---|---|---|---|
| Baseline rANS, `P_NSUM_STD`, `P_CRES_L9` | Contiguous horizontal column strips of width `w_l = ceil((w - l) / L)` (no wrap past `w_l`) | Skipped (decode nothing, do not advance state) | Cross rows within the same lane, skipping past `w_l` | 1. Token (`l = 0..active`) · 2. Low extra `min(nb, 16)` · 3. High extra `nb - 16` (if `nb > 16`) |
| `P_NCTX_U8`, `P_NCTX_U16` ([numeric.md](numeric.md)) | 16 contiguous strips padded to `steps = ceil(w / 16)` | **Decoded in lockstep** on all 16 lanes (output ignored past `w_l`) | None | 1. Token (`l = 0..16`, `M = 512`) · 2. Extra (`P_NCTX_U16` only, `l = 0..16`) |
| Lossy RunLevel AC ([transforms.md](transforms.md#282-runlevel-ac-entropy-ac_coder--0)) | Interleaved 8×8 parent columns `bx = l, l+16, l+32, ...` (`active = min(bw, 16)`) | Lane stops once `r == nby` (`!live[l]`) | `ZRL` skips 4 zigzag indices; passing `eob` ends channel | 1. Token (`l = 0..active`) · 2. Low extra `min(nb, 16)` · 3. High extra `nb - 16` |

### 3.2 Tokens (hybrid integers)

A model has parameters `k` and `m`. For slot depth `n`:

```
kv = min(max(k, m), n)          # value scheme
value tokens:  2^n if kv >= n, else 2^kv + (n - kv) * 2^m
rk = max(kv, m), rm = m         # run scheme
run tokens:    2^rk + (24 - rk) * 2^m     (follow the value tokens)
```

Token `t` of a scheme with parameters (k', m) decodes as: if `t < 2^k'`,
`base = t`, `nb = 0`; otherwise `q = t - 2^k'`, `msb = k' + q / 2^m`,
`nb = msb - m`, `base = (2^m | (q mod 2^m)) << nb`.

The alphabet (value + run tokens) is at most 256 symbols. A single run token
never exceeds 2^15 positions.

### 3.3 Models

The models bit stream (section 2) holds one model per slot in slot order,
then, when the head's present bit 0 is set, the palette index model (slot
depth `n = 8`). Each model:

```
k            5 bits   0..=16
m            3 bits   0..=4
cross        1 bit    written in every model; may be 1 only in later color slots
                      (1 <= s < color_slots: RGB/RGBA slots 1..2, CMYK slots 1..3,
                      Oklab/OklabAlpha slots 1..2, Perceptual/PerceptualAlpha slots 1..2;
                      for 64-bit samples the hi words' color slots only; never alpha,
                      lo words, or palette index), else 0
ctx_shift    5 bits   present only when the slot depth n is over 16
                      (absent and 0 otherwise); any value 0..=31
ctx_map      16 x 2 bits, class 0 first
tables       one per context 0..=max(ctx_map), in context order; a context
             above max(ctx_map) has no table and is never selected
```

In a table blob that carries seed selectors (lossy files' nested DC and
alpha images, "Seed tables" below) each table starts with its selector bit.

Table: quantized symbol weights, normalized to `M`:

```
last         8 bits     highest symbol with nonzero weight
prec - 1     3 bits     mantissa precision 1..=8
for sym in 0..=last:
  e: exponent (bit length of weight; 0 = absent), coded as
     gamma(zigzag(e - e_prev) + 1), e_prev starting at 0
  if e > 1: min(e-1, prec-1) mantissa bits below the leading one
weight = 0 if e == 0; 1 if e == 1; else ((1 << nb) | mant) << (e - 1 - nb)
```

**Bit packing and `gamma(v)`.** All bit streams in entropy/model blobs are packed
**LSB-first**: bit `0` of byte `0` is read first, and an `n`-bit integer puts
its LSB in the earliest bit position. `gamma(v)` (`v >= 1`) encodes `z = floor(log2 v)`
zero bits, then one `1` bit, then the low `z` bits of `v` (LSB-first). A reader
rejects `z > 24` as `Corrupt` (so `v <= 2^25 - 1`).

Normalization (deterministic integer arithmetic, 64-bit): `W = sum(weight)`;
`f = max(1, floor(weight * M / W))` for each nonzero weight; order nonzero
symbols by weight descending, then index ascending; while `sum(f) < M` add 1
to the next symbol in that order (cycling, from the first); while
`sum(f) > M` subtract 1 from the next symbol in that order whose `f > 1`
(cycling, from the first). `cum` is the prefix sum.

**Validity.** A decoder checks each model as it reads it, before anything
decodes; each of these is `Corrupt`:

* `k > 16` or `m > 4`;
* `k` other than the scheme's `kv = min(max(k, m), n)` (3.2): writers write
  the clamped value, so `k < m` (unless `k = n`) and `k > n` are corrupt
  (`n = 8, k = 0, m = 1` is, though its `kv` would be 1);
* a scheme whose alphabet (3.2) exceeds 256 symbols;
* `cross = 1` outside the slots named above, or in the palette index model;
* in a table: `last` at or past the alphabet; a `gamma` code with more than
  24 leading zero bits; an exponent `e` outside `0..=32`; no nonzero weight;
  weight on a run token past the run cap (3.2);
* a seed selector that names no seed (see "Seed tables");
* a bit stream that needs more bits than `models_len` bytes hold.

**Padding.** After the last model the stream may end anywhere inside
`models_len` bytes. Decoders do not read or check the rest: the bits after
the last table and any further bytes are ignored. Writers pad the last byte
with zero bits and write no further byte, so `models_len` is the number of
bytes the models' bits fill (`ceil(bits / 8)`).

## Seed tables (2026-10-07)

A lossy file may replace run-level or split-Huffman AC tables, and slot tables
of its nested DC/alpha images, with immutable built-in seed tables. In each
seeded blob every table starts with one selector bit: `0` = explicit table,
`1` = seed index (LSB-first, `index_bits = 0` when `n == 1`, else
`ceil(log2 n)` bits; if the bank has no section for this `(kind, key)` or
`index >= n`, the stream is `Corrupt`). Seed and explicit forms with identical
weights/lengths have identical decoding semantics.

The [lossy setup](settings.md#22-lossy-setup) lists the nonzero bank IDs
available to this payload. Each [model definition](../../SPEC_V1.md#4-one-model-definition-and-one-model-id-at-use)
selects a declared bank or uses `0` for unseeded tables. The plane determines
the role (`AC`, `DC`, or `alpha`; seeded `exact` is `Unsupported`). Unknown
banks are `Unsupported`. Nested files have their own declarations.

### Seed bank binary layout (`IMSB`, Bank 1)

Bank 1 is the immutable binary artifact `imij/src/seeds/bank1.bin`
(XXH3-128 `705599fa656da80b0ff01dc1caa1ce2e` in [bundle.md](bundle.md)).
Its binary format is self-describing and 4-byte aligned (little-endian):

```text
bytes 0..4   magic        ASCII "IMSB"
byte  4      layout       1
byte  5      bank_id      1
byte  6      kind_count   K (number of directory entries)
byte  7      reserved     0
bytes 8..    directory    K entries of 12 bytes each:
               kind       u8     0 = RunLevel EOB (alphabet 128, syms 0..63)
                                 1 = RunLevel AC  (alphabet 128, valid AC syms)
                                 4 = SplitHuf count (17 lengths, 4 bits each)
                                 5 = SplitHuf width (23 lengths, 4 bits each)
                                 6 = Numeric/lossless rANS slot table
               key        3 x u8 [k, m, depth] for kind 6; [0, 0, 0] for 0, 1, 4, 5
               n          u32 LE seed count (1..=256)
               offset     u32 LE absolute byte offset of section (multiple of 4;
                                 first section starts at 8 + 12 * K)
sections     at each section offset:
               offs       (n + 1) x u32 LE increasing byte offsets relative to
                          the start of `data` at (offset + 4 * (n + 1))
               data       seed i occupies data[offs[i] .. offs[i + 1]]
```

- **rANS kinds (`0, 1, 6`):** Each seed slice `data[offs[i]..offs[i + 1]]` is a
  standard LSB-first quantized-weight bitstream (`last`, `prec - 1`, gamma-coded
  exponents and mantissas, normalized to `M = 1024`) decoded with the exact same
  `read_weights` parser as an explicit table (for kind `6`, the alphabet size is
  determined by `(k, m, depth)`).
- **Huffman kinds (`4, 5`):** Each seed slice is `alpha` (`17` for kind 4, `23`
  for kind 5) consecutive 4-bit LSB-first code lengths (`0..=9`), checked against
  the same Kraft inequality as an explicit Huffman table.

New bank IDs never change the meaning of old ones. The default encoder prices
the complete file and retains the unseeded candidate when smaller. Standalone
lossless use remains lab-only rather than a normative profile feature.
