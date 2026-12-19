# Entropy coding and seed tables

[Format guide](../../SPEC.md)

## 3. Entropy coding: interleaved rANS

Per stripe and slot there is one stream:

```
initial states   u32 per active lane, each >= 2^16
words            u16 sequence
```

Each active lane `l` holds a state `x_l` in `[2^16, 2^32)`. Tables have
`M = 2^10` slots. Inactive lanes and positions past a lane's width decode
nothing.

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
cross        1 bit    written in every model; may be 1 only in slots 1 and
                      2 of an RGB or RGBA image (for 64-bit samples the hi
                      words' slots 1 and 2, 2.2), else 0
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

`gamma(v)`: `z` zero bits, a one bit, then the low `z` bits of `v`, where
`z = floor(log2 v)`.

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
seeded blob every table starts with one bit: 0 explicit, 1 followed by a
`ceil(log2 n)`-bit seed index. Seed and explicit forms with identical weights
have identical decoding semantics.

The [lossy setup](settings.md#22-lossy-setup) lists the nonzero bank IDs
available to this payload. Each [model definition](../../SPEC_V4.md#4-one-model-definition-and-one-model-id-at-use)
selects a declared bank or uses 0 for unseeded tables. The plane determines
the role. Unknown banks are `Unsupported`. Nested files have their own
declarations. Bank 1 uses `imij/src/seeds/bank1.bin`.
See the [table layout and identity](../SUBBLOCKS_AND_COMPACT_STREAMS.md#seed-tables).

New bank IDs never change the meaning of old ones. The default encoder prices
the complete file and retains the unseeded candidate when smaller. Standalone
lossless use remains lab-only rather than a normative profile feature.
