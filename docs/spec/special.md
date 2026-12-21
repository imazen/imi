# Template palette coding

[Format guide](../../SPEC.md)

Template palette stripes use the same [sample mapping and stripe geometry](lossless.md),
including 1-bit bilevel and 2-color palette scans.

### 2.14 Template palette stripes (feature `template_palettes`)

A payload may code a palette stripe (2.5) of up to 256 entries (including
1-bit bilevel images via a 2-entry shared palette) with a template model
instead of predictors and tokens. Per pixel, one binary symbol says whether
the pixel's index differs from its left neighbor's, in a context of which
nearby pixels equal that neighbor. When `n >= 3`, a pixel that differs tries up
to five neighboring indices in turn, and an index none of them matches is coded
directly. A row equal to the row above codes nothing (a *typical row*).
Lossless head record 35 holds the probabilities, the optional direct-index table,
and optional shared entries. The record is gated syntax of feature
`template_palettes` (feature 13) and is corrupt in the nested images of a lossy
payload and in a rANS-free head (`H_NO_RANS`). Stripe layouts `0x81` (shared
entries without typical-row bitmap), `0x83` (own entries with typical-row
bitmap), and `0x84` (shared entries with typical-row bitmap) use it and are
corrupt without record 35; they do not need head present bit 0.

```
record 35    bit stream, LSB-first, exactly ceil(bits / 8) bytes:
  prec       3 bits    probabilities have b = 4 + prec bits (4..=11)
  binary     1 bit     1 = binary-only (n <= 2, candidate/escape fields omitted)
  per context c = 0..=1023 (phase 0):
    used     1 bit
    v_c      b bits    when used: p_c, the probability that the pixel
                       equals W (below); an unused context has p_c = M / 2
  when binary == 0:
    per context c = 0..=39 (candidate phases):
      used   1 bit
      v_c    b bits    when used: q_c, the probability that the pixel
                       equals the candidate (unused: M / 2)
    escape   1 bit
    table    when escape is 1: one table as in 3.3 over index symbols
             0..=255 (the direct-index table)
  shared     1 bit
  entries    when shared is 1: count, 8 bits, n - 1 (n = 1..=256; n <= 2 when
             binary == 1), then n entries, each per slot in slot order the
             coded value in the slot's depth bits (every slot at most 16 bits deep)
template palette stripe:
  decor      u8        0x81 (shared entries, no typical-row bitmap),
                       0x83 (own entries, with typical-row bitmap), or
                       0x84 (shared entries, with typical-row bitmap)
  count      u8        0x83 only: n - 1 (n = 1..=256; n <= 2 when binary == 1)
  entries    0x83 only: as in 2.5
  rows       0x83 / 0x84 only: ceil(rows / 8) bytes, LSB-first: bit r is 1 when
             stripe row r repeats the row above (row 0 repeats a row of index 0);
             bits past the last row are 0
  stream     the rest of the unit record: empty when every row is typical
             (Corrupt if nonempty), else one rANS stream (section 3)
```

A probability is `v` itself when `b = 11` (corrupt above `M`), else
`v * 2^(10 - b)`. Layouts `0x81` and `0x84` are corrupt when record 35 has no
shared entries; their `n` and entries are the record's.

The stripe decodes an index `i(r, c)` per pixel. Lanes and steps are those
of 2.3, and the ten template pixels `t_k = i(r + dy_k, c + dx_k)` are:

```
k          0    1    2    3    4    5    6    7    8    9
(dy, dx)  -2-1 -2 0 -2+1 -1-2 -1-1 -1 0 -1+1 -1+2  0-2  0-1
```

where `t(y, x)` is 0 for rows above the stripe (`y < 0`) and for columns
outside the group (`x < 0` or `x >= gw`), and a pixel of the current row
left of the lane's first column (`dy = 0`, `c + dx < l * lw`) reads the pixel
one row up at the same column instead (0 on stripe row 0). `W = t_9` is the
left neighbor. A typical row (its bit set in `rows`) copies the row above,
decodes no symbol and leaves every state unchanged; when every row in the
stripe is typical, `stream` is omitted (0 bytes) and every row copies the row
above. Every other row decodes, per step, these phases, each over the lanes
taking part in ascending lane order, so words are consumed in order
`(step, phase, lane)`:

1. **Phase 0**, every active lane: with
   `ctx = (W == 0) << 9 | sum over k = 0..=8 of (t_k == W) << k`,
   `p = p_ctx` and `slot = x_l mod M`, decode `m = 1 if slot >= p, else 0`,
   update `x_l = (m ? M - p : p) * (x_l >> 10) + slot - (m ? p : 0)`, and
   renormalize (3.1). `m = 0`: `i = W`. `m = 1` with `n <= 2`: `i = 1 - W`
   (`W` is 0 or 1). `m = 1` with `n >= 3`: the lane is *open*.
2. **Candidate phases** `j = 0..=4` (only when `n >= 3`): candidate `c_j` is
   `t_5, t_6, t_4, t_8, t_1` (N, NE, NW, WW, NN). An open lane takes part when
   `c_j` differs from `W` and from `c_0 .. c_(j-1)`. With
   `q = q_(8 j + min(count of k = 0..=9 with t_k == c_j, 7))`, decode
   `b = 1 if slot >= q, else 0` and update the state the same way; `b = 0`:
   `i = c_j`, and the lane is no longer open.
3. **Escape phase** (only when `n >= 3`), every lane still open: decode a
   symbol `s` with the direct-index table as a token (3.1: slot lookup, state
   update, renormalize) and set `i = s`. Without the table the escape decodes 0
   and leaves the state unchanged (all of `M` on symbol 0).

Each index `i` selects entry `i` of the stripe (entry 0 when `i >= n`), and
its slot values go through the channel maps (section 4, step 4) as in 2.5.
A unit of an inter frame decoded this way does not read the reference.

With two entries the phase 0 context is a bijection of the 10-pixel binary
template context on the values themselves, so a decoder slides that context
from step to step and prefetches the probability one step ahead.
