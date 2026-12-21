# Bilevel, Quick and template coding

[Format guide](../../SPEC.md)

These modes use the same [sample mapping and stripe geometry](lossless.md).
Follow the declared mode to read the stripe body.

### 2.10 Bilevel stripes (feature `bilevel`)

A payload may code units of two-valued pixels as *bilevel stripes*: one
binary symbol per pixel, coded with a probability that depends on ten nearby
pixels, the three-line template of [JBIG](../REFERENCES.md#standards-and-format-specifications)
(ITU-T T.82). Lossless head record 25 holds one probability per context. The
record is gated syntax of feature `bilevel` and is corrupt in the nested
images of a lossy payload. Two stripe layouts use it, each corrupt without
record 25:

* 0x81, a *bilevel stripe*: the payload's only slot has depth 1 (a 1-bit gray
  image, with or without a Const alpha map); the decoded value is that slot's
  coded value (else corrupt).
* 0x82, a *bilevel palette stripe*: a palette stripe (2.5) of one or two
  entries (more is corrupt) whose index plane is coded as below instead of by
  predictors and tokens; the decoded value is the entry index (entry 0 for an
  index past the last entry). It does not need head present bit 0.

```
record 25    bit stream, LSB-first, exactly ceil(bits / 8) bytes:
  inv        1 bit     the coded value of a pixel is v = t xor inv
  per context c = 0..=1023:
    used     1 bit
    p_c      11 bits   when used: the probability of t = 0, in 1/M, <= M
                       (an unused context has p_c = M / 2)
bilevel stripe:
  decor      u8        0x81
  stream     the rest of the unit record: one stream (section 3)
bilevel palette stripe:
  decor      u8        0x82
  count      u8        n - 1 (n = 1 or 2)
  entries    as in 2.5
  stream     the rest of the unit record
```

Lanes and steps are those of 2.3. Each step has one phase: for every active
lane in ascending order, the lane's pixel at stripe row `r` and group column
`c = l * lw + x` (lane `l`, lane column `x`) decodes `t` from the context

```
ctx = sum over k of t(r + dy_k, c + dx_k) << k

k          0    1    2    3    4    5    6    7    8    9
(dy, dx)  -2-1 -2 0 -2+1 -1-2 -1-1 -1 0 -1+1 -1+2  0-2  0-1
```

where `t(y, x)` is 0 for rows above the stripe (`y < 0`) and for columns
outside the group (`x < 0` or `x >= gw`), and a pixel of the current row
left of the lane's first column (`dy = 0`, `c + dx < l * lw`) reads the pixel
one row up at the same column instead (0 on stripe row 0): the lane to the
left decodes it later in the same row. Template pixels on the rows above
cross lane boundaries like any other pixel (unlike the lane-local neighbors
of 2.3). With `p = p_ctx` and `slot = x_l mod M`:

```
t   = 1 if slot >= p, else 0
x_l = (t ? M - p : p) * (x_l >> 10) + slot - (t ? p : 0)
renormalize (3.1)
```

The value `v = t xor inv` is the coded value of a bilevel stripe, which goes
through the channel map (section 4, step 4), or the entry index of a bilevel
palette stripe. A unit of an inter frame decoded this way does not read the
reference.

### 2.13 Quick-pixel units

Feature 22 `quick_pixels` selects a lossless coding alternative through head
presence bit 3. It preserves every stored sample bit, including unused significant
bits, signed representations, floating-point NaNs and negative zero. Channel and
color meaning remain in the normal header; this mode performs no color conversion.
Older decoders reject the feature at header admission.

With bit 3 set, `lanes` MUST be 1. The channel maps, `models_len` and `models`
are absent. The optional head-record list follows `group_cols` directly. Palette,
seed-bank, near-lossless and bilevel syntax MUST NOT accompany quick coding.
Unit hints, reservations, indexes, checksums and unit ordering are unchanged.
Each main stripe record (id 59) contains a one-byte mode followed by its body:

- **0, raw:** exactly `unit_width * unit_height * channels * sample_bytes`
  bytes, row-major interleaved, each sample little-endian.
- **1, packets:** the packet stream below, with exactly that many pixels and
  no trailing bytes. No inner signature, dimensions or end marker occurs.
- **2, bit-smart planes:** the exact byte-plane body in 2.13.1. It requires
  lossless head bit 4 and feature 15.
- Other modes are `Unsupported`; missing mode/body bytes are `Corrupt`.

Each unit starts independently. Let `D` be the sample storage width (8, 16,
32 or 64). All arithmetic is unsigned modulo `2^D`, even for signed or float
sample types. Maintain tuple `(r,g,b,a)`, initially `(0,0,0,2^D-1)`, and a
64-entry tuple cache initially all zero. One/two-channel storage represents
`(x,x,x,a)`; three/four-channel storage represents `(x,y,z,a)`. A missing fourth
component is internal state only. For CMYK the fourth component is K; this tuple
convention never changes its channel identity or interpretation.

Read the next byte, testing literal values before the top-two-bit families:

| Tag | Operation |
| --- | --- |
| `FE` | Read one color word for 1/2-channel images or three for 3/4-channel images; preserve `a`. |
| `FF` | As `FE`, followed by one word for `a`. |
| `00xxxxxx` | Replace the tuple with cache entry `xxxxxx`. |
| `01rrggbb` | Add each two-bit field minus 2 to `r,g,b`; preserve `a`. |
| `10gggggg` then `rrrrbbbb` | Let `dg=gggggg-32`; add `dg+rrrr-8`, `dg`, `dg+bbbb-8` to `r,g,b`; preserve `a`. |
| `11xxxxxx` (except `FE/FF`) | Output the previous tuple `xxxxxx+1` times (1–62). |

Literal words are little-endian and `D/8` bytes each. For 1/2-channel storage,
color literals set all three color tuple components to the same word. After
**every output pixel**, insert its complete tuple into the cache. Its index is
`(3*fold(r)+5*fold(g)+7*fold(b)+11*fold(a)) mod 64`, where `fold` sums all bytes
of a word. For 1/2-channel images the three color components MUST be equal at
every output pixel; otherwise the stream is `Corrupt`. Emit the storage's
1–4 components without interpreting their bits. Runs may cross rows within a
unit but MUST NOT exceed its pixel count. A decoder validates the stream's end
when the last unit row is decoded; region requests need not decode unrequested
later rows.

The initial zero tuples occupy every cache slot even though their hash is zero.
An INDEX selecting an untouched initial slot still inserts its tuple at the
computed hash above; slot zero may previously have held another tuple.

An encoder may choose raw whenever packets would be larger. This choice needs
no separate feature or entropy model and cannot change reconstructed pixels.
Quick units have no reference predictor; an animation may still inherit pixels
outside a changed rectangle or reuse an empty frame through the common renderer.

Decoder scheduling does not alter this grammar. Independent units may be
reconstructed in any order into their corresponding output rectangles; tuple
and cache state MUST NOT cross unit boundaries. An implementation may reconstruct
several streams together or use fewer workers than requested, provided it
preserves the per-unit packet state, output bits and extent checks above.

The packet families follow Dominic Szablewski's
[QOI v1.0 specification](https://qoiformat.org/qoi-specification.pdf).
The generalized sample widths and IMI framing above are IMI syntax, not QOI
files. The implementation is original; provenance and interoperability evidence
are linked from [the quick-pixel study](../../tools/codec-speed/quick-pixels/README.md).

### 2.13.1 Exact bit-smart quick units

Feature 15 `quick_bit_smarts` and lossless head bit 4 allow unit mode 2;
head bit 4 without bit 3 or without feature 15 is `Corrupt`. A mode-2 unit
without head bit 4 is `Corrupt`. Maps/models remain absent. Encoding is opt-in;
ordinary quick encoding keeps its existing wire bytes. Over-declaring the
feature is allowed, and raw/ordinary packet units may coexist with mode 2.

There are exactly `N = channels * sample_bytes` byte planes, in stored component
order, least-significant byte first within each sample. After the unit mode byte,
read N minimal LEB128 plane-body lengths, then those N bodies consecutively.
Lengths include each plane's kind and metadata. The bodies must occupy the unit
exactly. Each plane reconstructs `unit_width * unit_height` bytes in row order.
No per-plane dimensions, sample meaning or cross-unit state are introduced.

| Kind | Body after the kind byte |
|---|---|
| 0 | Exactly one raw byte per pixel. |
| 1 | The 2.13 packet stream with one stored component and 8-bit words; no signature/end marker. |
| 2 | Exactly one constant byte. |
| 3 | `base u8`, `mask u8`, densely packed compact values, LSB-first. |
| 4 | `base u8`, `mask u8`, compact values encoded with the same one-component 8-bit packets as kind 1. |
| 5 | `entry_count_minus_one u8`, strictly increasing byte values, densely packed dictionary indices. |
| 6 | The same dictionary prefix as kind 5, then indices encoded as one-component 8-bit packets. |
| 7 | Exactly one earlier byte-plane ordinal, whose reconstructed bytes this plane repeats. |

For kinds 3 and 4, `base & mask` MUST be zero and `popcount(mask)` MUST be 1–7.
The compact value's bit i fills the i-th set mask bit, from least to most
significant; other output bits equal base. Kind 3 has exactly
`ceil(pixel_count * popcount(mask) / 8)` packed bytes, with unused final bits zero.
Kind 4 requires each decoded compact value to fit that bit count. Kinds 1, 4 and 6
retain the packet stream's hidden tuple component and cache rules; it does not
become a stored alpha channel. Runs may cross plane rows but not the plane's
pixel count. Every packet stream ends exactly when its final row completes.
Kinds 5/6 have 2–256 entries and index width `ceil(log2(entry_count))` (1–8).
Kind 5 has exactly `ceil(pixel_count * index_width / 8)` packed bytes and zero
unused final bits. Every decoded index MUST name an entry. Kind 7's ordinal
MUST be less than this plane's ordinal; references are local to the unit and
cannot form cycles or external dependencies.
Unknown kinds are `Unsupported`; malformed lengths, masks, compact values,
padding, packet streams or trailing bytes are `Corrupt`.

Reinterleave the planes to exact little-endian stored samples. Bit patterns,
including float NaNs/signed zero, opaque/undefined alpha and stored bits outside
a significant-bit declaration, MUST be unchanged. This preprocessing uses the
bits that actually occur; it does not discard bits based on metadata, convert
float values, or reinterpret color/channels.

The cheap encoder policy considers raw/constant/dense-mask/dictionary bodies
and duplicate-plane reuse. The
packet policy additionally considers packets on the original, compacted and
dictionary-indexed
byte values. An encoder may choose any exact valid representation, including
an ordinary raw/packet unit when smaller. Policy/selection heuristics are not
wire semantics. The renderer and metadata remain common to every mode.

The decoder retains at most N plane states plus one interleaved row's byte
scratch for each live unit. It borrows bounded plane ranges from the unit;
there is no full decoded-plane allocation in production. Admission charges
that state/scratch and mask/packet reconstruction work before DATA decoding.

### 2.14 Template palette stripes (feature `template_palettes`)

A payload may code a palette stripe (2.5) of up to 256 entries with a
template model instead of predictors and tokens. Per pixel, one binary
symbol says whether the pixel's index differs from its left neighbor's,
in a context of which nearby pixels equal that neighbor. A pixel that
differs then tries up to five neighboring indices in turn, and an index
none of them matches is coded directly. A row equal to the row above codes
nothing (a *typical row*). Lossless head record 35 holds the probabilities,
the direct-index table and optionally entries shared by the payload's
stripes. The record is gated syntax of feature `template_palettes` and is
corrupt in the nested images of a lossy payload and in a payload of
quick-pixel units (2.13). Stripe layouts 0x83 and 0x84 use it and are
corrupt without record 35; they do not need head present bit 0.

```
record 35    bit stream, LSB-first, exactly ceil(bits / 8) bytes:
  prec       3 bits    probabilities have b = 4 + prec bits (4..=11)
  per context c = 0..=1023 (phase 0):
    used     1 bit
    v_c      b bits    when used: p_c, the probability that the pixel
                       equals W (below); an unused context has p_c = M / 2
  per context c = 0..=39 (candidate phases):
    used     1 bit
    v_c      b bits    when used: q_c, the probability that the pixel
                       equals the candidate (unused: M / 2)
  escape     1 bit
  table      when escape is 1: one table as in 3.3 over index symbols
             0..=255 (the direct-index table)
  shared     1 bit
  entries    when shared is 1: count, 8 bits, n - 1 (n = 1..=256), then n
             entries, each per slot in slot order the coded value in the
             slot's depth bits (every slot at most 16 bits deep)
template palette stripe:
  decor      u8        0x83 (own entries) or 0x84 (the shared entries)
  count      u8        0x83 only: n - 1 (n = 1..=256 entries)
  entries    0x83 only: as in 2.5
  rows       ceil(rows / 8) bytes, LSB-first: bit r is 1 when stripe row r
             repeats the row above (row 0 repeats a row of index 0); bits
             past the last row are 0
  stream     the rest of the unit record: one stream (section 3)
```

A probability is `v` itself when `b = 11` (corrupt above `M`), else
`v * 2^(10 - b)`. Layout 0x84 is corrupt when record 35 has no shared
entries; its `n` and entries are the record's.

The stripe decodes an index `i(r, c)` per pixel. Lanes and steps are those
of 2.3, and the ten template pixels `t_k = i(r + dy_k, c + dx_k)` are those
of 2.10 with the same rules: 0 for rows above the stripe and columns outside
the group, and a pixel of the current row left of the lane's first column
reads the pixel one row up at the same column. `W = t_9` is the left
neighbor. A typical row (its bit set) copies the row above, decodes no
symbol and leaves every state unchanged; the template of later rows reads
the copied values. Every other row decodes, per step, these phases, each
over the lanes taking part in ascending lane order, so words are consumed in
order (step, phase, lane):

1. **Phase 0**, every active lane: with
   `ctx = (W == 0) << 9 | sum over k = 0..=8 of (t_k == W) << k`,
   `p = p_ctx` and `slot = x_l mod M`, decode `m = 1 if slot >= p, else 0`
   and update the state as in 2.10 (with `t = m`), then renormalize (3.1).
   `m = 0`: `i = W`. `m = 1` with `n <= 2`: `i = 1 - W` (`W` is 0 or 1).
   `m = 1` with `n >= 3`: the lane is *open*.
2. **Candidate phases** `j = 0..=4`: candidate `c_j` is `t_5, t_6, t_4,
   t_8, t_1` (N, NE, NW, WW, NN). An open lane takes part when `c_j` differs
   from `W` and from `c_0 .. c_(j-1)`. With
   `q = q_(8 j + min(count of k = 0..=9 with t_k == c_j, 7))`, decode
   `b = 1 if slot >= q, else 0` and update the state the same way; `b = 0`:
   `i = c_j`, and the lane is no longer open.
3. **Escape phase**, every lane still open: decode a symbol `s` with the
   direct-index table as a token (3.1: slot lookup, state update,
   renormalize) and set `i = s`. Without the table the escape decodes 0 and
   leaves the state unchanged (all of `M` on symbol 0).

Each index `i` selects entry `i` of the stripe (entry 0 when `i >= n`), and
its slot values go through the channel maps (section 4, step 4) as in 2.5.
A unit of an inter frame decoded this way does not read the reference.

With two entries the phase 0 context is a bijection of the bilevel context
(2.10) on the values themselves, so a decoder may slide that context from
step to step and look the probability up one step ahead, as for bilevel
stripes.
