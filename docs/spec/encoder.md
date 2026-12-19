# Encoder guidance

[Format guide](../../SPEC.md)

## 5. Encoder notes (non-normative)

The reference encoder picks, per stripe, the decorrelation mode and per row
the predictor minimizing a bit-length proxy; groups the 16 context classes
into up to 4 contexts by greedy merging; codes zero runs of at least 4
positions as run tokens; and chooses the table precision minimizing table
plus data bits.

Palette stripes: the encoder collects a stripe's slot tuples (up to 256),
orders the entries by the sum of their slot values, codes the index plane
with the same predictor search, and keeps the palette stripe when a
bit-length entropy estimate of the index residuals plus the entries is below
that of the slot residuals.

Bilevel stripes (2.10): for a payload with one 1-bit slot, or (bilevel
palette stripes, the same two entries in every unit, the commoner first) an
image of exactly two slot tuples that allows palette stripes, the encoder
takes `inv` so that the majority value reads as 0 (like the area outside the
image), counts each context's zeros and ones over every unit, and writes
`p_c = round(M * zeros / (zeros + ones))` limited to `1..=M-1` when both
occur (`M` or 0 when only one does). It codes every unit both ways and keeps
the bilevel stripe where it is smaller, writing record 25 only when the
units' saving exceeds the record's bytes (jointly with template palette
stripes when those are tried, below); nested images of lossy payloads
never use it.

Template palette stripes (2.14): in a payload that allows palette stripes
and has no near-lossless bounds, with every slot at most 16 bits deep, the
encoder orders entries by count, most frequent first (so index 0 is the
commonest, like the area outside the stripe). When the whole image has at
most 256 slot tuples, they are the shared entries, and each unit uses them
(0x84) unless it has at most two tuples of a larger shared set, which it
codes with its own (0x83, the two-entry rule of phase 0); otherwise each
unit with at most 256 tuples has its own. The encoder marks the rows equal
to the row above, counts each context's outcomes over the other rows of
every such unit, picks the probability precision with the smallest record
plus estimated stream size, and writes the direct-index table with the
smallest total size (3.3). It codes those units both ways and writes the
tables (none, bilevel, template, or both) giving the fewest bytes, each
unit taking its smallest allowed coding and each record counted with its
framing; ties keep fewer tables. Nested images of lossy payloads never use
template palette stripes.

Column groups: by default images at least 8192 pixels wide use `G = 2048`
(lanes of 128 columns, like a 2048-wide image); narrower images use none.

Near-lossless (2.6): the encoder runs the decoder's reconstruction while it
encodes. Per row it tries each allowed predictor on the reconstructed rows
above, reconstructing the row left to right per lane, and keeps the one with
the lowest bit-length proxy under the best decorrelation mode; the stripe's
mode minimizes the total over the chosen rows. From a bound `B` in sample
units it derives each channel's coded `δ`: `B` for Lsb and Offset maps,
`B >> (D - n)` for Shift, an exhaustive search over the coded range for
Replicate and Scale, capped at `2^(n-1) - 1`. When an unsigned channel
declares fewer significant bits than its storage and its map could expand a
clamped value above the declared range, it uses an Lsb map instead; an
Offset base is lowered so that `value + 2^n - 1` does not pass `2^32`. A
channel whose coded `δ` is 0 stays exact, and a payload with no nonzero
`δ`, or whose units are all palette stripes (exact), is written without
record 19 (and its file does not declare `near_lossless`).

FloatShift (map 8): the encoder ORs the raw float patterns of a channel and
uses map 8 when it codes fewer bits than the map otherwise chosen, or as
many as an F16InF32 map (whose f16 mantissa then holds dead low bits). Data
whose low bits are zero and whose samples are all positive is already coded
at its precision by Shift, so it keeps Shift and needs no `float_shift`
feature. The reference encoder does this by default
(`EncodeConfig::float_shift`, on by decision of 2026-10-09); with it off, it
never writes map 8.

Value tables (map 9): for a file's own payload, the encoder considers every
exact coded channel (not Const, no near-lossless bound) of words wider than
8 bits whose distinct values leave gaps in its regular map's coded range, up
to 2^14 entries (8-bit words keep their maps: palette stripes cover them,
docs/VALUE_TABLES.md). It estimates each choice with the
predictor search and token-entropy estimate on up to 16 windows of up to
256x16 pixels scaled to the image, plus each table's exact bytes: all
candidate tables, then one greedy pass toggling each channel. It keeps the
regular maps unless the estimate is 1% smaller. Nested lossy images never
use tables.
