# Frames, pages and sequence items

[Format guide](../../SPEC.md)

### 1.3 Frames and pages (`aNIM`, `fRAM`)

`DATA` holds frame 0 (or page 1), so a decoder that does not know frames
shows it. `aNIM` declares a multi-item sequence using a single unified version-1
grammar:

```
version      u8        1 (other values: Unsupported)
loop_count   varint    animation: 0 = forever, else plays this many times
frame_count  varint    items including item 0 (= fRAM chunks + 1)
duration     varint num, varint den (> 0): item 0's duration, num/den s
flags        u8        bit 0: 0 = pages, 1 = animation;
                       bits 1..7 reserved (nonzero: Unsupported)
```

No trailing bytes are permitted (`Corrupt`). Each further frame or page is an
`fRAM` chunk, in order:

```
x0, y0       varint    animation rectangle origin on the canvas (0, 0 for pages
                       and for items with FRAME_REFERENCE)
duration     varint num, varint den (> 0)
present      varint    bit 0: uses the previous frame (F_PREVIOUS);
                       bit 1: empty (F_EMPTY: repeats the previous frame;
                       requires animation, bit 0, and no nested image);
                       bit 2: a frame record list follows (F_RECORDS);
                       bits 3 and up: Unsupported
records_len  varint    (bit 2) bytes of the frame record list (section 1);
records                critical record 111 (FRAME_REFERENCE) selects an earlier
                       image ordinal and decoded-raster digest; other even ids
                       are skipped, other odd ids Unsupported
image        rest      a complete nested IMI file (absent when empty)
```

The outer header's feature set covers every frame's and page's (0.1): a
lossy frame or page under a lossless outer header needs `lossy` in the outer
mask, and a page with 32-bit samples or an i32 DC image needs `samples_32`.
Readers check every item's header when they open the file, before decoding any
pixels.

**Animation (`flags & 1 == 1`).** The canvas has the outer header's size and
item 0 covers it. Items may use either:
- **Canvas updates (`F_PREVIOUS`, optionally `F_EMPTY`):** an `fRAM` without
  `FRAME_REFERENCE` updates a rectangle `(x0, y0, w, h)` of the canvas (an
  independent keyframe without `F_PREVIOUS` must cover the full canvas). Channels,
  sample type, and significant bits must match the canvas; color inherits from
  the canvas. With `F_PREVIOUS`, pixels outside the rectangle are preserved and
  pixels inside may use inter prediction (lossless row predictors 7..=9,
  byte-filter inter transforms 23..=26, or lossy keep blocks).
- **Explicit earlier-image references (`FRAME_REFERENCE`, record 111):** full
  canvas dimensions (`x0 = y0 = 0`, `F_PREVIOUS = 0`, `F_EMPTY = 0`), identical
  `ImageInfo` to the canvas, item-local metadata, and an explicit reference to
  any earlier ordinal `0..index`.

**Pages (`flags & 1 == 0`).** Each page is a complete self-describing nested IMI
file with its own dimensions, pixel format, significant bits, color,
orientation, metadata, and coding (so one document can hold bilevel, gray,
color, lossless, and lossy pages like multi-page TIFF). `x0 = y0 = 0`,
`F_PREVIOUS = 0`, and `F_EMPTY = 0` are required; any page after page 0 may
optionally carry `FRAME_REFERENCE` (record 111) to predict from an earlier page
with matching `ImageInfo`.

#### Explicit item references (record 111, `FRAME_REFERENCE`)

`F_PREVIOUS`/`F_EMPTY` and `FRAME_REFERENCE` are mutually exclusive (`Corrupt`
if combined, or if `x0 != 0` or `y0 != 0`). Critical frame record 111 contains a
minimal varint zero-based earlier-item ordinal followed by that item's canonical
decoded-raster digest defined by `pSUM` (1.4.1), using its own ordinal: a
one-byte digest algorithm id (1.4.2) and that algorithm's result bytes. An
unknown algorithm id is `Unsupported`. Forward/self references, incompatible
`ImageInfo`, malformed controls and undeclared features are `Corrupt` at
constructor admission. The reference is a complete reconstructed raster, not
the original source before lossy or near-lossless coding. Its hash is verified
before overwriting any output.

For item attributes and sequence defaults (`sDEF`), see [metadata](metadata.md).
