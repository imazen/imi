# Frames, pages and sequence items

[Format guide](../../SPEC.md)

### 1.3 Frames and pages (`aNIM`, `fRAM`)

`DATA` holds frame 0 (or page 1), so a decoder that does not know frames
shows it. `aNIM` says the file holds more:

```
kind         u8        1 = animation, 2 = pages, 3 = mixed pages (feature
                       mixed_pages; below); other kinds: Unsupported where
                       frames are read (a reader of the primary image only
                       shows DATA)
loop_count   varint    animation: 0 = forever, else plays this many times
frame_count  varint    frames including frame 0 (= fRAM chunks + 1)
duration     varint num, varint den (> 0): frame 0's duration, num/den s
```

Each further frame or page is an `fRAM` chunk, in order:

```
x0, y0       varint    animation: the frame's rectangle origin on the canvas
duration     varint num, varint den (> 0)
present      varint    bit 0: uses the previous frame; bit 1: empty (the
                       frame repeats the previous one; requires bit 0 and
                       no image); bit 2: a frame record list follows; bits
                       3 and up: Unsupported (a future bit that changes
                       decoding comes with a feature)
records_len  varint    (bit 2) bytes of the frame record list (section 1);
records                record 111 selects a reference in kind 4 (below);
                       other even ids are skipped, other odd ids Unsupported
image        rest      a complete nested IMI file (absent when empty): its
                       size is the rectangle; channels and sample type equal
                       the canvas's; color, orientation and metadata are the
                       outer file's (nested metadata chunks are ignored)
```

The outer header's feature set covers every frame's and page's (0.1): a
lossy frame under a lossless outer header needs `lossy` in the outer mask.
Readers check every frame's header when they open the file.

Animation: the canvas has the outer header's size and frame 0 covers it.
A frame without bit 0 (intra) must cover the whole canvas. A frame with
bit 0 keeps the previous frame's canvas pixels outside its rectangle;
inside it, its image may also take pixels from the previous frame (inter
coding: lossless row predictors 7..=9, section 4; lossy keep blocks,
docs/LOSSY.md). A decoder therefore needs only the
canvas: it decodes each frame into the buffer holding the previous one.
Seeking to a frame decodes from the last intra frame before it.

Pages: every page is independent; its image's size is the page size, x0 =
y0 = 0 and bit 0 is clear.

#### Unified sequence items (kind 4, feature `sequence_items`)

Kind 4 uses the same `aNIM` fields, followed by one presentation byte:
0 = pages, 1 = animation; other values are `Unsupported`. No trailing bytes.
Feature 19 is required even for a single item and applies to primary-only
readers. The first item is DATA; later items are complete nested images in
fRAM with x0 = y0 = 0, no previous/empty bits, and an optional record list.
Each item has its own complete pixel description, color, orientation and
metadata. Nothing is inherited from another item. Animation items have identical
ImageInfo (geometry, sample/channel layout, significant bits, CICP and alpha
mode); pages may differ. Timing is the same rational grammar for both.

A missing reference record means an independent keyframe. Critical frame
record 111 (33 under header version 2) contains a minimal varint zero-based
earlier-item ordinal followed by that item's canonical decoded-raster digest
defined by pSUM (1.4.1), using its own ordinal: a digest algorithm id (1.4.2)
and that algorithm's result bytes in the order defined in 1.4.2, or, under header
version 2 only, exactly eight bytes without an id (XXH3-64; files written
before 2026-10-25). An unknown id is `Unsupported`. Forward/self
references, incompatible ImageInfo, malformed controls and undeclared features
are `Corrupt` at constructor admission. The reference is a complete reconstructed
raster, not the original source before lossy or near-lossless coding. Its hash
is verified before overwriting any output. This is accidental wrong-reference
detection, not cryptographic authentication.

The nested image uses the existing inter reconstruction when a reference is
present; its full dimensions replace the rectangle convention of kinds 1–3.
Lossless inter predictors remain limited to their existing supported slots;
near-lossless images remain intra. Lossy keep blocks use the current item's
own color interpretation. Both presentations use the same renderer. An encoder
may choose intra instead of a supplied candidate and may impose a keyframe
interval. Page defaults are independent. Clients control which earlier rasters
to retain or fetch; imij-set may cache seek/dependency summaries, but the IMI
file is authoritative for references and rendering.

For item attributes and sequence defaults, see [metadata](metadata.md).

#### Mixed pages (kind 3, feature `mixed_pages`)

`aNIM` kind 3 carries independent pages with per-page channel layout, sample
type, significant bits, CICP, orientation, metadata and lossless/lossy coding.
Every such file, including a one-page document, declares feature 6
`mixed_pages` (0.1), so a decoder without it rejects the file with
`Unsupported` at the outer header, even if it only requests page one. Kind 3
in a file that does not declare the feature is `Corrupt`; a file may declare
it without kind 3 (over-declaring).

This is a container capability, not a pixel-coding profile. Each nested file
keeps its own header and feature mask. The outer DATA is page one and keeps
its own description. Each later fRAM has x0 = y0 = 0, neither presence bit 0
nor bit 1 (a frame record list is allowed) and one complete nested file; no
previous-frame prediction, empty frame, animation or nested page document is
allowed. The duration grammar is the animation's. Uniform kind-2 pages and
kind-1 animations are unchanged.

`aNIM` kind 3 has the fields of kinds 1 and 2 and nothing after them. The
outer header's feature set covers every page's (0.1), what the page's fields
imply included: a lossy page in a document whose first page is lossless
needs `lossy` in the outer mask, and a page with 32-bit samples or an i32 DC
image (`dc_storage = 1`) `samples_32`. A decoder therefore knows from
the outer header alone whether it decodes every page. A page whose set the
outer one does not cover is `Corrupt`, found when the document is opened,
before any page is decoded (the reference `FrameDecoder` reads every page's
header).
