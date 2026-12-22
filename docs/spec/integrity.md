# File and pixel checksums

[Format guide](../../SPEC.md)

### 1.4 File checksum (`cSUM`)

An optional checksum of the file in fixed-size pieces, so decoders verify
it in parallel or as bytes stream in, and a decoder can check it with
container parsing alone. The tag's letters make the chunk ancillary (a
decoder that does not know it skips it), public, and unsafe to copy: an
editor that rewrites the file recomputes it or drops it.

```
algo         u8        digest algorithm id (1.4.2); writers default to 1
width        u8        digest bytes per piece: the algorithm's width, or a
                       4-, 8- or 32-byte prefix that fits the algorithm
piece_log2   u8        k, 10 ..= 40: pieces are 2^k bytes
covered_len  varint    bytes covered (below)
digests      ceil(covered_len / 2^k) x width bytes in algorithm order (1.4.2)
```

* **Coverage.** The covered bytes are the file with the whole `cSUM` chunk
  (tag, length and payload) removed: the signature, `header_len`, the
  header and every other chunk, nested files included. They are cut into
  `2^k`-byte pieces, the last one short. Offsets do not depend on where the
  chunk sits, so it may move between chunks without changing.
* **Header record.** A file with a `cSUM` chunk carries header record 2
  (even, ignorable): id 2, length 2, payload `k` (`10..=40`) followed by the
  algorithm id. It tells a streaming reader the piece size and algorithm before
  the table arrives and requires a matching `cSUM` table to be present. Any
  record 2 with length other than 2 or `k` outside `10..=40`, a file with
  record 2 and no `cSUM` table, a `cSUM` table without record 2, or a `cSUM`
  table whose algorithm id differs from record 2's is `Corrupt`. When the
  algorithm is supported, `k` in `cSUM` must also match record 2's `k` (`Corrupt`
  otherwise); when the algorithm is unknown, a reader skips the `cSUM` payload
  immediately after checking presence and algorithm identity (without parsing
  `width`, `k`, or `covered_len`).
* **Placement.** Anywhere among the chunks, at most once (a second one is
  corrupt). Writers that hold the file in memory put it just before `DATA`
  (this library does), so a streaming reader can check each piece before it
  decodes bytes from it. A writer that streams puts it last, or just before
  a trailing unit index (2.7), which stays the last chunk; readers then
  check pieces as bytes arrive and report a mismatch when the table arrives.
  An open `DATA` chunk (length 0) changes nothing: its bytes are covered
  like any other, and a table after it is found once `DATA` ends.
* **Validation.** A `width` the algorithm does not allow, `k` outside 10 ..= 40,
  `covered_len` 0 or different from the file length minus the chunk, or a
  digest count other than `ceil(covered_len / 2^k)` is corrupt. Another
  `algo` byte: the chunk is skipped (not checked); the record and placement
  rules still apply.
* **Verification.** A mismatching piece is corrupt (`file checksum
  mismatch`). The reference decoder verifies by default
  (`Limits::verify_checksum`; `PlaneSetLimits::with_checksum_verification`);
  turned off, it reads the file as a decoder without checksums would.
  Verifying, it checks header record 2 with the header (a malformed record is
  reported before chunks are read, whether or not a table follows). For an
  ordinary whole-slice decode, structural and container-walk errors return
  directly without triggering an unadmitted checksum rescan (`SPEC_V1.md` §1);
  streaming/region readers that have already admitted a preceding `cSUM` table
  verify pieces covering each span as they read it.
  Slice decoders check every piece before the first pixel. A
  multi-threaded decode checks them on its workers: lossy before decoding,
  lossless before each unit the pieces under that unit's bytes, reporting
  a mismatch after the output was written. `StreamDecoder` checks each
  stripe's pieces just before its first row. The `std::io::Read` decoder
  hashes pieces as bytes arrive; when the table came first it reads each
  piece of up to 4 MiB ahead and checks it before decoding from it (a
  larger piece is checked when it ends), and it compares a trailing table
  when the table arrives, after the rows. `previews` checks the pieces wholly before `DATA` when the
  table precedes them; `header` checks nothing. The region reader checks
  every piece under a byte it uses before decoding from it: each fetch is
  rounded out to whole pieces, and the table and the pieces under what
  opening read come with the first region (a table after `DATA` is found
  by reading the chunk headers after it). It charges the table and the
  pieces to the region's byte limit with the records, before it fetches:
  a region whose records and table exceed the limit is `TooLarge`, and
  pieces that do not fit with them are hashed through a buffer within the
  limit (at most 1 MiB), so a file's piece size never makes a small region
  read or allocate more than its limit.
* **Nested files.** Frames and pages after the first, previews, gain-map
  images, and full nested plane-set tile files (`pREC`) are complete `.imi`
  files and may carry a `cSUM` chunk (and header record 2) and `pSUM` before
  `DATA` (and optional `uIDX` after `DATA`). This library's sequence writers
  omit nested `cSUM` so the outer table covers them, while native plane-set
  tiles may retain `cSUM`/`pSUM`/`uIDX` ([planes.md](planes.md#13-paged-native-records-and-forward-publication)).
  A decoder that verifies checks the table of every complete file it parses;
  headerless planar subpayloads (`HEADER_PLANAR` record 33) have no outer chunk
  framing and carry no nested `cSUM`/`pSUM`.
* **Named planes.** In a plane set the chunk sits in the primary, before
  its `DATA` chunk, and covers the whole plane set. The records, the `pIDX`
  index and the `sLOC` locator keep their layout (records from the
  primary's end to the index, the locator right after the index, its
  `file_len` counting the whole file), so plane readers without checksums
  read such files. When the header record announces a table, the indexed
  reader finds it through the primary's chunk framing and checks the
  pieces wholly inside each range it fetches, or with round-out every
  piece a fetch overlaps (`PlaneSetLimits::with_checksum_round_out`).
* **Reserved unit tables.** The pieces cover the `DATA` head, a unit table
  reservation (2.7) included. A writer that fills the reservation in place
  fills it first and then computes the digests of the pieces under it (or
  recomputes them); the trailing unit index is covered like any chunk.
* **Choosing k.** One piece covers files up to 64 KiB; files up to 16 MiB
  get at most 16 pieces of 64 KiB to 1 MiB, larger files 1 MiB pieces
  (benchmarks/csum_pieces_2026-10-07).
  With one piece the table is the whole-file digest.

### 1.4.1 Decoded bitmap checksum (`pSUM`)

`pSUM` is optional, ancillary, public and unsafe to copy after pixels change.
It needs no feature bit or numeric record. It occurs at most once, bounded,
before `DATA`; an open, duplicate or after-`DATA` table is `Corrupt`.
It attests native reconstructed pixels independently of `cSUM` encoded bytes.

```
version      u8        1
algorithm    u8        digest algorithm id (1.4.2); writers default to 1
width        u8        the algorithm's digest width
reserved     varint    0 (canonical zero; no options defined)
count        varint    images, frames or pages; 1 ..= 1,000,000
digests      count x width bytes; ordinal order and algorithm byte order (1.4.2)
```

For version 1 and a known algorithm, count must equal the announced `aNIM`
count (or 1 without `aNIM`) and the actual `fRAM` count plus 1. Payload length
must be exactly the table header length plus `width * count`. Readers check
bounds and length before allocating; primary-only readers may consume the table
while retaining only digest 0. Unknown versions or algorithms are skipped and
never reported as verified; placement, uniqueness and the 128,000,014-byte
payload cap (the widest algorithm) still apply. Known malformed syntax and mismatching digests are `Corrupt`.

Each digest hashes this fixed 34-byte descriptor followed by the raster:

```
domain       16 bytes  ASCII "IMIJ/pSUM/v1" followed by four zero bytes
                       (literal "IMIJ" retained for domain stability — do NOT
                       substitute the frozen v1 file signature "\x89IMI")
width        u32 LE    complete image/canvas width
height       u32 LE    complete image/canvas height
channels     u8        header channel-layout wire identity (1.0), not channel count
sample       u8        header sample wire value
ordinal      u64 LE    zero-based image/frame/page ordinal
raster       bytes     rows top-to-bottom; pixels left-to-right
```

Raster channels follow the stored channel layout (1.0), including C/M/Y/K
and L/a/b with optional alpha. Every storage bit
of every sample is serialized little-endian; row padding is excluded. Integer
bits and float NaN payloads, infinities and signed zeros are preserved exactly,
without floating arithmetic. Hash before display color management, orientation,
alpha conversion or gain-map display application. Color labels, significant-bit
labels and display metadata are excluded; geometry and storage layout are included.
Lossy and near-lossless digests describe normative reconstructed output, never
original source pixels.

Animation ordinal digests attest the entire codec canvas after each frame,
including unchanged pixels outside cropped updates and every empty frame.
An internal cropped-frame file's own digest, if supplied with the appropriate
reference context, attests only its rectangle; it cannot replace the outer
full-canvas table. Uniform and mixed pages each attest their own entire image
with that page's dimensions and storage format. Preview and gain-map complete
files carry independent tables when their writer explicitly opts in. A primary
table in a plane set attests only the primary; named auxiliary planes and DATA-only
tiles have no whole-image attestation from that table.

The reference decoder verifies supported tables by default, independently of
`Limits::verify_checksum` (which remains `cSUM`-only). Allocating, strided and
threaded decoding checks actual final output. `StreamDecoder` checks the final
row before returning it successfully; failure is sticky on retry, and stopping
early leaves coverage `Pending`. Row callback decoders may already have delivered
rows when a later mismatch occurs; only a successful whole call establishes
primary verification. Primary-only decoders verify ordinal 0, not later frames.
`FrameDecoder` verifies the caller's whole canvas/page after every current frame,
even empty frames. Partial ROI reads remain `Pending`; a full-primary read may
be `Verified` without force-decoding anything beyond the requested rectangle.
Checking compressed pieces alone never establishes decoded bitmap verification.

`add_pixel_checksum` is an explicit encoder finalizer, off by default: existing
encoder output bytes are unchanged. It reconstructs still images row by row and
animations/pages in a reusable fallibly allocated buffer. Standalone inter-frame
updates without reference context, existing `pSUM` and indexed plane-set remux
are refused. Known `cSUM` is verified, then recomputed after insertion and locator
settling; unknown encoded checksum algorithms are refused. Seal a plane primary
before constructing its indexes, and seal preview/gain-map files before embedding.
Metadata-only compression retains the exact table because bitmap layout and pixels
remain unchanged. Parsed `Metadata` never exports `pSUM` as an opaque chunk;
encoders reserve the tag against stale caller injection. Pixel-changing editors
must recompute or explicitly drop the unsafe-to-copy checksum.

This is accidental-error and decoder-parity detection, not authentication.
An encoder using the shared reference decoder catches independent decoder
agreement failures; it cannot detect a common-mode error in that shared pipeline.
Algorithm reference: [xxHash](https://github.com/Cyan4973/xxHash).

### 1.4.2 Digest algorithms

Every table that stores digests names its algorithm with one byte. In `.imi`
image chunks (`cSUM`, `pSUM`), a reader verifies algorithms it knows and skips
(never reports as verified) an unknown algorithm. (In `.imijset` archives, a
footer reader requires a supported algorithm; fixed 32-byte slots store the
leading `min(width, 32)` bytes with checked zero padding on shorter digests,
variable-width columns store full digests, and `IMIJSEQ\x05` stores suffixes
beyond 32 bytes; see [imij-set/FORMAT.md](../../imij-set/FORMAT.md).)
Image digest tables carry 8 to 128 result bytes. XXH3 values use the upstream
xxHash canonical big-endian representation (`XXH64_canonicalFromHash` /
`XXH128_canonicalFromHash`: `high64` big-endian in bytes `0..8`, `low64`
big-endian in bytes `8..16`). Cryptographic hashes are stored in algorithm
output order.

| id | algorithm | width |
|---|---|---|
| 0 | XXH3-64, seed 0, default secret | 8 |
| 1 | XXH3-128, seed 0, default secret (the default since 2026-10-25) | 16 |
| 2 | Unkeyed BLAKE3, first 32 bytes | 32 |
| 3 | SHA-256 | 32 |
| 4 | SHA-512 | 64 |
| 5 | Unkeyed BLAKE3 XOF, first 64 bytes | 64 |
| 6 | Unkeyed BLAKE3 XOF, first 128 bytes | 128 |

Optional BLAKE3 and SHA-2 support is selected by build features.
[Counted scoped checks](scopes.md#61-counted-scoped-checks) share these exact
algorithm IDs (`0..=6`) directly. A field that defines a truncated copy compares
the declared prefix of the correct algorithm result over the same preimage. In
particular, BLAKE3-256 is the first 32 bytes of either longer unkeyed BLAKE3
result. A 32-byte prefix of SHA-512 is distinct from SHA-256.
