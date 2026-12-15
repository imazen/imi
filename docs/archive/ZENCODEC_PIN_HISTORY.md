# Historical zencodec integration

This record describes the pre-registry development pins. The [current guide](../ZENCODEC.md) uses the published shared crates.

### Applying the pipeline with other codecs

The `119f3133` shared API already supplies `ReadAt::read_many_at`, a known
length hint, sync and async byte-demand drivers, and `DecodeRowSink` for
caller-owned pixel storage. The sync and async drivers already bound
buffered input and in-flight ranges with `IoLimits`. The 0.3 collection
proposal supplies the candidate shared contract for item, level and region
selection. A qualifier should run the same selected-crop workload through
IMI and TIFF with the existing I/O driver, hold a decode result, and require
the next selection's reads to start. Preserve verified cached ranges for
the same source identity and check pixel and metadata outcomes separately
from request counts, bytes and latency. [0.3 selection proposal](https://github.com/imazen/zencodec/blob/119f31336e3d9a32aa7d78290cfc17035b78f050/docs/minimal-0.3.md#the-small-additions-that-earn-their-place).

The native adapter work has concrete controls:

- **zentiff** (`a5e7926`) opens complete input slices through an I/O cursor.
  Use the checked IFD and tile/strip offsets to request selected spans
  through `read_many_at`. Test tiled and stripped files with page-specific
  interpretation and metadata. Keep the whole-image decode as a pixel oracle.
- **zenpng** (`a5eeadd`) has a true row path and a
  `decode_into_rgb8` convenience that collects an owned raster and copies
  it. Try driving the existing row path into a reused strided destination
  for eligible non-interlaced inputs. Verify color, padding and terminal
  errors against the current path.
- **zenjpeg** (`762fa712`) already has direct native output and a native
  row-sink adapter. Compare the common row sink with native `decode_into`
  on matching inputs and explain each extra clear, copy or header pass.
  Measure configurations with crop, deblocking or color conversion
  separately because they have different output requirements.
- **zenwebp** (`162e05d`) has a native VP8 row path and a full-decode VP8L
  fallback through the same push interface. Use that pair to check that
  caller storage and completion timing are qualified alongside functional
  support. Record whether each route retains a frame.

Keep the whole-image convenience, retained row state and optional image
selection contracts usable through the normal registry. The IMI
`DecodeConfig` path currently uses the serial session. It is a direct
candidate for a shared-API versus native benchmark before carrying
parallel scheduling into the adapter.

### Historical release target and later contracts

As checked on 2026-10-27, the [published version is 0.1.26](https://docs.rs/crate/zencodec/0.1.26),
while [upstream main at `a20e4dd3`](https://github.com/imazen/zencodec/tree/a20e4dd3318cf2703ed383a7619819a7c32d6b7f)
still declares 0.1.27. Our exact revision is older than that main. All three
IMI workspaces pin it consistently; the version number alone does not identify
the contract. The pinned zenpixels revision is `789d69db`.

The recommended intermediate release target is the implemented 0.1.27-line
contract, qualified against a selected exact revision and its conformance
suite before replacing the pin with a published dependency. This is not a
publication approval. Downgrading to published 0.1.26 would require adapter
changes: IMI already uses additions including rational animation timing,
`StreamingDecode::next_batch`, streaming output timing and shared progress.

The longer-term target is the
[minimal 0.3 design](https://github.com/imazen/zencodec/blob/a20e4dd3318cf2703ed383a7619819a7c32d6b7f/docs/minimal-0.3.md),
which explicitly names the IMI explorer and TIFF as qualification consumers.
It proposes item/page/level/region selection, checked requirements and pixel
interpretation, and bounded driver admission. It is a proposal, not an
implemented or published 0.3 API. Current upstream already has the incremental
byte-demand and I/O-driver protocols; those do not by themselves provide page
or pyramid enumeration. Keep the native IMI APIs until their shared replacements
preserve dimensions, precision, color, stride, range access and bounded storage
under real viewport tests. Strict whole-file validation remains an independent
operation; successfully decoding a selected region is not whole-file validation.
