# IMI dataset I/O

Open an immutable `.imijset` as a local file or an HTTP(S) object. Select a
standalone image by archive key or an indexed sequence item by key and ordinal.
The native HTTP source requires byte ranges and a strong ETag. Every network
read must match that snapshot. Indexed access reads the requested item and its
reference chain through the archive's verified reader.

## Python and PyTorch

Run `maturin develop --locked --release` from this directory in your Python
environment. The extension releases the GIL during reads and decode. It returns
a writable, contiguous `uint8` NumPy array in NHWC order. `torch.from_numpy`
shares that CPU allocation, and `permute` can give it an NCHW view for scoring.
The values are the stored RGB8 samples. Color conversion and device transfer
are caller operations.

```python
from imij_dataset import Dataset
import torch

reader = Dataset("images.imijset", workers=4)
images = reader.read_rgb8([(24, 0), (24, 120)], width=512, height=384)
batch = torch.from_numpy(images).permute(0, 3, 1, 2)
```

Use `(key, None)` for a standalone image. Call `read_rgb8` with a complete batch
of one resolution.

Use `read_rgb` when scoring native HDR samples. It takes the dtype and the
expected standard CICP from the scoring manifest and matches every sample
against it. Accepted dtypes are `uint8`, `uint16`, `float16`, and `float32`.
For example, a full-range, 10-bit BT.2100 PQ dataset stored in `uint16` uses

```python
rgb = {"dtype": "uint16", "cicp": (9, 16, 0, True), "significant_bits": (10, 10, 10)}
images = reader.read_rgb([(24, 0), (24, 120)], width=512, height=384, **rgb)
```

The CICP tuple gives primaries, transfer, matrix and full range. Omit
`significant_bits` for full storage precision. Pass the same options as
`rgb=rgb` to the pair loader. Keep luminance calibration and any ICC-based
preparation in the scoring pipeline. The reader returns stored codes.

The [PyTorch pair loader](examples/torch_pairs.py) produces a
`(pairs, 2, 3, height, width)` CPU tensor for full-reference scoring. It uses a
spawned DataLoader with one native reader per worker and one read call per
minibatch. For remote scoring, give every worker the same quoted strong ETag
from the selected archive generation. The native reader checks it on the first
HTTP request as well as later reads. If using a disk cache in a multiprocess
caller, give each cache owner a separate directory.

## Rust

`Dataset<S>` accepts any `imij::planes::ReadAt` source, including via
`ZencodecReadAt`. Use `decode` for native sample types and image metadata,
`copy_entry` for streaming verified encoded bytes to a sink, or `read_rgb8_into`
for fixed-size packed batches. `BatchReader` is the native parallel version of the
batch method. Its workers reuse readers over the same source and fill a
caller-owned buffer in sample order. Each worker decodes with one codec thread.
It copies previously verified samples from earlier output slots within a
worker's part of a batch.
`read_packed_into` matches an expected `ImageInfo`, including the standard
or parametric CICP, alpha interpretation and significant-bit declarations.

```rust
use imij_dataset::{BatchReader, NativeSource, Sample};
use std::num::NonZeroUsize;

let mut reader = BatchReader::open(
    NativeSource::file("images.imijset")?,
    NonZeroUsize::new(4).unwrap(),
    64 << 20,
    imij::Limits::default(),
    None,
)?;
let mut rgb = vec![0; 512 * 384 * 3];
reader.read_rgb8_into(&[Sample::Item { key: 24, ordinal: 0 }], 512, 384, &mut rgb)?;
```

With default features disabled, the positional Rust API builds for
`wasm32-unknown-unknown` with `simd128`. In a browser the caller supplies the
positional source, typically from a worker with access to the host range broker.

## Cache and prefetch

A `DiskCache` is optional and has one process owner. Its limits count files and
logical payload bytes, including in-progress writes. Pass a shared cache to the
native Rust readers, or set `cache_dir` and `cache_bytes` in Python. Use a
dedicated directory for data eligible for disk storage. `prefetch_entries`
accepts explicit archive keys and caches whole verified entries. It can run on
a separate reader or Python thread. The current sparse sequence path continues
to use positional reads, including when a whole entry was prefetched.
