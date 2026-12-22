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
HTTP request as well as later reads. Multiprocess callers can share one local
disk cache by giving each worker the same directory and limits.

## Rust

`Dataset<S>` accepts any `imij::planes::ReadAt` source, including via
`ZencodecReadAt`. Use `decode` for native sample types and image metadata,
`copy_entry` for streaming verified encoded bytes to a sink, or `read_rgb8_into`
for fixed-size packed batches. `NativeSource::file` (or `file_with_concurrency`) wraps `imij_set::FileSource`
for single-FD lock-free `pread` and concurrent multi-range `read_many_at`
(default 8 threads; in Python, controlled by `requests=...`). `BatchReader`
opens one primary `Dataset` with a 1 MiB tail read and shares its immutable tail
and validated index cache across workers via `clone_shared()`, resolving keys
with `get_many` and fetching uncached still blobs in coalesced offset-sorted
waves via `read_entries_bounded`. Each worker decodes with one
codec thread and copies previously verified samples from earlier output slots
within its part of a batch.
`read_packed_into` matches an expected `ImageInfo`, including the standard
or parametric CICP, alpha interpretation and significant-bit declarations.

For NFS-mounted `.imijset` archives, keep `DiskCache` (`cache_dir`) on local
NVMe rather than on the NFS share; build archives with `IndexPlacement::AtCommit`
and `with_packed_index(true)` (the default in `imij-set pack`) so the entire
index fits inside the 1 MiB opening tail read.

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

The optional `DiskCache` stores verified archive entries in up to eight pack
files. The total is at most 12 files per cache, including locks, the cache tag
and a staging file. Old packs rotate out as new entries fill the cache.
The byte quota covers stored and staged payloads. Pack headers add at most
41 bytes per record plus fixed headers. Each hit checks the archive digest.

Use one local root and matching quotas across workers. Set `cache_dir`,
`cache_bytes` (default 1 GiB) and `cache_entries` (default 262,144) in Python.
Rust callers can open or clone a `DiskCache` with the same limits. The managed
`imij-cache-v2` child carries `CACHEDIR.TAG`. Use a directory for data eligible
for disk storage. For a new budget, choose a new root or clear the cache with
all readers stopped. Choose a fresh root when switching from the earlier
one-file-per-entry cache.

`prefetch_entries` accepts explicit archive keys and caches whole verified
entries. A separate reader or Python thread can prefetch concurrently.
The returned count reports admissions. A streaming fill reserves the one
staging file until the archive verifies the entry or the writer gives up.
Scoring can read through to the original archive when the optional cache
filesystem is unavailable. Prefetch reports cache I/O failures to its caller.
The sparse sequence path continues to use positional reads.

Scoring allows about 100 ms of retries per cache lock before reading from the
archive. Explicit cache open and prefetch allow about five seconds of retries
per lock and report a timeout if the lock stays busy. Open readers inside
their worker processes, and stop every worker before removing or replacing
a cache root.
