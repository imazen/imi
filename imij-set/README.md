# imij-set

Append-only, tamper-evident versioned archives (`IMIJSET\x03`) of standalone
IMI files and opaque blobs. Entries are copied unchanged by ordinary writes; the
archive does not decode images. `entry_source` presents an entry as
`imij::planes::ReadAt`, including batched remote region reads.

Each `IMIJSET\x03` generation stores full-width digests (`16..=64` bytes:
`XXH3-128`, `BLAKE3-256`, `SHA-256`, `SHA-384`, `SHA-512`), hash-chains the
preceding footer's exact bytes in `prev_footer_digest`, supports explicit key
deletion via leaf kind 9 tombstones with historical time-travel
(`OpenOptions::at_generation`, `OpenOptions::at_commit`, `Reader::into_generation`,
`Reader::into_commit`, `Reader::verify_generation_chain`), optional
`commit_meta` CBOR with hybrid detached DI signatures (`CommitSigner` /
`CommitVerifier` / `Reader::verify_commit_and_chain`, Ed25519 through 50 KiB PQ
`SLH-DSA`, zero crypto dependencies), and four-facet image leaf indexing
(`BlobMetadata::with_image_digests`) for O(delta) zero-decode semantic diffs
(`Reader::diff_generations`, `diff_generations_with_stop`).

Install the archive CLI with `cargo install --path imij-set --features cli --locked`,
or run it in the checkout with `just imij-set`:

```sh
imij-set pack --hash blake3-256 images.imijset first.imij second.imij
imij-set list images.imijset
imij-set verify --all-generations images.imijset
imij-set upgrade-v2 legacy-v2.imijset upgraded-v3.imijset
```

`imij-set pack` defaults to `IndexPlacement::AtCommit` with packed index pages
(MinLZ, archive page kind 8), stages through a 4 MiB buffered sibling `.part`
file, calls `sync_data()`, closes the file descriptor before atomic publication,
and refuses to overwrite an existing archive. Pass `--interleaved` for lower
writer memory or `--no-pack-index` for direct pages. In Rust, call
`Writer::with_index_placement(IndexPlacement::AtCommit)` and
`Writer::with_packed_index(true)` before inserting the first entry. See the
wire review for measured index sizes and access checks.

The CLI reads all supported hash algorithms. `list` prints full entry digests.
`verify` checks the index and each latest entry's encoded bytes. For codec
validation, run the image validator on the extracted images.

[Governed scopes](extensions.md#governed-held-out-scopes) hold a split's images
and scores in an ordinary nested archive. Use `Writer::insert_governed_scope`
to package it and `Reader::open_governed_scope` with an application-supplied
`HeldOutAccess` implementation to open it after approval and auditing.

Catalogs and transport distinguishes the
native archive index/pyramid/sequence structures from the viewer's external
JSON catalog, flat tile sidecar and physical part map. A normal archive reader
does not require those viewer sidecars.

The access model replays captured viewer demands
through the real readers/decoder, recording ranges, cache behavior and simulated
network costs. It compares serial and batched payload access without changing
archive bytes. Its layout comparison also repacks identical encoded blobs into
separate or nested pyramid archives, varies index placement and physical HTTP
part size, and checks all decoded outputs against the original layout.

The current IQA network evaluation
records the repaired supported V4 partial-sequence opening, bounded adjacent
numeric-tile reads and independent-image HTTP caching. It also records remaining
byte costs, old uploaded sequence-binding rejection and the distinction between
real R2 reads and V4 LAN controls. Grouped storage savings alone do not establish
efficient access for every query or transport.

To bundle an existing image pyramid without re-encoding, use
`just pyramid-pack scene.imijset catalog.json=scene.json lossless/full.imijset=full.imijset lossless/half.imijset=half.imijset`.
Include the existing tile indexes and other quality variants as additional
`NAME=PATH` arguments. The streaming packer creates a new archive and prints
entry offsets, lengths and checksums. Entries retain their original bytes;
nested level archives can be opened through `Reader::entry_source`. This
packages the data; the browser viewer still needs a container-aware catalog
and transport to use it as one HTTP resource.

```rust
use imij_set::{Reader, Summary, Writer};
use imij::planes::SliceReader;
let mut writer = Writer::new(Vec::new());
writer.insert(42, 3, 0, Summary::default(), &mut &b"abc"[..])?;
let (bytes, _) = writer.finish()?;
let mut reader = Reader::open(SliceReader::new(&bytes))?;
let entry = reader.get(42)?.unwrap();
let mut extracted = Vec::new();
reader.copy_to(&entry, &mut extracted)?;
assert_eq!(extracted, b"abc");
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Fast file and NFS workflows

For files on local disks or network filesystems (NFSv4), prefer the file helpers
rather than wrapping a raw `File` in `SeekReader` or reopening per thread:

- **Writing to files / NFS:** write into a sibling `.part` file through a
  4 MiB `BufWriter::with_capacity(4 << 20, file)` with
  `IndexPlacement::AtCommit` + `with_packed_index(true)`, call
  `writer.finish()`, `sync_data()`, **close/drop the `File` before `rename()`**
  (so NFSv4 runs close-to-open `COMMIT` before the final path becomes visible),
  and remove `.part` after closing on failure. `imij-set pack` does this
  internally; the staging helper is CLI-internal for now and can be exposed as
  a library API if requested.
- **Multi-threaded reading (`Reader::open_file` + `clone_shared`):** open the
  archive once with `Reader::open_file(path)` (single `FileSource` using lock-free
  `pread`, 8-way concurrent `read_many_at`, and a 1 MiB tail read that holds the
  packed `AtCommit` index of tens of thousands of entries in one read). Call
  `reader.clone_shared()` per worker thread instead of reopening the file; sibling
  clones share the immutable tail and validated index cache with zero extra I/O.
- **Batched blob reads (`read_entries_bounded`):** resolve batch keys with
  `reader.get_many(&keys)` and fetch payloads with
  `reader.read_entries_bounded(&entry_refs, max_total_bytes)` (or
  `read_entries_bounded_with_stop`). It deduplicates repeated entries, sorts by
  offset, coalesces adjacent blobs within `Limits::page_gap` (default 64 KiB) up
  to `Limits::max_merged_range_bytes` (default 1 MiB), issues concurrent
  `read_many_at` ranges, and checks every digest before returning bytes.

```no_run
use imij_set::{IndexPlacement, Reader, Summary, Writer};
use std::{fs::File, io::BufWriter};

let tmp = "/mnt/nfs/.dataset.imijset.part";
let dst = "/mnt/nfs/dataset.imijset";
let file = BufWriter::with_capacity(4 << 20, File::create_new(tmp)?);
let mut writer = Writer::new(file)
    .with_index_placement(IndexPlacement::AtCommit)?
    .with_packed_index(true)?;
writer.insert(1, 3, 0, Summary::default(), &mut &b"abc"[..])?;
let (bw, _) = writer.finish()?;
let file = bw.into_inner().map_err(|e| e.into_error())?;
file.sync_data()?;
drop(file); // close before rename so NFSv4 commits first
std::fs::rename(tmp, dst)?;

let primary = Reader::open_file(dst)?;
let mut worker = primary.clone_shared();
let entries: Vec<_> = worker.get_many(&[1])?.into_iter().flatten().collect();
let refs: Vec<&_> = entries.iter().collect();
let blobs = worker.read_entries_bounded(&refs, 1 << 20)?;
assert_eq!(blobs[0], b"abc");
# Ok::<(), Box<dyn std::error::Error>>(())
```

`Reader` retains validated index buffers across point/batch lookups in a shared
cache bounded to 4 MiB of encoded capacity and 64 ranges in addition to its
opening tail.
Merged buffers move into the cache without copying raw pages; every use still
checks the current node binding. This does not reduce cold tree depth or bound
process RSS. Reader and source/transport qualification.

Use a multi-MiB buffered `Write` sink for large archives, not a `Vec` or an
unbuffered `File`. `insert_stream` accepts an encoder callback without knowing
the blob length. Only one leaf and a bounded index frontier are retained while
writing (`Interleaved`); `AtCommit` holds encoded leaves (~26 bytes/entry, or
far less with `with_packed_index(true)`) until `finish`. Numeric u64 keys must
increase within each append batch; a later batch may replace any key. `finish`
commits a batch; it flushes but does not fsync. Callers provide single-writer
exclusion and their own durability policy.

`Reader::listing` merges segments, returning the latest entry for each key.
Filter its returned summaries to list without fetching blobs. It fetches up to
16 independent leaf pages per batch, retaining their validated decoded entries
instead of parsing metadata twice. The 2026-10-13 archive listing comparison
records CPU savings and the measured memory tradeoff. Reader memory grows with the number of
append segments, not the number of entries; the default segment limit is 64.
Compact with `compact` before long segment chains make lookup expensive.
Compaction checks every retained blob digest and copies encoded bytes unchanged.
It keeps a common source algorithm; mixed sources use the algorithm required by
retained sequence/attachment bindings, or the newest generation's algorithm when
no binding requires one (avoiding silent downgrades to `XXH3-128`). Conflicting
binding algorithms fail before writing; use `upgrade_container` to retain them
in separate generations.

`upgrade_container(&mut reader, sink)` rewrites every committed `IMIJSET\x03`
generation with current index pages and footers. It streams every generation,
preserving keys, tombstones, metadata, summaries, unsigned commit metadata
(dropping stale signatures), blob bytes and per-generation digest algorithms.
Sequence-index bindings remain unchanged. It retains superseded entries and
append history; it does not rewrite contained IMI files or nested archives.
Blob copying uses 64 KiB chunks and index state is bounded by page/tree limits
and `max_segments`.

Retired `IMIJSET\x02` archives fail closed on `Reader::open` and
`Reader::recover`. To migrate an existing v2 archive into `IMIJSET\x03`, call
`rewrite_v2_to_v3` / `rewrite_v2_to_v3_with_stop` (or run
`imij-set upgrade-v2 INPUT_V2 OUTPUT_V3`), which validates every v2 footer,
index page, and blob digest while streaming blobs unchanged into a hash-chained
v3 archive.
Use an immutable source and a separate empty staging sink. Only publish after
success: an error can leave partial output, including earlier completed
generations. The API flushes output; file sync and atomic publication belong
to the caller. Its Rust documentation includes a file-to-file example.

### Metadata on any blob

Use `BlobMetadata` for dimensions, filenames, scalar attributes, CBOR,
attachments and full-reference metric scores. Listing reads these fields from
the index. Attachment bytes are fetched only on request.

```rust
use imij::planes::SliceReader;
use imij_set::{BlobMetadata, Reader, Value, Writer};

let mut writer = Writer::new(Vec::new());
let reference = writer.insert_blob(1, &BlobMetadata::default(), b"original")?;
let details = writer.insert_blob(2, &BlobMetadata::default(), b"measurements")?;
let fields = BlobMetadata::default()
    .with_dimensions(840, 940)?
    .with_filename("candidate.imi".into())?
    .with_attribute("quality", Value::Unsigned(70))?
    .with_cbor("capture.v1", vec![0xa1, 0x61, b'x', 0x01])?
    .with_score("ssim2", 91.72, "scorer/v1", reference)?
    .with_attachment("details", details)?;
writer.insert_blob(3, &fields, b"candidate")?;
let (bytes, _) = writer.finish()?;

let mut reader = Reader::open(SliceReader::new(&bytes))?;
let item = reader.get(3)?.unwrap();
assert_eq!(item.fields().dimensions(), Some((840, 940)));
assert_eq!(reader.score(&item, "ssim2")?.unwrap().value(), 91.72);
let table = reader.attachment(&item, "details")?.unwrap();
assert_eq!(reader.read_entry_bounded(&table, 1024)?, b"measurements");
# Ok::<(), imij_set::At<imij_set::SetError>>(())
```

The example uses stand-in blob bytes and a supplied score. The archive
does not compute scores or validate image dimensions. `Reader::score`
checks the indexed reference identity. Verify payload bytes when reading.
The [metadata rules](../docs/spec/metadata.md) describe the 16 KiB map
limit and the three attributes used by each score. For a known later
target, `BlobRef::for_bytes` can bind it before insertion.

`Summary` and `EntryMetadata` remain available for callers that already
have the compact image columns and the typed map separately.

`Listing::next_matching` accepts a predicate over each latest entry's summary
and attributes. This scans index pages; typed attributes are not secondary
lookup keys. Replacements replace metadata too, and compaction retains it.
For a selective width/height range, `Reader::dimension_listing` prunes new
branch pages without fetching their leaves and verifies older candidates
against latest-key replacement. `Reader::cicp_listing(Some(code))` similarly
prunes exact cached CICP declarations; `cicp_listing(None)` selects entries
declaring no CICP. `Reader::filename_listing(name)` prunes disjoint UTF-8 prefix
ranges and checks the entire filename at each matching leaf. All three query
paths scan older branch kinds that lack the relevant bounds.
Results
are newest-segment first, then ascending by key within each segment; use
`listing` when global key order or full index verification is required. Width
and height are cached declarations, not substitutes for the image header.
The 2026-10-13 million-entry request-latency probe
records one 50 ms-per-batch case; it does not simulate an HTTP transport.
A separate 2026-10-13 1,000-entry append probe
checks the unchanged old prefix, latest listing and local append cost.
Index descriptions are caller declarations: the contained image's header and
metadata remain authoritative. CICP absence means unknown, not implicit sRGB;
an ICC-bearing image may need other attributes to describe its color authority.
Filenames are labels, never paths the library creates on extraction.

An entry permits at most 64 attributes and 16 KiB of encoded metadata. Pages
remain bounded to 64 KiB and flush early when metadata fills them. Writers that
opt into packed index pages (`with_packed_index(true)`) compress each direct
page with the shared MinLZ byte pack (kind 8) when smaller, preserving the
logical leaf bounds and byte-identical blobs. Larger metadata belongs in an
ordinary blob with an application reference. Entries without the new fields
keep the six-column basic leaf encoding and bytes.

`Reader::open` requires a complete final footer. After a torn append, explicitly
use `Reader::recover` with a scan-byte budget. Recovery finds a footer and valid
root; it does not verify all descendant pages or blobs. Those are checked when
read. Partial entry reads use the contained format's integrity policy; complete
`copy_to` checks the blob digest (FORMAT.md names the algorithm), possibly after output was written. Use a temporary file
when failed copies must not be exposed.

### Extracting standalone pictures

The extraction tool writes independent images by default:

```sh
cargo run --release -p imij-set --example extract -- archive.imijset new-directory
```

Still images are copied byte-for-byte. Each sequence page/frame is rendered
with its earlier references and encoded as a standalone **lossless** IMI
image. Lossy sources keep their exact reconstructed pixels, with no second
lossy generation. Each output retains its pixel/color description and image
metadata. The resulting images need neither the archive nor another file to
decode. This can use more disk space than the compressed sequence.

Select the lossless optimization effort with `--effort 0..10` (fractional
values are accepted). The default is 0; 2.5, 7.5 and 10 spend increasing search
budgets on compression. Higher effort does not guarantee a smaller file or a
longer encode for every image. It affects newly materialized sequence images;
already-standalone stills remain byte-for-byte copies.

```sh
just extract-imij-set archive.imijset new-directory 7.5
```

Measured effort/speed/size tradeoffs and optimization targets (2026-10-14 study)
cover real photos, graphics, grayscale and F32 fields on native and browser WASM.

`--keep-sequences` cannot be combined with `--effort`, because it does no
encoding. `--keep-sequences` instead copies complete entries unchanged, preserving
animation/page packaging and internal references. These complete sequence
files are also self-contained: current references name earlier images inside
the same file, not external filesystem paths. External archive seed resolution
remains a separate, unimplemented design.

The output directory must be new. Names derive from archive keys and image
ordinals; archive filenames are labels, never destination paths. `images.tsv`
records image order, exact durations and loop counts. `<key>.kvmd` preserves
the entry's filename and typed attributes in `EntryMetadata::to_bytes` format;
it is descriptive metadata, not a dependency needed to decode the image.
Opaque blobs are copied unchanged. Failed writes retain `.partial` files;
the final `images.tsv` appears only after successful extraction.

Materialization buffers one compressed entry (maximum 512 MiB) and the current
raster (maximum 256 MiB, also subject to the default pixel limit), plus codec
working memory and metadata. Earlier references are reloaded from completed
standalone outputs instead of retaining every raster in RAM. `--keep-sequences`
streams blobs and avoids this materialization limit. Sequence plane attachments
require that option rather than silently dropping indexed data. Builds needing
signed/wide sample decoding can add `--features imij/extended` to Cargo.

The library's `copy_to` contract remains byte-exact and does not re-encode.
Run `just test-imij-set-extract` for the standalone extraction tests. The
2026-10-14 extraction, archive and documentation gates passed at `00e40059`;
retained logs/test program are under logical key
`output/imij/set_extract_2026-10-14` (`artifacts.json` SHA256
`a3955d7cefdcf339aaee8dd56b0c113a21fda533c2eaaa89ed1db5054bedfc7d`).

### Bounded reads and sequence indexes

For a whole entry that fits a caller-specified memory limit,
`Reader::read_entry_bounded(&entry, max_bytes)` reserves its exact length once
and returns bytes only after the archive digest verifies. It issues one
positional read for a nonempty entry, so a remote `ReadAt` adapter can use one
range request; this still transfers the complete entry. Keep `copy_to` for
streaming to a bounded sink.

Optional sequence seek indexes live in ordinary blobs. Call
`Writer::insert_sequence_index` before inserting the image, attach its returned
`SequenceIndexRef` with `write_metadata`, then retrieve it from the image entry
with `from_metadata`. `open` binds the cached index to that image entry; `get`
fetches one ordinal and its earlier-image dependency. For a source whose bytes
remain fixed across positional reads, `Reader::decode_indexed_item` follows the
bounded dependency chain and fetches only the primary records and selected
nested files. It checks their frame controls, nested-file checksums and reference
raster hashes. Set explicit chain, compressed-item and decoded-raster limits.
The partial path requires unified sequence items and rejects legacy animation
semantics, empty updates and later items with supported outer pixel or file
checksums; use the complete-file frame decoder for those.
For a color-aware result, use `Reader::decode_indexed_raster`. It verifies
any declared IMI file and pixel checksums for the reconstructed item and its
references. `pixels()` supplies an exact Zenpixels view with the selected
item's active ICC or CICP interpretation. `native()` supplies the original IMI
descriptor, including significant-bit and parametric fields, and the selected
ICC payload. Scientific scalar samples remain untagged numeric data.

Selected nested files must immediately follow their `fRAM` controls, whose
prefix is capped at 64 KiB.
Partial reads do not verify the enclosing archive entry digest. Index creation
borrows the complete file and uses native frame admission; it does not decode
pixels. Reading the index uses constant storage and adds no bytes to images or
unindexed tiny blobs. See the
[optional sequence wire layout](extensions.md#optional-sequence-seek-blob).

Current limits: integer keys, one writer, in-process synchronous I/O. This first
implementation prunes width/height ranges, exact CICP declarations and exact
filenames; typed attributes and other predicates still scan index entries.
The 2026-10-13 million-entry CICP study measures
the added branch bytes and selective reads; the
HTTP repeat checks the same keys
locally and across a LAN. The
filename study measures kind-6
branch overhead and a same-result million-entry query. HTTP/object-store clients implement
`ReadAt` externally.
Immutable segment objects work as independent archives, but manifest CAS and
cross-object merging are not implemented here. A 2026-10-13 same-image I01 study
compares container bytes and exact payload readback. A
two-image HTTP pilot
measures range requests and injected per-request delay for imij-set, ZIP,
plain tar, Parquet and Zarr; WAN access and complete metadata-query comparison
remain unmeasured. A million-entry HTTP middle-key probe
checks five requests and a complete tiny-blob digest on the sealed synthetic
archive. These are remaining parts of
[issue 13](https://github.com/imazen/zqi/issues/13).

[Wire layout](FORMAT.md) · streaming image constraints
· shared-seed design
· structured-data proposal

Run `just test-imij-set`. `just measure-imij-set OUTPUT COUNT` uses fresh-process
`time -v`; output paths must be new. Measurements of this archive wrapper are
not measurements of low-memory image encoding.

### Batched lookup admission

`Reader::get_many` limits keys (duplicates included), decoded pages across every
level and append segment, and fetched bytes including gaps and older footers.
`Limits::max_merged_range_bytes` caps each range independently of `page_gap`.
Admission happens before range allocation and I/O; merged buffers are parsed
without copying each raw page. Tail and range buffer reservations are fallible.
The limits bound allocation dimensions, not allocator overhead or process RSS;
parsed metadata retains its existing per-entry and per-page format bounds.
`open_with_tail` is an explicit retained-buffer request made before `with_limits`.

The source must remain byte-identical while a reader exists. Pin a remote object
version or send conditional requests such as ETag/If-Match and fail on a changed
object. The checked footer and page hashes do not make independently fetched
ranges an atomic remote snapshot.

## Browse archives and IQA pairs

The web `/archive/` page uses the production reader in a Wasm worker. Open
a local file or an HTTP URL with byte ranges and a strong ETag. It lists
latest-generation entries, renders typed metadata, and downloads a selected
entry after verifying the archive digest. Listing can resume from a key with
`Reader::listing_from`.

The optional [IQA catalog profile](extensions.md#iqa-browser-catalog-profile)
adds paged reference/distorted pairs, presentation thumbnails and stored human
or metric scores. Each exact input binds the entry key to its encoded digest.
The browser client exposes both inputs through `ArchiveClient.fetchPair`.
Standalone outputs contain the original archived file bytes. An indexed
sequence locator returns tight little-endian samples with layout, significant
bits, CICP and alpha interpretation. With a migration-era index binding or
an unindexed page sequence, the worker can verify and read the complete
bounded blob before selecting the item. That fallback also carries item ICC
when present. For range-indexed items the download buttons request the selected
item’s authoritative ICC profile as a separate file. Standard or parametric
CICP takes precedence. The pair API keeps its pixel-only indexed reads.
Pair preparation and browser qualification are in the
[web guide](../tools/imij-wasm/web/README.md#iqa-archive-browser).
