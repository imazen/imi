# Package and read held-out datasets

Use an immutable dataset revision to bind image archives, pair membership, and
subjective labels. Use a governed archive scope when the reader must require
approval and an audit record before opening the protected payload.
[Governed scope format](../imij-set/FORMAT.md#governed-held-out-scopes)

## Package a revision

1. Assign the split by reference family. Keep a source, its crops, and its
   distortions together. Preserve official splits and check known aliases across
   datasets before adding them to a training population.
2. Publish a small revision manifest with a dataset ID, split-policy revision,
   and pointers to immutable archive and table objects. Bind object identities,
   pair and reference IDs, and the label revision. Each pair needs reference
   and distortion entry keys or sequence ordinals. Record sample format, color
   signaling, viewing protocol, score scale and direction, and distortion type.
   Keep item-level metadata inside its scope when the policy protects it.
3. Use separate R2 objects for material with different access policies.
   A governed object can use an outer archive containing a nested plaintext
   scope written by `Writer::insert_governed_scope`. Put associated labels,
   raw ratings, previews, and derived scores under the same access policy.
   For a protected split, keep the public catalog limited to policy-safe
   discovery metadata. Publish a new object when changing the policy of
   previously stored bytes. Older append generations still occupy byte ranges.
4. Compare pixels, color metadata, pair coverage, and label values against the
   source before publishing the manifest. Keep native integer and floating-point
   samples and their color declarations through decode.

For Python and Rust table interoperability, a sidecar can use Parquet with
internal Zstd and use the same split and object permissions as its images.
Join by dataset revision and pair ID, and keep label revision explicit.
Separate frequently read targets and confidence intervals from wide bootstrap
replicates or feature matrices. Use column projection and independently
compressed row groups for range scans. A second layer of whole-file compression
requires full decompression before projected reads. For IMI-native projected
tables, see [the tabular profile](TABULAR_CONVENTION.md). Compare size, range
count, transferred bytes, and time to the first batch using the same exact
values and null masks before changing the format of a large table.

## Open an approved scope

Use `Reader::open_governed_scope` with the host's `HeldOutAccess`
implementation. It checks both memory-only attestations, requests interactive
approval, and requires a durable acknowledgement. The opened reader exposes
`audit_receipt()`. Ordinary outer entry reads refuse the governed entry.
For an audited delivery guarantee, enforce the grant at the origin before any
protected range is returned. For example, a controlled R2 range endpoint can
verify the run and pinned object revision before returning a body. The outer
reader's metadata reads must also stay within authorized ranges. Profile 1
stores plaintext, so possession of direct object read access permits raw reads
outside this API. R2 object- or prefix-scoped temporary credentials can enforce
split-level access. [R2 credential scoping](https://developers.cloudflare.com/r2/api/s3/temporary-credentials/#paths)

Use bounded memory for compressed input, native images, prepared references,
and score data. Bypass shared disk cache lookups and writes, disk prefetch,
temporary downloads, and filesystem-backed intermediates for governed input.
Use a transport that bypasses shared HTTP caches for protected content.
Apply the same restrictions to labels, diagnostics, and scoring workers.
A grant records authorization even if the subsequent archive read fails.
Payload handling and output release belong to the host.

## Dataset reader integration

The existing archive API supplies the governed open and a bounded nested
reader. A future Rust and Python dataset adapter should carry the pinned
manifest, split, and receipt into cloned readers, batching, positional I/O and
table access. Resolve authorization and persistence policy before any payload
or cache access, including warm cache hits. Keep ordinary cacheable datasets
on the existing fast path. The governed reader can share request windows and
backpressure in memory with the ordinary path.

Optional object encryption is a separate storage profile. A future
range-readable encrypted object would authenticate independently fetched
blocks, authorize key access, and keep decrypted bytes in the governed path.
The currently assigned archive profile is plaintext.

Exercise denial with a warm ordinary cache, exact local versus remote SDR
and HDR decoding, and cancellation or retry with no governed disk artifacts.
Check labels and score data alongside pixels.
