# Seeded metadata compression

`compress_metadata(file, max_block_bytes)` explicitly remuxes ICC, EXIF and XMP
chunks. Existing encoders keep their bytes unless this helper is called.
Compression is selected only when the complete replacement chunk is smaller;
image payload bytes remain identical. The operation is idempotent.

`mCMP` carries the original four-byte identity (`iCCP`, `eXIf` or `xMPp`),
then a [byte pack](BYTE_PACK.md) admitting methods 0, 1 and 2. The same profile
is used for metadata and plane directories. Method 1 uses a fixed vocabulary;
method 2 uses a dictionary-free Zstandard frame.

The compatibility decoder caps expanded metadata at 16 MiB per identity.
Budgeted readers admit storage, expansion and any ratio limits supplied by
their metadata policy. Legacy streaming admission caps a serialized compressed
record at `2 × 16 MiB + 64` before reading its body. The remux caller may choose
a lower cap. Duplicate
original identities are rejected before expansion.

The structured metadata record `sMDT` ([SPEC.md 1.5](../SPEC.md)) embeds the
same pack record directly rather than going through `mCMP`: decoders reject
an `mCMP` whose inner identity is not `iCCP`, `eXIf` or `xMPp` as corrupt,
so wrapping a new identity in `mCMP` would make existing decoders fail the
whole file.

Compress a primary **before** building its plane set. Remuxing a file with
`pDAT`, `pIDX` or `sLOC` is rejected because moving bytes would invalidate its
absolute offsets. Build a fresh plane set to rewrite such a file. Container
framing is checked by the remuxer; closed native image entropy is not decoded or
validated by this metadata operation.
