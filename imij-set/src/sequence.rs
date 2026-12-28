//! Optional sequence locations stored as an ordinary archive blob.
use crate::wire::{NONE, SLOT, add, bad, hash_err};
use crate::{BlobRef, Entry, EntryMetadata, EntrySource, Reader, Summary, Writer};
use imij::planes::ReadAt;
use imij::planes::Rect;
use imij::{
    Digest, HashAlgorithm, HashProvider, Hasher, ImageInfo, IndexedReference, PixelChecksumStatus,
};
use std::io::{self, Write};
use std::sync::Arc;

fn digest_slot(digest: Digest) -> [u8; SLOT] {
    let width = digest.algorithm().width().min(SLOT);
    let mut slot = [0; SLOT];
    slot[..width].copy_from_slice(&digest.as_bytes()[..width]);
    slot
}

fn slot_matches(slot: &[u8], digest: Digest) -> bool {
    let width = digest.algorithm().width().min(SLOT);
    slot.len() == SLOT
        && slot[width..].iter().all(|&byte| byte == 0)
        && digest.matches_prefix(&slot[..width])
}

/// Unified sequence-index format (`IMIJSEQ\x05`): explicit `fRAM` offset and
/// four-byte controls prefix length in every row, plus header byte 18 naming
/// the wide-reference digest suffix width in `{0, 16, 32}` (row stride 96,
/// 112, or 128 bytes).
const MAGIC: &[u8; 8] = b"IMIJSEQ\x05";
/// magic (8), image length (8), index algorithm id + image digest algorithm
/// id + 6 zero bytes (8), image digest slot (32), image count (8), header
/// digest slot (32).
const HEADER: u64 = 96;
/// fRAM start, nested length, reference ordinal (u64 each), reference digest slot (32),
/// flags: present (1), reference digest algorithm id (1), controls length (4), 2 zero bytes,
/// record digest slot (32).
const RECORD: u64 = 96;
const MAX_SUFFIX: usize = Digest::MAX_RESULT_WIDTH - SLOT;
const MAX_RECORD: usize = RECORD as usize + MAX_SUFFIX;
const KEY: &str = "imij.sequence-index";

fn codec(error: impl std::error::Error + Send + Sync + 'static) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}
fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn record_hash(
    algo: HashAlgorithm,
    index: u64,
    bytes: &[u8],
    provider: Option<&dyn HashProvider>,
) -> io::Result<Digest> {
    let mut hash = Hasher::try_new(algo, provider).map_err(hash_err)?;
    hash.update(&index.to_le_bytes()).map_err(hash_err)?;
    hash.update(bytes).map_err(hash_err)?;
    hash.finish().map_err(hash_err)
}
fn slot(bytes: &[u8], at: usize) -> [u8; SLOT] {
    bytes[at..at + SLOT].try_into().unwrap()
}

fn reference_digest(algo: HashAlgorithm, prefix: &[u8; SLOT], suffix: &[u8]) -> io::Result<Digest> {
    let width = algo.width();
    let needed = width.saturating_sub(SLOT);
    if needed > suffix.len() || suffix[needed..].iter().any(|&byte| byte != 0) {
        return Err(bad("sequence index reference digest suffix"));
    }
    if needed == 0 {
        return Digest::from_slot(algo, prefix)
            .ok_or_else(|| bad("sequence index reference digest slot"));
    }
    let mut digest = [0; Digest::MAX_RESULT_WIDTH];
    digest[..SLOT].copy_from_slice(prefix);
    digest[SLOT..width].copy_from_slice(&suffix[..needed]);
    Digest::from_bytes(algo, &digest[..width])
        .ok_or_else(|| bad("sequence index reference digest width"))
}

/// Stable binding to a sequence-index blob. A replacement under the same key
/// must retain both length and digest or opening this reference fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceIndexRef {
    key: u64,
    length: u64,
    checksum: Digest,
}
impl SequenceIndexRef {
    pub fn key(&self) -> u64 {
        self.key
    }
    pub fn encoded_len(&self) -> u64 {
        self.length
    }
    pub fn checksum(&self) -> Digest {
        self.checksum
    }

    /// Read the reserved typed index attribute, without fetching the index blob.
    /// Uses the same compact wire encoding as [`BlobRef`]:
    /// `[algo:u8][key:u64][length:u64][digest[algo.width()]]`.
    pub fn from_metadata(metadata: &EntryMetadata) -> crate::SetResult<Option<Self>> {
        crate::trace_io(|| {
            let Some(value) = metadata.attributes().get(KEY) else {
                return Ok(None);
            };
            let binding = BlobRef::decode(value)?;
            let checksum = binding.checksum.as_standard().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "sequence index requires a registered digest algorithm (1..=5)",
                )
            })?;
            let result = Self {
                key: binding.key,
                length: binding.length,
                checksum,
            };
            if result.length < HEADER + RECORD
                || ![RECORD, RECORD + 16, RECORD + 32]
                    .into_iter()
                    .any(|width| (result.length - HEADER).is_multiple_of(width))
            {
                return Err(bad("sequence index length"));
            }
            Ok(Some(result))
        })
    }

    /// Replace only the sequence-index attribute, checking ordinary metadata
    /// bounds before changing the caller's value.
    pub fn write_metadata(self, metadata: &mut EntryMetadata) -> crate::SetResult<()> {
        crate::trace_io(|| {
            let binding = BlobRef {
                key: self.key,
                length: self.length,
                checksum: crate::ArchiveDigest::from(self.checksum),
            };
            let mut candidate = metadata.clone();
            candidate.insert(KEY.into(), binding.encode());
            crate::metadata::encode(&candidate)?;
            *metadata = candidate;
            Ok(())
        })
    }

    /// Resolve against the latest archive generation and bind the index header
    /// to the supplied image entry's length/digest. Only requested index records
    /// are fetched; each carries its own ordinal-bound checksum. Full-blob
    /// verification remains available through [`Reader::copy_to`].
    pub fn open<'a, S: ReadAt>(
        &self,
        archive: &'a mut Reader<S>,
        image: &Entry,
    ) -> crate::SetResult<SequenceIndex<EntrySource<'a, S>>> {
        crate::trace_io(|| {
            let entry = archive
                .get(self.key)
                .map_err(crate::SetError::into_io)?
                .ok_or_else(|| bad("missing sequence index"))?;
            if entry.len() != self.length || *entry.checksum() != self.checksum {
                return Err(bad("sequence index replacement differs"));
            }
            let image_digest = image.checksum().as_standard().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "sequence index requires a registered digest algorithm (1..=5)",
                )
            })?;
            let provider = archive.shared_hash_provider();
            SequenceIndex::open_with_provider(
                archive
                    .entry_source(&entry)
                    .map_err(crate::SetError::into_io)?,
                image.len(),
                image_digest,
                provider,
            )
            .map_err(crate::SetError::into_io)
        })
    }
}

/// One cached location. The image decoder remains authoritative for admission,
/// metadata, reference-raster validation and rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SequenceLocation {
    pub index: u64,
    /// Outer-file byte range; None denotes an empty legacy animation update.
    pub encoded: Option<core::ops::Range<u64>>,
    /// Checked extent of just the selected fRAM prefix, when indexed explicitly.
    pub controls: Option<core::ops::Range<u64>>,
    pub reference_index: Option<u64>,
    /// The reference raster's digest ([`imij::FrameSeekInfo::reference_hash`]).
    pub reference_hash: Option<Digest>,
}

/// Constant-memory positional reader for a cached sequence index. Does not fetch
/// or decode image bytes and is not permission to bypass the IMI file's checks.
pub struct SequenceIndex<S> {
    source: S,
    image_length: u64,
    count: u64,
    algo: HashAlgorithm,
    suffix_len: usize,
    hash_provider: Option<Arc<dyn HashProvider>>,
}
impl<S: ReadAt> SequenceIndex<S> {
    /// Open a standalone index against an expected immutable image identity.
    /// Digest is the archive entry's full-file digest, not a decoded pixel digest.
    pub fn open(source: S, image_length: u64, image_checksum: Digest) -> crate::SetResult<Self> {
        Self::open_with_provider(source, image_length, image_checksum, None)
    }

    /// Like [`Self::open`], supplying an optional external [`HashProvider`].
    pub fn open_with_provider(
        mut source: S,
        image_length: u64,
        image_checksum: Digest,
        hash_provider: Option<Arc<dyn HashProvider>>,
    ) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            let length = source.len().map_err(codec)?;
            if length < HEADER {
                return Err(bad("truncated sequence index"));
            }
            let mut bytes = [0; HEADER as usize];
            source.read_exact_at(0, &mut bytes).map_err(codec)?;
            let (Some(algo), Some(image_algo)) = (
                HashAlgorithm::from_wire(bytes[16]),
                HashAlgorithm::from_wire(bytes[17]),
            ) else {
                return Err(bad("sequence index digest algorithm"));
            };
            if &bytes[..8] != MAGIC || !matches!(bytes[18], 0 | 16 | 32) {
                return Err(bad("sequence index version/reference width"));
            }
            let suffix_len = usize::from(bytes[18]);
            let hdr_digest = algo
                .try_digest(&bytes[..64], hash_provider.as_deref())
                .map_err(hash_err)?;
            if bytes[19..24] != [0; 5] || !slot_matches(&bytes[64..], hdr_digest) {
                return Err(bad("sequence index header/checksum"));
            }
            let count = word(&bytes, 56);
            if word(&bytes, 8) != image_length
                || image_algo != image_checksum.algorithm()
                || !slot_matches(&bytes[24..56], image_checksum)
            {
                return Err(bad("sequence index image identity"));
            }
            if count == 0
                || count
                    .checked_mul(RECORD + suffix_len as u64)
                    .and_then(|n| n.checked_add(HEADER))
                    != Some(length)
            {
                return Err(bad("sequence index count/length"));
            }
            Ok(Self {
                source,
                image_length,
                count,
                algo,
                suffix_len,
                hash_provider,
            })
        })
    }
    pub fn image_count(&self) -> u64 {
        self.count
    }
    pub fn into_inner(self) -> S {
        self.source
    }

    /// Fetch exactly one fixed-size record. Earlier-only dependencies cannot
    /// form cycles; callers bound their own cache and dependency-chain traversal.
    pub fn get(&mut self, index: u64) -> crate::SetResult<SequenceLocation> {
        crate::trace_io(|| {
            if index >= self.count {
                return Err(bad("sequence index ordinal"));
            }
            let record_len = RECORD + self.suffix_len as u64;
            let at = add(
                HEADER,
                index
                    .checked_mul(record_len)
                    .ok_or_else(|| bad("sequence index offset"))?,
            )?;
            let mut storage = [0; MAX_RECORD];
            let bytes = &mut storage[..record_len as usize];
            self.source.read_exact_at(at, bytes).map_err(codec)?;
            let (record, checksum) = bytes.split_at(64 + self.suffix_len);
            let expected = record_hash(self.algo, index, record, self.hash_provider.as_deref())?;
            if !slot_matches(checksum, expected) {
                return Err(bad("sequence index record checksum"));
            }
            let (start, len, reference) = (word(record, 0), word(record, 8), word(record, 16));
            if bytes[62..64] != [0; 2] {
                return Err(bad("sequence index reserved"));
            }
            let controls_len = u64::from(u32::from_le_bytes(record[58..62].try_into().unwrap()));
            let digest = match bytes[56] {
                0 => {
                    if record[57] != 0
                        || slot(record, 24) != [0; SLOT]
                        || record[64..].iter().any(|&byte| byte != 0)
                    {
                        return Err(bad("sequence index flags"));
                    }
                    None
                }
                1 => {
                    let algo = HashAlgorithm::from_wire(bytes[57])
                        .ok_or_else(|| bad("sequence index reference digest algorithm"))?;
                    Some(reference_digest(algo, &slot(record, 24), &record[64..])?)
                }
                _ => return Err(bad("sequence index flags")),
            };
            if reference == NONE && digest.is_some() {
                return Err(bad("sequence index flags"));
            }
            let reference_index = if reference == NONE {
                None
            } else {
                if reference >= index {
                    return Err(bad("sequence index reference order"));
                }
                Some(reference)
            };
            let (encoded, controls) = if start == NONE {
                if controls_len != 0 {
                    return Err(bad("sequence index empty item controls"));
                }
                if len != 0 || reference_index.is_none() {
                    return Err(bad("sequence index empty item"));
                }
                (None, None)
            } else {
                if (index == 0) != (controls_len == 0) {
                    return Err(bad("sequence index controls extent"));
                }
                let nested = add(start, controls_len)?;
                let end = add(nested, len)?;
                if len == 0 || end > self.image_length {
                    return Err(bad("sequence index image range"));
                }
                (
                    Some(nested..end),
                    (controls_len != 0).then_some(start..nested),
                )
            };
            if index == 0 && (encoded != Some(0..self.image_length) || reference_index.is_some()) {
                return Err(bad("sequence index primary image"));
            }
            Ok(SequenceLocation {
                index,
                encoded,
                controls,
                reference_index,
                reference_hash: digest,
            })
        })
    }
}

type ItemWithIcc = (ImageInfo, Vec<u8>, Option<Vec<u8>>);

#[derive(Clone, Copy, PartialEq)]
enum ItemMode {
    Pixels,
    Verified,
    VerifiedWithIcc,
}

impl<S: ReadAt> Reader<S> {
    /// Decode a selected unified-sequence item through its indexed byte spans.
    ///
    /// The index must be attached to `image`. A complete nested file is fetched
    /// for each item in the dependency chain; the primary uses the native
    /// random-access region decoder. `max_chain` and `max_compressed_bytes`
    /// bound dependency traversal and each compressed nested file. `limits`
    /// bounds every decoded raster. The outer archive blob digest is not
    /// verified by partial reads, and a supported outer pixel checksum on a
    /// later item is not yet available through this interface; those files
    /// are rejected. The source must keep an immutable identity across reads.
    pub fn decode_indexed_item(
        &mut self,
        image: &Entry,
        ordinal: u64,
        max_chain: usize,
        max_compressed_bytes: usize,
        limits: &imij::Limits,
        threads: usize,
    ) -> crate::SetResult<(ImageInfo, Vec<u8>)> {
        crate::trace_io(|| {
            self.decode_indexed_item_inner(
                image,
                ordinal,
                max_chain,
                max_compressed_bytes,
                (limits, ItemMode::Pixels),
                threads,
            )
            .map(|(info, pixels, _)| (info, pixels))
        })
    }

    /// Decode one indexed item while checking any declared outer file checksum
    /// and every reconstructed reference's stored pixel checksum. With an
    /// outer checksum present, disabled verification fails closed.
    pub fn decode_indexed_item_verified(
        &mut self,
        image: &Entry,
        ordinal: u64,
        max_chain: usize,
        max_compressed_bytes: usize,
        limits: &imij::Limits,
        threads: usize,
    ) -> crate::SetResult<(ImageInfo, Vec<u8>)> {
        crate::trace_io(|| {
            self.decode_indexed_item_inner(
                image,
                ordinal,
                max_chain,
                max_compressed_bytes,
                (limits, ItemMode::Verified),
                threads,
            )
            .map(|(info, pixels, _)| (info, pixels))
        })
    }

    /// Like [`Self::decode_indexed_item_verified`], also returning the selected
    /// item's authoritative ICC bytes, if any. Specified or parametric CICP
    /// takes precedence. No profile is inherited from references.
    /// The decoded profile is bounded by `limits.max_bytes`. Finding a primary
    /// profile can require reading the trailing chunk headers.
    pub fn decode_indexed_item_verified_with_icc(
        &mut self,
        image: &Entry,
        ordinal: u64,
        max_chain: usize,
        max_compressed_bytes: usize,
        limits: &imij::Limits,
        threads: usize,
    ) -> crate::SetResult<ItemWithIcc> {
        crate::trace_io(|| {
            self.decode_indexed_item_inner(
                image,
                ordinal,
                max_chain,
                max_compressed_bytes,
                (limits, ItemMode::VerifiedWithIcc),
                threads,
            )
        })
    }

    /// Reconstruct a selected image and verify its declared file and pixel checksums.
    /// The returned Zenpixels raster carries the item's active color description.
    /// Its native description retains IMI layout details and the bounded ICC, if present.
    pub fn decode_indexed_raster(
        &mut self,
        image: &Entry,
        ordinal: u64,
        max_chain: usize,
        max_compressed_bytes: usize,
        limits: &imij::Limits,
        threads: usize,
    ) -> crate::SetResult<imij::codec::DecodedRaster> {
        crate::trace_io(|| {
            let (info, pixels, icc) = self.decode_indexed_item_inner(
                image,
                ordinal,
                max_chain,
                max_compressed_bytes,
                (limits, ItemMode::VerifiedWithIcc),
                threads,
            )?;
            let mut metadata = imij::Metadata::default();
            metadata.set_icc(icc);
            imij::codec::DecodedRaster::from_native(info, pixels, metadata).map_err(codec)
        })
    }

    fn decode_indexed_item_inner(
        &mut self,
        image: &Entry,
        ordinal: u64,
        max_chain: usize,
        max_compressed_bytes: usize,
        (limits, mode): (&imij::Limits, ItemMode),
        threads: usize,
    ) -> io::Result<ItemWithIcc> {
        let verify_outer = mode != ItemMode::Pixels;
        if verify_outer && !limits.verify_checksum {
            return Err(bad(
                "verified indexed access requires checksum verification enabled",
            ));
        }
        let binding = SequenceIndexRef::from_metadata(image.metadata())
            .map_err(crate::SetError::into_io)?
            .ok_or_else(|| bad("missing sequence index"))?;
        let chain = {
            let mut index = binding
                .open(self, image)
                .map_err(crate::SetError::into_io)?;
            let mut chain = Vec::new();
            let mut next = Some(ordinal);
            while let Some(i) = next {
                if chain.len() >= max_chain {
                    return Err(bad("sequence reference chain limit"));
                }
                let location = index.get(i).map_err(crate::SetError::into_io)?;
                next = location.reference_index;
                chain.push(location);
            }
            chain
        };

        let hash_provider = self.shared_hash_provider();
        let source = self.entry_source(image).map_err(crate::SetError::into_io)?;
        let (mut primary, mut icc) = if ordinal == 0 && mode == ItemMode::VerifiedWithIcc {
            imij::region::RegionReader::open_with_icc(source, limits).map_err(codec)?
        } else {
            (
                imij::region::RegionReader::open_with_limits(source, limits).map_err(codec)?,
                None,
            )
        };
        let outer = primary.header().clone();
        if ordinal != 0 && !primary.is_unified_sequence() {
            return Err(bad("indexed item requires unified sequence"));
        }
        if !verify_outer
            && ordinal != 0
            && (primary.pixel_checksum_status() == PixelChecksumStatus::Pending
                || primary.has_file_checksum())
        {
            return Err(bad("indexed item needs outer checksum verification"));
        }
        let primary_end = primary.primary_end();
        let mut previous: Option<(u64, ImageInfo, Vec<u8>)> = None;
        if chain.last().is_some_and(|location| location.index == 0) {
            let info = primary.info().clone();
            let (row, mut pixels) = bounded_raster(&info, limits)?;
            primary
                .decode_region_threads(
                    Rect::new(0, 0, info.width(), info.height()),
                    &mut pixels,
                    row,
                    threads,
                )
                .map_err(codec)?;
            previous = Some((0, info, pixels));
        }
        for location in chain.into_iter().rev() {
            if location.index == 0 {
                continue;
            }
            let span = location
                .encoded
                .ok_or_else(|| bad("empty indexed item needs canvas decoder"))?;
            let controls_start = location
                .controls
                .ok_or_else(|| bad("indexed fRAM controls missing"))?
                .start;
            if controls_start < primary_end {
                return Err(bad("indexed fRAM precedes primary end"));
            }
            let controls_len = span
                .start
                .checked_sub(controls_start)
                .and_then(|len| usize::try_from(len).ok())
                .filter(|&len| len <= 64 * 1024)
                .ok_or_else(|| bad("indexed fRAM controls limit"))?;
            let len = usize::try_from(span.end - span.start)
                .ok()
                .filter(|&len| len <= max_compressed_bytes)
                .ok_or_else(|| bad("indexed compressed item limit"))?;
            let total = controls_len
                .checked_add(len)
                .ok_or_else(|| bad("indexed span size"))?;
            let mut source_bytes = Vec::new();
            source_bytes
                .try_reserve_exact(total)
                .map_err(io::Error::other)?;
            source_bytes.resize(total, 0);
            primary
                .read_verified_at(controls_start, &mut source_bytes)
                .map_err(codec)?;
            let (controls, nested) = source_bytes.split_at(controls_len);
            imij::check_indexed_frame_prefix(
                controls,
                outer.version,
                len as u64,
                location.index,
                location.reference_index.zip(location.reference_hash),
            )
            .map_err(codec)?;
            let info = imij::header(nested).map_err(codec)?.info;
            let (row, mut pixels) = bounded_raster(&info, limits)?;
            let reference = match location.reference_index {
                Some(index) => {
                    let (earlier, info, pixels) = previous
                        .as_ref()
                        .ok_or_else(|| bad("missing indexed reference"))?;
                    if *earlier != index {
                        return Err(bad("indexed reference chain differs"));
                    }
                    Some(IndexedReference {
                        index,
                        hash: location
                            .reference_hash
                            .ok_or_else(|| bad("missing reference raster checksum"))?,
                        info,
                        pixels,
                        stride: row,
                    })
                }
                None => None,
            };
            if location.index == ordinal && mode == ItemMode::VerifiedWithIcc {
                (_, icc) = imij::decode_indexed_nested_with_icc_and_provider(
                    nested,
                    &outer,
                    reference,
                    &mut pixels,
                    row,
                    threads,
                    usize::try_from(limits.max_bytes).unwrap_or(usize::MAX),
                    hash_provider.as_deref(),
                )
                .map_err(codec)?;
            } else {
                imij::decode_indexed_nested_with_provider(
                    nested,
                    &outer,
                    reference,
                    &mut pixels,
                    row,
                    threads,
                    hash_provider.as_deref(),
                )
                .map_err(codec)?;
            }
            if verify_outer {
                let ordinal = usize::try_from(location.index).map_err(io::Error::other)?;
                primary
                    .verify_indexed_pixels(ordinal, &info, &pixels, row)
                    .map_err(codec)?;
            }
            previous = Some((location.index, info, pixels));
        }
        let (_, info, pixels) = previous.ok_or_else(|| bad("empty sequence chain"))?;
        Ok((info, pixels, icc))
    }
}

fn bounded_raster(info: &ImageInfo, limits: &imij::Limits) -> io::Result<(usize, Vec<u8>)> {
    let pixels = (info.width() as u64)
        .checked_mul(info.height() as u64)
        .ok_or_else(|| bad("indexed raster dimensions"))?;
    let row = (info.width() as usize)
        .checked_mul(info.bytes_per_pixel())
        .ok_or_else(|| bad("indexed raster row"))?;
    let len = row
        .checked_mul(info.height() as usize)
        .ok_or_else(|| bad("indexed raster length"))?;
    if pixels > limits.max_pixels || len as u64 > limits.max_bytes {
        return Err(io::Error::other("indexed raster exceeds decoder limits"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(io::Error::other)?;
    out.resize(len, 0);
    Ok((row, out))
}

impl<W: Write> Writer<W> {
    /// Insert an optional seek/dependency index as an ordinary opaque blob.
    /// Insert it before its image entry, then attach the returned reference to
    /// that entry's metadata. No index bytes are injected into the IMI file.
    ///
    /// Input is a complete borrowed file. Existing native admission and nested
    /// metadata/checksum parsing apply; pixels are not decoded. Output streams
    /// one record at a time, with no second frame-count-sized index allocation.
    pub fn insert_sequence_index(
        &mut self,
        key: u64,
        image: &[u8],
        limits: &imij::Limits,
    ) -> crate::SetResult<SequenceIndexRef> {
        crate::trace_io(|| {
            let mut decoder = imij::FrameDecoder::with_limits(image, limits).map_err(codec)?;
            let count = decoder.frame_count() as u64;
            let mut suffix_len = 0;
            for index in 1..decoder.frame_count() {
                if let Some(digest) = decoder
                    .frame_seek_info(index)
                    .map_err(codec)?
                    .reference_hash
                {
                    suffix_len = suffix_len.max(digest.algorithm().width().saturating_sub(SLOT));
                }
            }
            let record_len = RECORD + suffix_len as u64;
            let length = count
                .checked_mul(record_len)
                .and_then(|n| n.checked_add(HEADER))
                .ok_or_else(|| bad("sequence index size"))?;
            let algo = self.hash_algorithm().standard().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "sequence index requires a registered digest algorithm (1..=5)",
                )
            })?;
            let provider = self.hash_provider().map(|_| ()).is_some();
            let _ = provider;
            let image_digest = algo
                .try_digest(image, self.hash_provider())
                .map_err(hash_err)?;
            let mut header = [0u8; HEADER as usize];
            header[..8].copy_from_slice(MAGIC);
            header[8..16].copy_from_slice(&(image.len() as u64).to_le_bytes());
            header[16] = algo.wire();
            header[17] = image_digest.algorithm().wire();
            header[18] = suffix_len as u8;
            header[24..24 + SLOT].copy_from_slice(&digest_slot(image_digest));
            header[56..64].copy_from_slice(&count.to_le_bytes());
            let hash = algo
                .try_digest(&header[..64], self.hash_provider())
                .map_err(hash_err)?;
            header[64..].copy_from_slice(&digest_slot(hash));
            let mut all = Hasher::try_new(algo, self.hash_provider()).map_err(hash_err)?;
            let summary = Summary::default();
            let metadata = EntryMetadata::default();
            let shared_provider = self.shared_hash_provider();
            self.insert_stream_with_metadata(key, 0, summary, &metadata, |out| {
                out.write_all(&header)?;
                all.update(&header).map_err(hash_err)?;
                for index in 0..count {
                    // Use the ordinary selector so malformed nested metadata and
                    // container controls cannot be promoted into a successful cache.
                    decoder.seek_frame(index as usize).map_err(codec)?;
                    let point = decoder.frame_seek_info(index as usize).map_err(codec)?;
                    let (mut start, len) = point
                        .encoded
                        .map_or((NONE, 0), |r| (r.start, r.end - r.start));
                    let controls = match point.controls {
                        Some(range) => {
                            start = range.start;
                            u32::try_from(range.end - range.start)
                                .map_err(|_| bad("sequence index controls length"))?
                        }
                        None => 0,
                    };
                    let mut storage = [0; MAX_RECORD];
                    let bytes = &mut storage[..record_len as usize];
                    for (dst, value) in bytes[..24].as_chunks_mut::<8>().0.iter_mut().zip([
                        start,
                        len,
                        point.reference_index.map_or(NONE, |n| n as u64),
                    ]) {
                        *dst = value.to_le_bytes();
                    }
                    if let Some(digest) = point.reference_hash {
                        bytes[24..24 + SLOT].copy_from_slice(&digest_slot(digest));
                        let extra = digest.algorithm().width().saturating_sub(SLOT);
                        if extra != 0 {
                            bytes[64..64 + extra].copy_from_slice(&digest.as_bytes()[SLOT..]);
                        }
                        bytes[56] = 1;
                        bytes[57] = digest.algorithm().wire();
                    }
                    bytes[58..62].copy_from_slice(&controls.to_le_bytes());
                    let (record, checksum) = bytes.split_at_mut(64 + suffix_len);
                    let rec_digest = record_hash(algo, index, record, shared_provider.as_deref())?;
                    checksum.copy_from_slice(&digest_slot(rec_digest));
                    out.write_all(bytes)?;
                    all.update(bytes).map_err(hash_err)?;
                }
                Ok(())
            })
            .map_err(crate::SetError::into_io)?;
            Ok(SequenceIndexRef {
                key,
                length,
                checksum: all.finish().map_err(hash_err)?,
            })
        })
    }
}
