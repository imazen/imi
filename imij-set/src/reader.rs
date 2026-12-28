use crate::commit::{
    CommitMetadata, CommitVerifier, build_signing_payload, decode_commit_cbor, encode_commit_cbor,
};
use crate::wire::*;
use imij::planes::ReadAt;
use imij::{Digest, HashAlgorithm, HashProvider, Hasher};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

/// Which of the four image identity facets changed between two versions of a
/// key, computed purely from leaf index metadata without decoding blobs.
///
/// Note: `samples_changed`, `interpretation_changed`, and `metadata_changed`
/// compare caller-supplied `imij.digest.*` leaf declarations; decode the blobs
/// via [`imij::image_digests`] when independent verification is required.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FacetChange {
    /// Raw encoded bytes changed (`Some(true)` if lengths differ or digests
    /// differ under the same algorithm; `Some(false)` if identical under the
    /// same algorithm; `None` if same length under different algorithms).
    pub raw_changed: Option<bool>,
    /// Decoded pixel raster digest (`imij.digest.samples`) changed when both
    /// entries recorded it under the same algorithm; `None` if absent or mismatched algorithm.
    pub samples_changed: Option<bool>,
    /// Visual/scientific interpretation digest (`imij.digest.interp`) changed when
    /// both entries recorded it under the same algorithm; `None` otherwise.
    pub interpretation_changed: Option<bool>,
    /// Descriptive metadata digest (`imij.digest.meta`) changed when both entries
    /// recorded it under the same algorithm; `None` otherwise.
    pub metadata_changed: Option<bool>,
}

impl FacetChange {
    /// True when the raw bytes changed while indexed samples, interpretation,
    /// and descriptive metadata are all declared identical (e.g. recompression).
    pub const fn is_recompression_only(&self) -> bool {
        matches!(self.raw_changed, Some(true))
            && matches!(self.samples_changed, Some(false))
            && matches!(self.interpretation_changed, Some(false))
            && matches!(self.metadata_changed, Some(false))
    }

    /// True when only indexed descriptive metadata (`eXIf`/`xMPp`/`sMDT`/ancillary)
    /// changed while indexed samples and interpretation are declared unchanged.
    pub const fn is_metadata_only(&self) -> bool {
        matches!(self.samples_changed, Some(false))
            && matches!(self.interpretation_changed, Some(false))
            && matches!(self.metadata_changed, Some(true))
    }

    /// True when indexed visual or scientific interpretation changed while
    /// indexed samples are declared unchanged.
    pub const fn is_interpretation_only(&self) -> bool {
        matches!(self.samples_changed, Some(false))
            && matches!(self.interpretation_changed, Some(true))
    }

    /// True when indexed decoded sample values changed.
    pub const fn is_samples_changed(&self) -> bool {
        matches!(self.samples_changed, Some(true))
    }
}

/// Semantic diff entry for one key between two archive generations, produced by
/// [`Reader::diff_generations`] without reading or decoding any blobs.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum KeyChange {
    /// Key was absent (or tombstoned) in `from_gen` and is live in `to_gen`.
    Added { after: Box<Entry> },
    /// Key was live in `from_gen` and tombstoned in `to_gen`.
    Deleted { before: Box<Entry> },
    /// Key was live in both generations and replaced with different bytes or metadata.
    Modified {
        before: Box<Entry>,
        after: Box<Entry>,
        facets: FacetChange,
    },
}

impl KeyChange {
    /// Numeric key affected by this change.
    pub fn key(&self) -> u64 {
        match self {
            Self::Added { after } => after.key(),
            Self::Deleted { before } => before.key(),
            Self::Modified { after, .. } => after.key(),
        }
    }
}

#[cfg(test)]
#[path = "reader/cache_tests.rs"]
mod cache_tests;

fn source_error(error: imij::Error) -> io::Error {
    io::Error::other(format!("archive source read failed: {error}"))
}

fn allocation_error(_: std::collections::TryReserveError) -> io::Error {
    io::Error::other("archive buffer allocation failed")
}
fn reserved<T>(len: usize) -> io::Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(allocation_error)?;
    Ok(out)
}
fn zeroed(len: usize) -> io::Result<Vec<u8>> {
    let mut out = reserved(len)?;
    out.resize(len, 0);
    Ok(out)
}
#[derive(Debug)]
struct BatchCancelled;
impl std::fmt::Display for BatchCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("batch index traversal cancelled")
    }
}
impl std::error::Error for BatchCancelled {}
fn batch_cancelled() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, BatchCancelled)
}
fn is_batch_cancelled(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|error| error.downcast_ref::<BatchCancelled>().is_some())
}
fn check_batch_stop(stop: Option<&dyn how_far::Stop>) -> io::Result<()> {
    if let Some(stop) = stop {
        stop.check().map_err(|_| batch_cancelled())?;
    }
    Ok(())
}
struct BatchBudget {
    pages: usize,
    bytes: u64,
    range_bytes: u64,
    gap: u64,
}
impl BatchBudget {
    fn read(&mut self, bytes: u64) -> io::Result<()> {
        self.bytes = self
            .bytes
            .checked_sub(bytes)
            .ok_or_else(|| bad("batch read limit"))?;
        Ok(())
    }
}

/// Reader admission limits. Batch limits bound work and allocation dimensions;
/// they are not an allocator/RSS budget. Each parsed page and entry metadata
/// also obey the wire-format bounds.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Limits {
    pub max_segments: usize,
    /// Index pages to read in one batch whose byte ranges are at most this
    /// far apart are read as one range, gap included: one request instead of
    /// several on a range-per-request source.
    pub page_gap: u64,
    /// Maximum keys in one `get_many`, including duplicates.
    pub max_batch_keys: usize,
    /// Maximum decoded pages across all levels and segments of one `get_many`.
    pub max_batch_pages: usize,
    /// Maximum fetched bytes, including merged gaps and older footers, per lookup.
    pub max_batch_read_bytes: u64,
    /// Maximum bytes in a merged lookup range. A larger gap never overrides this cap.
    pub max_merged_range_bytes: u64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_segments: 64,
            page_gap: MAX_PAGE as u64,
            max_batch_keys: 4096,
            max_batch_pages: 1024,
            max_batch_read_bytes: 32 * 1024 * 1024,
            max_merged_range_bytes: 1024 * 1024,
        }
    }
}

/// A snapshot reader over positional I/O, including remote range sources.
/// The source must remain byte-identical for the reader lifetime. Remote sources
/// must pin an immutable object version or use conditional reads (for example,
/// an ETag with If-Match) and fail if it changes; a footer is not a remote lock.
/// Opening fetches 64 KiB from the tail ([`Reader::open_with_tail`] chooses
/// more, and [`Reader::open_file`] fetches 1 MiB); the top index normally shares
/// it, and with [`crate::IndexPlacement::AtCommit`] every branch level of a
/// segment up to about 150,000 entries does.
///
/// Use [`Reader::clone_shared`] when `S: Clone` (such as [`crate::FileSource`])
/// to share the immutable tail and validated index cache across worker threads
/// with zero additional file opens or tail reads.
pub struct Reader<S> {
    source: S,
    snapshot: Snapshot,
    owner: Arc<()>,
    audit_receipt: Option<String>,
    tail_start: u64,
    tail: Arc<[u8]>,
    limits: Limits,
    index_cache: Arc<Mutex<IndexCache>>,
    unpacker: imij::byte_pack::MinlzUnpacker,
    hash_provider: Option<Arc<dyn HashProvider>>,
}

// Retain fetched buffers, including merged batches, without copying raw pages.
// The opening tail is separate. This bounds encoded capacity, not process RSS.
const INDEX_CACHE_BYTES: usize = 4 * 1024 * 1024;
const INDEX_CACHE_RANGES: usize = 64;
struct CachedIndex {
    offset: u64,
    bytes: Arc<[u8]>,
}
#[derive(Default)]
struct IndexCache {
    ranges: VecDeque<CachedIndex>,
    bytes: usize,
}
impl IndexCache {
    fn get(&self, node: &Node) -> Option<(Arc<[u8]>, usize, usize)> {
        self.ranges.iter().find_map(|range| {
            let start = usize::try_from(node.offset.checked_sub(range.offset)?).ok()?;
            let end = start.checked_add(usize::try_from(node.len).ok()?)?;
            if end <= range.bytes.len() {
                Some((Arc::clone(&range.bytes), start, end))
            } else {
                None
            }
        })
    }
    fn touch(&mut self, node: &Node) {
        let Some(i) = self.ranges.iter().position(|range| {
            node.offset >= range.offset
                && node.offset - range.offset <= range.bytes.len() as u64
                && node.len <= range.bytes.len() as u64 - (node.offset - range.offset)
        }) else {
            return;
        };
        if i + 1 != self.ranges.len() {
            let range = self.ranges.remove(i).unwrap();
            self.ranges.push_back(range);
        }
    }
    fn retain(&mut self, offset: u64, bytes: Vec<u8>) -> io::Result<()> {
        let len = bytes.len();
        if len > INDEX_CACHE_BYTES {
            return Ok(());
        }
        while self.ranges.len() >= INDEX_CACHE_RANGES || self.bytes + len > INDEX_CACHE_BYTES {
            let Some(range) = self.ranges.pop_front() else {
                break;
            };
            self.bytes -= range.bytes.len();
        }
        self.ranges.try_reserve(1).map_err(allocation_error)?;
        let shared: Arc<[u8]> = Arc::from(bytes);
        self.bytes += shared.len();
        self.ranges.push_back(CachedIndex {
            offset,
            bytes: shared,
        });
        Ok(())
    }
}
impl Reader<crate::FileSource> {
    /// Open an archive file with a single lock-free `pread` handle and a 1 MiB
    /// tail read (matching typical NFS `rsize`).
    ///
    /// With [`crate::IndexPlacement::AtCommit`], one tail read covers the entire
    /// branch tree and packed leaves of most datasets. Call [`Self::clone_shared`]
    /// to share this reader across worker threads without reopening the file.
    pub fn open_file(path: impl AsRef<Path>) -> crate::SetResult<Self> {
        let source = crate::FileSource::open(path)?;
        Self::open_with_tail(source, crate::file_io::DEFAULT_FILE_TAIL_BYTES)
    }
}
impl<S: Clone> Reader<S> {
    /// Create a sibling reader sharing this reader's immutable tail buffer,
    /// validated index cache, and snapshot ownership with zero extra I/O.
    ///
    /// Entries returned by one clone are immediately accepted by every sibling
    /// clone without re-verifying against the index.
    pub fn clone_shared(&self) -> Self {
        Self {
            source: self.source.clone(),
            snapshot: self.snapshot.clone(),
            owner: Arc::clone(&self.owner),
            audit_receipt: self.audit_receipt.clone(),
            tail_start: self.tail_start,
            tail: Arc::clone(&self.tail),
            limits: self.limits,
            index_cache: Arc::clone(&self.index_cache),
            unpacker: imij::byte_pack::MinlzUnpacker::new(),
            hash_provider: self.hash_provider.clone(),
        }
    }
}
#[derive(Clone, Copy, Debug)]
enum OpenTarget {
    Latest,
    Generation(u64),
    Commit(Digest),
    Recover(u64),
}

/// Composable builder for opening or recovering a [`Reader`] with custom tail
/// sizing, [`Limits`], external [`HashProvider`], or historical time-travel.
#[derive(Clone)]
pub struct OpenOptions {
    tail_bytes: Option<u64>,
    limits: Limits,
    hash_provider: Option<Arc<dyn HashProvider>>,
    target: OpenTarget,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenOptions {
    /// Start with default limits, 64 KiB tail (1 MiB for [`Self::open_file`]),
    /// no external [`HashProvider`], and latest generation.
    pub fn new() -> Self {
        Self {
            tail_bytes: None,
            limits: Limits::default(),
            hash_provider: None,
            target: OpenTarget::Latest,
        }
    }

    /// Override the initial tail prefetch size in bytes (minimum 64 KiB).
    pub fn tail_bytes(mut self, bytes: u64) -> Self {
        self.tail_bytes = Some(bytes);
        self
    }

    /// Set reader admission [`Limits`] (including `max_segments` before
    /// time-travel traversal).
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Supply an external [`HashProvider`] for DI-only algorithms
    /// (`SHA-256`, `SHA-384`, `SHA-512`) or hardware-accelerated overrides.
    pub fn hash_provider(mut self, provider: Arc<dyn HashProvider>) -> Self {
        self.hash_provider = Some(provider);
        self
    }

    /// Pin the opened reader to historical `generation` (`1..=latest`).
    /// Verifies the hash chain from the latest footer back to `generation`.
    pub fn at_generation(mut self, generation: u64) -> Self {
        self.target = OpenTarget::Generation(generation);
        self
    }

    /// Pin the opened reader to the exact commit identified by `footer_digest`.
    /// Verifies the hash chain from the latest footer back to that commit.
    pub fn at_commit(mut self, footer_digest: Digest) -> Self {
        self.target = OpenTarget::Commit(footer_digest);
        self
    }

    /// Scan backwards from EOF within `max_scan_bytes` to recover the last
    /// valid `IMIJSET\x03` footer after a torn append.
    pub fn recover(mut self, max_scan_bytes: u64) -> Self {
        self.target = OpenTarget::Recover(max_scan_bytes);
        self
    }

    /// Open `source` with the configured options.
    pub fn open<S: ReadAt>(self, source: S) -> crate::SetResult<Reader<S>> {
        let tail = self.tail_bytes.unwrap_or(MAX_PAGE as u64);
        match self.target {
            OpenTarget::Latest => Reader::open_inner(source, tail, self.limits, self.hash_provider),
            OpenTarget::Generation(generation) => {
                let reader = Reader::open_inner(source, tail, self.limits, self.hash_provider)?;
                reader.into_generation(generation)
            }
            OpenTarget::Commit(digest) => {
                let reader = Reader::open_inner(source, tail, self.limits, self.hash_provider)?;
                reader.into_commit(digest)
            }
            OpenTarget::Recover(max_scan) => {
                Reader::recover_inner(source, max_scan, self.limits, self.hash_provider)
            }
        }
    }

    /// Open a local or NFS file via [`crate::FileSource`] (defaulting tail
    /// prefetch to 1 MiB when [`Self::tail_bytes`] was not explicitly set).
    pub fn open_file(
        mut self,
        path: impl AsRef<Path>,
    ) -> crate::SetResult<Reader<crate::FileSource>> {
        if self.tail_bytes.is_none() {
            self.tail_bytes = Some(crate::file_io::DEFAULT_FILE_TAIL_BYTES);
        }
        let source = crate::FileSource::open(path)?;
        self.open(source)
    }
}

impl<S: ReadAt> Reader<S> {
    pub fn open(source: S) -> crate::SetResult<Self> {
        Self::open_with_tail(source, MAX_PAGE as u64)
    }
    /// [`Self::open`] reading the last `tail_bytes` (at least 64 KiB) in its
    /// one read. Index pages inside the tail cost no further read; this
    /// memory is held while the reader lives.
    pub fn open_with_tail(source: S, tail_bytes: u64) -> crate::SetResult<Self> {
        Self::open_inner(source, tail_bytes, Limits::default(), None)
    }
    fn open_inner(
        mut source: S,
        tail_bytes: u64,
        limits: Limits,
        hash_provider: Option<Arc<dyn HashProvider>>,
    ) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            let len = source.len().map_err(source_error)?;
            if len < MIN_FOOTER_V3 as u64 {
                return Err(bad("archive has no committed footer"));
            }
            let want = tail_bytes.max(MAX_PAGE as u64);
            let start = len.saturating_sub(want);
            if usize::try_from(len - start).is_err() {
                return Err(bad("tail read too large"));
            }
            let mut tail =
                zeroed(usize::try_from(len - start).map_err(|_| bad("tail read too large"))?)?;
            source
                .read_exact_at(start, &mut tail)
                .map_err(source_error)?;
            let snapshot =
                Snapshot::parse_tail_with_provider(&tail, len, hash_provider.as_deref())?;
            let mut out = Self {
                source,
                snapshot,
                owner: Arc::new(()),
                audit_receipt: None,
                tail_start: start,
                tail: Arc::from(tail),
                limits,
                index_cache: Arc::new(Mutex::new(IndexCache::default())),
                unpacker: imij::byte_pack::MinlzUnpacker::new(),
                hash_provider,
            };
            let root = out.snapshot.root.clone();
            let level = out.snapshot.level;
            let snap = out.snapshot.clone();
            out.page(&snap, &root, level)?;
            Ok(out)
        })
    }
    /// Re-pin an open reader to an earlier `generation` (`1..=self.snapshot().generation()`)
    /// without reopening the underlying source. Verifies the hash chain down to `generation`.
    pub fn into_generation(mut self, generation: u64) -> crate::SetResult<Self> {
        let target = crate::trace_io(|| {
            if generation == 0 || generation > self.snapshot.generation {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "requested archive generation out of range",
                ));
            }
            let mut seg = self.snapshot.clone();
            let mut steps = 0usize;
            while seg.generation > generation {
                steps += 1;
                if steps >= self.limits.max_segments {
                    return Err(bad("segment limit"));
                }
                seg = self
                    .previous(&seg)?
                    .ok_or_else(|| bad("generation chain ended before target generation"))?;
            }
            if seg.generation != generation {
                return Err(bad("generation chain"));
            }
            self.page(&seg, &seg.root, seg.level)?;
            Ok(seg)
        })?;
        self.snapshot = target;
        self.owner = Arc::new(());
        Ok(self)
    }
    /// Re-pin an open reader to the exact commit identified by `footer_digest`
    /// without reopening the underlying source. Verifies the hash chain from
    /// the current snapshot back to that commit and verifies its root page.
    pub fn into_commit(mut self, footer_digest: Digest) -> crate::SetResult<Self> {
        let target = crate::trace_io(|| {
            let mut seg = self.snapshot.clone();
            for _ in 0..self.limits.max_segments {
                if seg.footer_digest() == footer_digest {
                    self.page(&seg, &seg.root, seg.level)?;
                    return Ok(seg);
                }
                match self.previous(&seg)? {
                    Some(prev) => seg = prev,
                    None => {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            "commit digest not found in archive generation chain",
                        ));
                    }
                }
            }
            Err(bad("segment limit"))
        })?;
        self.snapshot = target;
        self.owner = Arc::new(());
        Ok(self)
    }
    /// Find the last valid `IMIJSET\x03` footer within an explicit tail scan
    /// budget after a torn append.
    /// No old bytes are changed. Callers may increase the budget or retain a known snapshot.
    pub fn recover(source: S, max_scan_bytes: u64) -> crate::SetResult<Self> {
        Self::recover_inner(source, max_scan_bytes, Limits::default(), None)
    }
    fn recover_inner(
        mut source: S,
        max_scan_bytes: u64,
        limits: Limits,
        hash_provider: Option<Arc<dyn HashProvider>>,
    ) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            let mut unpacker = imij::byte_pack::MinlzUnpacker::new();
            let len = source.len().map_err(source_error)?;
            let lower = len.saturating_sub(max_scan_bytes);
            let mut end = len;
            while end >= MIN_FOOTER_V3 as u64 && end > lower {
                let start = end.saturating_sub(MAX_PAGE as u64).max(lower);
                let mut bytes = vec![0; (end - start) as usize];
                source
                    .read_exact_at(start, &mut bytes)
                    .map_err(source_error)?;
                if bytes.len() < TRAILER_V3 {
                    break;
                }
                // Scan candidate v3 footer end positions from newest to oldest.
                for tail_end in (TRAILER_V3..=bytes.len()).rev() {
                    let trailer = &bytes[tail_end - TRAILER_V3..tail_end];
                    if &trailer[..8] != MAGIC_V3 {
                        continue;
                    }
                    let flen = u32::from_le_bytes(trailer[8..12].try_into().unwrap()) as usize;
                    let abs_end = start + tail_end as u64;
                    if !(MIN_FOOTER_V3..=MAX_FOOTER_V3).contains(&flen) || abs_end < flen as u64 {
                        continue;
                    }
                    let abs_start = abs_end - flen as u64;
                    let candidate = if abs_start >= start {
                        let rel = (abs_start - start) as usize;
                        Snapshot::parse_v3_with_provider(
                            &bytes[rel..tail_end],
                            abs_start,
                            hash_provider.as_deref(),
                        )
                    } else {
                        let mut exact = vec![0; flen];
                        source
                            .read_exact_at(abs_start, &mut exact)
                            .map_err(source_error)?;
                        Snapshot::parse_v3_with_provider(
                            &exact,
                            abs_start,
                            hash_provider.as_deref(),
                        )
                    };
                    let snapshot = match candidate {
                        Ok(s) => s,
                        Err(error) if error.kind() == io::ErrorKind::InvalidData => continue,
                        Err(error) => return Err(error),
                    };
                    let root = match read_page(
                        &mut source,
                        &mut unpacker,
                        &snapshot,
                        &snapshot.root,
                        snapshot.level,
                        hash_provider.as_deref(),
                    ) {
                        Ok((bytes, _)) => bytes,
                        Err(error) if error.kind() == io::ErrorKind::InvalidData => continue,
                        Err(error) => return Err(error),
                    };
                    // Keep the checked top page; arbitrary damaged bytes are not retained.
                    return Ok(Self {
                        source,
                        owner: Arc::new(()),
                        audit_receipt: None,
                        tail_start: snapshot.root.offset,
                        tail: Arc::from(root),
                        snapshot,
                        limits,
                        index_cache: Arc::new(Mutex::new(IndexCache::default())),
                        unpacker,
                        hash_provider,
                    });
                }
                if start == lower {
                    break;
                }
                end = add(start, (TRAILER_V3 - 1) as u64)?;
            }
            Err(bad("no committed footer in recovery budget"))
        })
    }
    pub fn hash_provider(&self) -> Option<&dyn HashProvider> {
        self.hash_provider.as_deref()
    }
    pub(crate) fn shared_hash_provider(&self) -> Option<Arc<dyn HashProvider>> {
        self.hash_provider.clone()
    }
    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
    pub fn into_inner(self) -> S {
        self.source
    }
    fn cached_index(&self, node: &Node) -> Option<(Arc<[u8]>, usize, usize)> {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(node)
    }
    fn touch_index(&mut self, node: &Node) {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .touch(node);
    }
    fn retain_index(&mut self, offset: u64, bytes: Vec<u8>) -> io::Result<()> {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(offset, bytes)
    }
    #[cfg(test)]
    fn index_cache_len(&self) -> usize {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ranges
            .len()
    }
    #[cfg(test)]
    fn index_cache_bytes(&self) -> usize {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .bytes
    }
    #[cfg(test)]
    fn index_cache_sum(&self) -> usize {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ranges
            .iter()
            .map(|r| r.bytes.len())
            .sum()
    }
    fn page(&mut self, segment: &Snapshot, node: &Node, level: u8) -> io::Result<Page> {
        let end = add(node.offset, node.len)?;
        let provider = self.hash_provider.as_deref();
        if node.offset >= self.tail_start && end <= add(self.tail_start, self.tail.len() as u64)? {
            validate_page(
                &self.tail
                    [(node.offset - self.tail_start) as usize..(end - self.tail_start) as usize],
                node,
                level,
                segment.before(),
                segment.algo,
                &mut self.unpacker,
                provider,
            )
        } else if let Some((buf, start, end)) = self.cached_index(node) {
            let page = validate_page(
                &buf[start..end],
                node,
                level,
                segment.before(),
                segment.algo,
                &mut self.unpacker,
                provider,
            )?;
            self.touch_index(node);
            Ok(page)
        } else {
            let (bytes, page) = read_page(
                &mut self.source,
                &mut self.unpacker,
                segment,
                node,
                level,
                provider,
            )?;
            self.retain_index(node.offset, bytes)?;
            Ok(page)
        }
    }
    fn previous(&mut self, current: &Snapshot) -> io::Result<Option<Snapshot>> {
        if current.previous == NONE {
            return Ok(None);
        }
        let span = current.previous.min(MAX_FOOTER_V3 as u64) as usize;
        if span < MIN_FOOTER_V3 {
            return Err(bad("archive footer bounds/checksum"));
        }
        let win_start = current.previous - span as u64;
        let tail_end = add(self.tail_start, self.tail.len() as u64)?;
        let mut owned = Vec::new();
        let window: &[u8] = if win_start >= self.tail_start && current.previous <= tail_end {
            let o = (win_start - self.tail_start) as usize;
            &self.tail[o..o + span]
        } else {
            owned.resize(span, 0);
            self.source
                .read_exact_at(win_start, &mut owned)
                .map_err(source_error)?;
            &owned
        };
        let raw = Snapshot::locate_tail_footer(window)?;
        // Tamper-evident hash chain: every generation > 1 commits to the
        // exact raw bytes of its predecessor's footer under the newer segment's algorithm.
        let expected = current
            .prev_footer_digest
            .ok_or_else(|| bad("v3 generation missing prev_footer_digest"))?;
        let actual = current
            .algo
            .try_digest(raw, self.hash_provider.as_deref())
            .map_err(hash_err)?;
        if actual != expected {
            return Err(bad("archive generation hash chain mismatch"));
        }
        let prev_at = current
            .previous
            .checked_sub(raw.len() as u64)
            .ok_or_else(|| bad("archive footer bounds/checksum"))?;
        let prev = Snapshot::parse_v3_with_provider(raw, prev_at, self.hash_provider.as_deref())?;
        if prev.end != current.previous
            || prev.generation.checked_add(1) != Some(current.generation)
        {
            return Err(bad("generation chain"));
        }
        Ok(Some(prev))
    }
    pub(crate) fn generation_snapshots(&mut self) -> io::Result<Vec<Snapshot>> {
        let mut segments = Vec::new();
        let mut segment = self.snapshot.clone();
        loop {
            if segments.len() >= self.limits.max_segments {
                return Err(bad("segment limit"));
            }
            segments.try_reserve(1).map_err(allocation_error)?;
            segments.push(segment.clone());
            match self.previous(&segment)? {
                Some(previous) => segment = previous,
                None => break,
            }
        }
        if segment.generation != 1 {
            return Err(bad("first archive generation must be one"));
        }
        Ok(segments)
    }
    /// Verify the entire generation hash chain (every footer digest, every v3
    /// `prev_footer_digest` link, generation numbering `1..=N`, every
    /// generation's root index page digest, and every present `commit_meta`
    /// CBOR blob digest) and return the snapshots in chronological order
    /// (`generation 1..=N`).
    pub fn verify_generation_chain(&mut self) -> crate::SetResult<Vec<Snapshot>> {
        crate::trace_io(|| {
            let mut chain = self.generation_snapshots()?;
            chain.reverse();
            for snap in &chain {
                self.page(snap, &snap.root, snap.level)?;
                if let Some(bytes) = self.read_commit_meta_bytes(snap)? {
                    let _ = crate::commit::decode_commit_cbor(&bytes)?;
                }
            }
            Ok(chain)
        })
    }
    fn read_commit_meta_bytes(&mut self, snapshot: &Snapshot) -> io::Result<Option<Vec<u8>>> {
        let Some(cm) = snapshot.commit_meta else {
            return Ok(None);
        };
        let len = usize::try_from(cm.len).map_err(|_| bad("commit metadata exceeds usize"))?;
        let end = add(cm.offset, cm.len)?;
        if end > self.snapshot.before() {
            return Err(bad("commit metadata outside pinned snapshot"));
        }
        let tail_end = add(self.tail_start, self.tail.len() as u64)?;
        let bytes = if cm.offset >= self.tail_start && end <= tail_end {
            let o = (cm.offset - self.tail_start) as usize;
            self.tail[o..o + len].to_vec()
        } else {
            let mut buf = zeroed(len)?;
            self.source
                .read_exact_at(cm.offset, &mut buf)
                .map_err(source_error)?;
            buf
        };
        let actual = snapshot
            .algo
            .try_digest(&bytes, self.hash_provider.as_deref())
            .map_err(hash_err)?;
        if actual != cm.digest {
            return Err(bad("commit metadata digest mismatch"));
        }
        Ok(Some(bytes))
    }
    /// Read and authenticate this snapshot's optional `commit_meta` CBOR blob.
    pub fn commit_metadata(&mut self) -> crate::SetResult<Option<CommitMetadata>> {
        let snap = self.snapshot.clone();
        self.commit_metadata_for(&snap)
    }
    /// Read and authenticate `snapshot`'s optional `commit_meta` CBOR blob.
    pub fn commit_metadata_for(
        &mut self,
        snapshot: &Snapshot,
    ) -> crate::SetResult<Option<CommitMetadata>> {
        crate::trace_io(|| {
            let Some(bytes) = self.read_commit_meta_bytes(snapshot)? else {
                return Ok(None);
            };
            Ok(Some(decode_commit_cbor(&bytes)?))
        })
    }
    /// Read, authenticate, and reconstruct the domain-separated canonical signing
    /// payload (`b"IMIJSET/v3/commit-sig\0"...`) together with decoded
    /// [`CommitMetadata`] for custom multi-signature or hybrid verification policies.
    pub fn commit_signing_payload_for(
        &mut self,
        snapshot: &Snapshot,
    ) -> crate::SetResult<Option<(Vec<u8>, CommitMetadata)>> {
        crate::trace_io(|| {
            let Some(bytes) = self.read_commit_meta_bytes(snapshot)? else {
                return Ok(None);
            };
            let meta = decode_commit_cbor(&bytes)?;
            let unsigned_cbor = encode_commit_cbor(&meta, false)?;
            let payload = build_signing_payload(
                snapshot.generation,
                snapshot.entries,
                snapshot.algo,
                snapshot.root.hash,
                snapshot.prev_footer_digest,
                &unsigned_cbor,
            )?;
            Ok(Some((payload, meta)))
        })
    }
    /// Verify the current snapshot's detached signature set using `verifier`.
    /// Fails if the commit has no metadata or zero signatures, or if `verifier`
    /// rejects the signature set.
    ///
    /// Note: this checks only the current snapshot's commit envelope. To verify
    /// the entire generation hash chain and enforce cryptographic ancestors in
    /// one call, use [`Self::verify_commit_and_chain`].
    pub fn verify_commit_signatures(
        &mut self,
        verifier: &dyn CommitVerifier,
    ) -> crate::SetResult<CommitMetadata> {
        let snap = self.snapshot.clone();
        self.verify_commit_signatures_for(&snap, verifier)
    }
    /// Verify `snapshot`'s detached signature set using `verifier`.
    pub fn verify_commit_signatures_for(
        &mut self,
        snapshot: &Snapshot,
        verifier: &dyn CommitVerifier,
    ) -> crate::SetResult<CommitMetadata> {
        let Some((payload, meta)) = self.commit_signing_payload_for(snapshot)? else {
            return Err(whereat::at!(crate::SetError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                "generation has no commit metadata",
            ))));
        };
        crate::trace_io(|| {
            if meta.signatures().is_empty() {
                return Err(bad("commit metadata contains no signatures"));
            }
            verifier.verify(&payload, meta.signatures())?;
            Ok(meta)
        })
    }
    /// Verify the entire generation hash chain (`1..=current`, including footers,
    /// `prev_footer_digest` links, root pages, and `commit_meta` digests) AND
    /// authenticate the current snapshot's detached commit signatures.
    ///
    /// When `require_cryptographic_chain` is `true`, every generation in
    /// `1..=current` must use a cryptographic hash ([`HashAlgorithm::is_cryptographic`],
    /// rejecting non-cryptographic `XXH3-128` ancestors).
    pub fn verify_commit_and_chain(
        &mut self,
        verifier: &dyn CommitVerifier,
        require_cryptographic_chain: bool,
    ) -> crate::SetResult<(CommitMetadata, Vec<Snapshot>)> {
        let chain = self.verify_generation_chain()?;
        if require_cryptographic_chain {
            for snap in &chain {
                if !snap.algorithm().is_cryptographic() {
                    return Err(whereat::at!(crate::SetError::Io(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "archive generation chain contains non-cryptographic algorithm",
                    ))));
                }
            }
        }
        let meta = self.verify_commit_signatures(verifier)?;
        Ok((meta, chain))
    }
    /// Compare archive generations `from_gen` and `to_gen` (`1 <= from_gen <= to_gen <= current`)
    /// purely from index pages — reading and decoding zero blobs — and classify each
    /// changed key as [`KeyChange::Added`], [`KeyChange::Deleted`], or [`KeyChange::Modified`]
    /// with four-facet change attribution ([`FacetChange`]) when `imij.digest.*` metadata is indexed.
    ///
    /// Cost is proportional to keys touched in `(from_gen, to_gen]` rather than total archive size.
    /// For bounded result counts and cooperative cancellation, use [`Self::diff_generations_with_stop`].
    pub fn diff_generations(
        &mut self,
        from_gen: u64,
        to_gen: u64,
    ) -> crate::SetResult<Vec<KeyChange>> {
        self.diff_generations_with_stop(from_gen, to_gen, usize::MAX, &how_far::Unstoppable)
    }
    /// Bounded, cooperatively cancellable variant of [`Self::diff_generations`].
    ///
    /// Walks only `(from_gen, to_gen]` to discover touched keys (without
    /// scanning the full generation chain up front), resolves each touched
    /// key's prior state at `from_gen` within `Limits::max_segments`, caps
    /// touched keys at `max_changes`, checks `stop` on every segment, scanned
    /// entry, and resolved key, and returns historical entries unbound from
    /// `self` when their generation differs from `self.snapshot()`.
    pub fn diff_generations_with_stop(
        &mut self,
        from_gen: u64,
        to_gen: u64,
        max_changes: usize,
        stop: &dyn how_far::Stop,
    ) -> crate::SetResult<Vec<KeyChange>> {
        crate::check_stop(stop)?;
        if from_gen == 0 || to_gen < from_gen || to_gen > self.snapshot.generation {
            return Err(whereat::at!(crate::SetError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid generation range for diff",
            ))));
        }
        if from_gen == to_gen {
            return Ok(Vec::new());
        }
        // Walk backwards only from current snapshot down to `from_gen`.
        let mut seg = self.snapshot.clone();
        let mut delta_segments: Vec<Snapshot> = Vec::new();
        let mut steps = 0usize;
        while seg.generation > from_gen {
            crate::check_stop(stop)?;
            if seg.generation <= to_gen {
                delta_segments
                    .try_reserve(1)
                    .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                delta_segments.push(seg.clone());
            }
            steps += 1;
            if steps >= self.limits.max_segments {
                return Err(whereat::at!(crate::SetError::Io(bad("segment limit"))));
            }
            seg = crate::trace_io(|| {
                self.previous(&seg)?
                    .ok_or_else(|| bad("generation chain ended before from_gen"))
            })?;
        }
        if seg.generation != from_gen {
            return Err(whereat::at!(crate::SetError::Io(bad("generation chain"))));
        }
        let snap_from = seg;
        let to_is_current = to_gen == self.snapshot.generation;

        // `delta_segments` is already newest-first (`to_gen` down to `from_gen + 1`).
        let mut touched: BTreeMap<u64, Entry> = BTreeMap::new();
        for delta_seg in delta_segments {
            crate::check_stop(stop)?;
            let mut scan = Scan::new(delta_seg);
            while let Some(entry) = crate::trace_io(|| scan.next(self))? {
                crate::check_stop(stop)?;
                if !touched.contains_key(&entry.key) {
                    if touched.len() >= max_changes {
                        return Err(whereat::at!(crate::SetError::Io(bad(
                            "diff touched key limit"
                        ))));
                    }
                    let entry = if to_is_current { entry } else { entry.unbind() };
                    touched.insert(entry.key, entry);
                }
            }
        }

        let mut changes = Vec::new();
        for (key, after) in touched {
            crate::check_stop(stop)?;
            // `before` belongs to `from_gen < to_gen <= current`, so keep it unbound from `self`.
            let before = crate::trace_io(|| self.get_at(&snap_from, key))?.map(Entry::unbind);
            match (before, after.tombstone) {
                (None, true) => {
                    // Added and deleted within (from_gen, to_gen]: no net change.
                }
                (None, false) => {
                    changes
                        .try_reserve(1)
                        .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                    changes.push(KeyChange::Added {
                        after: Box::new(after),
                    });
                }
                (Some(before), true) => {
                    changes
                        .try_reserve(1)
                        .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                    changes.push(KeyChange::Deleted {
                        before: Box::new(before),
                    });
                }
                (Some(before), false) => {
                    let raw_changed = if before.length != after.length {
                        Some(true)
                    } else if before.checksum.algorithm() == after.checksum.algorithm() {
                        Some(before.checksum != after.checksum)
                    } else {
                        None
                    };
                    if raw_changed == Some(false) && before.fields == after.fields {
                        continue;
                    }
                    let b_facets = before.fields.image_digests()?;
                    let a_facets = after.fields.image_digests()?;
                    let cmp_digest = |x: Digest, y: Digest| -> Option<bool> {
                        (x.algorithm() == y.algorithm()).then_some(x != y)
                    };
                    let facets = match (b_facets, a_facets) {
                        (Some(bf), Some(af)) => FacetChange {
                            raw_changed,
                            samples_changed: match (bf.samples(), af.samples()) {
                                (Some(bs), Some(as_)) => cmp_digest(bs, as_),
                                _ => None,
                            },
                            interpretation_changed: cmp_digest(
                                bf.interpretation(),
                                af.interpretation(),
                            ),
                            metadata_changed: cmp_digest(bf.metadata(), af.metadata()),
                        },
                        _ => FacetChange {
                            raw_changed,
                            samples_changed: None,
                            interpretation_changed: None,
                            metadata_changed: None,
                        },
                    };
                    changes
                        .try_reserve(1)
                        .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                    changes.push(KeyChange::Modified {
                        before: Box::new(before),
                        after: Box::new(after),
                        facets,
                    });
                }
            }
        }
        Ok(changes)
    }
    pub(crate) fn upgrade_container_into<W: Write>(
        &mut self,
        mut sink: W,
    ) -> crate::SetResult<(W, Snapshot)> {
        let segments = crate::trace_io(|| self.generation_snapshots())?;
        let mut committed: Option<Snapshot> = None;
        for segment in segments.into_iter().rev() {
            let writer = match &committed {
                None => crate::Writer::new(sink),
                Some(previous) => crate::Writer::append(sink, previous, previous.end())?,
            };
            let mut writer = writer.with_hash_algorithm(segment.algo)?;
            if let Some(provider) = self.hash_provider.clone() {
                writer = writer.with_hash_provider(provider)?;
            }
            if let Some(meta) = self.commit_metadata_for(&segment)? {
                // Rewriting index pages changes root digests, so drop detached signatures
                // while retaining unsigned commit metadata (timestamp, author, message, attrs).
                let unsigned = meta.without_signatures();
                if !unsigned.is_empty_unsigned() {
                    writer = writer.with_commit_metadata(unsigned)?;
                }
            }
            let mut scan = Scan::new(segment);
            while let Some(entry) = crate::trace_io(|| scan.next(self))? {
                if entry.tombstone {
                    writer.delete(entry.key())?;
                    continue;
                }
                writer.insert_stream_with_metadata(
                    entry.key(),
                    entry.head_size(),
                    entry.summary(),
                    entry.metadata(),
                    |out| {
                        self.copy_to(&entry, &mut { out })
                            .map_err(crate::SetError::into_io)
                    },
                )?;
            }
            let (output, snapshot) = writer.finish()?;
            sink = output;
            committed = Some(snapshot);
        }
        // The admitted chain always contains the reader's current snapshot.
        Ok((
            sink,
            crate::trace_io(|| committed.ok_or_else(|| bad("empty generation chain")))?,
        ))
    }
    /// Latest key wins across segments. Tombstones hide older generations.
    /// Each segment uses a bounded-depth index descent.
    pub fn get(&mut self, key: u64) -> crate::SetResult<Option<Entry>> {
        crate::trace_io(|| self.get_at(&self.snapshot.clone(), key))
    }
    pub(crate) fn get_at(&mut self, snapshot: &Snapshot, key: u64) -> io::Result<Option<Entry>> {
        let mut segment = snapshot.clone();
        for _ in 0..self.limits.max_segments {
            let mut node = segment.root.clone();
            let mut level = segment.level;
            loop {
                match self.page(&segment, &node, level)? {
                    Page::Leaf(mut entries) => {
                        if let Ok(i) = entries.binary_search_by_key(&key, |e| e.key) {
                            let found = entries.swap_remove(i);
                            if found.tombstone {
                                return Ok(None);
                            }
                            return Ok(Some(found.bind(&self.owner)));
                        }
                        break;
                    }
                    Page::Branch(children) => {
                        let Some(child) = children.into_iter().find(|n| n.max >= Some(key)) else {
                            break;
                        };
                        node = child;
                        level -= 1;
                    }
                }
            }
            match self.previous(&segment)? {
                Some(prev) => segment = prev,
                None => return Ok(None),
            }
        }
        Err(bad(
            "segment limit; compact archive or raise explicit reader limit",
        ))
    }
    /// Cooperatively cancellable, `whereat`-traced variant of [`Self::get_many`].
    /// Checks `stop` per append segment, per index level, per validated index
    /// page, and every 256 resolved keys. Peak memory is one decoded page plus
    /// the matched output: a wide level's pages are never retained together.
    pub fn get_many_with_stop(
        &mut self,
        keys: &[u64],
        stop: &dyn how_far::Stop,
    ) -> crate::SetResult<Vec<Option<Entry>>> {
        crate::check_stop(stop)?;
        if keys.len() > self.limits.max_batch_keys {
            return Err(whereat::at!(crate::SetError::Io(bad("batch key limit"))));
        }
        let mut out = reserved(keys.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        out.resize_with(keys.len(), || None);
        let mut pending = reserved(keys.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        pending.extend(0..keys.len());
        let mut budget = BatchBudget {
            pages: self.limits.max_batch_pages,
            bytes: self.limits.max_batch_read_bytes,
            range_bytes: self.limits.max_merged_range_bytes,
            gap: self.limits.page_gap,
        };
        if keys.is_empty() {
            return Ok(out);
        }
        let mut segment = self.snapshot.clone();
        for _ in 0..self.limits.max_segments {
            crate::check_stop(stop)?;
            if pending.is_empty() {
                return Ok(out);
            }
            let mut unresolved =
                reserved(keys.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            let mut frontier = reserved(1).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            frontier.push((segment.root.clone(), pending));
            let mut level = segment.level;
            loop {
                crate::check_stop(stop)?;
                let mut nodes =
                    reserved(frontier.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                nodes.extend(frontier.iter().map(|f| f.0.clone()));
                let mut next =
                    reserved(keys.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                // Validate and resolve one page at a time so a wide level never
                // retains every parsed leaf at once: peak memory is one page
                // plus the matched output, not the whole level.
                let owner = self.owner.clone();
                let mut order = frontier.into_iter();
                let result = self.each_page(
                    &segment,
                    &nodes,
                    level,
                    &mut budget,
                    Some(stop),
                    |_, page| {
                        let (_, wanted) = order.next().ok_or_else(|| bad("batch page order"))?;
                        match page {
                            Page::Leaf(entries) => {
                                for (idx, i) in wanted.into_iter().enumerate() {
                                    if idx & 0xFF == 0 {
                                        check_batch_stop(Some(stop))?;
                                    }
                                    match entries.binary_search_by_key(&keys[i], |e| e.key) {
                                        Ok(j) => {
                                            if !entries[j].tombstone {
                                                out[i] = Some(entries[j].clone().bind(&owner));
                                            }
                                            // Tombstones resolve to `None` and hide older segments.
                                        }
                                        Err(_) => unresolved.push(i),
                                    }
                                }
                            }
                            Page::Branch(children) => {
                                let mut groups = reserved(children.len())?;
                                groups.resize_with(children.len(), Vec::new);
                                for (idx, i) in wanted.into_iter().enumerate() {
                                    if idx & 0xFF == 0 {
                                        check_batch_stop(Some(stop))?;
                                    }
                                    match children.iter().position(|n| n.max >= Some(keys[i])) {
                                        Some(c) => {
                                            groups[c].try_reserve(1).map_err(allocation_error)?;
                                            groups[c].push(i);
                                        }
                                        None => unresolved.push(i),
                                    }
                                }
                                next.extend(
                                    children
                                        .into_iter()
                                        .zip(groups)
                                        .filter(|(_, g)| !g.is_empty()),
                                );
                            }
                        }
                        Ok(())
                    },
                );
                match result {
                    Ok(()) => {}
                    Err(error) if is_batch_cancelled(&error) => {
                        return Err(whereat::at!(crate::SetError::Cancelled));
                    }
                    Err(error) => {
                        return Err(whereat::at!(crate::SetError::Io(error)));
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
                level = level.checked_sub(1).ok_or_else(|| {
                    whereat::at!(crate::SetError::Io(bad("index level below leaves")))
                })?;
            }
            pending = unresolved;
            if pending.is_empty() {
                return Ok(out);
            }
            if segment.previous != NONE {
                let span = segment.previous.min(MAX_FOOTER_V3 as u64);
                let win_start = segment.previous - span;
                let tail_end = add(self.tail_start, self.tail.len() as u64)
                    .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                if win_start < self.tail_start || segment.previous > tail_end {
                    budget
                        .read(span)
                        .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                }
            }
            match self
                .previous(&segment)
                .map_err(|e| whereat::at!(crate::SetError::Io(e)))?
            {
                Some(prev) => segment = prev,
                None => return Ok(out),
            }
        }
        Err(whereat::at!(crate::SetError::Io(bad(
            "segment limit; compact archive or raise explicit reader limit",
        ))))
    }

    /// [`Self::get`] for many keys at once, results in the order given
    /// (duplicates allowed). Each append segment is descended one index
    /// level at a time for every key still unresolved there, reading that
    /// level's distinct pages in one `read_many_at` batch; pages inside the
    /// tail read at open cost no read. Latest key wins across segments, as
    /// with `get`: a key a newer segment lacks continues to older ones.
    pub fn get_many(&mut self, keys: &[u64]) -> crate::SetResult<Vec<Option<Entry>>> {
        self.get_many_with_stop(keys, &how_far::Unstoppable)
    }
    /// Index pages `nodes` at `level`: those in the open tail from it, the
    /// rest in one `read_many_at` batch, each validated.
    fn pages(
        &mut self,
        segment: &Snapshot,
        nodes: &[Node],
        level: u8,
        budget: &mut BatchBudget,
        stop: Option<&dyn how_far::Stop>,
    ) -> io::Result<Vec<Page>> {
        let mut out = reserved(nodes.len())?;
        self.each_page(segment, nodes, level, budget, stop, |_, page| {
            out.push(page);
            Ok(())
        })?;
        Ok(out)
    }
    /// Validate `nodes` one page at a time, invoking `visit` with each page
    /// before the next is expanded and parsed. Callers that consume a page
    /// immediately never retain the level's decoded pages simultaneously.
    fn each_page(
        &mut self,
        segment: &Snapshot,
        nodes: &[Node],
        level: u8,
        budget: &mut BatchBudget,
        stop: Option<&dyn how_far::Stop>,
        mut visit: impl FnMut(&Node, Page) -> io::Result<()>,
    ) -> io::Result<()> {
        check_batch_stop(stop)?;
        budget.pages = budget
            .pages
            .checked_sub(nodes.len())
            .ok_or_else(|| bad("batch page limit"))?;
        let before = segment.before();
        let tail_end = add(self.tail_start, self.tail.len() as u64)?;
        let mut cached = reserved(nodes.len())?;
        let mut want = reserved(nodes.len())?;
        for node in nodes {
            let end = add(node.offset, node.len)?;
            if node.len < 4 || node.len > MAX_PAGE as u64 || end > before {
                return Err(bad("page bounds"));
            }
            if node.offset >= self.tail_start && end <= tail_end {
                cached.push(None);
            } else if let Some(hit) = self.cached_index(node) {
                cached.push(Some(hit));
            } else {
                cached.push(None);
                if node.len > budget.range_bytes {
                    return Err(bad("merged range limit smaller than page"));
                }
                want.push((node.offset, end));
            }
        }
        sort_slice_by(&mut want, |a, b| a < b);
        let mut runs: Vec<(u64, u64)> = reserved(want.len())?;
        for (offset, end) in want {
            match runs.last_mut() {
                Some(r)
                    if offset <= r.1.saturating_add(budget.gap)
                        && end.max(r.1) - r.0 <= budget.range_bytes =>
                {
                    r.1 = r.1.max(end);
                }
                _ => runs.push((offset, end)),
            }
        }
        // Admit the entire level before allocating or issuing any range read.
        let bytes = runs.iter().try_fold(0u64, |sum, r| add(sum, r.1 - r.0))?;
        budget.read(bytes)?;
        let mut bufs = reserved(runs.len())?;
        for r in &runs {
            check_batch_stop(stop)?;
            bufs.push(zeroed(
                usize::try_from(r.1 - r.0).map_err(|_| bad("range size"))?,
            )?);
        }
        if !runs.is_empty() {
            let mut requests = reserved(runs.len())?;
            requests.extend(
                runs.iter()
                    .zip(&mut bufs)
                    .map(|(r, b)| (r.0, b.as_mut_slice())),
            );
            self.source
                .read_many_at(&mut requests)
                .map_err(source_error)?;
        }
        check_batch_stop(stop)?;
        for (idx, node) in nodes.iter().enumerate() {
            check_batch_stop(stop)?;
            let end = add(node.offset, node.len)?;
            let bytes = if node.offset >= self.tail_start && end <= tail_end {
                let o = (node.offset - self.tail_start) as usize;
                &self.tail[o..o + node.len as usize]
            } else if let Some((buf, start, end)) = &cached[idx] {
                &buf[*start..*end]
            } else {
                let i = runs
                    .iter()
                    .position(|r| r.0 <= node.offset && end <= r.1)
                    .ok_or_else(|| bad("missing page range"))?;
                let r = runs.get(i).ok_or_else(|| bad("missing page range"))?;
                let o = usize::try_from(
                    node.offset
                        .checked_sub(r.0)
                        .ok_or_else(|| bad("page range"))?,
                )
                .map_err(|_| bad("page offset"))?;
                &bufs[i][o..o + node.len as usize]
            };
            // Parse directly from the merged range, without a second raw-page buffer.
            let page = validate_page(
                bytes,
                node,
                level,
                before,
                segment.algo,
                &mut self.unpacker,
                self.hash_provider.as_deref(),
            )?;
            visit(node, page)?;
        }
        // All requested bindings validate before any buffer can be evicted.
        for node in nodes {
            self.touch_index(node);
        }
        for (range, bytes) in runs.iter().zip(bufs) {
            self.retain_index(range.0, bytes)?;
        }
        Ok(())
    }
    /// Begin sorted, latest-wins listing without reading blob payloads.
    /// Memory holds up to 16 decoded prefetched leaves, one current leaf and a bounded
    /// index stack per append segment.
    pub fn listing(&mut self) -> crate::SetResult<Listing> {
        crate::trace_io(|| self.listing_at(None))
    }

    /// Begin a sorted latest-wins listing at the first key at or above `key`.
    /// Skips earlier index subtrees and reads no blob payloads.
    pub fn listing_from(&mut self, key: u64) -> crate::SetResult<Listing> {
        crate::trace_io(|| self.listing_at(Some(key)))
    }

    fn listing_at(&mut self, key: Option<u64>) -> io::Result<Listing> {
        let mut states = Vec::new();
        let mut segment = self.snapshot.clone();
        loop {
            if states.len() >= self.limits.max_segments {
                return Err(bad("segment limit"));
            }
            let mut scan = Scan::new(segment.clone());
            scan.min_key = key;
            states.push(scan);
            match self.previous(&segment)? {
                Some(prev) => segment = prev,
                None => break,
            }
        }
        let mut listing = Listing {
            states,
            heap: BinaryHeap::new(),
            ready: Vec::new(),
            end: self.snapshot.end,
            root_hash: self.snapshot.root.hash,
            failed: false,
        };
        for i in 0..listing.states.len() {
            let entry = listing.states[i].next(self)?;
            if let Some(e) = &entry {
                listing.heap.push(Reverse((e.key, i)));
            }
            listing.ready.push(entry);
        }
        Ok(listing)
    }
    /// Query cached width/height declarations without fetching blob payloads.
    /// New branch pages prune disjoint subtrees; older branch pages are scanned.
    /// Results are newest-segment first, then ascending key within each segment.
    /// A point lookup verifies each candidate against later replacements, so a
    /// nonmatching replacement cannot expose an older matching declaration.
    pub fn dimension_listing(
        &mut self,
        width: RangeInclusive<u32>,
        height: RangeInclusive<u32>,
    ) -> crate::SetResult<DimensionListing> {
        crate::trace_io(|| {
            let bounds = (
                (*width.start(), *width.end()),
                (*height.start(), *height.end()),
            );
            if bounds.0.0 > bounds.0.1 || bounds.1.0 > bounds.1.1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "empty dimension range",
                ));
            }
            self.filtered_listing(bounds.0, bounds.1, None, None)
        })
    }
    /// Query entries declaring exactly this CICP value, or no CICP when `None`.
    /// Kind 5 branches prune disjoint code-point ranges; older pages are scanned.
    /// Declarations are cached index hints, not the contained image's authority.
    pub fn cicp_listing(&mut self, cicp: Option<imij::Cicp>) -> crate::SetResult<CicpListing> {
        crate::trace_io(|| {
            Ok(CicpListing(self.filtered_listing(
                (0, u32::MAX),
                (0, u32::MAX),
                Some(CicpBounds::key(cicp)),
                None,
            )?))
        })
    }
    /// Query entries with an exact indexed filename. Kind 6 branch pages prune
    /// disjoint 16-byte UTF-8 prefix ranges; older pages are scanned. The leaf
    /// always checks the complete filename, including prefix collisions.
    pub fn filename_listing(&mut self, filename: &str) -> crate::SetResult<FilenameListing> {
        crate::trace_io(|| {
            if filename.is_empty() || filename.len() > 4096 || filename.contains('\0') {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid indexed filename",
                ));
            }
            Ok(FilenameListing(self.filtered_listing(
                (0, u32::MAX),
                (0, u32::MAX),
                None,
                Some(filename.to_owned()),
            )?))
        })
    }
    fn filtered_listing(
        &mut self,
        width: (u32, u32),
        height: (u32, u32),
        cicp: Option<u32>,
        filename: Option<String>,
    ) -> io::Result<DimensionListing> {
        let mut states = Vec::new();
        let mut segment = self.snapshot.clone();
        loop {
            if states.len() >= self.limits.max_segments {
                return Err(bad("segment limit"));
            }
            states.push(DimensionScan {
                segment: segment.clone(),
                stack: vec![(segment.root.clone(), segment.level)],
                leaf: Vec::new().into_iter(),
                last: None,
                prior_end: 0,
            });
            match self.previous(&segment)? {
                Some(prev) => segment = prev,
                None => break,
            }
        }
        Ok(DimensionListing {
            states,
            current: 0,
            width,
            height,
            cicp,
            filename,
            end: self.snapshot.end,
            root_hash: self.snapshot.root.hash,
            failed: false,
        })
    }
    /// Copy an entire entry while independently checking its indexed digest.
    /// A failed checksum may occur after bytes reached the sink; use a temporary
    /// output plus atomic rename when unverified bytes must not be exposed.
    /// Cooperatively cancellable, `whereat`-traced variant of [`Self::copy_to`]
    /// checking `pulse` every 64 KiB copied chunk (`<= 20 ms` latency).
    pub fn copy_to_with_pulse(
        &mut self,
        entry: &Entry,
        out: &mut dyn Write,
        pulse: &dyn how_far::Pulse,
    ) -> crate::SetResult<()> {
        crate::check_pulse(pulse)?;
        if self.audit_receipt.is_some() {
            return Err(whereat::at!(crate::SetError::Io(crate::policy::denied())));
        }
        self.check_public_entry(entry)
            .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        let mut buffer = [0; 64 * 1024];
        let mut hash = Hasher::try_new(entry.checksum.algorithm(), self.hash_provider.as_deref())
            .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
        let mut pos = 0;
        while pos < entry.length {
            crate::check_pulse(pulse)?;
            let n = (entry.length - pos).min(buffer.len() as u64) as usize;
            let off = add(entry.offset, pos).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            self.source
                .read_exact_at(off, &mut buffer[..n])
                .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
            hash.update(&buffer[..n])
                .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
            out.write_all(&buffer[..n])
                .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            pos += n as u64;
        }
        let got = hash
            .finish()
            .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
        if got != entry.checksum {
            return Err(whereat::at!(crate::SetError::Io(bad(
                "entry checksum mismatch"
            ))));
        }
        Ok(())
    }

    pub fn copy_to<W: Write>(&mut self, entry: &Entry, out: &mut W) -> crate::SetResult<()> {
        self.copy_to_with_pulse(entry, out, &how_far::NoPulse)
    }
    /// Read one entry into a single allocation, returning bytes only after its
    /// indexed digest verifies. The caller's limit is checked before reserving
    /// memory. Use [`Self::copy_to`] for larger entries or streaming sinks.
    pub fn read_entry_bounded(
        &mut self,
        entry: &Entry,
        max_bytes: usize,
    ) -> crate::SetResult<Vec<u8>> {
        crate::trace_io(|| {
            self.check_public_entry(entry)?;
            let len = usize::try_from(entry.length)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "entry exceeds usize"))?;
            if len > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "entry exceeds caller byte limit",
                ));
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(io::Error::other)?;
            bytes.resize(len, 0);
            let mut hash =
                Hasher::try_new(entry.checksum.algorithm(), self.hash_provider.as_deref())
                    .map_err(hash_err)?;
            // The caller has already accepted the complete entry in memory. One
            // positional read lets an HTTP ReadAt source use one range request.
            // Keep the digest check before exposing any of the returned bytes.
            if !bytes.is_empty() {
                self.source
                    .read_exact_at(entry.offset, &mut bytes)
                    .map_err(source_error)?;
            }
            hash.update(&bytes).map_err(hash_err)?;
            if hash.finish().map_err(hash_err)? != entry.checksum {
                return Err(bad("entry checksum mismatch"));
            }
            Ok(bytes)
        })
    }
    /// Fetch and verify an entry under the caller's byte and cancellation limits.
    /// With cancellation enabled, reads at most 64 KiB at a time. A source
    /// read must return before the next cancellation check can run.
    pub fn read_entry_bounded_with_stop(
        &mut self,
        entry: &Entry,
        max_bytes: usize,
        stop: &dyn how_far::Stop,
    ) -> crate::SetResult<Vec<u8>> {
        if !stop.may_stop() {
            return self.read_entry_bounded(entry, max_bytes);
        }
        crate::check_stop(stop)?;
        let len = usize::try_from(entry.length)
            .ok()
            .filter(|&len| len <= max_bytes)
            .ok_or_else(|| {
                whereat::at!(crate::SetError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "entry exceeds caller byte limit"
                )))
            })?;
        let mut out = reserved(len).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        let pulse = how_far::StopOnly::borrowed(stop);
        self.copy_to_with_pulse(entry, &mut out, &pulse)?;
        crate::check_stop(stop)?;
        Ok(out)
    }

    /// Read and verify multiple entries in caller order using offset-sorted,
    /// gap-coalesced [`ReadAt::read_many_at`] range batches.
    ///
    /// Duplicate entries are fetched and hashed once. Adjacent blobs within
    /// [`Limits::page_gap`] are merged up to [`Limits::max_merged_range_bytes`]
    /// so NFS and HTTP sources receive full-size pipelined range requests.
    /// Every digest is verified before any bytes are returned.
    pub fn read_entries_bounded(
        &mut self,
        entries: &[&Entry],
        max_total_bytes: usize,
    ) -> crate::SetResult<Vec<Vec<u8>>> {
        self.read_entries_bounded_with_stop(entries, max_total_bytes, &how_far::Unstoppable)
    }

    /// Cooperatively cancellable variant of [`Self::read_entries_bounded`].
    pub fn read_entries_bounded_with_stop(
        &mut self,
        entries: &[&Entry],
        max_total_bytes: usize,
        stop: &dyn how_far::Stop,
    ) -> crate::SetResult<Vec<Vec<u8>>> {
        crate::check_stop(stop)?;
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut total_bytes: usize = 0;
        let mut unique: Vec<(u64, u64, Digest)> = Vec::new();
        let mut slots =
            reserved(entries.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for entry in entries {
            crate::check_stop(stop)?;
            self.check_public_entry(entry)
                .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            let len = usize::try_from(entry.length).map_err(|_| {
                whereat::at!(crate::SetError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "entry exceeds usize"
                )))
            })?;
            total_bytes = total_bytes
                .checked_add(len)
                .filter(|&sum| sum <= max_total_bytes)
                .ok_or_else(|| {
                    whereat::at!(crate::SetError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "batch entries exceed caller byte limit"
                    )))
                })?;
            let key = (entry.offset, entry.length, entry.checksum);
            if let Some(pos) = unique.iter().position(|u| *u == key) {
                slots.push(pos);
            } else {
                slots.push(unique.len());
                unique
                    .try_reserve(1)
                    .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                unique.push(key);
            }
        }

        let mut payloads: Vec<Vec<u8>> =
            reserved(unique.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        payloads.resize_with(unique.len(), Vec::new);
        let mut order: Vec<usize> =
            reserved(unique.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for (idx, (_, len, digest)) in unique.iter().enumerate() {
            if *len == 0 {
                let empty = digest
                    .algorithm()
                    .try_digest(&[], self.hash_provider.as_deref())
                    .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
                if empty != *digest {
                    return Err(whereat::at!(crate::SetError::Io(bad(
                        "entry checksum mismatch"
                    ))));
                }
            } else {
                order.push(idx);
            }
        }
        order.sort_unstable_by_key(|&i| (unique[i].0, unique[i].1));

        let gap = self.limits.page_gap;
        let max_range = self.limits.max_merged_range_bytes;
        let mut gap_used: u64 = 0;
        let mut runs: Vec<(u64, u64, Vec<usize>)> = Vec::new();
        for idx in order {
            let (off, len, _) = &unique[idx];
            let (off, len) = (*off, *len);
            let end = add(off, len).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            if let Some(last) = runs.last_mut() {
                let extra = off.saturating_sub(last.1);
                let new_end = last.1.max(end);
                if off <= last.1.saturating_add(gap)
                    && new_end - last.0 <= max_range
                    && gap_used.saturating_add(extra) <= max_range
                {
                    last.1 = new_end;
                    last.2.push(idx);
                    gap_used += extra;
                    continue;
                }
            }
            runs.push((off, end, vec![idx]));
        }

        let mut bufs: Vec<Vec<u8>> =
            reserved(runs.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for &(start, end, _) in &runs {
            crate::check_stop(stop)?;
            let span = usize::try_from(end - start)
                .map_err(|_| whereat::at!(crate::SetError::Io(bad("blob range exceeds usize"))))?;
            bufs.push(zeroed(span).map_err(|e| whereat::at!(crate::SetError::Io(e)))?);
        }
        if stop.may_stop() {
            for ((start, _, _), buf) in runs.iter().zip(&mut bufs) {
                let mut pos = 0usize;
                while pos < buf.len() {
                    crate::check_stop(stop)?;
                    let n = (buf.len() - pos).min(256 * 1024);
                    self.source
                        .read_exact_at(*start + pos as u64, &mut buf[pos..pos + n])
                        .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
                    pos += n;
                }
            }
        } else if !runs.is_empty() {
            let mut reqs =
                reserved(runs.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            reqs.extend(
                runs.iter()
                    .zip(&mut bufs)
                    .map(|((s, _, _), b)| (*s, b.as_mut_slice())),
            );
            self.source
                .read_many_at(&mut reqs)
                .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
        }

        for ((start, end, members), buf) in runs.into_iter().zip(bufs) {
            if members.len() == 1
                && unique[members[0]].0 == start
                && start + unique[members[0]].1 == end
            {
                crate::check_stop(stop)?;
                let digest = &unique[members[0]].2;
                let got = digest
                    .algorithm()
                    .try_digest(&buf, self.hash_provider.as_deref())
                    .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
                if got != *digest {
                    return Err(whereat::at!(crate::SetError::Io(bad(
                        "entry checksum mismatch"
                    ))));
                }
                payloads[members[0]] = buf;
                continue;
            }
            for uid in members {
                crate::check_stop(stop)?;
                let (off, len, digest) = unique[uid];
                let rel = (off - start) as usize;
                let slice = &buf[rel..rel + len as usize];
                let got = digest
                    .algorithm()
                    .try_digest(slice, self.hash_provider.as_deref())
                    .map_err(|e| whereat::at!(crate::SetError::Io(hash_err(e))))?;
                if got != digest {
                    return Err(whereat::at!(crate::SetError::Io(bad(
                        "entry checksum mismatch"
                    ))));
                }
                let mut owned =
                    reserved(slice.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                owned.extend_from_slice(slice);
                payloads[uid] = owned;
            }
        }

        let mut uses = vec![0usize; unique.len()];
        for &u in &slots {
            uses[u] += 1;
        }
        let mut out = reserved(entries.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for u in slots {
            uses[u] -= 1;
            if uses[u] == 0 {
                out.push(std::mem::take(&mut payloads[u]));
            } else {
                out.push(payloads[u].clone());
            }
        }
        Ok(out)
    }

    fn check_entry(&mut self, e: &Entry) -> io::Result<()> {
        if add(e.offset, e.length)? > self.snapshot.before() {
            return Err(bad("entry outside snapshot"));
        }
        // A descriptor from another reader can address an unrelated payload at
        // the same offset. Recheck it against this reader's authoritative index.
        if !e
            .owner
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.owner))
            && self.get_at(&self.snapshot.clone(), e.key)?.as_ref() != Some(e)
        {
            return Err(bad("entry belongs to another archive snapshot"));
        }
        Ok(())
    }

    pub(crate) fn check_public_entry(&mut self, entry: &Entry) -> io::Result<()> {
        self.check_entry(entry)?;
        if entry.access_policy().is_some() {
            return Err(crate::policy::denied());
        }
        Ok(())
    }

    /// Bounded view of a standalone entry for IMI RegionReader or other ReadAt consumers.
    /// Partial reads do not verify the whole-blob digest; IMI's own piece checksums apply.
    pub fn entry_source<'a>(&'a mut self, entry: &Entry) -> crate::SetResult<EntrySource<'a, S>> {
        crate::trace_io(|| {
            self.check_public_entry(entry)?;
            Ok(self.bounded_entry_source(entry))
        })
    }

    fn bounded_entry_source(&mut self, entry: &Entry) -> EntrySource<'_, S> {
        EntrySource {
            source: &mut self.source,
            offset: entry.offset,
            length: entry.length,
        }
    }

    /// Open the scope's ordinary nested archive after both memory attestations,
    /// interactive approval and durable audit acknowledgement.
    pub fn open_governed_scope(
        &mut self,
        key: u64,
        run: crate::EvaluationRun<'_>,
        policy: &mut impl crate::HeldOutAccess,
    ) -> crate::SetResult<Reader<EntrySource<'_, S>>> {
        crate::trace_io(|| {
            use crate::{AccessDecision, ScopeAccess};

            let entry = self
                .get_at(&self.snapshot.clone(), key)?
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "governed scope key"))?;
            let (profile, split_policy) = entry
                .access_policy()
                .ok_or_else(|| bad("entry has no governed scope declaration"))?;
            if profile != crate::policy::PLAINTEXT {
                return Err(io::Error::new(io::ErrorKind::Unsupported, "access profile"));
            }
            if [run.actor, run.run_id, run.frozen_revision, run.reason]
                .iter()
                .any(|field| field.trim().is_empty())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "blank evaluation run field",
                ));
            }
            let access = ScopeAccess {
                run,
                entry_key: key,
                entry_digest: entry.checksum(),
                archive_generation: self.snapshot.generation(),
                split_policy,
            };
            let approval = (|| {
                policy
                    .attest_that_encoded_images_and_decoded_pixels_stay_only_in_memory(&access)?;
                policy.attest_that_human_ratings_and_other_associated_scores_stay_only_in_memory(
                    &access,
                )?;
                let approval =
                    policy.obtain_interactive_user_approval_for_this_held_out_run(&access)?;
                if approval.trim().is_empty() {
                    return Err(crate::policy::denied());
                }
                Ok(approval)
            })();
            let approval_id = match approval {
                Ok(id) => id,
                Err(error) => {
                    policy.append_scope_access_decision_to_the_durable_audit_log(
                        &access,
                        AccessDecision::Denied,
                    )?;
                    return Err(error);
                }
            };
            let receipt = policy.append_scope_access_decision_to_the_durable_audit_log(
                &access,
                AccessDecision::Granted {
                    approval_id: &approval_id,
                },
            )?;
            if receipt.trim().is_empty() {
                return Err(crate::policy::denied());
            }
            let provider = self.hash_provider.clone();
            let mut nested = Reader::open_inner(
                self.bounded_entry_source(&entry),
                MAX_PAGE as u64,
                Limits::default(),
                provider,
            )
            .map_err(crate::SetError::into_io)?;
            nested.audit_receipt = Some(receipt);
            Ok(nested)
        })
    }

    /// Durable authorization acknowledgement for an opened governed scope.
    pub fn audit_receipt(&self) -> Option<&str> {
        self.audit_receipt.as_deref()
    }
}
#[derive(Debug)]
enum Page {
    Leaf(Vec<Entry>),
    Branch(Vec<Node>),
}

// Validation returns the parsed contents so callers cannot accidentally use an
// unchecked page or repeat metadata parsing and allocation after admission.
fn validate_page(
    bytes: &[u8],
    node: &Node,
    level: u8,
    before: u64,
    algo: HashAlgorithm,
    unpacker: &mut imij::byte_pack::MinlzUnpacker,
    provider: Option<&dyn HashProvider>,
) -> io::Result<Page> {
    if node.len < 4
        || node.len > MAX_PAGE as u64
        || add(node.offset, node.len)? > before
        || bytes.len() as u64 != node.len
        || node.hash != algo.try_digest(bytes, provider).map_err(hash_err)?
    {
        return Err(bad("index page bounds/checksum"));
    }
    let expanded;
    let bytes = if bytes[0] == PACKED_PAGE {
        expanded = unpacker
            .unpack(&bytes[1..], MAX_PAGE)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        &expanded[..]
    } else {
        bytes
    };
    let (actual, bounds, cicp_bounds, filename_bounds, page) = if level == 0 {
        let entries = entries(bytes, node.offset, algo)?;
        (
            entries.last().map(|e| e.key),
            Bounds::from_entries(&entries),
            CicpBounds::from_entries(&entries),
            FilenameBounds::from_entries(&entries),
            Page::Leaf(entries),
        )
    } else {
        let children = children(bytes, level, node.offset, algo)?;
        (
            children.last().and_then(|n| n.max),
            Bounds::from_nodes(&children),
            CicpBounds::from_nodes(&children),
            FilenameBounds::from_nodes(&children),
            Page::Branch(children),
        )
    };
    if node.max.is_some() && node.max != actual {
        return Err(bad("index child maximum differs from contents"));
    }
    if node.bounds.is_some() && node.bounds != bounds {
        return Err(bad("index child dimension bounds differ from contents"));
    }
    if node.cicp_bounds.is_some() && node.cicp_bounds != cicp_bounds {
        return Err(bad("index child CICP bounds differ from contents"));
    }
    if node.filename_bounds.is_some() && node.filename_bounds != filename_bounds {
        return Err(bad("index child filename bounds differ from contents"));
    }
    Ok(page)
}
fn read_page<S: ReadAt>(
    source: &mut S,
    unpacker: &mut imij::byte_pack::MinlzUnpacker,
    snapshot: &Snapshot,
    node: &Node,
    level: u8,
    provider: Option<&dyn HashProvider>,
) -> io::Result<(Vec<u8>, Page)> {
    if node.len < 4 || node.len > MAX_PAGE as u64 || add(node.offset, node.len)? > snapshot.before()
    {
        return Err(bad("page bounds"));
    }
    let mut bytes = vec![0; node.len as usize];
    source
        .read_exact_at(node.offset, &mut bytes)
        .map_err(source_error)?;
    let page = validate_page(
        &bytes,
        node,
        level,
        snapshot.before(),
        snapshot.algo,
        unpacker,
        provider,
    )?;
    Ok((bytes, page))
}

pub(crate) struct Scan {
    segment: Snapshot,
    stack: Vec<(Node, u8)>,
    leaf: std::vec::IntoIter<Entry>,
    prefetched: std::vec::IntoIter<Page>,
    seen: u64,
    expected: u64,
    min_key: Option<u64>,
    pruned: bool,
    last: Option<u64>,
    prior_end: u64,
}
impl Scan {
    pub(crate) fn new(segment: Snapshot) -> Self {
        Self {
            stack: vec![(segment.root.clone(), segment.level)],
            expected: segment.entries,
            min_key: None,
            pruned: false,
            segment,
            leaf: Vec::new().into_iter(),
            prefetched: Vec::new().into_iter(),
            seen: 0,
            last: None,
            prior_end: 0,
        }
    }

    pub(crate) fn next<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> io::Result<Option<Entry>> {
        loop {
            if let Some(e) = self.leaf.next() {
                if self.last.is_some_and(|k| k >= e.key) {
                    return Err(bad("segment key order"));
                }
                if !e.tombstone {
                    if e.offset < self.prior_end {
                        return Err(bad("segment blob order/overlap"));
                    }
                    self.prior_end = add(e.offset, e.length)?;
                }
                self.last = Some(e.key);
                self.seen = add(self.seen, 1)?;
                if self.seen > self.expected {
                    return Err(bad("segment entry count"));
                }
                if self.min_key.is_none_or(|key| e.key >= key) {
                    return Ok(Some(e.bind(&reader.owner)));
                }
                continue;
            }
            if let Some(page) = self.prefetched.next() {
                let Page::Leaf(entries) = page else {
                    unreachable!("level zero is a leaf");
                };
                self.leaf = entries.into_iter();
                continue;
            }
            let Some((node, level)) = self.stack.pop() else {
                if !self.pruned && self.seen != self.expected {
                    return Err(bad("segment entry count"));
                }
                return Ok(None);
            };
            if self
                .min_key
                .is_some_and(|key| node.max.is_some_and(|max| max < key))
            {
                self.pruned = true;
                continue;
            }
            if level == 0 {
                let mut nodes = vec![node];
                let prefetch = if self.min_key.is_some() { 2 } else { 16 };
                while nodes.len() < prefetch
                    && self.stack.last().is_some_and(|(_, level)| *level == 0)
                {
                    nodes.push(self.stack.pop().unwrap().0);
                }
                let mut budget = BatchBudget {
                    pages: nodes.len(),
                    bytes: nodes.len() as u64 * MAX_PAGE as u64,
                    range_bytes: MAX_PAGE as u64,
                    gap: 0,
                };
                self.prefetched = reader
                    .pages(&self.segment, &nodes, 0, &mut budget, None)?
                    .into_iter();
            } else {
                let Page::Branch(children) = reader.page(&self.segment, &node, level)? else {
                    unreachable!("nonzero level is a branch");
                };
                for child in children.into_iter().rev() {
                    self.stack.push((child, level - 1));
                }
            }
        }
    }
}
struct DimensionScan {
    segment: Snapshot,
    stack: Vec<(Node, u8)>,
    leaf: std::vec::IntoIter<Entry>,
    last: Option<u64>,
    prior_end: u64,
}
impl DimensionScan {
    fn next<S: ReadAt>(
        &mut self,
        reader: &mut Reader<S>,
        width: (u32, u32),
        height: (u32, u32),
        cicp: Option<u32>,
        filename: Option<&str>,
    ) -> io::Result<Option<Entry>> {
        loop {
            if let Some(entry) = self.leaf.next() {
                if self.last.is_some_and(|key| key >= entry.key) {
                    return Err(bad("segment key order"));
                }
                self.last = Some(entry.key);
                if entry.tombstone {
                    continue;
                }
                if entry.offset < self.prior_end {
                    return Err(bad("segment blob order/overlap"));
                }
                self.prior_end = add(entry.offset, entry.length)?;
                if width.0 <= entry.fields.summary.width
                    && entry.fields.summary.width <= width.1
                    && height.0 <= entry.fields.summary.height
                    && entry.fields.summary.height <= height.1
                    && cicp.is_none_or(|key| key == CicpBounds::key(entry.fields.summary.cicp))
                    && filename.is_none_or(|name| entry.fields.metadata.filename() == Some(name))
                {
                    return Ok(Some(entry.bind(&reader.owner)));
                }
                continue;
            }
            let Some((node, level)) = self.stack.pop() else {
                return Ok(None);
            };
            if node
                .bounds
                .is_some_and(|bounds| !bounds.intersects(width, height))
            {
                continue;
            }
            if cicp.is_some_and(|key| node.cicp_bounds.is_some_and(|bounds| !bounds.contains(key)))
            {
                continue;
            }
            if filename.is_some_and(|name| {
                node.filename_bounds
                    .is_some_and(|bounds| !bounds.contains(FilenameBounds::key(Some(name))))
            }) {
                continue;
            }
            match reader.page(&self.segment, &node, level)? {
                Page::Leaf(entries) => self.leaf = entries.into_iter(),
                Page::Branch(children) => {
                    for child in children.into_iter().rev() {
                        self.stack.push((child, level - 1));
                    }
                }
            }
        }
    }
}
/// Incremental dimension query over cached index declarations.
/// Results are not globally key-sorted across append segments.
pub struct DimensionListing {
    states: Vec<DimensionScan>,
    current: usize,
    width: (u32, u32),
    height: (u32, u32),
    cicp: Option<u32>,
    filename: Option<String>,
    end: u64,
    root_hash: Digest,
    failed: bool,
}
impl DimensionListing {
    pub fn next<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> crate::SetResult<Option<Entry>> {
        crate::trace_io(|| {
            if self.failed {
                return Err(bad("filtered listing failed earlier"));
            }
            let result = self.next_inner(reader);
            self.failed = result.is_err();
            result
        })
    }
    fn next_inner<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> io::Result<Option<Entry>> {
        if reader.snapshot.end != self.end || reader.snapshot.root.hash != self.root_hash {
            return Err(bad("dimension listing belongs to another snapshot"));
        }
        while self.current < self.states.len() {
            let Some(candidate) = self.states[self.current].next(
                reader,
                self.width,
                self.height,
                self.cicp,
                self.filename.as_deref(),
            )?
            else {
                self.current += 1;
                continue;
            };
            if self.current == 0
                || reader
                    .get_at(&reader.snapshot.clone(), candidate.key)?
                    .is_some_and(|latest| latest == candidate)
            {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }
}
/// Incremental exact-CICP query over cached index declarations.
/// Results are not globally key-sorted across append segments.
pub struct CicpListing(DimensionListing);
impl CicpListing {
    pub fn next<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> crate::SetResult<Option<Entry>> {
        self.0.next(reader)
    }
}
/// Incremental exact-filename query over cached index metadata.
/// Results are not globally key-sorted across append segments.
pub struct FilenameListing(DimensionListing);
impl FilenameListing {
    pub fn next<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> crate::SetResult<Option<Entry>> {
        self.0.next(reader)
    }
}
/// Incremental sorted listing. Repeated keys emit the newest segment's entry once.
pub struct Listing {
    states: Vec<Scan>,
    heap: BinaryHeap<Reverse<(u64, usize)>>,
    ready: Vec<Option<Entry>>,
    end: u64,
    root_hash: Digest,
    failed: bool,
}
impl Listing {
    /// Scan cached summaries/metadata after latest-key resolution, without fetching blobs.
    /// This is a bounded sequential index scan. Use `Reader::filename_listing`
    /// for exact names; typed-attribute predicates still scan.
    pub fn next_matching<S: ReadAt>(
        &mut self,
        reader: &mut Reader<S>,
        mut predicate: impl FnMut(&Entry) -> bool,
    ) -> crate::SetResult<Option<Entry>> {
        while let Some(entry) = self.next(reader)? {
            if predicate(&entry) {
                return Ok(Some(entry));
            }
        }
        Ok(None)
    }
    pub fn next<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> crate::SetResult<Option<Entry>> {
        crate::trace_io(|| {
            if self.failed {
                return Err(bad("listing failed earlier"));
            }
            let result = self.next_inner(reader);
            self.failed = result.is_err();
            result
        })
    }
    fn next_inner<S: ReadAt>(&mut self, reader: &mut Reader<S>) -> io::Result<Option<Entry>> {
        if reader.snapshot.end != self.end || reader.snapshot.root.hash != self.root_hash {
            return Err(bad("listing belongs to another snapshot"));
        }
        loop {
            let Some(Reverse((key, index))) = self.heap.peek().copied() else {
                return Ok(None);
            };
            let result = self.ready[index].take().unwrap();
            while self.heap.peek().is_some_and(|Reverse((k, _))| *k == key) {
                let Reverse((_, i)) = self.heap.pop().unwrap();
                let next = self.states[i].next(reader)?;
                if let Some(e) = &next {
                    self.heap.push(Reverse((e.key, i)));
                }
                self.ready[i] = next;
            }
            if result.tombstone {
                continue;
            }
            return Ok(Some(result));
        }
    }
}

/// Entry-relative offsets, including batched ROI requests, translated without copying pixels.
pub struct EntrySource<'a, S> {
    source: &'a mut S,
    offset: u64,
    length: u64,
}
impl<S: ReadAt> ReadAt for EntrySource<'_, S> {
    fn len(&mut self) -> Result<u64, imij::Error> {
        Ok(self.length)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        if offset
            .checked_add(out.len() as u64)
            .is_none_or(|end| end > self.length)
        {
            return Err(imij::Error::Read);
        }
        self.source.read_exact_at(
            self.offset
                .checked_add(offset)
                .ok_or(imij::Error::TooLarge)?,
            out,
        )
    }
    fn read_many_at(&mut self, requests: &mut [(u64, &mut [u8])]) -> Result<(), imij::Error> {
        for (offset, out) in requests.iter() {
            if offset
                .checked_add(out.len() as u64)
                .is_none_or(|end| end > self.length)
                || self.offset.checked_add(*offset).is_none()
            {
                return Err(imij::Error::Read);
            }
        }
        for (offset, _) in requests.iter_mut() {
            *offset += self.offset;
        }
        let result = self.source.read_many_at(requests);
        for (offset, _) in requests.iter_mut() {
            *offset -= self.offset;
        }
        result
    }
}

#[cfg(test)]
mod structural_tests {
    use super::*;
    use imij::planes::SliceReader;

    #[test]
    fn packed_page_requires_one_bounded_direct_page() {
        let algorithm = HashAlgorithm::DEFAULT;
        let mut packer = imij::byte_pack::MinlzPacker::default();
        let pack = |packer: &mut imij::byte_pack::MinlzPacker, page: &[u8]| {
            let mut bytes = vec![PACKED_PAGE];
            bytes.extend(packer.pack(page).unwrap().unwrap());
            bytes
        };
        let wrapped = |bytes: &[u8], level| {
            let node = Node {
                max: None,
                offset: 0,
                len: bytes.len() as u64,
                hash: algorithm.try_digest(bytes, None).unwrap(),
                bounds: None,
                cicp_bounds: None,
                filename_bounds: None,
            };
            validate_page(
                bytes,
                &node,
                level,
                MAX_PAGE as u64,
                algorithm,
                &mut imij::byte_pack::MinlzUnpacker::new(),
                None,
            )
        };
        let entries = (0..256)
            .map(|key| Entry {
                owner: None,
                key,
                offset: 0,
                length: 0,
                head: 0,
                checksum: algorithm.try_digest(b"", None).unwrap(),
                fields: crate::BlobMetadata {
                    summary: Summary::default(),
                    metadata: crate::EntryMetadata::default(),
                },
                tombstone: false,
            })
            .collect::<Vec<_>>();
        let page = leaf(&entries);
        let valid = pack(&mut packer, &page);
        assert!(matches!(wrapped(&valid, 0), Ok(Page::Leaf(v)) if v.len() == 256));
        assert!(wrapped(&valid, 1).is_err());

        let mut wrong_method = valid.clone();
        wrong_method[1] = 0;
        let mut wrong_length = valid.clone();
        wrong_length[2] ^= 1;
        let mut trailing = valid.clone();
        trailing.push(0);
        let mut nested = valid;
        nested.resize(1024, 0);
        for bad in [
            wrong_method,
            wrong_length,
            trailing,
            pack(&mut packer, &nested),
            pack(&mut packer, &vec![0; MAX_PAGE + 1]),
        ] {
            assert!(wrapped(&bad, 0).is_err());
        }
    }

    // Deliberately invalid index structures, with valid hashes at every layer.
    fn archive(wrong_max: bool, overlap: bool, branch_kind: u8) -> Vec<u8> {
        assert!([1, 4, 5, 6].contains(&branch_kind));
        let mut bytes = b"ab".to_vec();
        let mut nodes = Vec::new();
        for i in 0..2u64 {
            let offset = if overlap { 0 } else { i };
            let mut metadata = crate::EntryMetadata::default();
            metadata.set_filename(Some("legacy.imij".into()));
            let data = leaf(&[Entry {
                owner: None,
                key: i + 1,
                offset,
                length: 1,
                head: 0,
                checksum: imij::Digest::xxh3_128(&bytes[offset as usize..offset as usize + 1]),
                fields: crate::BlobMetadata {
                    summary: Summary::default(),
                    metadata,
                },
                tombstone: false,
            }]);
            nodes.push(Node {
                max: Some(if wrong_max && i == 0 { 0 } else { i + 1 }),
                offset: bytes.len() as u64,
                len: data.len() as u64,
                hash: imij::Digest::xxh3_128(&data),
                bounds: None,
                cicp_bounds: None,
                filename_bounds: None,
            });
            bytes.extend_from_slice(&data);
        }
        let mut branch = vec![branch_kind, 1, 2, 0];
        for node in &nodes {
            node.write(&mut branch);
            if branch_kind >= 4 {
                Bounds {
                    width_min: 0,
                    width_max: 0,
                    height_min: 0,
                    height_max: 0,
                }
                .write(&mut branch);
            }
            if branch_kind >= 5 {
                CicpBounds { min: 0, max: 0 }.write(&mut branch);
            }
            if branch_kind == 6 {
                let key = FilenameBounds::key(Some("legacy.imij"));
                FilenameBounds { min: key, max: key }.write(&mut branch);
            }
        }
        let root = Node {
            max: None,
            offset: bytes.len() as u64,
            len: branch.len() as u64,
            hash: imij::Digest::xxh3_128(&branch),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: None,
        };
        bytes.extend_from_slice(&branch);
        let (_, footer) = Snapshot::build_v3(
            bytes.len() as u64,
            NONE,
            root,
            2,
            1,
            1,
            HashAlgorithm::DEFAULT,
            None,
            None,
            None,
        )
        .unwrap();
        bytes.extend_from_slice(&footer);
        bytes
    }
    #[test]
    fn full_listing_rejects_wrong_child_max_cross_leaf_overlap_and_retired_branches() {
        let control = archive(false, false, 6);
        let mut r = Reader::open(SliceReader::new(&control)).unwrap();
        let mut scan = r.listing().unwrap();
        assert_eq!(scan.next(&mut r).unwrap().unwrap().key(), 1);
        assert_eq!(scan.next(&mut r).unwrap().unwrap().key(), 2);
        assert!(scan.next(&mut r).unwrap().is_none());

        let wrong = archive(true, false, 6);
        let mut r = Reader::open(SliceReader::new(&wrong)).unwrap();
        assert_eq!(
            r.listing().err().unwrap().to_string(),
            "index child maximum differs from contents"
        );
        let wrong = archive(false, true, 6);
        let mut r = Reader::open(SliceReader::new(&wrong)).unwrap();
        let mut scan = r.listing().unwrap();
        assert_eq!(
            scan.next(&mut r).unwrap_err().to_string(),
            "segment blob order/overlap"
        );
        assert!(scan.next(&mut r).is_err());

        for branch_kind in [1, 4, 5] {
            let retired = archive(false, false, branch_kind);
            assert!(
                Reader::open(SliceReader::new(&retired)).is_err(),
                "retired branch kind {branch_kind} must fail closed"
            );
        }
    }
    #[test]
    fn fetched_leaf_rejects_forged_cicp_bounds() {
        let summary = Summary {
            cicp: Some(imij::Cicp::SRGB),
            ..Summary::default()
        };
        let bytes = leaf(&[Entry {
            owner: None,
            key: 1,
            offset: 0,
            length: 1,
            head: 0,
            checksum: imij::Digest::xxh3_128(b"x"),
            fields: crate::BlobMetadata {
                summary,
                metadata: crate::EntryMetadata::default(),
            },
            tombstone: false,
        }]);
        let node = Node {
            max: Some(1),
            offset: 1,
            len: bytes.len() as u64,
            hash: imij::Digest::xxh3_128(&bytes),
            bounds: None,
            cicp_bounds: Some(CicpBounds { min: 0, max: 0 }),
            filename_bounds: None,
        };
        assert_eq!(
            validate_page(
                &bytes,
                &node,
                0,
                node.offset + node.len,
                HashAlgorithm::DEFAULT,
                &mut imij::byte_pack::MinlzUnpacker::new(),
                None,
            )
            .unwrap_err()
            .to_string(),
            "index child CICP bounds differ from contents"
        );
    }
    #[test]
    fn fetched_leaf_rejects_forged_filename_bounds() {
        let mut metadata = crate::EntryMetadata::default();
        metadata.set_filename(Some("actual.imij".into()));
        let bytes = leaf(&[Entry {
            owner: None,
            key: 1,
            offset: 0,
            length: 1,
            head: 0,
            checksum: imij::Digest::xxh3_128(b"x"),
            fields: crate::BlobMetadata {
                summary: Summary::default(),
                metadata,
            },
            tombstone: false,
        }]);
        let node = Node {
            max: Some(1),
            offset: 1,
            len: bytes.len() as u64,
            hash: imij::Digest::xxh3_128(&bytes),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: Some(FilenameBounds { min: 0, max: 0 }),
        };
        assert_eq!(
            validate_page(
                &bytes,
                &node,
                0,
                node.offset + node.len,
                HashAlgorithm::DEFAULT,
                &mut imij::byte_pack::MinlzUnpacker::new(),
                None,
            )
            .unwrap_err()
            .to_string(),
            "index child filename bounds differ from contents"
        );
    }
}
