use crate::wire::*;
use imij::planes::ReadAt;
use imij::{HashAlgorithm, Hasher};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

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
    /// Adjacent blob reads in [`Reader::read_entries_bounded`] separated by at
    /// most this many bytes are coalesced into one range read (up to
    /// `max_merged_range_bytes`).
    pub blob_gap: u64,
    /// Maximum encoded index bytes retained in the shared index cache (separate
    /// from the opening tail read).
    pub max_index_cache_bytes: usize,
    /// Maximum cached index ranges retained in the shared index cache.
    pub max_index_cache_ranges: usize,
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
            blob_gap: 64 * 1024,
            max_index_cache_bytes: INDEX_CACHE_BYTES,
            max_index_cache_ranges: INDEX_CACHE_RANGES,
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
    fn get(&self, node: Node) -> Option<(Arc<[u8]>, usize, usize)> {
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
    fn touch(&mut self, node: Node) {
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
    fn retain(
        &mut self,
        offset: u64,
        bytes: Vec<u8>,
        max_bytes: usize,
        max_ranges: usize,
    ) -> io::Result<()> {
        let len = bytes.len();
        if max_ranges == 0 || len > max_bytes {
            return Ok(());
        }
        while self.ranges.len() >= max_ranges || self.bytes + len > max_bytes {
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
        Self::open_with_tail(source, crate::DEFAULT_FILE_TAIL_BYTES)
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
        }
    }
}
impl<S: ReadAt> Reader<S> {
    pub fn open(source: S) -> crate::SetResult<Self> {
        Self::open_with_tail(source, MAX_PAGE as u64)
    }
    /// [`Self::open`] reading the last `tail_bytes` (at least 64 KiB) in its
    /// one read. Index pages inside the tail cost no further read; this
    /// memory is held while the reader lives.
    pub fn open_with_tail(mut source: S, tail_bytes: u64) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            let len = source.len().map_err(source_error)?;
            if len < FOOTER as u64 {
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
            let snapshot = Snapshot::parse(&tail[tail.len() - FOOTER..], len - FOOTER as u64)?;
            let mut out = Self {
                source,
                snapshot,
                owner: Arc::new(()),
                audit_receipt: None,
                tail_start: start,
                tail: Arc::from(tail),
                limits: Limits::default(),
                index_cache: Arc::new(Mutex::new(IndexCache::default())),
                unpacker: imij::byte_pack::MinlzUnpacker::new(),
            };
            out.page(&out.snapshot.clone(), out.snapshot.root, out.snapshot.level)?;
            Ok(out)
        })
    }
    /// Find the last valid footer within an explicit tail scan budget after a torn append.
    /// No old bytes are changed. Callers may increase the budget or retain a known snapshot.
    pub fn recover(mut source: S, max_scan_bytes: u64) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            let mut unpacker = imij::byte_pack::MinlzUnpacker::new();
            let len = source.len().map_err(source_error)?;
            let lower = len.saturating_sub(max_scan_bytes);
            let mut end = len;
            while end >= FOOTER as u64 && end > lower {
                let start = end.saturating_sub(MAX_PAGE as u64).max(lower);
                let mut bytes = vec![0; (end - start) as usize];
                source
                    .read_exact_at(start, &mut bytes)
                    .map_err(source_error)?;
                if bytes.len() < FOOTER {
                    break;
                }
                for i in (0..=bytes.len() - FOOTER).rev() {
                    let footer = &bytes[i..i + FOOTER];
                    if !footer.starts_with(MAGIC) {
                        continue;
                    }
                    if let Ok(snapshot) = Snapshot::parse(footer, start + i as u64) {
                        let root = match read_page(
                            &mut source,
                            &mut unpacker,
                            &snapshot,
                            snapshot.root,
                            snapshot.level,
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
                            limits: Limits::default(),
                            index_cache: Arc::new(Mutex::new(IndexCache::default())),
                            unpacker,
                        });
                    }
                }
                if start == lower {
                    break;
                }
                end = add(start, (FOOTER - 1) as u64)?;
            }
            Err(bad("no committed footer in recovery budget"))
        })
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
    fn cached_index(&self, node: Node) -> Option<(Arc<[u8]>, usize, usize)> {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(node)
    }
    fn touch_index(&mut self, node: Node) {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .touch(node);
    }
    fn retain_index(&mut self, offset: u64, bytes: Vec<u8>) -> io::Result<()> {
        self.index_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(
                offset,
                bytes,
                self.limits.max_index_cache_bytes,
                self.limits.max_index_cache_ranges,
            )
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
    fn page(&mut self, segment: &Snapshot, node: Node, level: u8) -> io::Result<Page> {
        let end = add(node.offset, node.len)?;
        if node.offset >= self.tail_start && end <= add(self.tail_start, self.tail.len() as u64)? {
            validate_page(
                &self.tail
                    [(node.offset - self.tail_start) as usize..(end - self.tail_start) as usize],
                node,
                level,
                segment.before(),
                segment.algo,
                &mut self.unpacker,
            )
        } else if let Some((buf, start, end)) = self.cached_index(node) {
            let page = validate_page(
                &buf[start..end],
                node,
                level,
                segment.before(),
                segment.algo,
                &mut self.unpacker,
            )?;
            self.touch_index(node);
            Ok(page)
        } else {
            let (bytes, page) =
                read_page(&mut self.source, &mut self.unpacker, segment, node, level)?;
            self.retain_index(node.offset, bytes)?;
            Ok(page)
        }
    }
    fn previous(&mut self, current: &Snapshot) -> io::Result<Option<Snapshot>> {
        if current.previous == NONE {
            return Ok(None);
        }
        let at = current
            .previous
            .checked_sub(FOOTER as u64)
            .ok_or_else(|| bad("archive footer bounds/checksum"))?;
        let mut bytes = [0; FOOTER];
        self.source
            .read_exact_at(at, &mut bytes)
            .map_err(source_error)?;
        let prev = Snapshot::parse(&bytes, at)?;
        if prev.generation.checked_add(1) != Some(current.generation) {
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
            let mut scan = Scan::new(segment);
            while let Some(entry) = crate::trace_io(|| scan.next(self))? {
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
    /// Latest key wins across segments. Each segment uses a bounded-depth index descent.
    pub fn get(&mut self, key: u64) -> crate::SetResult<Option<Entry>> {
        crate::trace_io(|| self.get_at(&self.snapshot.clone(), key))
    }
    pub(crate) fn get_at(&mut self, snapshot: &Snapshot, key: u64) -> io::Result<Option<Entry>> {
        let mut segment = snapshot.clone();
        for _ in 0..self.limits.max_segments {
            let mut node = segment.root;
            let mut level = segment.level;
            loop {
                match self.page(&segment, node, level)? {
                    Page::Leaf(mut entries) => {
                        if let Ok(i) = entries.binary_search_by_key(&key, |e| e.key) {
                            return Ok(Some(entries.swap_remove(i).bind(&self.owner)));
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
            frontier.push((segment.root, pending));
            let mut level = segment.level;
            loop {
                crate::check_stop(stop)?;
                let mut nodes =
                    reserved(frontier.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                nodes.extend(frontier.iter().map(|f| f.0));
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
                                        Ok(j) => out[i] = Some(entries[j].clone().bind(&owner)),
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
                budget
                    .read(FOOTER as u64)
                    .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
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
        mut visit: impl FnMut(Node, Page) -> io::Result<()>,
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
            } else if let Some(hit) = self.cached_index(*node) {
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
                *node,
                level,
                before,
                segment.algo,
                &mut self.unpacker,
            )?;
            visit(*node, page)?;
        }
        // All requested bindings validate before any buffer can be evicted.
        for node in nodes {
            self.touch_index(*node);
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
                stack: vec![(segment.root, segment.level)],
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
        let mut hash = Hasher::new(entry.checksum.algorithm());
        let mut pos = 0;
        while pos < entry.length {
            crate::check_pulse(pulse)?;
            let n = (entry.length - pos).min(buffer.len() as u64) as usize;
            let off = add(entry.offset, pos).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            self.source
                .read_exact_at(off, &mut buffer[..n])
                .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
            hash.update(&buffer[..n]);
            out.write_all(&buffer[..n])
                .map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            pos += n as u64;
        }
        if hash.finish() != entry.checksum {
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
            let mut hash = Hasher::new(entry.checksum.algorithm());
            // The caller has already accepted the complete entry in memory. One
            // positional read lets an HTTP ReadAt source use one range request.
            // Keep the digest check before exposing any of the returned bytes.
            if !bytes.is_empty() {
                self.source
                    .read_exact_at(entry.offset, &mut bytes)
                    .map_err(source_error)?;
            }
            hash.update(&bytes);
            if hash.finish() != entry.checksum {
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
    /// Identical entries in `entries` are fetched and hashed once. Adjacent
    /// blobs within [`Limits::blob_gap`] are merged up to
    /// [`Limits::max_merged_range_bytes`] so NFS and HTTP sources receive
    /// full-size pipelined range requests instead of one small read per blob.
    /// Every entry digest is verified before any bytes are returned.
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
        // Validate every entry and check the aggregate byte budget before any IO.
        let mut total_out_bytes: usize = 0;
        let mut unique: Vec<(u64, u64, crate::Digest, usize)> = Vec::new();
        let mut slot_to_unique =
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
            total_out_bytes = total_out_bytes
                .checked_add(len)
                .filter(|&sum| sum <= max_total_bytes)
                .ok_or_else(|| {
                    whereat::at!(crate::SetError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "batch entries exceed caller byte limit"
                    )))
                })?;
            if let Some(pos) = unique.iter().position(|(off, l, dig, _)| {
                *off == entry.offset && *l == entry.length && *dig == entry.checksum
            }) {
                unique[pos].3 += 1;
                slot_to_unique.push(pos);
            } else {
                let pos = unique.len();
                unique
                    .try_reserve(1)
                    .map_err(|e| whereat::at!(crate::SetError::Io(allocation_error(e))))?;
                unique.push((entry.offset, entry.length, entry.checksum, 1));
                slot_to_unique.push(pos);
            }
        }

        let mut payloads: Vec<Option<Vec<u8>>> =
            reserved(unique.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        payloads.resize_with(unique.len(), || None);

        // Verify empty blobs immediately and collect non-empty unique spans.
        let mut order: Vec<usize> =
            reserved(unique.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for (idx, &(_, len, digest, _)) in unique.iter().enumerate() {
            if len == 0 {
                let hash = Hasher::new(digest.algorithm()).finish();
                if hash != digest {
                    return Err(whereat::at!(crate::SetError::Io(bad(
                        "entry checksum mismatch"
                    ))));
                }
                payloads[idx] = Some(Vec::new());
            } else {
                order.push(idx);
            }
        }
        order.sort_unstable_by_key(|&idx| (unique[idx].0, unique[idx].1));

        struct BlobRun {
            start: u64,
            end: u64,
            members: Vec<usize>,
        }
        let max_range = self.limits.max_merged_range_bytes;
        let gap = self.limits.blob_gap;
        let max_gap_extra = self.limits.max_merged_range_bytes;
        let mut gap_used: u64 = 0;
        let mut runs: Vec<BlobRun> = Vec::new();
        for idx in order {
            let (off, len, _, _) = unique[idx];
            let end = add(off, len).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            let merged = if let Some(last) = runs.last_mut() {
                let extra = off.saturating_sub(last.end);
                let new_end = last.end.max(end);
                if off <= last.end.saturating_add(gap)
                    && new_end.saturating_sub(last.start) <= max_range
                    && gap_used.saturating_add(extra) <= max_gap_extra
                {
                    last.end = new_end;
                    last.members.push(idx);
                    gap_used = gap_used.saturating_add(extra);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !merged {
                runs.push(BlobRun {
                    start: off,
                    end,
                    members: vec![idx],
                });
            }
        }

        // Fetch coalesced spans in waves when cancellation is enabled, or in one
        // concurrent `read_many_at` batch when unstoppable.
        let stop_wave_bytes: u64 = 4 * 1024 * 1024;
        let mut run_idx = 0;
        while run_idx < runs.len() {
            crate::check_stop(stop)?;
            let wave_start = run_idx;
            let mut wave_bytes: u64 = 0;
            while run_idx < runs.len() {
                let span_len = runs[run_idx].end - runs[run_idx].start;
                if stop.may_stop()
                    && run_idx > wave_start
                    && wave_bytes.saturating_add(span_len) > stop_wave_bytes
                {
                    break;
                }
                wave_bytes = wave_bytes.saturating_add(span_len);
                run_idx += 1;
                if stop.may_stop() && span_len > 1024 * 1024 {
                    break;
                }
            }
            let wave = &runs[wave_start..run_idx];
            let mut bufs: Vec<Vec<u8>> =
                reserved(wave.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
            for r in wave {
                crate::check_stop(stop)?;
                let span_len = usize::try_from(r.end - r.start).map_err(|_| {
                    whereat::at!(crate::SetError::Io(bad("blob range exceeds usize")))
                })?;
                bufs.push(zeroed(span_len).map_err(|e| whereat::at!(crate::SetError::Io(e)))?);
            }
            if stop.may_stop() && wave.len() == 1 && (wave[0].end - wave[0].start) > 1024 * 1024 {
                let r = &wave[0];
                let buf = &mut bufs[0];
                let mut pos = 0usize;
                while pos < buf.len() {
                    crate::check_stop(stop)?;
                    let n = (buf.len() - pos).min(256 * 1024);
                    self.source
                        .read_exact_at(r.start + pos as u64, &mut buf[pos..pos + n])
                        .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
                    pos += n;
                }
            } else {
                let mut requests =
                    reserved(wave.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                requests.extend(
                    wave.iter()
                        .zip(&mut bufs)
                        .map(|(r, b)| (r.start, b.as_mut_slice())),
                );
                self.source
                    .read_many_at(&mut requests)
                    .map_err(|e| whereat::at!(crate::SetError::Io(source_error(e))))?;
            }
            crate::check_stop(stop)?;
            for (r, buf) in wave.iter().zip(bufs) {
                if r.members.len() == 1 {
                    let uid = r.members[0];
                    let (off, len, digest, _) = unique[uid];
                    if off == r.start && off + len == r.end {
                        crate::check_stop(stop)?;
                        let mut hash = Hasher::new(digest.algorithm());
                        hash.update(&buf);
                        if hash.finish() != digest {
                            return Err(whereat::at!(crate::SetError::Io(bad(
                                "entry checksum mismatch"
                            ))));
                        }
                        payloads[uid] = Some(buf);
                        continue;
                    }
                }
                for &uid in &r.members {
                    crate::check_stop(stop)?;
                    let (off, len, digest, _) = unique[uid];
                    let rel = usize::try_from(off - r.start)
                        .map_err(|_| whereat::at!(crate::SetError::Io(bad("blob range offset"))))?;
                    let blen = usize::try_from(len)
                        .map_err(|_| whereat::at!(crate::SetError::Io(bad("blob length"))))?;
                    let slice = &buf[rel..rel + blen];
                    let mut hash = Hasher::new(digest.algorithm());
                    hash.update(slice);
                    if hash.finish() != digest {
                        return Err(whereat::at!(crate::SetError::Io(bad(
                            "entry checksum mismatch"
                        ))));
                    }
                    let mut owned =
                        reserved(blen).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                    owned.extend_from_slice(slice);
                    payloads[uid] = Some(owned);
                }
            }
        }

        // Assemble results in caller order, moving the payload on the last use.
        let mut remaining_uses: Vec<usize> = unique.iter().map(|u| u.3).collect();
        let mut out: Vec<Vec<u8>> =
            reserved(entries.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
        for uid in slot_to_unique {
            remaining_uses[uid] -= 1;
            let data = if remaining_uses[uid] == 0 {
                payloads[uid].take().unwrap()
            } else {
                let src = payloads[uid].as_ref().unwrap();
                let mut dup =
                    reserved(src.len()).map_err(|e| whereat::at!(crate::SetError::Io(e)))?;
                dup.extend_from_slice(src);
                dup
            };
            out.push(data);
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
            let mut nested = Reader::open(self.bounded_entry_source(&entry))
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
    node: Node,
    level: u8,
    before: u64,
    algo: HashAlgorithm,
    unpacker: &mut imij::byte_pack::MinlzUnpacker,
) -> io::Result<Page> {
    if node.len < 4
        || node.len > MAX_PAGE as u64
        || add(node.offset, node.len)? > before
        || bytes.len() as u64 != node.len
        || !node.hash.matches(algo.digest(bytes))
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
    node: Node,
    level: u8,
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
            stack: vec![(segment.root, segment.level)],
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
                if e.offset < self.prior_end {
                    return Err(bad("segment blob order/overlap"));
                }
                self.prior_end = add(e.offset, e.length)?;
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
                let Page::Branch(children) = reader.page(&self.segment, node, level)? else {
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
                if entry.offset < self.prior_end {
                    return Err(bad("segment blob order/overlap"));
                }
                self.prior_end = add(entry.offset, entry.length)?;
                self.last = Some(entry.key);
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
            match reader.page(&self.segment, node, level)? {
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
    root_hash: PageHash,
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
                    .is_some_and(|latest| latest.offset == candidate.offset)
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
    root_hash: PageHash,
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
        Ok(Some(result))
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
            validate_page(
                bytes,
                Node {
                    max: None,
                    offset: 0,
                    len: bytes.len() as u64,
                    hash: algorithm.digest(bytes).into(),
                    bounds: None,
                    cicp_bounds: None,
                    filename_bounds: None,
                },
                level,
                MAX_PAGE as u64,
                algorithm,
                &mut imij::byte_pack::MinlzUnpacker::new(),
            )
        };
        let entries = (0..256)
            .map(|key| Entry {
                owner: None,
                key,
                offset: 0,
                length: 0,
                head: 0,
                checksum: algorithm.digest(b""),
                fields: crate::BlobMetadata {
                    summary: Summary::default(),
                    metadata: crate::EntryMetadata::default(),
                },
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
                checksum: HashAlgorithm::Xxh3_64
                    .digest(&bytes[offset as usize..offset as usize + 1]),
                fields: crate::BlobMetadata {
                    summary: Summary::default(),
                    metadata,
                },
            }]);
            nodes.push(Node {
                max: Some(if wrong_max && i == 0 { 0 } else { i + 1 }),
                offset: bytes.len() as u64,
                len: data.len() as u64,
                hash: HashAlgorithm::Xxh3_64.digest(&data).into(),
                bounds: None,
                cicp_bounds: None,
                filename_bounds: None,
            });
            bytes.extend_from_slice(&data);
        }
        let mut branch = vec![branch_kind, 1, 2, 0];
        for node in nodes {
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
            hash: HashAlgorithm::Xxh3_64.digest(&branch).into(),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: None,
        };
        bytes.extend_from_slice(&branch);
        let footer = Snapshot {
            end: bytes.len() as u64 + FOOTER as u64,
            previous: NONE,
            root,
            entries: 2,
            level: 1,
            generation: 1,
            algo: HashAlgorithm::Xxh3_64,
        };
        bytes.extend_from_slice(&footer.encode().unwrap());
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
            checksum: HashAlgorithm::Xxh3_64.digest(b"x"),
            fields: crate::BlobMetadata {
                summary,
                metadata: crate::EntryMetadata::default(),
            },
        }]);
        let node = Node {
            max: Some(1),
            offset: 1,
            len: bytes.len() as u64,
            hash: HashAlgorithm::Xxh3_64.digest(&bytes).into(),
            bounds: None,
            cicp_bounds: Some(CicpBounds { min: 0, max: 0 }),
            filename_bounds: None,
        };
        assert_eq!(
            validate_page(
                &bytes,
                node,
                0,
                node.offset + node.len,
                HashAlgorithm::Xxh3_64,
                &mut imij::byte_pack::MinlzUnpacker::new(),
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
            checksum: HashAlgorithm::Xxh3_64.digest(b"x"),
            fields: crate::BlobMetadata {
                summary: Summary::default(),
                metadata,
            },
        }]);
        let node = Node {
            max: Some(1),
            offset: 1,
            len: bytes.len() as u64,
            hash: HashAlgorithm::Xxh3_64.digest(&bytes).into(),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: Some(FilenameBounds { min: 0, max: 0 }),
        };
        assert_eq!(
            validate_page(
                &bytes,
                node,
                0,
                node.offset + node.len,
                HashAlgorithm::Xxh3_64,
                &mut imij::byte_pack::MinlzUnpacker::new(),
            )
            .unwrap_err()
            .to_string(),
            "index child filename bounds differ from contents"
        );
    }
}
