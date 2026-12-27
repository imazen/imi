use crate::EntryMetadata;
use crate::algo::{ArchiveAlgorithm, ArchiveDigest};
use crate::commit::MAX_COMMIT_META_BYTES;
use imij::{Digest, HashAlgorithm, HashProvider};
use std::io::{self, ErrorKind};
use std::sync::Arc;

pub(crate) const FANOUT: usize = 128;
pub(crate) const LEAF: usize = 256;
pub(crate) const MAX_PAGE: usize = 64 * 1024;
pub(crate) const PACKED_PAGE: u8 = 8;
pub(crate) const TOMBSTONE_LEAF_KIND: u8 = 9;

/// Version 2 footer: fixed 136 bytes with 32-byte digest slots (read-supported for compatibility).
pub(crate) const FOOTER_V2: usize = 136;
pub(crate) const MAGIC_V2: &[u8; 8] = b"IMIJSET\x02";

/// Version 3 footer: variable-length full-width body + full-width footer digest + 16-byte EOF trailer.
pub(crate) const MAGIC_V3: &[u8; 8] = b"IMIJSET\x03";
pub(crate) const TRAILER_V3: usize = 16;
pub(crate) const MIN_FOOTER_V3: usize = 68;
pub(crate) const MAX_FOOTER_V3: usize = 1024;
pub(crate) const FLAG_COMMIT_META: u32 = 1 << 0;

pub(crate) const NONE: u64 = u64::MAX;

pub(crate) fn bad(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

pub(crate) fn hash_err(error: imij::Error) -> io::Error {
    match error {
        imij::Error::Unsupported(msg) => io::Error::new(ErrorKind::Unsupported, msg),
        other => io::Error::new(ErrorKind::InvalidData, other),
    }
}

/// Compact `O(n log n)` unstable heapsort over an arbitrary slice without
/// monomorphizing `core::slice::sort` quicksort/smallsort per call site.
#[inline(never)]
pub(crate) fn sort_slice_by<T>(s: &mut [T], less: fn(&T, &T) -> bool) {
    let n = s.len();
    if n <= 1 {
        return;
    }
    let sift_down = |s: &mut [T], mut root: usize, end: usize| loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && less(&s[child], &s[child + 1]) {
            child += 1;
        }
        if less(&s[root], &s[child]) {
            s.swap(root, child);
            root = child;
        } else {
            break;
        }
    };
    for start in (0..n / 2).rev() {
        sift_down(s, start, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift_down(s, 0, end);
    }
}

pub(crate) const SLOT: usize = Digest::MAX_WIDTH;

pub(crate) fn digest_slot(digest: Digest) -> [u8; SLOT] {
    let width = digest.algorithm().width().min(SLOT);
    let mut slot = [0; SLOT];
    slot[..width].copy_from_slice(&digest.as_bytes()[..width]);
    slot
}

/// Check a legacy v2 / sequence-index 32-byte fixed slot against a complete
/// digest. Short digests require canonical zero padding; wide digests store a
/// 32-byte prefix.
pub(crate) fn slot_matches_v2(slot: &[u8], digest: Digest) -> bool {
    let width = digest.algorithm().width().min(SLOT);
    slot.len() == SLOT
        && slot[width..].iter().all(|&byte| byte == 0)
        && digest.matches_prefix(&slot[..width])
}

/// Full-width page digest (all v3 pages and all child nodes), plus prefix
/// compatibility solely for reading legacy v2 footers with wide algorithms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PageHash {
    Full(ArchiveDigest),
    V2Prefix {
        algorithm: HashAlgorithm,
        bytes: [u8; SLOT],
    },
}

impl From<ArchiveDigest> for PageHash {
    fn from(digest: ArchiveDigest) -> Self {
        Self::Full(digest)
    }
}

impl From<Digest> for PageHash {
    fn from(digest: Digest) -> Self {
        Self::Full(ArchiveDigest::from(digest))
    }
}

impl PageHash {
    fn from_v2_slot(algorithm: HashAlgorithm, bytes: [u8; SLOT]) -> io::Result<Self> {
        if algorithm.width() > SLOT {
            Ok(Self::V2Prefix { algorithm, bytes })
        } else {
            Digest::from_slot(algorithm, &bytes)
                .map(|d| Self::Full(ArchiveDigest::from(d)))
                .ok_or_else(|| bad("archive footer root digest padding"))
        }
    }

    pub(crate) fn full_digest(&self) -> Option<&ArchiveDigest> {
        match self {
            Self::Full(digest) => Some(digest),
            Self::V2Prefix { .. } => None,
        }
    }

    pub(crate) fn matches(&self, digest: &ArchiveDigest) -> bool {
        match self {
            Self::Full(expected) => expected == digest,
            Self::V2Prefix { algorithm, bytes } => {
                *digest.algorithm() == *algorithm && digest.matches_prefix(bytes)
            }
        }
    }
}

pub(crate) fn add(a: u64, b: u64) -> io::Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| bad("archive offset overflow"))
}

pub(crate) fn put(out: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        out.push((n as u8 & 127) | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

pub(crate) struct Cursor<'a>(pub &'a [u8]);
impl<'a> Cursor<'a> {
    pub fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(bad("truncated index"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    pub fn byte(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn fixed(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// An `algo` digest, `algo.width()` bytes.
    pub fn digest(&mut self, algo: &ArchiveAlgorithm) -> io::Result<ArchiveDigest> {
        ArchiveDigest::from_bytes(algo.clone(), self.take(algo.width())?)
            .ok_or_else(|| bad("index digest"))
    }
    pub fn var(&mut self) -> io::Result<u64> {
        let mut n = 0;
        for shift in (0..70).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                return Err(bad("index integer overflow"));
            }
            n |= u64::from(b & 127) << shift;
            if b < 128 {
                if shift > 0 && b == 0 {
                    return Err(bad("noncanonical index integer"));
                }
                return Ok(n);
            }
        }
        Err(bad("index integer overflow"))
    }
    pub fn end(self) -> io::Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(bad("index trailing bytes"))
        }
    }
}

/// Optional header summary. Zero dimensions denote an opaque blob.
/// Values describe the entry, not an archive-wide pixel format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Summary {
    pub width: u32,
    pub height: u32,
    /// IMI channel-layout wire identity, not a physical channel count.
    pub channels: u8,
    pub sample: u8,
    pub coding: u8,
    pub features: u64,
    /// Optional cached color code points. Does not override the image's color authority.
    pub cicp: Option<imij::Cicp>,
    /// Number of images in the entry, when known. None means unknown; zero is invalid.
    pub image_count: Option<u64>,
}

/// An immutable indexed byte range. Keys are unsigned 64-bit application IDs.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub(crate) owner: Option<Arc<()>>,
    pub(crate) key: u64,
    pub(crate) offset: u64,
    pub(crate) length: u64,
    pub(crate) head: u64,
    pub(crate) checksum: ArchiveDigest,
    pub(crate) fields: crate::BlobMetadata,
    pub(crate) tombstone: bool,
}
impl Entry {
    /// The published access profile and split policy, if this entry is governed.
    pub fn access_policy(&self) -> Option<(u64, &str)> {
        crate::policy::declaration(&self.fields.metadata).expect("validated index metadata")
    }

    pub(crate) fn bind(mut self, owner: &Arc<()>) -> Self {
        self.owner = Some(Arc::clone(owner));
        self
    }

    pub(crate) fn tombstone(key: u64, algo: ArchiveAlgorithm) -> Self {
        Self {
            owner: None,
            key,
            offset: 0,
            length: 0,
            head: 0,
            checksum: ArchiveDigest::zero(algo),
            fields: crate::BlobMetadata::default(),
            tombstone: true,
        }
    }

    pub fn key(&self) -> u64 {
        self.key
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn len(&self) -> u64 {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn head_size(&self) -> u64 {
        self.head
    }
    /// The blob's full-width digest under the segment's algorithm.
    pub fn checksum(&self) -> &ArchiveDigest {
        &self.checksum
    }
    pub fn metadata(&self) -> &EntryMetadata {
        &self.fields.metadata
    }
    pub fn summary(&self) -> Summary {
        self.fields.summary
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub max: Option<u64>,
    pub offset: u64,
    pub len: u64,
    pub hash: PageHash,
    pub bounds: Option<Bounds>,
    pub cicp_bounds: Option<CicpBounds>,
    pub filename_bounds: Option<FilenameBounds>,
}

/// Conservative first-16-byte UTF-8 prefix range. Exact equality is checked
/// at the leaf; prefixes that collide only cause extra page reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FilenameBounds {
    pub min: u128,
    pub max: u128,
}
impl FilenameBounds {
    pub fn key(name: Option<&str>) -> u128 {
        let mut prefix = [0; 16];
        if let Some(name) = name {
            let bytes = name.as_bytes();
            let len = bytes.len().min(prefix.len());
            prefix[..len].copy_from_slice(&bytes[..len]);
        }
        u128::from_be_bytes(prefix)
    }
    pub fn from_entries(entries: &[Entry]) -> Option<Self> {
        let first = Self::key(entries.first()?.fields.metadata.filename());
        let mut out = Self {
            min: first,
            max: first,
        };
        for entry in &entries[1..] {
            let key = Self::key(entry.fields.metadata.filename());
            out.min = out.min.min(key);
            out.max = out.max.max(key);
        }
        Some(out)
    }
    pub fn from_nodes(nodes: &[Node]) -> Option<Self> {
        let mut iter = nodes.iter();
        let mut out = iter.next()?.filename_bounds?;
        for node in iter {
            let next = node.filename_bounds?;
            out.min = out.min.min(next.min);
            out.max = out.max.max(next.max);
        }
        Some(out)
    }
    pub fn write(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.min.to_be_bytes());
        out.extend_from_slice(&self.max.to_be_bytes());
    }
    pub fn read(c: &mut Cursor<'_>) -> io::Result<Self> {
        let min = u128::from_be_bytes(c.take(16)?.try_into().unwrap());
        let max = u128::from_be_bytes(c.take(16)?.try_into().unwrap());
        if min > max {
            return Err(bad("index filename bounds"));
        }
        Ok(Self { min, max })
    }
    pub fn contains(self, key: u128) -> bool {
        self.min <= key && key <= self.max
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CicpBounds {
    pub min: u32,
    pub max: u32,
}
impl CicpBounds {
    pub fn key(cicp: Option<imij::Cicp>) -> u32 {
        cicp.map_or(0, |c| {
            u32::from_le_bytes([
                c.color_primaries,
                c.transfer_characteristics,
                c.matrix_coefficients,
                u8::from(c.full_range),
            ]) + 1
        })
    }
    pub fn from_entries(entries: &[Entry]) -> Option<Self> {
        let first = Self::key(entries.first()?.fields.summary.cicp);
        let mut out = Self {
            min: first,
            max: first,
        };
        for entry in &entries[1..] {
            let key = Self::key(entry.fields.summary.cicp);
            out.min = out.min.min(key);
            out.max = out.max.max(key);
        }
        Some(out)
    }
    pub fn from_nodes(nodes: &[Node]) -> Option<Self> {
        let mut iter = nodes.iter();
        let mut out = iter.next()?.cicp_bounds?;
        for node in iter {
            let next = node.cicp_bounds?;
            out.min = out.min.min(next.min);
            out.max = out.max.max(next.max);
        }
        Some(out)
    }
    pub fn write(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.min.to_le_bytes());
        out.extend_from_slice(&self.max.to_le_bytes());
    }
    pub fn read(c: &mut Cursor<'_>) -> io::Result<Self> {
        let min = u32::from_le_bytes(c.take(4)?.try_into().unwrap());
        let max = u32::from_le_bytes(c.take(4)?.try_into().unwrap());
        if min > max {
            return Err(bad("index CICP bounds"));
        }
        Ok(Self { min, max })
    }
    pub fn contains(self, key: u32) -> bool {
        self.min <= key && key <= self.max
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub width_min: u32,
    pub width_max: u32,
    pub height_min: u32,
    pub height_max: u32,
}
impl Bounds {
    pub fn from_entries(entries: &[Entry]) -> Option<Self> {
        let first = entries.first()?;
        let mut out = Self {
            width_min: first.fields.summary.width,
            width_max: first.fields.summary.width,
            height_min: first.fields.summary.height,
            height_max: first.fields.summary.height,
        };
        for entry in &entries[1..] {
            out.include(entry.fields.summary.width, entry.fields.summary.height);
        }
        Some(out)
    }
    pub fn from_nodes(nodes: &[Node]) -> Option<Self> {
        let mut iter = nodes.iter();
        let mut out = iter.next()?.bounds?;
        for node in iter {
            let next = node.bounds?;
            out.include(next.width_min, next.height_min);
            out.include(next.width_max, next.height_max);
        }
        Some(out)
    }
    fn include(&mut self, width: u32, height: u32) {
        self.width_min = self.width_min.min(width);
        self.width_max = self.width_max.max(width);
        self.height_min = self.height_min.min(height);
        self.height_max = self.height_max.max(height);
    }
    pub fn write(self, out: &mut Vec<u8>) {
        for value in [
            self.width_min,
            self.width_max,
            self.height_min,
            self.height_max,
        ] {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    pub fn read(c: &mut Cursor<'_>) -> io::Result<Self> {
        let mut next =
            || -> io::Result<u32> { Ok(u32::from_le_bytes(c.take(4)?.try_into().unwrap())) };
        let out = Self {
            width_min: next()?,
            width_max: next()?,
            height_min: next()?,
            height_max: next()?,
        };
        if out.width_min > out.width_max || out.height_min > out.height_max {
            return Err(bad("index dimension bounds"));
        }
        Ok(out)
    }
    pub fn intersects(self, width: (u32, u32), height: (u32, u32)) -> bool {
        self.width_min <= width.1
            && width.0 <= self.width_max
            && self.height_min <= height.1
            && height.0 <= self.height_max
    }
}

impl Node {
    pub fn write(&self, out: &mut Vec<u8>) {
        for n in [self.max.expect("child maximum"), self.offset, self.len] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        let PageHash::Full(hash) = &self.hash else {
            unreachable!("writer child nodes carry full digests");
        };
        out.extend_from_slice(hash.as_bytes());
    }
    pub fn read(c: &mut Cursor<'_>, algo: &ArchiveAlgorithm) -> io::Result<Self> {
        Ok(Self {
            max: Some(c.fixed()?),
            offset: c.fixed()?,
            len: c.fixed()?,
            hash: c.digest(algo)?.into(),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: None,
        })
    }
}

/// Authenticated byte location of a v3 `commit_meta` CBOR blob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CommitMetaRef {
    pub offset: u64,
    pub len: u64,
    pub digest: ArchiveDigest,
}

/// A committed archive generation. Obtained by reading or finishing a writer.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub(crate) version: u8,
    pub(crate) end: u64,
    pub(crate) previous: u64,
    pub(crate) root: Node,
    pub(crate) entries: u64,
    pub(crate) level: u8,
    pub(crate) generation: u64,
    /// The digest algorithm of this generation's pages, blobs, and footer.
    pub(crate) algo: ArchiveAlgorithm,
    pub(crate) footer_len: u64,
    /// Full-width digest of this generation's footer.
    pub(crate) footer_digest: ArchiveDigest,
    /// Hash-chain link to the preceding footer's raw bytes (present on v3 generations > 1).
    pub(crate) prev_footer_digest: Option<ArchiveDigest>,
    /// Optional authenticated `commit_meta` blob location (v3).
    pub(crate) commit_meta: Option<CommitMetaRef>,
    /// Exact raw bytes of this footer so subsequent appends can hash-chain onto it under any algorithm.
    pub(crate) raw_footer: Arc<[u8]>,
}

impl Snapshot {
    /// Archive container format version (`3` for `IMIJSET\x03`, `2` for legacy `IMIJSET\x02`).
    pub fn format_version(&self) -> u8 {
        self.version
    }
    pub fn end(&self) -> u64 {
        self.end
    }
    /// Committed end offset of the immediately preceding generation, if any.
    pub fn previous_end(&self) -> Option<u64> {
        (self.previous != NONE).then_some(self.previous)
    }
    /// The digest algorithm of this generation's pages, blobs, and footer.
    pub fn algorithm(&self) -> &ArchiveAlgorithm {
        &self.algo
    }
    /// This footer's length in bytes (136 for v2; variable self-describing length for v3).
    pub fn footer_len(&self) -> u64 {
        self.footer_len
    }
    /// Full-width digest of this generation's footer (uniquely identifies this commit).
    pub fn footer_digest(&self) -> &ArchiveDigest {
        &self.footer_digest
    }
    /// Full-width hash-chain digest of the preceding generation's raw footer bytes
    /// (always `Some` on `IMIJSET\x03` generations `> 1`, `None` on generation 1 or legacy v2).
    pub fn prev_footer_digest(&self) -> Option<&ArchiveDigest> {
        self.prev_footer_digest.as_ref()
    }
    /// Whether this generation carries an authenticated `commit_meta` CBOR blob.
    pub fn has_commit_metadata(&self) -> bool {
        self.commit_meta.is_some()
    }
    /// Byte length of this generation's `commit_meta` blob, if present.
    pub fn commit_metadata_len(&self) -> Option<u64> {
        self.commit_meta.as_ref().map(|m| m.len)
    }
    /// Full-width digest of this generation's `commit_meta` blob, if present.
    pub fn commit_metadata_digest(&self) -> Option<&ArchiveDigest> {
        self.commit_meta.as_ref().map(|m| &m.digest)
    }
    /// Full-width digest of this generation's root index page, when available
    /// (always `Some` on `IMIJSET\x03` and on `IMIJSET\x02` with narrow `<= 32` B digests).
    pub fn root_digest(&self) -> Option<&ArchiveDigest> {
        self.root.hash.full_digest()
    }
    /// The committed bytes before this footer.
    pub(crate) fn before(&self) -> u64 {
        self.end - self.footer_len
    }
    /// Entries in this append segment, including replacements and tombstones.
    pub fn segment_entries(&self) -> u64 {
        self.entries
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Encode a v3 (`IMIJSET\x03`) footer starting at byte offset `at`, returning
    /// the finalized [`Snapshot`] and raw footer bytes to write.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_v3(
        at: u64,
        previous: u64,
        root: Node,
        entries: u64,
        level: u8,
        generation: u64,
        algo: ArchiveAlgorithm,
        prev_footer_digest: Option<ArchiveDigest>,
        commit_meta: Option<CommitMetaRef>,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<(Self, Vec<u8>)> {
        let PageHash::Full(root_digest) = &root.hash else {
            return Err(bad("v3 writer requires full-width root digest"));
        };
        if (generation == 1) != (previous == NONE)
            || (previous == NONE) != prev_footer_digest.is_none()
        {
            return Err(bad("v3 footer generation/chain invariant"));
        }
        let mut flags = 0u32;
        if commit_meta.is_some() {
            flags |= FLAG_COMMIT_META;
        }
        let width = algo.width();
        let algo_spec_len = algo.encoded_spec_len();
        let body_len = 6 * 8
            + 1
            + algo_spec_len
            + width
            + if prev_footer_digest.is_some() {
                width
            } else {
                0
            }
            + if commit_meta.is_some() { 16 + width } else { 0 };
        let footer_len = body_len + width + TRAILER_V3;
        if !(MIN_FOOTER_V3..=MAX_FOOTER_V3).contains(&footer_len) {
            return Err(bad("v3 footer length out of bounds"));
        }
        let end = add(at, footer_len as u64)?;
        let mut body = Vec::with_capacity(body_len);
        for n in [end, previous, root.offset, root.len, entries, generation] {
            body.extend_from_slice(&n.to_le_bytes());
        }
        body.push(level);
        algo.encode_spec(&mut body);
        body.extend_from_slice(root_digest.as_bytes());
        if let Some(prev_digest) = &prev_footer_digest {
            if prev_digest.algorithm() != &algo {
                return Err(bad("v3 prev_footer_digest algorithm mismatch"));
            }
            body.extend_from_slice(prev_digest.as_bytes());
        }
        if let Some(cm) = &commit_meta {
            if cm.digest.algorithm() != &algo {
                return Err(bad("v3 commit_meta digest algorithm mismatch"));
            }
            body.extend_from_slice(&cm.offset.to_le_bytes());
            body.extend_from_slice(&cm.len.to_le_bytes());
            body.extend_from_slice(cm.digest.as_bytes());
        }
        debug_assert_eq!(body.len(), body_len);

        let mut trailer = [0u8; TRAILER_V3];
        trailer[..8].copy_from_slice(MAGIC_V3);
        trailer[8..12].copy_from_slice(&(footer_len as u32).to_le_bytes());
        trailer[12..16].copy_from_slice(&flags.to_le_bytes());

        let footer_digest = algo.try_digest_parts(&[&body, &trailer], provider)?;
        let mut out = Vec::with_capacity(footer_len);
        out.extend_from_slice(&body);
        out.extend_from_slice(footer_digest.as_bytes());
        out.extend_from_slice(&trailer);
        debug_assert_eq!(out.len(), footer_len);

        let raw_footer: Arc<[u8]> = Arc::from(out.as_slice());
        let snapshot = Self {
            version: 3,
            end,
            previous,
            root,
            entries,
            level,
            generation,
            algo,
            footer_len: footer_len as u64,
            footer_digest,
            prev_footer_digest,
            commit_meta,
            raw_footer,
        };
        Ok((snapshot, out))
    }

    /// Inspect the trailing bytes of a committed archive or generation ending at `end`
    /// and return the exact raw footer slice (`IMIJSET\x03` or legacy `IMIJSET\x02`).
    pub(crate) fn locate_tail_footer(tail: &[u8]) -> io::Result<&[u8]> {
        if tail.len() >= TRAILER_V3 {
            let trailer = &tail[tail.len() - TRAILER_V3..];
            if &trailer[..8] == MAGIC_V3 {
                let len = u32::from_le_bytes(trailer[8..12].try_into().unwrap()) as usize;
                if !(MIN_FOOTER_V3..=MAX_FOOTER_V3).contains(&len) || len > tail.len() {
                    return Err(bad("archive v3 footer length out of bounds"));
                }
                return Ok(&tail[tail.len() - len..]);
            }
        }
        if tail.len() >= FOOTER_V2 {
            let v2 = &tail[tail.len() - FOOTER_V2..];
            if v2.starts_with(MAGIC_V2) {
                return Ok(v2);
            }
        }
        Err(bad("archive footer magic/version"))
    }

    /// Parse a trailing buffer ending at byte offset `end` (supports v3 and legacy v2).
    pub(crate) fn parse_tail_with_provider(
        tail: &[u8],
        end: u64,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<Self> {
        let raw = Self::locate_tail_footer(tail)?;
        let at = end
            .checked_sub(raw.len() as u64)
            .ok_or_else(|| bad("archive footer offset underflow"))?;
        Self::parse_exact_with_provider(raw, at, provider)
    }

    /// Parse an exact raw footer slice (`IMIJSET\x03` or `IMIJSET\x02`) starting at `at`.
    pub(crate) fn parse_exact_with_provider(
        bytes: &[u8],
        at: u64,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<Self> {
        if bytes.len() >= TRAILER_V3
            && &bytes[bytes.len() - TRAILER_V3..bytes.len() - 8] == MAGIC_V3
        {
            Self::parse_v3_with_provider(bytes, at, provider)
        } else if bytes.len() == FOOTER_V2 && bytes.starts_with(MAGIC_V2) {
            Self::parse_v2_with_provider(bytes, at, provider)
        } else {
            Err(bad("archive footer magic/version"))
        }
    }

    pub(crate) fn parse_v3_with_provider(
        bytes: &[u8],
        at: u64,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<Self> {
        if !(MIN_FOOTER_V3..=MAX_FOOTER_V3).contains(&bytes.len()) {
            return Err(bad("archive v3 footer length"));
        }
        let trailer = &bytes[bytes.len() - TRAILER_V3..];
        if &trailer[..8] != MAGIC_V3 {
            return Err(bad("archive v3 footer magic"));
        }
        let declared_len = u32::from_le_bytes(trailer[8..12].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(trailer[12..16].try_into().unwrap());
        if declared_len != bytes.len() {
            return Err(bad("archive v3 footer length mismatch"));
        }
        if flags & !FLAG_COMMIT_META != 0 {
            return Err(bad("archive v3 footer unknown flags"));
        }
        let has_commit_meta = (flags & FLAG_COMMIT_META) != 0;

        let payload = &bytes[..bytes.len() - TRAILER_V3];
        let mut c = Cursor(payload);
        let end = c.fixed()?;
        let previous = c.fixed()?;
        let root_offset = c.fixed()?;
        let root_len = c.fixed()?;
        let entries = c.fixed()?;
        let generation = c.fixed()?;
        let level = c.byte()?;
        let algo = ArchiveAlgorithm::decode_spec(&mut c)?;
        let width = algo.width();
        let root_digest = c.digest(&algo)?;
        let prev_footer_digest = if previous != NONE {
            Some(c.digest(&algo)?)
        } else {
            None
        };
        let commit_meta = if has_commit_meta {
            let offset = c.fixed()?;
            let len = c.fixed()?;
            let digest = c.digest(&algo)?;
            Some(CommitMetaRef {
                offset,
                len,
                digest,
            })
        } else {
            None
        };
        // Remaining bytes in `c` must be the exact trailing footer_digest.
        if c.0.len() != width {
            return Err(bad("archive v3 footer body length mismatch"));
        }
        let body_len = payload.len() - width;
        let stored_footer_digest = c.digest(&algo)?;
        c.end()?;

        let computed = algo.try_digest_parts(&[&payload[..body_len], trailer], provider)?;
        let checked = computed == stored_footer_digest;

        let commit_meta_ok = match &commit_meta {
            None => true,
            Some(cm) => {
                cm.len >= 1
                    && cm.len <= MAX_COMMIT_META_BYTES as u64
                    && add(cm.offset, cm.len)? <= at
            }
        };

        if end != add(at, bytes.len() as u64)?
            || level > 15
            || generation == 0
            || (generation == 1) != (previous == NONE)
            || (previous != NONE && (previous >= at || previous < MIN_FOOTER_V3 as u64))
            || root_len < 4
            || root_len > MAX_PAGE as u64
            || add(root_offset, root_len)? > at
            || !commit_meta_ok
            || !checked
        {
            return Err(bad("archive footer bounds/checksum"));
        }

        let root = Node {
            max: None,
            offset: root_offset,
            len: root_len,
            hash: PageHash::Full(root_digest),
            bounds: None,
            cicp_bounds: None,
            filename_bounds: None,
        };
        Ok(Self {
            version: 3,
            end,
            previous,
            root,
            entries,
            level,
            generation,
            algo,
            footer_len: bytes.len() as u64,
            footer_digest: stored_footer_digest,
            prev_footer_digest,
            commit_meta,
            raw_footer: Arc::from(bytes),
        })
    }

    pub(crate) fn parse_v2_with_provider(
        bytes: &[u8],
        at: u64,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<Self> {
        if bytes.len() != FOOTER_V2 || !bytes.starts_with(MAGIC_V2) {
            return Err(bad("archive footer magic/version"));
        }
        let mut c = Cursor(&bytes[8..]);
        let end = c.fixed()?;
        let previous = c.fixed()?;
        let (root_offset, root_len) = (c.fixed()?, c.fixed()?);
        let slot: [u8; Digest::MAX_WIDTH] = c.take(Digest::MAX_WIDTH)?.try_into().unwrap();
        let entries = c.fixed()?;
        let level = c.fixed()?;
        let generation = c.fixed()?;
        let id = c.take(8)?;
        let Some(algo) = HashAlgorithm::from_wire(id[0]) else {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                format!(
                    "archive digest algorithm ID {} is not supported by this build",
                    id[0]
                ),
            ));
        };
        if id[1..] != [0; 7] {
            return Err(bad("archive footer reserved bytes"));
        }
        let root_hash = PageHash::from_v2_slot(algo, slot)?;
        let hash = c.take(SLOT)?;
        let computed = algo
            .try_digest(&bytes[..FOOTER_V2 - SLOT], provider)
            .map_err(hash_err)?;
        let checked = slot_matches_v2(hash, computed);
        c.end()?;
        let root = Node {
            max: None,
            offset: root_offset,
            len: root_len,
            hash: root_hash,
            bounds: None,
            cicp_bounds: None,
            filename_bounds: None,
        };
        if end != add(at, FOOTER_V2 as u64)?
            || level > 15
            || generation == 0
            || (previous != NONE && (previous >= at || previous < FOOTER_V2 as u64))
            || root.len < 4
            || root.len > MAX_PAGE as u64
            || add(root.offset, root.len)? > at
            || !checked
        {
            return Err(bad("archive footer bounds/checksum"));
        }
        Ok(Self {
            version: 2,
            end,
            previous,
            root,
            entries,
            level: level as u8,
            generation,
            algo: ArchiveAlgorithm::from_standard(algo),
            footer_len: FOOTER_V2 as u64,
            footer_digest: ArchiveDigest::from(computed),
            prev_footer_digest: None,
            commit_meta: None,
            raw_footer: Arc::from(bytes),
        })
    }
}

pub(crate) fn leaf(entries: &[Entry]) -> Vec<u8> {
    let has_tombstone = entries.iter().any(|e| e.tombstone);
    let extended = has_tombstone
        || entries.iter().any(|e| {
            e.fields.summary.cicp.is_some()
                || e.fields.summary.image_count.is_some()
                || !e.fields.metadata.is_empty()
        });
    let governed = entries.iter().any(|e| {
        !e.tombstone
            && e.fields
                .metadata
                .attributes()
                .contains_key(crate::policy::PROFILE)
    });
    let kind = if has_tombstone {
        TOMBSTONE_LEAF_KIND
    } else if governed {
        crate::policy::LEAF_KIND
    } else if extended {
        2
    } else {
        0
    };
    let mut out = vec![kind, 0];
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    // Six basic columns, two optional metadata columns, plus optional tombstone flag column.
    let mut cols: [Vec<u8>; 9] = std::array::from_fn(|_| Vec::new());
    let (mut key, mut offset) = (0, 0);
    for e in entries {
        put(&mut cols[0], e.key - key);
        key = e.key;
        if e.tombstone {
            put(&mut cols[1], 0);
            put(&mut cols[2], 0);
            put(&mut cols[3], 0);
            cols[4].extend_from_slice(e.checksum.as_bytes());
            put(&mut cols[5], 0);
            put(&mut cols[5], 0);
            cols[5].extend_from_slice(&[0, 0, 0]);
            put(&mut cols[5], 0);
            cols[6].push(0);
            put(&mut cols[6], 0);
            put(&mut cols[7], 0);
            cols[8].push(1);
        } else {
            put(&mut cols[1], e.offset - offset);
            offset = e.offset;
            put(&mut cols[2], e.length);
            put(&mut cols[3], e.head);
            cols[4].extend_from_slice(e.checksum.as_bytes());
            put(&mut cols[5], u64::from(e.fields.summary.width));
            put(&mut cols[5], u64::from(e.fields.summary.height));
            cols[5].extend_from_slice(&[
                e.fields.summary.channels,
                e.fields.summary.sample,
                e.fields.summary.coding,
            ]);
            put(&mut cols[5], e.fields.summary.features);
            if extended {
                cols[6].push(u8::from(e.fields.summary.cicp.is_some()));
                if let Some(c) = e.fields.summary.cicp {
                    cols[6].extend_from_slice(&[
                        c.color_primaries,
                        c.transfer_characteristics,
                        c.matrix_coefficients,
                        u8::from(c.full_range),
                    ]);
                }
                put(&mut cols[6], e.fields.summary.image_count.unwrap_or(0));
                let metadata =
                    crate::metadata::encode(&e.fields.metadata).expect("writer validated metadata");
                put(&mut cols[7], metadata.len() as u64);
                cols[7].extend_from_slice(&metadata);
            }
            if has_tombstone {
                cols[8].push(0);
            }
        }
    }
    let columns = if has_tombstone {
        9
    } else if extended {
        8
    } else {
        6
    };
    for col in &cols[..columns] {
        put(&mut out, col.len() as u64);
    }
    for col in &cols[..columns] {
        out.extend_from_slice(col);
    }
    out
}

pub(crate) fn page_header(bytes: &[u8], level: u8) -> io::Result<(usize, Cursor<'_>)> {
    let mut c = Cursor(bytes);
    let kind = c.byte()?;
    let got = c.byte()?;
    let count = u16::from_le_bytes(c.take(2)?.try_into().unwrap()) as usize;
    if bytes.len() > MAX_PAGE
        || got != level
        || if level == 0 {
            !matches!(kind, 0 | 2 | crate::policy::LEAF_KIND | TOMBSTONE_LEAF_KIND)
        } else {
            kind != 6
        }
        || count > if level == 0 { LEAF } else { FANOUT }
        || (level > 0 && count == 0)
    {
        return Err(bad("index page kind/count/level"));
    }
    Ok((count, c))
}

pub(crate) fn entries(bytes: &[u8], at: u64, algo: &ArchiveAlgorithm) -> io::Result<Vec<Entry>> {
    let (count, mut c) = page_header(bytes, 0)?;
    let kind = bytes[0];
    let has_tombstone_col = kind == TOMBSTONE_LEAF_KIND;
    let extended = kind >= 2;
    let governed = kind == crate::policy::LEAF_KIND;
    let mut has_governed_entry = false;
    let mut has_tombstone_entry = false;
    let col_count = if has_tombstone_col {
        9
    } else if extended {
        8
    } else {
        6
    };
    let mut lengths = vec![0; col_count];
    for n in &mut lengths {
        *n = usize::try_from(c.var()?).map_err(|_| bad("column size"))?;
    }
    let mut cols = Vec::new();
    for n in lengths {
        cols.push(Cursor(c.take(n)?));
    }
    c.end()?;
    let mut out = Vec::with_capacity(count);
    let (mut key, mut offset, mut prior_end) = (0u64, 0u64, 0u64);
    for i in 0..count {
        let dk = cols[0].var()?;
        if i > 0 && dk == 0 {
            return Err(bad("unordered archive keys"));
        }
        key = add(key, dk)?;
        let doff = cols[1].var()?;
        let length = cols[2].var()?;
        let head = cols[3].var()?;
        let checksum = cols[4].digest(algo)?;
        let mut summary = Summary {
            width: u32::try_from(cols[5].var()?).map_err(|_| bad("summary width"))?,
            height: u32::try_from(cols[5].var()?).map_err(|_| bad("summary height"))?,
            channels: cols[5].byte()?,
            sample: cols[5].byte()?,
            coding: cols[5].byte()?,
            features: cols[5].var()?,
            cicp: None,
            image_count: None,
        };
        let metadata = if extended {
            summary.cicp = match cols[6].byte()? {
                0 => None,
                1 => {
                    let b = cols[6].take(4)?;
                    if b[3] > 1 {
                        return Err(bad("CICP range flag"));
                    }
                    Some(imij::Cicp {
                        color_primaries: b[0],
                        transfer_characteristics: b[1],
                        matrix_coefficients: b[2],
                        full_range: b[3] != 0,
                    })
                }
                _ => return Err(bad("CICP presence flag")),
            };
            let image_count = cols[6].var()?;
            summary.image_count = (image_count != 0).then_some(image_count);
            let len = usize::try_from(cols[7].var()?).map_err(|_| bad("index metadata size"))?;
            let encoded = cols[7].take(len)?;
            crate::metadata::decode(encoded)?
        } else {
            EntryMetadata::default()
        };
        let tombstone = if has_tombstone_col {
            match cols[8].byte()? {
                0 => false,
                1 => true,
                _ => return Err(bad("invalid tombstone flag byte")),
            }
        } else {
            false
        };

        if tombstone {
            has_tombstone_entry = true;
            if doff != 0
                || length != 0
                || head != 0
                || checksum.as_bytes().iter().any(|&b| b != 0)
                || summary != Summary::default()
                || !metadata.is_empty()
            {
                return Err(bad("noncanonical tombstone entry"));
            }
            out.push(Entry {
                owner: None,
                key,
                offset: 0,
                length: 0,
                head: 0,
                checksum,
                fields: crate::BlobMetadata { summary, metadata },
                tombstone: true,
            });
        } else {
            if crate::policy::declaration(&metadata)?.is_some() {
                if !governed && !has_tombstone_col {
                    return Err(bad("governed entry requires a governed index leaf"));
                }
                has_governed_entry = true;
            }
            offset = add(offset, doff)?;
            let end = add(offset, length)?;
            if head > length || end > at || offset < prior_end {
                return Err(bad("entry bounds"));
            }
            prior_end = end;
            out.push(Entry {
                owner: None,
                key,
                offset,
                length,
                head,
                checksum,
                fields: crate::BlobMetadata { summary, metadata },
                tombstone: false,
            });
        }
    }
    for c in cols {
        c.end()?;
    }
    if governed && !has_governed_entry {
        return Err(bad("governed index leaf has no declaration"));
    }
    if has_tombstone_col && !has_tombstone_entry {
        return Err(bad("tombstone index leaf has no tombstone"));
    }
    Ok(out)
}

pub(crate) fn children(
    bytes: &[u8],
    level: u8,
    at: u64,
    algo: &ArchiveAlgorithm,
) -> io::Result<Vec<Node>> {
    let (count, mut c) = page_header(bytes, level)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut n = Node::read(&mut c, algo)?;
        n.bounds = Some(Bounds::read(&mut c)?);
        n.cicp_bounds = Some(CicpBounds::read(&mut c)?);
        n.filename_bounds = Some(FilenameBounds::read(&mut c)?);
        if n.len < 4
            || n.len > MAX_PAGE as u64
            || add(n.offset, n.len)? > at
            || out.last().is_some_and(|p: &Node| p.max >= n.max)
        {
            return Err(bad("index child bounds/order"));
        }
        out.push(n);
    }
    c.end()?;
    Ok(out)
}

#[cfg(test)]
mod leaf_tests {
    use super::*;
    use crate::Value;

    fn entry(key: u64, metadata: EntryMetadata) -> Entry {
        Entry {
            owner: None,
            key,
            offset: key,
            length: 1,
            head: 0,
            checksum: ArchiveDigest::from(
                Digest::from_bytes(HashAlgorithm::Xxh3_128, &[0; 16]).unwrap(),
            ),
            fields: crate::BlobMetadata {
                summary: Summary::default(),
                metadata,
            },
            tombstone: false,
        }
    }

    #[test]
    fn basic_and_metadata_leaves_roundtrip_and_retired_kind_3_fails_closed() {
        let algo = ArchiveAlgorithm::from_standard(HashAlgorithm::Xxh3_128);
        let basic = leaf(&[entry(0, EntryMetadata::default())]);
        let mut expected = vec![0, 0, 1, 0, 1, 1, 1, 1, 16, 6, 0, 0, 1, 0];
        expected.extend_from_slice(&[0; 22]);
        assert_eq!(basic, expected);
        let mut meta = EntryMetadata::default();
        meta.set_filename(Some("variants/photo.imij".into()));
        meta.insert("codec-name".into(), Value::Text("zenjpeg".into()));
        let original: Vec<_> = (0..256).map(|key| entry(key, meta.clone())).collect();
        let bytes = leaf(&original);
        assert_eq!(bytes[0], 2);
        assert!(bytes.len() <= MAX_PAGE);
        assert_eq!(entries(&bytes, 256, &algo).unwrap(), original);
        // Retired dictionary leaf kind 3 fails closed.
        let mut retired = bytes.clone();
        retired[0] = 3;
        assert!(entries(&retired, 256, &algo).is_err());
    }

    #[test]
    fn governed_leaf_requires_its_tag_and_complete_declaration() {
        use crate::policy::{LEAF_KIND, POLICY, PROFILE};

        let algo = ArchiveAlgorithm::from_standard(HashAlgorithm::Xxh3_128);
        let mut metadata = EntryMetadata::default();
        metadata.insert(PROFILE.into(), Value::Unsigned(1));
        metadata.insert(POLICY.into(), Value::Text("test revision 1".into()));
        let mut page = leaf(&[
            entry(0, metadata.clone()),
            entry(1, EntryMetadata::default()),
        ]);
        assert_eq!(page[0], LEAF_KIND);
        let parsed = entries(&page, 2, &algo).unwrap();
        assert_eq!(parsed[0].access_policy(), Some((1, "test revision 1")));
        assert!(parsed[1].access_policy().is_none());
        page[0] = 2;
        assert!(entries(&page, 2, &algo).is_err());

        metadata.remove(POLICY);
        assert!(entries(&leaf(&[entry(0, metadata)]), 1, &algo).is_err());

        let mut metadata = EntryMetadata::default();
        metadata.set_filename(Some("ordinary".into()));
        let mut page = leaf(&[entry(0, metadata)]);
        assert_eq!(page[0], 2);
        page[0] = LEAF_KIND;
        assert!(entries(&page, 1, &algo).is_err());
    }

    #[test]
    fn tombstone_leaf_kind_9_roundtrips_and_enforces_canonical_tombstones() {
        let algo = ArchiveAlgorithm::from_standard(HashAlgorithm::Xxh3_128);
        let rows = vec![
            entry(1, EntryMetadata::default()),
            Entry::tombstone(5, algo.clone()),
            entry(9, EntryMetadata::default()),
        ];
        let mut page = leaf(&rows);
        assert_eq!(page[0], TOMBSTONE_LEAF_KIND);
        let parsed = entries(&page, 100, &algo).unwrap();
        assert_eq!(parsed, rows);

        // Corrupting tombstone flag byte fails closed.
        let last = page.len() - 1;
        page[last] = 2;
        assert!(entries(&page, 100, &algo).is_err());

        // Kind 9 without any tombstones fails closed.
        let mut no_tomb = leaf(&[entry(1, EntryMetadata::default())]);
        no_tomb[0] = TOMBSTONE_LEAF_KIND;
        assert!(entries(&no_tomb, 100, &algo).is_err());
    }
}
