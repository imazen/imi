use crate::EntryMetadata;
use crate::commit::{
    CommitMetadata, CommitSignature, CommitSigner, MAX_SIGNATURES, build_signing_payload,
    encode_commit_cbor,
};
use crate::wire::*;
use imij::{HashAlgorithm, HashProvider, Hasher};
use std::io::{self, Read, Write};
use std::sync::Arc;

/// Where a segment's index pages go in the file. Both are the same format;
/// every reader reads either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexPlacement {
    /// Each page as soon as it fills, between blobs. Memory holds one leaf
    /// and at most 127 nodes per level.
    #[default]
    Interleaved,
    /// Every page at commit, after the segment's last blob: the leaves in key
    /// order, then each branch level in key order, the root last, then the
    /// footer. One tail read then holds the footer and the branch levels
    /// (about 0.4 bytes per entry), and the leaves of a key range are one
    /// contiguous byte range. Memory holds the segment's encoded leaf pages
    /// until commit (about 26 bytes per entry without metadata).
    AtCommit,
}

/// Append-only archive writer producing tamper-evident `IMIJSET\x03` generations.
/// Input keys must increase strictly within a segment.
/// The sink needs only Write. Memory holds one leaf and at most 127 nodes per level
/// ([`IndexPlacement::Interleaved`], the default).
/// An I/O error poisons this writer; an earlier committed generation stays usable.
pub struct Writer<W> {
    sink: W,
    pos: u64,
    previous: u64,
    prev_raw_footer: Option<Arc<[u8]>>,
    generation: u64,
    count: u64,
    last: Option<u64>,
    leaf: Vec<Entry>,
    leaf_budget: usize,
    levels: Vec<Vec<Node>>,
    poisoned: bool,
    placement: IndexPlacement,
    /// [`IndexPlacement::AtCommit`]: encoded leaf pages and their descriptors.
    held: Vec<HeldLeaf>,
    packer: Option<imij::byte_pack::MinlzPacker>,
    /// The digest algorithm of this segment's blobs, pages, and footer.
    algo: HashAlgorithm,
    /// Optional external digest provider for DI-only algorithms or hardware overrides.
    hash_provider: Option<Arc<dyn HashProvider>>,
    /// Cached blob streaming hasher reused across entries via `Hasher::reset`.
    blob_hasher: Option<Hasher>,
    /// Optional per-generation commit metadata stored in `commit_meta` CBOR.
    commit_meta: Option<CommitMetadata>,
    /// Optional detached commit signers invoked at `finish`.
    commit_signers: Vec<Arc<dyn CommitSigner>>,
}

/// A leaf page held until commit.
struct HeldLeaf {
    bytes: Vec<u8>,
    max: u64,
    bounds: Option<Bounds>,
    cicp_bounds: Option<CicpBounds>,
    filename_bounds: Option<FilenameBounds>,
}

impl<W: Write> Writer<W> {
    /// The sink must be empty and positioned at byte zero.
    pub fn new(sink: W) -> Self {
        Self::at(sink, 0, NONE, None, 1, HashAlgorithm::DEFAULT)
    }

    /// The sink must be positioned at `start`, at or beyond the committed end.
    /// No old byte is rewritten. Trailing incomplete writes can be left in place.
    ///
    /// Inherits `previous.algorithm()` by default so appending onto a cryptographic
    /// archive never silently downgrades to `XXH3-128` (override with
    /// [`Self::with_hash_algorithm`] before the first entry if desired). The new
    /// `IMIJSET\x03` footer cryptographically hash-chains `previous`'s raw footer
    /// bytes under this segment's algorithm.
    pub fn append(sink: W, previous: &Snapshot, start: u64) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if start < previous.end {
                return Err(bad("append would overwrite committed bytes"));
            }
            Ok(Self::at(
                sink,
                start,
                previous.end,
                Some(Arc::clone(&previous.raw_footer)),
                add(previous.generation, 1)?,
                previous.algorithm(),
            ))
        })
    }

    fn at(
        sink: W,
        pos: u64,
        previous: u64,
        prev_raw_footer: Option<Arc<[u8]>>,
        generation: u64,
        algo: HashAlgorithm,
    ) -> Self {
        Self {
            sink,
            pos,
            previous,
            prev_raw_footer,
            generation,
            count: 0,
            last: None,
            leaf: Vec::with_capacity(LEAF),
            leaf_budget: 128,
            levels: Vec::new(),
            poisoned: false,
            placement: IndexPlacement::Interleaved,
            held: Vec::new(),
            packer: None,
            algo,
            hash_provider: None,
            blob_hasher: None,
            commit_meta: None,
            commit_signers: Vec::new(),
        }
    }

    /// The digest algorithm of this segment's blobs, pages, and footer
    /// (`XXH3-128` for [`Self::new`], or `previous.algorithm()` for
    /// [`Self::append`]); call before the first entry.
    pub fn with_hash_algorithm(mut self, algorithm: HashAlgorithm) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if self.count != 0 {
                return Err(bad("hash algorithm after the first entry"));
            }
            self.algo = algorithm;
            self.blob_hasher = None;
            Ok(self)
        })
    }

    pub fn hash_algorithm(&self) -> HashAlgorithm {
        self.algo
    }

    /// Attach an external [`HashProvider`] for DI-only algorithms (`SHA-256`,
    /// `SHA-384`, `SHA-512`) or hardware-accelerated overrides; before the first
    /// entry.
    pub fn with_hash_provider(mut self, provider: Arc<dyn HashProvider>) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if self.count != 0 {
                return Err(bad("hash provider after the first entry"));
            }
            self.hash_provider = Some(provider);
            self.blob_hasher = None;
            Ok(self)
        })
    }

    pub fn hash_provider(&self) -> Option<&dyn HashProvider> {
        self.hash_provider.as_deref()
    }

    pub(crate) fn shared_hash_provider(&self) -> Option<Arc<dyn HashProvider>> {
        self.hash_provider.clone()
    }

    /// Attach optional per-generation commit metadata (timestamp, author,
    /// message, custom typed attributes) stored in the v3 `commit_meta` CBOR blob.
    ///
    /// Any pre-populated signatures on `metadata` are rejected; attach signers
    /// with [`Self::with_commit_signer`] so signatures cover the finalized root
    /// and hash-chain digest.
    pub fn with_commit_metadata(mut self, metadata: CommitMetadata) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if !metadata.signatures().is_empty() {
                return Err(bad(
                    "commit metadata signatures must be produced via with_commit_signer",
                ));
            }
            // Validate CBOR encoding eagerly so bad metadata fails before writing blobs.
            encode_commit_cbor(&metadata, false)?;
            self.commit_meta = Some(metadata);
            Ok(self)
        })
    }

    /// Attach a detached commit signer invoked during [`Self::finish`].
    /// May be called multiple times (up to 16 distinct `(scheme, key_id)` pairs)
    /// for hybrid classical + post-quantum or multi-party commit signatures.
    pub fn with_commit_signer(mut self, signer: Arc<dyn CommitSigner>) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if self.commit_signers.len() >= MAX_SIGNATURES {
                return Err(bad("too many commit signers"));
            }
            if self
                .commit_signers
                .iter()
                .any(|s| s.scheme() == signer.scheme() && s.key_id() == signer.key_id())
            {
                return Err(bad("duplicate commit signer (scheme, key_id)"));
            }
            // Validate scheme and key_id eagerly using a 1-byte probe.
            CommitSignature::new_io(
                signer.scheme().to_owned(),
                signer.key_id().to_owned(),
                vec![0],
            )?;
            self.commit_signers.push(signer);
            Ok(self)
        })
    }

    /// Choose where this segment's index pages go; before the first insert.
    pub fn with_index_placement(mut self, placement: IndexPlacement) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if self.count != 0 {
                return Err(bad("index placement after the first entry"));
            }
            self.placement = placement;
            Ok(self)
        })
    }

    /// Enable independent MinLZ packing for index pages before the first entry.
    ///
    /// The writer emits a packed page only when the complete wrapper is
    /// smaller. Readers need packed-page support to open or traverse one.
    pub fn with_packed_index(mut self, enabled: bool) -> crate::SetResult<Self> {
        crate::trace_io(|| {
            if self.count != 0 {
                return Err(bad("index packing after the first entry"));
            }
            self.packer = enabled.then(imij::byte_pack::MinlzPacker::default);
            Ok(self)
        })
    }

    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        let end = add(self.pos, bytes.len() as u64)?;
        self.sink.write_all(bytes)?;
        self.pos = end;
        Ok(())
    }

    /// Record an explicit tombstone deleting `key` in this generation without
    /// rewriting prior generations. Keys (including inserts and deletes) must
    /// still increase strictly within a segment.
    ///
    /// Readers hide any earlier generation's entry for `key` while preserving
    /// it for historical time-travel opens (`OpenOptions::at_generation` /
    /// `OpenOptions::at_commit`). Compaction removes tombstoned keys.
    pub fn delete(&mut self, key: u64) -> crate::SetResult<()> {
        crate::trace_io(|| {
            if self.poisoned {
                return Err(bad("writer failed earlier"));
            }
            if self.last.is_some_and(|k| key <= k) {
                return Err(bad("keys must increase within a segment"));
            }
            let digest_width = self.algo.width();
            let cost = 32 + digest_width;
            self.poisoned = true;
            if self.leaf_budget + cost > MAX_PAGE {
                self.flush_leaf()?;
            }
            self.leaf.push(Entry::tombstone(key, self.algo));
            self.leaf_budget += cost;
            self.last = Some(key);
            self.count = add(self.count, 1)?;
            if self.leaf.len() == LEAF {
                self.flush_leaf()?;
            }
            self.poisoned = false;
            Ok(())
        })
    }

    /// Copy exactly `length` bytes, calculating the checksum without holding the blob.
    /// `head_size` is a caller-provided image prefix hint; zero means unknown.
    /// Header summaries are caller declarations, not independently decoded here.
    pub fn insert<R: Read>(
        &mut self,
        key: u64,
        length: u64,
        head_size: u64,
        summary: Summary,
        source: &mut R,
    ) -> crate::SetResult<()> {
        self.insert_with_metadata(
            key,
            length,
            head_size,
            summary,
            &EntryMetadata::default(),
            source,
        )
    }

    /// Copy a blob with optional filename and typed index attributes.
    /// Metadata is bounded and checked before any blob bytes are consumed.
    pub fn insert_with_metadata<R: Read>(
        &mut self,
        key: u64,
        length: u64,
        head_size: u64,
        summary: Summary,
        metadata: &EntryMetadata,
        source: &mut R,
    ) -> crate::SetResult<()> {
        self.insert_stream_with_metadata(key, head_size, summary, metadata, |out| {
            let mut remaining = length;
            let mut buffer = [0u8; 64 * 1024];
            while remaining > 0 {
                let n = usize::try_from(remaining.min(buffer.len() as u64)).unwrap();
                source.read_exact(&mut buffer[..n])?;
                out.write_all(&buffer[..n])?;
                remaining -= n as u64;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Cooperatively cancellable, `whereat`-traced variant of [`Self::insert_with_metadata`].
    /// Checks `stop` before starting and every 64 KiB copied chunk (`<= 20 ms` latency).
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_stop<R: Read>(
        &mut self,
        key: u64,
        length: u64,
        head_size: u64,
        summary: Summary,
        metadata: &EntryMetadata,
        source: &mut R,
        stop: &dyn how_far::Stop,
    ) -> crate::SetResult<()> {
        crate::check_stop(stop)?;
        let mut cancelled = false;
        let res = self.insert_stream_with_metadata(key, head_size, summary, metadata, |out| {
            let mut remaining = length;
            let mut buffer = [0u8; 64 * 1024];
            while remaining > 0 {
                if stop.check().is_err() {
                    cancelled = true;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
                }
                let n = usize::try_from(remaining.min(buffer.len() as u64)).unwrap();
                source.read_exact(&mut buffer[..n])?;
                out.write_all(&buffer[..n])?;
                remaining -= n as u64;
            }
            Ok(())
        });
        if cancelled {
            return Err(whereat::at!(crate::SetError::Cancelled));
        }
        res?;
        Ok(())
    }

    /// Let an encoder stream a blob of initially unknown length directly to the sink.
    /// A failed callback leaves uncommitted bytes and poisons this writer.
    pub fn insert_stream<F>(
        &mut self,
        key: u64,
        head_size: u64,
        summary: Summary,
        write_blob: F,
    ) -> crate::SetResult<u64>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        self.insert_stream_with_metadata(
            key,
            head_size,
            summary,
            &EntryMetadata::default(),
            write_blob,
        )
    }

    /// Stream a plaintext nested archive containing the held-out images and scores.
    /// Put the public policy and split revision in `split_policy`.
    pub fn insert_governed_scope<F>(
        &mut self,
        key: u64,
        split_policy: &str,
        write_archive: F,
    ) -> crate::SetResult<u64>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        let mut metadata = EntryMetadata::default();
        metadata.insert(
            crate::policy::PROFILE.into(),
            crate::Value::Unsigned(crate::policy::PLAINTEXT),
        );
        metadata.insert(
            crate::policy::POLICY.into(),
            crate::Value::Text(split_policy.into()),
        );
        self.insert_stream_with_metadata(key, 0, Summary::default(), &metadata, write_archive)
    }

    /// Stream a blob with optional index metadata; metadata is never injected into its bytes.
    pub fn insert_stream_with_metadata<F>(
        &mut self,
        key: u64,
        head_size: u64,
        summary: Summary,
        metadata: &EntryMetadata,
        write_blob: F,
    ) -> crate::SetResult<u64>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        self.write_indexed_blob(key, head_size, summary, metadata, write_blob)
            .map(|binding| binding.length)
    }

    /// Write the payload once and return its binding for later entries.
    pub fn insert_blob(
        &mut self,
        key: u64,
        fields: &crate::BlobMetadata,
        bytes: &[u8],
    ) -> crate::SetResult<crate::BlobRef> {
        self.insert_blob_stream(key, 0, fields, |out| out.write_all(bytes))
    }

    /// Stream a payload of unknown length. Use zero if there is no prefix hint.
    pub fn insert_blob_stream<F>(
        &mut self,
        key: u64,
        head_size: u64,
        fields: &crate::BlobMetadata,
        write_blob: F,
    ) -> crate::SetResult<crate::BlobRef>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        self.write_indexed_blob(key, head_size, fields.summary, &fields.metadata, write_blob)
    }

    fn write_indexed_blob<F>(
        &mut self,
        key: u64,
        head_size: u64,
        summary: Summary,
        metadata: &EntryMetadata,
        write_blob: F,
    ) -> crate::SetResult<crate::BlobRef>
    where
        F: FnOnce(&mut dyn Write) -> io::Result<()>,
    {
        crate::trace_io(|| {
            if self.poisoned {
                return Err(bad("writer failed earlier"));
            }
            if summary.image_count == Some(0) {
                return Err(bad("zero image count"));
            }
            crate::policy::declaration(metadata)?;
            let encoded_metadata = crate::metadata::encode(metadata)?;
            // Budget all scalar columns plus optional tombstone column byte
            // (10*4 varints + 23 summary + 15 cicp/count + 3 meta len + 1 tombstone = 82 + width).
            let digest_width = self.algo.width();
            let overhead = 82 + digest_width;
            let cost = overhead + encoded_metadata.len();
            if self.last.is_some_and(|k| key <= k) {
                return Err(bad("keys must increase within a segment"));
            }
            self.poisoned = true;
            if self.leaf_budget + cost > MAX_PAGE {
                self.flush_leaf()?;
            }
            let offset = self.pos;
            let hash = match &mut self.blob_hasher {
                Some(h) => {
                    h.reset().map_err(hash_err)?;
                    h
                }
                slot @ None => {
                    *slot = Some(
                        Hasher::try_new(self.algo, self.hash_provider.as_deref())
                            .map_err(hash_err)?,
                    );
                    slot.as_mut().unwrap()
                }
            };
            let mut counted = BlobWriter {
                sink: &mut self.sink,
                length: 0,
                hash,
            };
            write_blob(&mut counted)?;
            let length = counted.length;
            let checksum = counted.hash.finish().map_err(hash_err)?;
            if head_size > length {
                return Err(bad("head size exceeds blob"));
            }
            self.pos = add(offset, length)?;
            self.leaf.push(Entry {
                owner: None,
                key,
                offset,
                length,
                head: head_size,
                checksum,
                fields: crate::BlobMetadata {
                    summary,
                    metadata: metadata.clone(),
                },
                tombstone: false,
            });
            self.leaf_budget += cost;
            self.last = Some(key);
            self.count = add(self.count, 1)?;
            if self.leaf.len() == LEAF {
                self.flush_leaf()?;
            }
            self.poisoned = false;
            Ok(crate::BlobRef {
                key,
                length,
                checksum,
            })
        })
    }

    fn stored_page(&mut self, bytes: Vec<u8>) -> io::Result<Vec<u8>> {
        if bytes.len() > MAX_PAGE {
            return Err(bad("index page too large"));
        }
        if let Some(packer) = &mut self.packer
            && let Some(mut packed) = packer.pack(&bytes).map_err(io::Error::other)?
            && packed.len() + 1 < bytes.len()
        {
            packed.try_reserve(1).map_err(io::Error::other)?;
            packed.insert(0, PACKED_PAGE);
            return Ok(packed);
        }
        Ok(bytes)
    }

    fn page(
        &mut self,
        bytes: Vec<u8>,
        max: u64,
        bounds: Option<Bounds>,
        cicp_bounds: Option<CicpBounds>,
        filename_bounds: Option<FilenameBounds>,
    ) -> io::Result<Node> {
        let n = Node {
            max: Some(max),
            offset: self.pos,
            len: bytes.len() as u64,
            hash: self
                .algo
                .try_digest(&bytes, self.hash_provider.as_deref())
                .map_err(hash_err)?,
            bounds,
            cicp_bounds,
            filename_bounds,
        };
        self.write(&bytes)?;
        Ok(n)
    }

    fn push(&mut self, level: usize, node: Node) -> io::Result<()> {
        if level >= 16 {
            return Err(bad("archive index too deep"));
        }
        while self.levels.len() <= level {
            self.levels.push(Vec::with_capacity(FANOUT));
        }
        self.levels[level].push(node);
        if self.levels[level].len() == FANOUT {
            let node = self.flush_level(level)?;
            self.push(level + 1, node)?;
        }
        Ok(())
    }

    fn flush_leaf(&mut self) -> io::Result<()> {
        let max = self.leaf.last().map_or(0, |e| e.key);
        let bounds = Bounds::from_entries(&self.leaf);
        let cicp_bounds = CicpBounds::from_entries(&self.leaf);
        let filename_bounds = FilenameBounds::from_entries(&self.leaf);
        let bytes = leaf(&self.leaf);
        let bytes = self.stored_page(bytes)?;
        self.leaf.clear();
        self.leaf_budget = 128;
        if self.placement == IndexPlacement::AtCommit {
            self.held.push(HeldLeaf {
                bytes,
                max,
                bounds,
                cicp_bounds,
                filename_bounds,
            });
            return Ok(());
        }
        let node = self.page(bytes, max, bounds, cicp_bounds, filename_bounds)?;
        self.push(0, node)
    }

    fn flush_level(&mut self, level: usize) -> io::Result<Node> {
        let nodes = std::mem::take(&mut self.levels[level]);
        self.branch(level, nodes)
    }

    /// Writes the branch page at `level + 1` over `nodes`.
    fn branch(&mut self, level: usize, nodes: Vec<Node>) -> io::Result<Node> {
        let bounds = Bounds::from_nodes(&nodes).ok_or_else(|| bad("missing child bounds"))?;
        let cicp_bounds =
            CicpBounds::from_nodes(&nodes).ok_or_else(|| bad("missing child CICP bounds"))?;
        let filename_bounds = FilenameBounds::from_nodes(&nodes)
            .ok_or_else(|| bad("missing child filename bounds"))?;
        let mut bytes = vec![6, (level + 1) as u8];
        bytes.extend_from_slice(&(nodes.len() as u16).to_le_bytes());
        let max = nodes.last().unwrap().max.expect("child maximum");
        for n in &nodes {
            n.write(&mut bytes);
            n.bounds.expect("writer child bounds").write(&mut bytes);
            n.cicp_bounds
                .expect("writer child CICP bounds")
                .write(&mut bytes);
            n.filename_bounds
                .expect("writer child filename bounds")
                .write(&mut bytes);
        }
        let bytes = self.stored_page(bytes)?;
        self.page(
            bytes,
            max,
            Some(bounds),
            Some(cicp_bounds),
            Some(filename_bounds),
        )
    }

    fn finalize_commit(&mut self, root: Node, level: u8) -> io::Result<Snapshot> {
        let provider = self.hash_provider.as_deref();
        let prev_footer_digest = match &self.prev_raw_footer {
            Some(raw) => Some(self.algo.try_digest(raw, provider).map_err(hash_err)?),
            None => None,
        };

        let has_fields = self
            .commit_meta
            .as_ref()
            .is_some_and(|m| !m.is_empty_unsigned());
        let commit_meta_ref = if has_fields || !self.commit_signers.is_empty() {
            let mut meta = self.commit_meta.take().unwrap_or_default();
            if !self.commit_signers.is_empty() {
                let unsigned_cbor = encode_commit_cbor(&meta, false)?;
                let payload = build_signing_payload(
                    self.generation,
                    self.count,
                    self.algo,
                    root.hash,
                    prev_footer_digest,
                    &unsigned_cbor,
                )?;
                let signers = std::mem::take(&mut self.commit_signers);
                for signer in signers {
                    let sig_bytes = signer.sign(&payload)?;
                    let sig = CommitSignature::new_io(
                        signer.scheme().to_owned(),
                        signer.key_id().to_owned(),
                        sig_bytes,
                    )?;
                    meta.push_signature(sig)?;
                }
            }
            let full_cbor = encode_commit_cbor(&meta, true)?;
            let cm_digest = self
                .algo
                .try_digest(&full_cbor, self.hash_provider.as_deref())
                .map_err(hash_err)?;
            let cm_offset = self.pos;
            self.write(&full_cbor)?;
            Some(CommitMetaRef {
                offset: cm_offset,
                len: full_cbor.len() as u64,
                digest: cm_digest,
            })
        } else {
            self.commit_meta = None;
            None
        };

        let (snapshot, footer) = Snapshot::build_v3(
            self.pos,
            self.previous,
            root,
            self.count,
            level,
            self.generation,
            self.algo,
            prev_footer_digest,
            commit_meta_ref,
            self.hash_provider.as_deref(),
        )?;
        self.write(&footer)?;
        self.sink.flush()?;
        Ok(snapshot)
    }

    /// Commit one `IMIJSET\x03` segment. Flushes the sink; durability/fsync is
    /// the caller's policy.
    pub fn finish(mut self) -> crate::SetResult<(W, Snapshot)> {
        crate::trace_io(|| {
            if self.poisoned {
                return Err(bad("writer failed earlier"));
            }
            if !self.leaf.is_empty() || self.count == 0 {
                self.flush_leaf()?;
            }
            if self.placement == IndexPlacement::AtCommit {
                return self.finish_at_commit();
            }
            let mut level = 0;
            loop {
                let higher = self.levels.iter().skip(level + 1).any(|v| !v.is_empty());
                if !higher && self.levels[level].len() == 1 {
                    break;
                }
                if !self.levels[level].is_empty() {
                    let n = self.flush_level(level)?;
                    self.push(level + 1, n)?;
                }
                level += 1;
            }
            let root = self.levels[level].pop().unwrap();
            let snapshot = self.finalize_commit(root, level as u8)?;
            Ok((self.sink, snapshot))
        })
    }

    /// [`IndexPlacement::AtCommit`]: the held leaves, then each branch level
    /// in level order (the same chunks of 128 children the interleaved
    /// writer makes), the root last, then optional `commit_meta` and the v3 footer.
    fn finish_at_commit(mut self) -> io::Result<(W, Snapshot)> {
        let held = std::mem::take(&mut self.held);
        let mut nodes = Vec::with_capacity(held.len());
        for h in held {
            nodes.push(self.page(h.bytes, h.max, h.bounds, h.cicp_bounds, h.filename_bounds)?);
        }
        let mut level = 0;
        while nodes.len() > 1 {
            if level >= 15 {
                return Err(bad("archive index too deep"));
            }
            let mut parents = Vec::with_capacity(nodes.len().div_ceil(FANOUT));
            let mut rest = nodes.into_iter().peekable();
            while rest.peek().is_some() {
                let chunk: Vec<Node> = rest.by_ref().take(FANOUT).collect();
                parents.push(self.branch(level, chunk)?);
            }
            nodes = parents;
            level += 1;
        }
        let root = nodes.pop().unwrap();
        let snapshot = self.finalize_commit(root, level as u8)?;
        Ok((self.sink, snapshot))
    }
}

struct BlobWriter<'a, W> {
    sink: &'a mut W,
    length: u64,
    hash: &'a mut Hasher,
}

impl<W: Write> Write for BlobWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let limit = add(self.length, buf.len() as u64)?;
        let n = self.sink.write(buf)?;
        if n > buf.len() {
            return Err(bad("invalid sink byte count"));
        }
        self.length = limit - (buf.len() - n) as u64;
        self.hash.update(&buf[..n]).map_err(hash_err)?;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.sink.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OpenOptions;
    use imij::planes::SliceReader;
    use imij::{CheckDescriptor, Digest, Error as ImiError, HashProvider, HashStream};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSha256 {
        starts: AtomicUsize,
        oneshots: AtomicUsize,
    }

    struct CountingStream(Vec<u8>);

    impl HashStream for CountingStream {
        fn update(&mut self, data: &[u8]) -> Result<(), ImiError> {
            self.0.extend_from_slice(data);
            Ok(())
        }
        fn finish_into(&self, out: &mut [u8]) -> Result<usize, ImiError> {
            let d = Digest::blake3_256(&self.0);
            out[..32].copy_from_slice(d.as_bytes());
            Ok(32)
        }
        fn reset(&mut self) -> Result<(), ImiError> {
            self.0.clear();
            Ok(())
        }
    }

    impl HashProvider for CountingSha256 {
        fn supports(&self, desc: CheckDescriptor<'_>) -> Result<bool, ImiError> {
            Ok(desc.suite_id == 3 && desc.result_bytes == 32)
        }
        fn start(
            &self,
            desc: CheckDescriptor<'_>,
        ) -> Result<Option<Box<dyn HashStream>>, ImiError> {
            if desc.suite_id == 3 && desc.result_bytes == 32 {
                self.starts.fetch_add(1, Ordering::SeqCst);
                Ok(Some(Box::new(CountingStream(Vec::new()))))
            } else {
                Ok(None)
            }
        }
        fn digest_into(
            &self,
            desc: CheckDescriptor<'_>,
            data: &[u8],
            out: &mut [u8],
        ) -> Result<Option<usize>, ImiError> {
            if desc.suite_id == 3 && desc.result_bytes == 32 {
                self.oneshots.fetch_add(1, Ordering::SeqCst);
                let d = Digest::blake3_256(data);
                out[..32].copy_from_slice(d.as_bytes());
                Ok(Some(32))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn writer_reuses_blob_hasher_across_entries_and_uses_oneshot_for_pages() {
        let provider = Arc::new(CountingSha256 {
            starts: AtomicUsize::new(0),
            oneshots: AtomicUsize::new(0),
        });
        let mut writer = Writer::new(Vec::new())
            .with_hash_algorithm(HashAlgorithm::Sha256)
            .unwrap()
            .with_hash_provider(provider.clone())
            .unwrap();
        for i in 0..12u64 {
            let payload = format!("blob-entry-{i:04}-payload");
            let mut slice = payload.as_bytes();
            writer
                .insert(i, slice.len() as u64, 0, Summary::default(), &mut slice)
                .unwrap();
        }
        let (bytes, snap) = writer.finish().unwrap();
        assert_eq!(snap.entries, 12);
        // Only ONE streaming HashStream allocation for all 12 blobs!
        // Pages + footer use zero-alloc one-shot `digest_into` (or at most one
        // streaming footer hash).
        assert!(
            provider.starts.load(Ordering::SeqCst) <= 2,
            "expected cached blob hasher reuse, saw {} start() calls",
            provider.starts.load(Ordering::SeqCst)
        );
        assert!(
            provider.oneshots.load(Ordering::SeqCst) >= 1,
            "expected one-shot digest_into for pages"
        );

        let mut reader = OpenOptions::new()
            .hash_provider(provider)
            .open(SliceReader::new(&bytes))
            .unwrap();
        for i in 0..12u64 {
            let entry = reader.get(i).unwrap().unwrap();
            let got = reader.read_entry_bounded(&entry, 128).unwrap();
            assert_eq!(got, format!("blob-entry-{i:04}-payload").as_bytes());
        }
    }
}
