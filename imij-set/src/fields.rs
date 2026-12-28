//! One description per blob. Standard fields keep their compact index columns.
use crate::{
    Digest, Entry, EntryMetadata, HashAlgorithm, HashProvider, Reader, SetResult, Summary, Value,
    trace_io,
    wire::{Cursor, bad, hash_err},
};
use imij::science::{CborLimits, CborReader};
use std::io;

const LINK: &str = "imij.link.";
const CBOR: &str = "imij.cbor.";
const SCORE: &str = "imij.score.";
const VERSION: &str = "imij.version.";
const REFERENCE: &str = "imij.reference.";
pub(crate) const DIGEST_SAMPLES: &str = "imij.digest.samples";
pub(crate) const DIGEST_INTERP: &str = "imij.digest.interp";
pub(crate) const DIGEST_META: &str = "imij.digest.meta";

fn encode_facet_digest(digest: Digest) -> Value {
    let mut bytes = Vec::with_capacity(1 + digest.as_bytes().len());
    bytes.push(digest.algorithm().wire());
    bytes.extend_from_slice(digest.as_bytes());
    Value::Bytes(bytes)
}

fn decode_facet_digest(value: &Value) -> io::Result<Digest> {
    let Value::Bytes(bytes) = value else {
        return Err(bad("expected facet digest bytes"));
    };
    let (&wire, rest) = bytes
        .split_first()
        .ok_or_else(|| bad("empty facet digest"))?;
    let Some(algo) = HashAlgorithm::from_wire(wire) else {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("facet digest algorithm ID {wire} is not supported by this build"),
        ));
    };
    Digest::from_bytes(algo, rest).ok_or_else(|| bad("invalid facet digest width"))
}

/// Indexed semantic facets of an IMI image stored in leaf metadata so tools can
/// compare generations without reading or decoding image blobs.
///
/// The fourth facet (`raw`) is the entry's own [`Entry::checksum`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedImageDigests {
    samples: Option<Digest>,
    interpretation: Digest,
    metadata: Digest,
}

impl IndexedImageDigests {
    /// Decoded pixel raster digest (`pSUM`), when indexed.
    pub const fn samples(&self) -> Option<Digest> {
        self.samples
    }
    /// Canonical visual/scientific interpretation digest.
    pub const fn interpretation(&self) -> Digest {
        self.interpretation
    }
    /// Canonical descriptive metadata digest (`eXIf`/`xMPp`/`sMDT`/ancillary).
    pub const fn metadata(&self) -> Digest {
        self.metadata
    }
    /// Canonical combined `(samples + interpretation)` content binding digest
    /// (`"IMI/v1/content\0\0"`), when `samples()` was indexed.
    pub fn content_digest(&self, provider: Option<&dyn HashProvider>) -> SetResult<Option<Digest>> {
        trace_io(|| match self.samples {
            Some(samples) => {
                let d = imij::content_digest_from_parts(samples, self.interpretation, provider)
                    .map_err(hash_err)?;
                Ok(Some(d))
            }
            None => Ok(None),
        })
    }
}

/// A content binding. Resolving it checks the current entry before returning it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobRef {
    pub(crate) key: u64,
    pub(crate) length: u64,
    pub(crate) checksum: Digest,
}

impl BlobRef {
    /// Bind a later key when its exact bytes are already known. Use the
    /// target segment's algorithm. Prefer the receipt from `Writer::insert_blob`
    /// for a target that was written earlier, to avoid a second digest pass.
    pub fn for_bytes(key: u64, algorithm: HashAlgorithm, bytes: &[u8]) -> SetResult<Self> {
        Self::for_bytes_with_provider(key, algorithm, bytes, None)
    }

    /// Like [`Self::for_bytes`], consulting `provider` for DI-only algorithms
    /// (`SHA-256`, `SHA-384`, `SHA-512`).
    pub fn for_bytes_with_provider(
        key: u64,
        algorithm: HashAlgorithm,
        bytes: &[u8],
        provider: Option<&dyn HashProvider>,
    ) -> SetResult<Self> {
        trace_io(|| {
            Ok(Self {
                key,
                length: bytes.len() as u64,
                checksum: algorithm.try_digest(bytes, provider).map_err(hash_err)?,
            })
        })
    }

    pub fn key(&self) -> u64 {
        self.key
    }

    pub(crate) fn encode(&self) -> Value {
        let mut bytes = Vec::with_capacity(17 + self.checksum.as_bytes().len());
        bytes.push(self.checksum.algorithm().wire());
        bytes.extend_from_slice(&self.key.to_le_bytes());
        bytes.extend_from_slice(&self.length.to_le_bytes());
        bytes.extend_from_slice(self.checksum.as_bytes());
        Value::Bytes(bytes)
    }

    pub(crate) fn decode(value: &Value) -> io::Result<Self> {
        let Value::Bytes(bytes) = value else {
            return Err(bad("expected blob binding"));
        };
        if bytes.is_empty() {
            return Err(bad("short blob binding"));
        }
        let mut c = Cursor(bytes);
        let wire = c.byte()?;
        let Some(algo) = HashAlgorithm::from_wire(wire) else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("blob binding digest algorithm ID {wire} is not supported by this build"),
            ));
        };
        let key = c.fixed()?;
        let length = c.fixed()?;
        let checksum = c.digest(algo)?;
        c.end()?;
        Ok(Self {
            key,
            length,
            checksum,
        })
    }
}

impl Entry {
    /// Indexed metadata. Accessing this never reads the payload.
    pub fn fields(&self) -> &BlobMetadata {
        &self.fields
    }

    /// Indexed semantic image digests (`samples`, `interpretation`, `metadata`),
    /// if recorded on this entry. Never reads the payload.
    pub fn image_digests(&self) -> SetResult<Option<IndexedImageDigests>> {
        self.fields.image_digests()
    }

    /// Use an existing entry as an attachment or a metric reference.
    pub fn binding(&self) -> BlobRef {
        BlobRef {
            key: self.key(),
            length: self.len(),
            checksum: self.checksum,
        }
    }
}

/// Indexed fields for an image or an opaque blob. Dimensions are hints for
/// listing. Always check the image header before allocating or decoding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlobMetadata {
    pub(crate) summary: Summary,
    pub(crate) metadata: EntryMetadata,
}

fn name(prefix: &str, suffix: &str) -> io::Result<String> {
    if suffix.len() > 128 - prefix.len() || suffix.trim().is_empty() || suffix.contains('\0') {
        return Err(bad("invalid metadata name"));
    }
    Ok(format!("{prefix}{suffix}"))
}

fn cbor_error(error: imij::Error) -> io::Error {
    match error {
        imij::Error::Unsupported(_) => io::Error::new(io::ErrorKind::Unsupported, error),
        _ => io::Error::new(io::ErrorKind::InvalidData, error),
    }
}

fn check_cbor(bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > 16 * 1024 {
        return Err(bad("inline CBOR too large"));
    }
    let mut reader = CborReader::new(bytes, CborLimits::default()).map_err(cbor_error)?;
    while reader.next_event().map_err(cbor_error)?.is_some() {}
    Ok(())
}

impl BlobMetadata {
    /// Start with all standard fields from an existing image description.
    pub fn from_summary(summary: Summary) -> Self {
        Self {
            summary,
            ..Self::default()
        }
    }

    /// The cached image fields, including sample and coding IDs.
    pub fn summary(&self) -> Summary {
        self.summary
    }

    /// Enumerate custom fields and raw convention keys without fetching linked blobs.
    pub fn attributes(&self) -> &std::collections::BTreeMap<String, Value> {
        self.metadata.attributes()
    }

    pub fn dimensions(&self) -> Option<(u32, u32)> {
        let (w, h) = (self.summary.width, self.summary.height);
        (w != 0 && h != 0).then_some((w, h))
    }

    pub fn with_dimensions(mut self, width: u32, height: u32) -> SetResult<Self> {
        trace_io(|| {
            if width == 0 || height == 0 {
                return Err(bad("omit unknown dimensions"));
            }
            self.summary.width = width;
            self.summary.height = height;
            Ok(self)
        })
    }

    pub fn filename(&self) -> Option<&str> {
        self.metadata.filename()
    }

    pub fn with_filename(mut self, filename: String) -> SetResult<Self> {
        trace_io(|| {
            self.metadata.set_filename(Some(filename));
            crate::metadata::encode(&self.metadata)?;
            Ok(self)
        })
    }

    pub fn attribute(&self, key: &str) -> Option<&Value> {
        self.metadata.attributes().get(key)
    }

    fn add(&mut self, key: String, value: Value) -> io::Result<()> {
        if self.metadata.insert(key, value).is_some() {
            return Err(bad("duplicate indexed field"));
        }
        crate::metadata::encode(&self.metadata)?;
        Ok(())
    }

    /// Record the semantic image facets (`samples`, `interpretation`, `metadata`)
    /// from [`imij::ImageDigests`] under reserved `imij.digest.*` keys so
    /// [`Reader::diff_generations`] can classify changes without decoding blobs.
    pub fn with_image_digests(mut self, digests: &imij::ImageDigests) -> SetResult<Self> {
        trace_io(|| {
            if let Some(samples) = digests.samples() {
                self.add(DIGEST_SAMPLES.into(), encode_facet_digest(samples))?;
            }
            self.add(
                DIGEST_INTERP.into(),
                encode_facet_digest(digests.interpretation()),
            )?;
            self.add(DIGEST_META.into(), encode_facet_digest(digests.metadata()))?;
            Ok(self)
        })
    }

    /// Read indexed semantic image digests (`imij.digest.*`) without fetching the blob.
    pub fn image_digests(&self) -> SetResult<Option<IndexedImageDigests>> {
        trace_io(|| {
            let samples = self.attribute(DIGEST_SAMPLES);
            let interp = self.attribute(DIGEST_INTERP);
            let meta = self.attribute(DIGEST_META);
            match (samples, interp, meta) {
                (None, None, None) => Ok(None),
                (samples, Some(interp), Some(meta)) => Ok(Some(IndexedImageDigests {
                    samples: samples.map(decode_facet_digest).transpose()?,
                    interpretation: decode_facet_digest(interp)?,
                    metadata: decode_facet_digest(meta)?,
                })),
                _ => Err(bad("incomplete imij.digest.* facet metadata")),
            }
        })
    }

    /// Add a custom scalar or opaque bytes. Standard fields and imij.* have dedicated encodings.
    pub fn with_attribute(mut self, key: &str, value: Value) -> SetResult<Self> {
        trace_io(|| {
            if key.starts_with("imij.")
                || matches!(
                    key,
                    "width"
                        | "height"
                        | "filename"
                        | "channels"
                        | "sample"
                        | "coding"
                        | "features"
                        | "cicp"
                        | "image_count"
                )
            {
                return Err(bad("reserved indexed field"));
            }
            self.add(name("", key)?, value)?;
            Ok(self)
        })
    }

    /// Store a small deterministic, text-keyed CBOR document under a schema name.
    pub fn with_cbor(mut self, schema: &str, bytes: Vec<u8>) -> SetResult<Self> {
        trace_io(|| {
            check_cbor(&bytes)?;
            self.add(name(CBOR, schema)?, Value::Bytes(bytes))?;
            Ok(self)
        })
    }

    /// Validate the entire document before returning its borrowed bytes.
    pub fn cbor(&self, schema: &str) -> SetResult<Option<&[u8]>> {
        trace_io(|| match self.attribute(&name(CBOR, schema)?) {
            None => Ok(None),
            Some(Value::Bytes(bytes)) => {
                check_cbor(bytes)?;
                Ok(Some(bytes.as_slice()))
            }
            _ => Err(bad("expected CBOR bytes")),
        })
    }

    /// Attach an independently addressable blob. Listing never follows the link.
    pub fn with_attachment(mut self, label: &str, target: BlobRef) -> SetResult<Self> {
        trace_io(|| {
            self.add(name(LINK, label)?, target.encode())?;
            Ok(self)
        })
    }

    /// Record a full-reference measurement for this blob. Include the scorer
    /// implementation and settings in `version` when they affect comparability.
    pub fn with_score(
        mut self,
        metric: &str,
        value: f64,
        version: &str,
        reference: BlobRef,
    ) -> SetResult<Self> {
        trace_io(|| {
            if !value.is_finite() || version.len() > 16 * 1024 || version.trim().is_empty() {
                return Err(bad("invalid score or version"));
            }
            self.add(name(SCORE, metric)?, Value::Float(value))?;
            self.add(name(VERSION, metric)?, Value::Text(version.into()))?;
            self.add(name(REFERENCE, metric)?, reference.encode())?;
            Ok(self)
        })
    }

    /// A mixed-algorithm compaction must retain the target digest identities.
    pub(crate) fn binding_algorithms(&self) -> impl Iterator<Item = SetResult<HashAlgorithm>> + '_ {
        self.metadata
            .attributes()
            .iter()
            .filter(|(key, _)| key.starts_with(LINK) || key.starts_with(REFERENCE))
            .map(|(_, value)| trace_io(|| Ok(BlobRef::decode(value)?.checksum.algorithm())))
    }
}

/// A metric result and the reference entry against which it was measured.
#[non_exhaustive]
#[derive(Debug)]
pub struct Score<'a> {
    value: f64,
    version: &'a str,
    reference: Entry,
}

impl Score<'_> {
    pub fn value(&self) -> f64 {
        self.value
    }
    pub fn version(&self) -> &str {
        self.version
    }
    pub fn reference(&self) -> &Entry {
        &self.reference
    }
}

impl<S: imij::planes::ReadAt> Reader<S> {
    fn resolve_binding(&mut self, binding: BlobRef) -> SetResult<Entry> {
        let target = self.get(binding.key)?;
        trace_io(|| {
            let entry = target
                .filter(|e| e.binding() == binding)
                .ok_or_else(|| bad("missing or stale blob binding"))?;
            self.check_public_entry(&entry)?;
            Ok(entry)
        })
    }

    /// Resolve one link in this snapshot. Use `read_entry_bounded` to fetch and verify its bytes.
    pub fn attachment(&mut self, entry: &Entry, label: &str) -> SetResult<Option<Entry>> {
        let binding = trace_io(|| {
            self.check_public_entry(entry)?;
            entry
                .fields()
                .attribute(&name(LINK, label)?)
                .map(BlobRef::decode)
                .transpose()
        })?;
        binding.map(|b| self.resolve_binding(b)).transpose()
    }

    /// Check the current reference identity using only the index. A stale
    /// reference is an error, distinct from an absent score.
    pub fn score<'a>(&mut self, entry: &'a Entry, metric: &str) -> SetResult<Option<Score<'a>>> {
        let fields = entry.fields();
        let result = trace_io(|| {
            self.check_public_entry(entry)?;
            match (
                fields.attribute(&name(SCORE, metric)?),
                fields.attribute(&name(VERSION, metric)?),
                fields.attribute(&name(REFERENCE, metric)?),
            ) {
                (None, None, None) => Ok(None),
                (Some(Value::Float(value)), Some(Value::Text(version)), Some(binding))
                    if value.is_finite() && !version.trim().is_empty() =>
                {
                    Ok(Some((*value, version.as_str(), BlobRef::decode(binding)?)))
                }
                _ => Err(bad("incomplete score metadata")),
            }
        })?;
        result
            .map(|(value, version, binding)| {
                Ok(Score {
                    value,
                    version,
                    reference: self.resolve_binding(binding)?,
                })
            })
            .transpose()
    }

    /// Store one canonical sequence-index blob and bind it from `image_key` in
    /// the same commit so the image entry and its index share one digest family.
    pub fn sequence_index_for_entry(
        &mut self,
        entry: &Entry,
    ) -> SetResult<Option<crate::SequenceIndexRef>> {
        trace_io(|| {
            self.check_public_entry(entry)?;
            crate::SequenceIndexRef::from_metadata(entry.metadata()).map_err(|e| {
                match e.decompose().0 {
                    crate::SetError::Io(io_err) => io_err,
                    crate::SetError::Cancelled => {
                        io::Error::new(io::ErrorKind::Interrupted, "cancelled")
                    }
                }
            })
        })
    }
}
