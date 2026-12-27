//! Archive segment digest algorithms and full-width digests.
//!
//! `IMIJSET\x03` supports the registered IMI digest registry (`1..=5`) plus
//! arbitrary named custom algorithms (`algo_id = 255` + 1..=64 ASCII name +
//! 1..=64 byte digest width) supplied via [`imij::HashProvider`].

use crate::wire::{bad, hash_err};
use crate::{SetResult, trace_io};
use imij::v4::CheckDescriptor;
use imij::{Digest, HashAlgorithm, HashProvider, Hasher, StreamHasher};
use std::fmt;
use std::io;
use std::sync::Arc;

/// Wire ID in `IMIJSET\x03` footers and bindings for named custom DI algorithms.
pub(crate) const CUSTOM_ALGO_WIRE: u8 = 255;
/// Maximum ASCII length of a custom algorithm name in `IMIJSET\x03`.
pub(crate) const MAX_CUSTOM_ALGO_NAME: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ArchiveAlgorithmKind {
    Standard(HashAlgorithm),
    Custom { name: Arc<str>, width: u8 },
}

/// Digest algorithm for an archive segment: either a registered IMI
/// [`HashAlgorithm`] (`1..=5`) or a named custom DI algorithm (`algo_id = 255`,
/// 1..=64 ASCII name matching `[a-z0-9._-]`, 1..=64 byte digest width).
///
/// Custom algorithms pass [`CheckDescriptor`] with `suite_id = 255`,
/// `result_bytes = width`, and `parameters = name.as_bytes()` to [`HashProvider::start`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArchiveAlgorithm(ArchiveAlgorithmKind);

impl Default for ArchiveAlgorithm {
    fn default() -> Self {
        Self(ArchiveAlgorithmKind::Standard(HashAlgorithm::DEFAULT))
    }
}

impl From<HashAlgorithm> for ArchiveAlgorithm {
    fn from(algo: HashAlgorithm) -> Self {
        Self(ArchiveAlgorithmKind::Standard(algo))
    }
}

impl From<&ArchiveAlgorithm> for ArchiveAlgorithm {
    fn from(algo: &ArchiveAlgorithm) -> Self {
        algo.clone()
    }
}

impl PartialEq<HashAlgorithm> for ArchiveAlgorithm {
    fn eq(&self, other: &HashAlgorithm) -> bool {
        matches!(self.0, ArchiveAlgorithmKind::Standard(a) if a == *other)
    }
}

impl PartialEq<HashAlgorithm> for &ArchiveAlgorithm {
    fn eq(&self, other: &HashAlgorithm) -> bool {
        (*self).eq(other)
    }
}

impl PartialEq<ArchiveAlgorithm> for HashAlgorithm {
    fn eq(&self, other: &ArchiveAlgorithm) -> bool {
        other == self
    }
}

impl PartialEq<&ArchiveAlgorithm> for HashAlgorithm {
    fn eq(&self, other: &&ArchiveAlgorithm) -> bool {
        *other == self
    }
}

pub(crate) fn validate_custom_algo(name: &str, width: usize) -> io::Result<u8> {
    if name.is_empty()
        || name.len() > MAX_CUSTOM_ALGO_NAME
        || !name.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
    {
        return Err(bad(
            "custom algorithm name must be 1..=64 ASCII bytes matching [a-z0-9._-]",
        ));
    }
    if width == 0 || width > Digest::MAX_RESULT_WIDTH {
        return Err(bad("custom algorithm digest width must be 1..=64 bytes"));
    }
    Ok(width as u8)
}

impl ArchiveAlgorithm {
    /// Construct from a registered IMI [`HashAlgorithm`] (`1..=5`).
    pub const fn from_standard(algorithm: HashAlgorithm) -> Self {
        Self(ArchiveAlgorithmKind::Standard(algorithm))
    }

    /// Construct a named custom digest algorithm (`algo_id = 255` in `IMIJSET\x03`).
    ///
    /// `name` must be 1..=64 ASCII bytes from `[a-z0-9._-]` (e.g. `"sha3-512"`,
    /// `"shake256-512"`), and `width` must be `1..=64` bytes.
    pub fn custom(name: &str, width: usize) -> SetResult<Self> {
        trace_io(|| Self::custom_io(name, width))
    }

    pub(crate) fn custom_io(name: &str, width: usize) -> io::Result<Self> {
        let width = validate_custom_algo(name, width)?;
        Ok(Self(ArchiveAlgorithmKind::Custom {
            name: Arc::from(name),
            width,
        }))
    }

    /// Wire algorithm ID (`1..=5` for registered algorithms, `255` for custom).
    pub fn wire(&self) -> u8 {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(a) => a.wire(),
            ArchiveAlgorithmKind::Custom { .. } => CUSTOM_ALGO_WIRE,
        }
    }

    /// Digest output length in bytes (`1..=64`).
    pub fn width(&self) -> usize {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(a) => a.width(),
            ArchiveAlgorithmKind::Custom { width, .. } => usize::from(*width),
        }
    }

    /// Whether this is a named custom algorithm (`algo_id = 255`).
    pub fn is_custom(&self) -> bool {
        matches!(self.0, ArchiveAlgorithmKind::Custom { .. })
    }

    /// Canonical ASCII name for this algorithm.
    pub fn name(&self) -> &str {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(HashAlgorithm::Xxh3_128) => "xxh3-128",
            ArchiveAlgorithmKind::Standard(HashAlgorithm::Blake3_256) => "blake3-256",
            ArchiveAlgorithmKind::Standard(HashAlgorithm::Sha256) => "sha256",
            ArchiveAlgorithmKind::Standard(HashAlgorithm::Sha384) => "sha384",
            ArchiveAlgorithmKind::Standard(HashAlgorithm::Sha512) => "sha512",
            ArchiveAlgorithmKind::Standard(_) => "unknown",
            ArchiveAlgorithmKind::Custom { name, .. } => name,
        }
    }

    /// The underlying registered [`HashAlgorithm`], if this is a standard ID `1..=5`.
    pub fn standard(&self) -> Option<HashAlgorithm> {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(a) => Some(*a),
            ArchiveAlgorithmKind::Custom { .. } => None,
        }
    }

    /// Build the [`CheckDescriptor`] passed to [`HashProvider::start`].
    pub fn descriptor(&self) -> CheckDescriptor<'_> {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(a) => a.descriptor(),
            ArchiveAlgorithmKind::Custom { name, width } => CheckDescriptor {
                suite_id: u64::from(CUSTOM_ALGO_WIRE),
                result_bytes: usize::from(*width),
                parameters: name.as_bytes(),
            },
        }
    }

    /// Hash `data` using this algorithm, consulting `provider` for DI-only or custom suites.
    pub fn try_digest(
        &self,
        data: &[u8],
        provider: Option<&dyn HashProvider>,
    ) -> SetResult<ArchiveDigest> {
        trace_io(|| self.try_digest_io(data, provider))
    }

    pub(crate) fn try_digest_io(
        &self,
        data: &[u8],
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<ArchiveDigest> {
        self.try_digest_parts(&[data], provider)
    }

    pub(crate) fn try_digest_parts(
        &self,
        parts: &[&[u8]],
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<ArchiveDigest> {
        let mut hasher = self.start_hasher(provider)?;
        for part in parts {
            hasher.update(part)?;
        }
        hasher.finish()
    }

    pub(crate) fn start_hasher(
        &self,
        provider: Option<&dyn HashProvider>,
    ) -> io::Result<SegmentHasher> {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(algo) => Ok(SegmentHasher::Standard(
                Hasher::try_new(*algo, provider).map_err(hash_err)?,
            )),
            ArchiveAlgorithmKind::Custom { .. } => {
                let desc = self.descriptor();
                let stream = StreamHasher::start(desc, provider, true).map_err(hash_err)?;
                Ok(SegmentHasher::Custom {
                    algo: self.clone(),
                    stream,
                })
            }
        }
    }

    pub(crate) fn encoded_spec_len(&self) -> usize {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(_) => 1,
            ArchiveAlgorithmKind::Custom { name, .. } => 3 + name.len(),
        }
    }

    pub(crate) fn encode_spec(&self, out: &mut Vec<u8>) {
        match &self.0 {
            ArchiveAlgorithmKind::Standard(a) => out.push(a.wire()),
            ArchiveAlgorithmKind::Custom { name, width } => {
                out.push(CUSTOM_ALGO_WIRE);
                out.push(name.len() as u8);
                out.extend_from_slice(name.as_bytes());
                out.push(*width);
            }
        }
    }

    pub(crate) fn decode_spec(c: &mut crate::wire::Cursor<'_>) -> io::Result<Self> {
        let wire = c.byte()?;
        if wire == CUSTOM_ALGO_WIRE {
            let name_len = usize::from(c.byte()?);
            let name_bytes = c.take(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| bad("non-UTF-8 custom algorithm name"))?;
            let width = usize::from(c.byte()?);
            Self::custom_io(name, width)
        } else if let Some(algo) = HashAlgorithm::from_wire(wire) {
            Ok(Self::from_standard(algo))
        } else {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("archive digest algorithm ID {wire} is not supported by this build"),
            ))
        }
    }
}

pub(crate) enum SegmentHasher {
    Standard(Hasher),
    Custom {
        algo: ArchiveAlgorithm,
        stream: StreamHasher,
    },
}

impl SegmentHasher {
    pub(crate) fn update(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            Self::Standard(h) => h.update(data).map_err(hash_err),
            Self::Custom { stream, .. } => stream.update(data).map_err(hash_err),
        }
    }

    pub(crate) fn finish(self) -> io::Result<ArchiveDigest> {
        match self {
            Self::Standard(h) => Ok(ArchiveDigest::from(h.finish().map_err(hash_err)?)),
            Self::Custom { algo, stream } => {
                let width = algo.width();
                let mut bytes = [0u8; Digest::MAX_RESULT_WIDTH];
                let written = stream.finish_into(&mut bytes[..width]).map_err(hash_err)?;
                if written != width {
                    return Err(bad("custom hash provider returned unexpected digest width"));
                }
                Ok(ArchiveDigest { algo, bytes })
            }
        }
    }
}

/// Full-width digest value (up to 64 bytes) paired with its [`ArchiveAlgorithm`].
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ArchiveDigest {
    algo: ArchiveAlgorithm,
    bytes: [u8; Digest::MAX_RESULT_WIDTH],
}

impl From<Digest> for ArchiveDigest {
    fn from(digest: Digest) -> Self {
        let mut bytes = [0u8; Digest::MAX_RESULT_WIDTH];
        let src = digest.as_bytes();
        bytes[..src.len()].copy_from_slice(src);
        Self {
            algo: ArchiveAlgorithm::from_standard(digest.algorithm()),
            bytes,
        }
    }
}

impl PartialEq<Digest> for ArchiveDigest {
    fn eq(&self, other: &Digest) -> bool {
        self.algo == other.algorithm() && self.as_bytes() == other.as_bytes()
    }
}

impl PartialEq<Digest> for &ArchiveDigest {
    fn eq(&self, other: &Digest) -> bool {
        (*self).eq(other)
    }
}

impl PartialEq<ArchiveDigest> for Digest {
    fn eq(&self, other: &ArchiveDigest) -> bool {
        other == self
    }
}

impl PartialEq<&ArchiveDigest> for Digest {
    fn eq(&self, other: &&ArchiveDigest) -> bool {
        *other == self
    }
}

impl PartialEq<&ArchiveDigest> for ArchiveDigest {
    fn eq(&self, other: &&ArchiveDigest) -> bool {
        self == *other
    }
}

impl PartialEq<ArchiveDigest> for &ArchiveDigest {
    fn eq(&self, other: &ArchiveDigest) -> bool {
        *self == other
    }
}

impl ArchiveDigest {
    /// Construct from exact algorithm-width wire bytes.
    pub fn from_bytes(algo: impl Into<ArchiveAlgorithm>, raw: &[u8]) -> Option<Self> {
        let algo = algo.into();
        if raw.len() != algo.width() {
            return None;
        }
        let mut bytes = [0u8; Digest::MAX_RESULT_WIDTH];
        bytes[..raw.len()].copy_from_slice(raw);
        Some(Self { algo, bytes })
    }

    pub(crate) fn zero(algo: ArchiveAlgorithm) -> Self {
        Self {
            algo,
            bytes: [0u8; Digest::MAX_RESULT_WIDTH],
        }
    }

    /// The digest's algorithm.
    pub fn algorithm(&self) -> &ArchiveAlgorithm {
        &self.algo
    }

    /// Digest bytes in canonical wire order (`self.algorithm().width()` bytes).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.algo.width()]
    }

    /// Convert to [`imij::Digest`] when this digest uses a standard algorithm (`1..=5`).
    pub fn as_standard(&self) -> Option<Digest> {
        let algo = self.algo.standard()?;
        Digest::from_bytes(algo, self.as_bytes())
    }

    /// First 8 bytes interpreted as little-endian `u64` (or zero-padded if shorter than 8 bytes).
    pub fn low_u64(&self) -> u64 {
        let mut buf = [0u8; 8];
        let n = self.algo.width().min(8);
        buf[..n].copy_from_slice(&self.bytes[..n]);
        u64::from_le_bytes(buf)
    }

    /// Whether `prefix` matches the leading bytes of this digest.
    pub fn matches_prefix(&self, prefix: &[u8]) -> bool {
        let b = self.as_bytes();
        prefix.len() <= b.len() && &b[..prefix.len()] == prefix
    }
}

impl fmt::LowerHex for ArchiveDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &b in self.as_bytes() {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for ArchiveDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ArchiveDigest({}:{self:x})", self.algo.name())
    }
}
