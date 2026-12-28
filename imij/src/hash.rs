//! The digest algorithms IMI files and `imij-set` archives store: a wire ID,
//! a digest width, a streaming hasher, and a dependency-injection hook
//! ([`HashProvider`] / [`HashStream`]) for external, FIPS/CNSA, or
//! hardware-accelerated implementations.
//!
//! Built-in algorithms (`XXH3-128` and `BLAKE3-256`) are pure safe-Rust
//! (`#![forbid(unsafe_code)]`, `#![no_std]`) scoped to **public content
//! integrity** (not keyed MACs, secret-bearing cryptography, or formal
//! constant-time / state-erasure guarantees). `SHA-256` (`3`), `SHA-384` (`4`),
//! `SHA-512` (`5`), and extension suites (`suite_id >= 16`) are supplied via
//! [`HashProvider`].

use alloc::boxed::Box;
#[cfg(feature = "encode")]
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::Error;
use crate::v4::CheckDescriptor;

/// Internal `Clone + Debug + PartialEq` wrapper around `Arc<dyn HashProvider>`
/// for encoder configs that derive `PartialEq` / `Debug`.
#[cfg(feature = "encode")]
#[derive(Clone)]
pub(crate) struct SharedHashProvider(pub(crate) Arc<dyn HashProvider>);

#[cfg(feature = "encode")]
impl SharedHashProvider {
    #[inline]
    pub(crate) fn as_dyn(&self) -> &dyn HashProvider {
        &*self.0
    }
}

#[cfg(feature = "encode")]
impl core::fmt::Debug for SharedHashProvider {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("<HashProvider>")
    }
}

#[cfg(feature = "encode")]
impl PartialEq for SharedHashProvider {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A digest algorithm and its wire ID (`1..=5`).
///
/// ID `0` (`XXH3-64`) and wide XOF IDs (`BLAKE3-512`/`BLAKE3-1024`) are
/// retired; `6..=15` are reserved; `16+` are extension suites in scoped checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HashAlgorithm {
    /// XXH3-128, seed 0, default secret (16 bytes, canonical big-endian).
    /// Built-in default.
    Xxh3_128,
    /// Unkeyed BLAKE3-256 (32 bytes, output order). Built-in pure safe-Rust.
    Blake3_256,
    /// SHA-256 (32 bytes, FIPS 180-4). Supplied via [`HashProvider`].
    Sha256,
    /// SHA-384 (48 bytes, FIPS 180-4 / CNSA 2.0 minimum). Supplied via [`HashProvider`].
    Sha384,
    /// SHA-512 (64 bytes, FIPS 180-4 / CNSA 2.0 preferred). Supplied via [`HashProvider`].
    Sha512,
}

impl HashAlgorithm {
    /// What writers use unless told otherwise.
    pub const DEFAULT: Self = Self::Xxh3_128;

    /// The wire ID (one byte in every table that stores digests).
    pub const fn wire(self) -> u8 {
        match self {
            Self::Xxh3_128 => 1,
            Self::Blake3_256 => 2,
            Self::Sha256 => 3,
            Self::Sha384 => 4,
            Self::Sha512 => 5,
        }
    }

    /// The algorithm with wire ID `id`, or `None` if unassigned/retired.
    pub const fn from_wire(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Xxh3_128),
            2 => Some(Self::Blake3_256),
            3 => Some(Self::Sha256),
            4 => Some(Self::Sha384),
            5 => Some(Self::Sha512),
            _ => None,
        }
    }

    /// Digest width in bytes (`16..=64`).
    pub const fn width(self) -> usize {
        match self {
            Self::Xxh3_128 => 16,
            Self::Blake3_256 => 32,
            Self::Sha256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 => 64,
        }
    }

    /// Whether `imij` provides an in-tree pure safe-Rust implementation
    /// without requiring an external [`HashProvider`].
    pub const fn is_builtin(self) -> bool {
        matches!(self, Self::Xxh3_128 | Self::Blake3_256)
    }

    /// Whether this algorithm is a cryptographic (collision-resistant) hash,
    /// as opposed to a non-cryptographic accidental-corruption checksum (`XXH3-128`).
    pub const fn is_cryptographic(self) -> bool {
        !matches!(self, Self::Xxh3_128)
    }

    /// Canonical lowercase ASCII identifier for this algorithm.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Xxh3_128 => "xxh3-128",
            Self::Blake3_256 => "blake3-256",
            Self::Sha256 => "sha256",
            Self::Sha384 => "sha384",
            Self::Sha512 => "sha512",
        }
    }

    /// Canonical [`CheckDescriptor`] for this algorithm (`parameters = &[]`).
    pub const fn descriptor(self) -> CheckDescriptor<'static> {
        CheckDescriptor {
            suite_id: self.wire() as u64,
            result_bytes: self.width(),
            parameters: &[],
        }
    }

    /// Check whether this algorithm can be computed using `provider` or a
    /// built-in implementation, without allocating streaming state when the
    /// provider implements [`HashProvider::supports`].
    pub fn is_supported(self, provider: Option<&dyn HashProvider>) -> Result<bool, Error> {
        if let Some(p) = provider
            && p.supports(self.descriptor())?
        {
            return Ok(true);
        }
        Ok(self.is_builtin())
    }

    /// Compute the digest of `data`, using `provider` when supplied (via its
    /// zero-allocation [`HashProvider::digest_into`] fast path) or falling back
    /// to a built-in implementation when `provider` is `None` or declines.
    ///
    /// Returns [`Error::Unsupported`] for DI-only algorithms (`Sha256`,
    /// `Sha384`, `Sha512`) when no provider handles them.
    pub fn try_digest(
        self,
        data: &[u8],
        provider: Option<&dyn HashProvider>,
    ) -> Result<Digest, Error> {
        if let Some(p) = provider {
            let mut bytes = [0u8; Digest::STORAGE_WIDTH];
            let width = self.width();
            if let Some(written) = p.digest_into(self.descriptor(), data, &mut bytes[..width])? {
                if written != width {
                    return Err(Error::InvalidInput(
                        "HashProvider returned wrong digest width",
                    ));
                }
                return Ok(Digest { algo: self, bytes });
            }
        }
        match self {
            Self::Xxh3_128 => Ok(Digest::xxh3_128(data)),
            Self::Blake3_256 => Ok(Digest::blake3_256(data)),
            Self::Sha256 | Self::Sha384 | Self::Sha512 => Err(Error::Unsupported(
                "digest algorithm requires a HashProvider",
            )),
        }
    }

    /// Parallel one-shot digest for large contiguous buffers, parallelizing
    /// built-in `BLAKE3-256` subtrees over `crate::par::par_map` when
    /// `threads > 1` and `provider` declines or is absent.
    pub(crate) fn try_digest_parallel(
        self,
        data: &[u8],
        threads: usize,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Digest, Error> {
        if let Some(p) = provider {
            let mut bytes = [0u8; Digest::STORAGE_WIDTH];
            let width = self.width();
            if let Some(written) = p.digest_into(self.descriptor(), data, &mut bytes[..width])? {
                if written != width {
                    return Err(Error::InvalidInput(
                        "HashProvider returned wrong digest width",
                    ));
                }
                return Ok(Digest { algo: self, bytes });
            }
        }
        match self {
            Self::Xxh3_128 => Ok(Digest::xxh3_128(data)),
            Self::Blake3_256 => {
                let mut bytes = [0u8; Digest::STORAGE_WIDTH];
                bytes[..32].copy_from_slice(&crate::blake3::Blake3::digest_parallel(data, threads));
                Ok(Digest { algo: self, bytes })
            }
            Self::Sha256 | Self::Sha384 | Self::Sha512 => Err(Error::Unsupported(
                "digest algorithm requires a HashProvider",
            )),
        }
    }

    /// Compute one digest per slice in `inputs`, calling
    /// [`HashProvider::digest_many_into`] when a provider accepts this
    /// algorithm (enabling multi-buffer SIMD providers such as 8-way AVX-512
    /// `SHA-512`).
    pub fn try_digest_many(
        self,
        inputs: &[&[u8]],
        provider: Option<&dyn HashProvider>,
    ) -> Result<Vec<Digest>, Error> {
        let mut out = Vec::new();
        out.try_reserve_exact(inputs.len())
            .map_err(|_| Error::TooLarge)?;
        if inputs.is_empty() {
            return Ok(out);
        }
        if let Some(p) = provider {
            let width = self.width();
            let total = inputs.len().checked_mul(width).ok_or(Error::TooLarge)?;
            let mut flat = Vec::new();
            flat.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
            flat.resize(total, 0);
            let mut slices: Vec<&mut [u8]> = Vec::new();
            slices
                .try_reserve_exact(inputs.len())
                .map_err(|_| Error::TooLarge)?;
            for chunk in flat.chunks_exact_mut(width) {
                slices.push(chunk);
            }
            if p.digest_many_into(self.descriptor(), inputs, &mut slices)?
                .is_some()
            {
                for chunk in flat.chunks_exact(width) {
                    let mut bytes = [0u8; Digest::STORAGE_WIDTH];
                    bytes[..width].copy_from_slice(chunk);
                    out.push(Digest { algo: self, bytes });
                }
                return Ok(out);
            }
        }
        match self {
            Self::Xxh3_128 => {
                for input in inputs {
                    out.push(Digest::xxh3_128(input));
                }
                Ok(out)
            }
            Self::Blake3_256 => {
                for input in inputs {
                    out.push(Digest::blake3_256(input));
                }
                Ok(out)
            }
            Self::Sha256 | Self::Sha384 | Self::Sha512 => Err(Error::Unsupported(
                "digest algorithm requires a HashProvider",
            )),
        }
    }
}

impl Default for HashAlgorithm {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Pluggable digest provider for DI-only algorithms (`SHA-256`, `SHA-384`,
/// `SHA-512`), hardware-accelerated overrides of built-in algorithms, or
/// extension suites (`suite_id >= 16`).
///
/// Providers are trusted code and must agree bit-for-bit with the standard
/// specification for any registered suite ID they accept.
pub trait HashProvider: Send + Sync {
    /// Start a streaming digest instance for `descriptor`.
    ///
    /// Return `Ok(None)` to decline before consuming input (falling back to a
    /// built-in implementation when available, or treating the suite as
    /// unsupported/unverified). Returning `Err(_)` aborts immediately without
    /// falling back.
    fn start(&self, descriptor: CheckDescriptor<'_>) -> Result<Option<Box<dyn HashStream>>, Error>;

    /// Probe whether this provider handles `descriptor` without allocating
    /// streaming state. The default delegates to [`Self::start`]; providers
    /// should override this for zero-allocation capability checks.
    fn supports(&self, descriptor: CheckDescriptor<'_>) -> Result<bool, Error> {
        Ok(self.start(descriptor)?.is_some())
    }

    /// One-shot digest of `data` into `out` (whose length equals
    /// `descriptor.result_bytes`), avoiding `Box<dyn HashStream>` allocation.
    ///
    /// Return `Ok(None)` to decline, `Ok(Some(written))` on success, or
    /// `Err(_)` on backend failure. The default delegates to [`Self::start`].
    fn digest_into(
        &self,
        descriptor: CheckDescriptor<'_>,
        data: &[u8],
        out: &mut [u8],
    ) -> Result<Option<usize>, Error> {
        let Some(mut stream) = self.start(descriptor)? else {
            return Ok(None);
        };
        stream.update(data)?;
        stream.finish_into(out).map(Some)
    }

    /// Batch one-shot digest of independent `inputs` into matching `outputs`
    /// slices (each of length `descriptor.result_bytes`). Enables multi-buffer
    /// SIMD providers (for example 8-way AVX-512 `SHA-512`) on `pSUM` v2
    /// 64 KiB leaves and `cSUM` pieces.
    ///
    /// Return `Ok(None)` to decline, `Ok(Some(()))` when every output was
    /// written, or `Err(_)` on backend failure. The default loops over
    /// [`Self::digest_into`].
    fn digest_many_into(
        &self,
        descriptor: CheckDescriptor<'_>,
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
    ) -> Result<Option<()>, Error> {
        if inputs.len() != outputs.len() {
            return Err(Error::InvalidInput("digest batch length mismatch"));
        }
        if inputs.is_empty() {
            return if self.supports(descriptor)? {
                Ok(Some(()))
            } else {
                Ok(None)
            };
        }
        for (input, out) in inputs.iter().zip(outputs.iter_mut()) {
            let Some(written) = self.digest_into(descriptor, input, out)? else {
                return Ok(None);
            };
            if written != descriptor.result_bytes {
                return Err(Error::InvalidInput(
                    "HashProvider returned wrong digest width",
                ));
            }
        }
        Ok(Some(()))
    }
}

/// Stateful streaming digest instance returned by [`HashProvider::start`].
pub trait HashStream: Send {
    /// Feed bytes into the digest state.
    fn update(&mut self, data: &[u8]) -> Result<(), Error>;

    /// Write the digest of all bytes fed so far into `out` without consuming
    /// state, returning the number of bytes written (must equal
    /// `descriptor.result_bytes`).
    fn finish_into(&self, out: &mut [u8]) -> Result<usize, Error>;

    /// Reset to the initial empty state for reuse.
    fn reset(&mut self) -> Result<(), Error>;
}

/// A digest in its algorithm's canonical wire byte order.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Digest {
    algo: HashAlgorithm,
    bytes: [u8; Digest::STORAGE_WIDTH],
}

impl Digest {
    /// Fixed 32-byte slot width used in legacy v2 archive headers.
    pub const MAX_WIDTH: usize = 32;
    /// Maximum registered digest width in bytes (64 B: covers `SHA-512` and
    /// Category-5 post-quantum 512-bit hashes).
    pub const MAX_RESULT_WIDTH: usize = 64;
    pub(crate) const STORAGE_WIDTH: usize = Self::MAX_RESULT_WIDTH;

    /// Infallible one-shot `XXH3-128` digest.
    pub fn xxh3_128(data: &[u8]) -> Self {
        let mut bytes = [0u8; Self::STORAGE_WIDTH];
        bytes[..16].copy_from_slice(&zenhash::xxh3_128(data).to_be_bytes());
        Self {
            algo: HashAlgorithm::Xxh3_128,
            bytes,
        }
    }

    /// Infallible one-shot unkeyed `BLAKE3-256` digest.
    pub fn blake3_256(data: &[u8]) -> Self {
        let mut bytes = [0u8; Self::STORAGE_WIDTH];
        bytes[..32].copy_from_slice(&crate::blake3::Blake3::digest(data));
        Self {
            algo: HashAlgorithm::Blake3_256,
            bytes,
        }
    }

    /// A digest from its stored bytes: exactly `algo.width()` bytes.
    pub fn from_bytes(algo: HashAlgorithm, bytes: &[u8]) -> Option<Self> {
        if bytes.len() != algo.width() {
            return None;
        }
        let mut out = [0u8; Self::STORAGE_WIDTH];
        out[..bytes.len()].copy_from_slice(bytes);
        Some(Self { algo, bytes: out })
    }

    /// A digest from a [`Self::MAX_WIDTH`]-byte slot: the width's bytes
    /// followed by zeros (anything else is `None`).
    pub fn from_slot(algo: HashAlgorithm, slot: &[u8; Self::MAX_WIDTH]) -> Option<Self> {
        if algo.width() > slot.len() || slot[algo.width()..].iter().any(|&b| b != 0) {
            return None;
        }
        Self::from_bytes(algo, &slot[..algo.width()])
    }

    pub const fn algorithm(&self) -> HashAlgorithm {
        self.algo
    }

    /// The digest's bytes, in wire order, `algorithm().width()` long.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.algo.width()]
    }

    /// The digest in a [`Self::MAX_WIDTH`]-byte slot, zero-padded.
    /// Panics for digests wider than 32 bytes; use [`Self::try_to_slot`] when
    /// `algorithm()` may be `Sha384` or `Sha512`.
    pub const fn to_slot(&self) -> [u8; Self::MAX_WIDTH] {
        assert!(
            self.algo.width() <= Self::MAX_WIDTH,
            "digest exceeds fixed 32-byte slot width"
        );
        let mut slot = [0; Self::MAX_WIDTH];
        let mut i = 0;
        while i < slot.len() {
            slot[i] = self.bytes[i];
            i += 1;
        }
        slot
    }

    /// A fixed 32-byte slot for a digest whose full result fits.
    pub const fn try_to_slot(&self) -> Option<[u8; Self::MAX_WIDTH]> {
        if self.algo.width() <= Self::MAX_WIDTH {
            Some(self.to_slot())
        } else {
            None
        }
    }

    /// Whether `stored` is a prefix (truncation) of this digest.
    pub fn matches_prefix(&self, stored: &[u8]) -> bool {
        stored.len() <= self.algo.width() && self.bytes[..stored.len()] == *stored
    }

    /// The low 64 bits (canonical low lane for `XXH3-128`, first 8 LE bytes
    /// for cryptographic digests).
    pub fn low_u64(&self) -> u64 {
        match self.algo {
            HashAlgorithm::Xxh3_128 => u64::from_be_bytes(self.bytes[8..16].try_into().unwrap()),
            _ => u64::from_le_bytes(self.bytes[..8].try_into().unwrap()),
        }
    }
}

impl core::fmt::LowerHex for Digest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in self.as_bytes() {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl core::fmt::Debug for Digest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?}:", self.algo)?;
        for b in self.as_bytes() {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

/// A streaming hasher for one registered [`HashAlgorithm`] (`1..=5`).
pub struct Hasher {
    state: State,
    algo: HashAlgorithm,
}

// Keep XXH3-128 inline so the default hot path avoids heap allocation;
// BLAKE3 (~1.9 KiB) and external DI streams are boxed.
#[allow(clippy::large_enum_variant)]
enum State {
    Xxh3(zenhash::Xxh3),
    Blake3(Box<crate::blake3::Blake3>),
    External(Box<dyn HashStream>),
}

impl Hasher {
    /// Infallible streaming `XXH3-128` hasher.
    pub fn xxh3_128() -> Self {
        Self {
            state: State::Xxh3(zenhash::Xxh3::new()),
            algo: HashAlgorithm::Xxh3_128,
        }
    }

    /// Infallible streaming unkeyed `BLAKE3-256` hasher.
    pub fn blake3_256() -> Self {
        Self {
            state: State::Blake3(Box::new(crate::blake3::Blake3::new())),
            algo: HashAlgorithm::Blake3_256,
        }
    }

    /// Start a streaming hasher for `algo`, consulting `provider` first if
    /// present and falling back to built-in implementations for `Xxh3_128` and
    /// `Blake3_256`.
    ///
    /// Returns [`Error::Unsupported`] when `algo` is DI-only (`Sha256`,
    /// `Sha384`, `Sha512`) and `provider` is absent or declines.
    pub fn try_new(
        algo: HashAlgorithm,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        Self::try_start_optional(algo, provider)?.ok_or(Error::Unsupported(
            "digest algorithm requires a HashProvider",
        ))
    }

    /// Like [`Self::try_new`], but returns `Ok(None)` when `algo` is DI-only
    /// and no provider accepted it (used by optional `cSUM`/`pSUM`/scoped check
    /// verifiers that skip unknown/unprovided algorithms). Backend errors from
    /// `provider` still propagate as `Err(_)`.
    pub fn try_start_optional(
        algo: HashAlgorithm,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Option<Self>, Error> {
        if let Some(p) = provider
            && let Some(ext) = p.start(algo.descriptor())?
        {
            return Ok(Some(Self {
                state: State::External(ext),
                algo,
            }));
        }
        match algo {
            HashAlgorithm::Xxh3_128 => Ok(Some(Self::xxh3_128())),
            HashAlgorithm::Blake3_256 => Ok(Some(Self::blake3_256())),
            HashAlgorithm::Sha256 | HashAlgorithm::Sha384 | HashAlgorithm::Sha512 => Ok(None),
        }
    }

    pub const fn algorithm(&self) -> HashAlgorithm {
        self.algo
    }

    pub fn update(&mut self, data: &[u8]) -> Result<(), Error> {
        match &mut self.state {
            State::Xxh3(hash) => {
                hash.update(data);
                Ok(())
            }
            State::Blake3(hash) => hash.update(data),
            State::External(hash) => hash.update(data),
        }
    }

    /// The digest of everything fed so far; the hasher may continue accepting
    /// updates afterward.
    pub fn finish(&self) -> Result<Digest, Error> {
        let mut bytes = [0u8; Digest::STORAGE_WIDTH];
        let width = self.algo.width();
        match &self.state {
            State::Xxh3(hash) => bytes[..16].copy_from_slice(&hash.digest128().to_be_bytes()),
            State::Blake3(hash) => bytes[..32].copy_from_slice(&hash.finish()),
            State::External(hash) => {
                let written = hash.finish_into(&mut bytes[..width])?;
                if written != width {
                    return Err(Error::InvalidInput(
                        "HashProvider returned wrong digest width",
                    ));
                }
            }
        }
        Ok(Digest {
            algo: self.algo,
            bytes,
        })
    }

    /// Reset to the initial empty state for reuse.
    pub fn reset(&mut self) -> Result<(), Error> {
        match &mut self.state {
            State::Xxh3(hash) => {
                hash.reset();
                Ok(())
            }
            State::Blake3(hash) => {
                hash.reset();
                Ok(())
            }
            State::External(hash) => hash.reset(),
        }
    }
}

/// Streaming hasher bound to an arbitrary [`CheckDescriptor`], supporting both
/// registered algorithms (`1..=5`) and extension suites (`suite_id >= 16`)
/// accepted by a [`HashProvider`].
pub struct StreamHasher {
    suite_id: u64,
    width: usize,
    state: State,
}

impl StreamHasher {
    /// Start a hasher for `descriptor`. Extension suites (`suite_id >= 16`)
    /// require both `allow_extensions == true` and a `provider` that accepts
    /// the descriptor.
    pub fn start(
        descriptor: CheckDescriptor<'_>,
        provider: Option<&dyn HashProvider>,
        allow_extensions: bool,
    ) -> Result<Self, Error> {
        Self::try_start_optional(descriptor, provider, allow_extensions)?
            .ok_or(Error::Unsupported("integrity suite"))
    }

    /// Probe whether `descriptor` is supported by `provider` or a built-in
    /// implementation without allocating streaming state.
    pub fn is_supported(
        descriptor: CheckDescriptor<'_>,
        provider: Option<&dyn HashProvider>,
        allow_extensions: bool,
    ) -> Result<bool, Error> {
        if descriptor.result_bytes == 0
            || (descriptor.suite_id < 16 && !descriptor.parameters.is_empty())
        {
            return Err(Error::Corrupt("invalid integrity descriptor"));
        }
        if let Some(algo) =
            HashAlgorithm::from_wire(u8::try_from(descriptor.suite_id).unwrap_or(u8::MAX))
        {
            if descriptor.result_bytes != algo.width() {
                return Err(Error::Corrupt("integrity descriptor width mismatch"));
            }
            return algo.is_supported(provider);
        }
        if descriptor.suite_id < 16 || !allow_extensions {
            return Ok(false);
        }
        let Some(p) = provider else {
            return Ok(false);
        };
        p.supports(descriptor)
    }

    /// Like [`Self::start`], returning `Ok(None)` when the suite is
    /// unimplemented/declined, while propagating syntax errors and backend
    /// failures.
    pub fn try_start_optional(
        descriptor: CheckDescriptor<'_>,
        provider: Option<&dyn HashProvider>,
        allow_extensions: bool,
    ) -> Result<Option<Self>, Error> {
        if descriptor.result_bytes == 0
            || (descriptor.suite_id < 16 && !descriptor.parameters.is_empty())
        {
            return Err(Error::Corrupt("invalid integrity descriptor"));
        }
        if let Some(algo) =
            HashAlgorithm::from_wire(u8::try_from(descriptor.suite_id).unwrap_or(u8::MAX))
        {
            if descriptor.result_bytes != algo.width() {
                return Err(Error::Corrupt("integrity descriptor width mismatch"));
            }
            let Some(h) = Hasher::try_start_optional(algo, provider)? else {
                return Ok(None);
            };
            return Ok(Some(Self {
                suite_id: descriptor.suite_id,
                width: descriptor.result_bytes,
                state: h.state,
            }));
        }
        if descriptor.suite_id < 16 || !allow_extensions {
            return Ok(None);
        }
        let Some(p) = provider else {
            return Ok(None);
        };
        let Some(ext) = p.start(descriptor)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            suite_id: descriptor.suite_id,
            width: descriptor.result_bytes,
            state: State::External(ext),
        }))
    }

    pub const fn suite_id(&self) -> u64 {
        self.suite_id
    }

    pub const fn result_bytes(&self) -> usize {
        self.width
    }

    pub fn update(&mut self, data: &[u8]) -> Result<(), Error> {
        match &mut self.state {
            State::Xxh3(hash) => {
                hash.update(data);
                Ok(())
            }
            State::Blake3(hash) => hash.update(data),
            State::External(hash) => hash.update(data),
        }
    }

    pub fn finish_into(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() != self.width {
            return Err(Error::InvalidInput("output buffer length mismatch"));
        }
        match &self.state {
            State::Xxh3(hash) => {
                out.copy_from_slice(&hash.digest128().to_be_bytes());
                Ok(16)
            }
            State::Blake3(hash) => {
                out.copy_from_slice(&hash.finish());
                Ok(32)
            }
            State::External(hash) => {
                let n = hash.finish_into(out)?;
                if n != self.width {
                    return Err(Error::InvalidInput(
                        "HashProvider returned wrong digest width",
                    ));
                }
                Ok(n)
            }
        }
    }

    pub fn reset(&mut self) -> Result<(), Error> {
        match &mut self.state {
            State::Xxh3(hash) => {
                hash.reset();
                Ok(())
            }
            State::Blake3(hash) => {
                hash.reset();
                Ok(())
            }
            State::External(hash) => hash.reset(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{format, vec::Vec};

    /// Minimal pure safe-Rust test provider for SHA-256 (wrapping `test_sha256`)
    /// plus synthetic fixed-width 48/64-byte deterministic digests for DI contract
    /// verification without adding external hash crates.
    struct TestProvider {
        fail_suite: Option<u64>,
    }

    struct VecStream {
        buf: Vec<u8>,
        suite_id: u64,
        width: usize,
    }

    impl HashStream for VecStream {
        fn update(&mut self, data: &[u8]) -> Result<(), Error> {
            self.buf.extend_from_slice(data);
            Ok(())
        }
        fn finish_into(&self, out: &mut [u8]) -> Result<usize, Error> {
            if out.len() != self.width {
                return Err(Error::InvalidInput("width"));
            }
            match self.suite_id {
                3 => {
                    #[cfg(all(feature = "std", feature = "encode"))]
                    {
                        out.copy_from_slice(&crate::test_sha256::sha256(&self.buf));
                    }
                    #[cfg(not(all(feature = "std", feature = "encode")))]
                    {
                        out.copy_from_slice(&crate::blake3::Blake3::digest(&self.buf));
                    }
                }
                _ => {
                    // Deterministic domain-tagged test fill for width 48/64/custom.
                    let mut seed = crate::blake3::Blake3::digest(&self.buf);
                    let mut off = 0;
                    let mut ctr = 0u8;
                    while off < self.width {
                        let mut inp = [0u8; 41];
                        inp[..32].copy_from_slice(&seed);
                        inp[32..40].copy_from_slice(&self.suite_id.to_le_bytes());
                        inp[40] = ctr;
                        seed = crate::blake3::Blake3::digest(&inp);
                        let take = (self.width - off).min(32);
                        out[off..off + take].copy_from_slice(&seed[..take]);
                        off += take;
                        ctr = ctr.wrapping_add(1);
                    }
                }
            }
            Ok(self.width)
        }
        fn reset(&mut self) -> Result<(), Error> {
            self.buf.clear();
            Ok(())
        }
    }

    impl HashProvider for TestProvider {
        fn start(&self, desc: CheckDescriptor<'_>) -> Result<Option<Box<dyn HashStream>>, Error> {
            if self.fail_suite == Some(desc.suite_id) {
                return Err(Error::InvalidInput("injected backend failure"));
            }
            match desc.suite_id {
                3..=5 | 300 => Ok(Some(Box::new(VecStream {
                    buf: Vec::new(),
                    suite_id: desc.suite_id,
                    width: desc.result_bytes,
                }))),
                _ => Ok(None),
            }
        }
    }

    #[test]
    fn registry_wire_ids_widths_and_builtins() {
        assert_eq!(HashAlgorithm::from_wire(0), None);
        assert_eq!(HashAlgorithm::from_wire(1), Some(HashAlgorithm::Xxh3_128));
        assert_eq!(HashAlgorithm::from_wire(2), Some(HashAlgorithm::Blake3_256));
        assert_eq!(HashAlgorithm::from_wire(3), Some(HashAlgorithm::Sha256));
        assert_eq!(HashAlgorithm::from_wire(4), Some(HashAlgorithm::Sha384));
        assert_eq!(HashAlgorithm::from_wire(5), Some(HashAlgorithm::Sha512));
        assert_eq!(HashAlgorithm::from_wire(6), None);
        assert_eq!(HashAlgorithm::from_wire(255), None);

        assert_eq!(HashAlgorithm::Xxh3_128.width(), 16);
        assert_eq!(HashAlgorithm::Blake3_256.width(), 32);
        assert_eq!(HashAlgorithm::Sha256.width(), 32);
        assert_eq!(HashAlgorithm::Sha384.width(), 48);
        assert_eq!(HashAlgorithm::Sha512.width(), 64);

        assert!(HashAlgorithm::Xxh3_128.is_builtin());
        assert!(HashAlgorithm::Blake3_256.is_builtin());
        assert!(!HashAlgorithm::Sha256.is_builtin());
        assert!(!HashAlgorithm::Sha384.is_builtin());
        assert!(!HashAlgorithm::Sha512.is_builtin());

        assert!(!HashAlgorithm::Xxh3_128.is_cryptographic());
        assert!(HashAlgorithm::Blake3_256.is_cryptographic());
        assert!(HashAlgorithm::Sha256.is_cryptographic());
        assert!(HashAlgorithm::Sha384.is_cryptographic());
        assert!(HashAlgorithm::Sha512.is_cryptographic());

        assert_eq!(HashAlgorithm::Xxh3_128.name(), "xxh3-128");
        assert_eq!(HashAlgorithm::Blake3_256.name(), "blake3-256");
        assert_eq!(HashAlgorithm::Sha256.name(), "sha256");
        assert_eq!(HashAlgorithm::Sha384.name(), "sha384");
        assert_eq!(HashAlgorithm::Sha512.name(), "sha512");
    }

    #[test]
    fn builtin_digests_and_slots() {
        let data = b"hello world";
        let x = Digest::xxh3_128(data);
        assert_eq!(x.as_bytes(), zenhash::xxh3_128(data).to_be_bytes());
        assert_eq!(x.low_u64(), zenhash::xxh3_128(data) as u64);
        assert_eq!(
            format!("{x:x}"),
            format!("{:032x}", zenhash::xxh3_128(data))
        );
        assert_eq!(
            Digest::from_slot(HashAlgorithm::Xxh3_128, &x.to_slot()),
            Some(x)
        );
        let mut bad_slot = x.to_slot();
        bad_slot[31] = 1;
        assert_eq!(Digest::from_slot(HashAlgorithm::Xxh3_128, &bad_slot), None);

        let b = Digest::blake3_256(data);
        assert_eq!(b.as_bytes().len(), 32);
        assert_eq!(
            format!("{b:x}"),
            "d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24"
        );
        assert_eq!(
            Digest::from_slot(HashAlgorithm::Blake3_256, &b.to_slot()),
            Some(b)
        );
        assert_eq!(HashAlgorithm::Blake3_256.try_digest(data, None).unwrap(), b);
    }

    #[test]
    fn di_provider_handles_sha_extensions_and_declines() {
        let provider = TestProvider {
            fail_suite: Some(301),
        };
        // Without provider, DI-only algorithms fail closed on try_new / return None on optional.
        for algo in [
            HashAlgorithm::Sha256,
            HashAlgorithm::Sha384,
            HashAlgorithm::Sha512,
        ] {
            assert!(matches!(
                Hasher::try_new(algo, None),
                Err(Error::Unsupported(_))
            ));
            assert!(Hasher::try_start_optional(algo, None).unwrap().is_none());
            // With provider, all three succeed and produce exact declared widths.
            let mut h = Hasher::try_new(algo, Some(&provider)).unwrap();
            h.update(b"a").unwrap();
            let _ = h.finish().unwrap();
            h.update(b"bc").unwrap();
            let d = h.finish().unwrap();
            assert_eq!(d.algorithm(), algo);
            assert_eq!(d.as_bytes().len(), algo.width());
            assert_eq!(d, algo.try_digest(b"abc", Some(&provider)).unwrap());
            h.reset().unwrap();
            h.update(b"abc").unwrap();
            assert_eq!(h.finish().unwrap(), d);
            if algo.width() > Digest::MAX_WIDTH {
                assert_eq!(d.try_to_slot(), None);
            } else {
                assert!(d.try_to_slot().is_some());
            }
        }
        // Built-in fallback when provider declines ID 1/2.
        assert_eq!(
            HashAlgorithm::Blake3_256
                .try_digest(b"abc", Some(&provider))
                .unwrap(),
            Digest::blake3_256(b"abc")
        );
        // Extension suite 300 requires explicit allow_extensions.
        let ext = CheckDescriptor {
            suite_id: 300,
            result_bytes: 48,
            parameters: b"custom-pq-v1",
        };
        assert!(
            StreamHasher::try_start_optional(ext, Some(&provider), false)
                .unwrap()
                .is_none()
        );
        let mut sh = StreamHasher::start(ext, Some(&provider), true).unwrap();
        sh.update(b"abc").unwrap();
        let mut out = [0u8; 48];
        assert_eq!(sh.finish_into(&mut out).unwrap(), 48);
        // Backend failure propagates without falling back.
        let failing = CheckDescriptor {
            suite_id: 301,
            result_bytes: 32,
            parameters: b"x",
        };
        assert!(matches!(
            StreamHasher::try_start_optional(failing, Some(&provider), true),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn oneshot_batch_and_supports_skip_stream_allocation() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct FastTestProvider {
            inner: TestProvider,
            starts: AtomicUsize,
            oneshots: AtomicUsize,
            batches: AtomicUsize,
            probes: AtomicUsize,
        }

        impl HashProvider for FastTestProvider {
            fn start(
                &self,
                desc: CheckDescriptor<'_>,
            ) -> Result<Option<Box<dyn HashStream>>, Error> {
                self.starts.fetch_add(1, Ordering::Relaxed);
                self.inner.start(desc)
            }
            fn supports(&self, desc: CheckDescriptor<'_>) -> Result<bool, Error> {
                self.probes.fetch_add(1, Ordering::Relaxed);
                Ok(matches!(desc.suite_id, 3..=5))
            }
            fn digest_into(
                &self,
                desc: CheckDescriptor<'_>,
                data: &[u8],
                out: &mut [u8],
            ) -> Result<Option<usize>, Error> {
                self.oneshots.fetch_add(1, Ordering::Relaxed);
                let Some(mut s) = self.inner.start(desc)? else {
                    return Ok(None);
                };
                s.update(data)?;
                s.finish_into(out).map(Some)
            }
            fn digest_many_into(
                &self,
                desc: CheckDescriptor<'_>,
                inputs: &[&[u8]],
                outputs: &mut [&mut [u8]],
            ) -> Result<Option<()>, Error> {
                self.batches.fetch_add(1, Ordering::Relaxed);
                for (inp, dst) in inputs.iter().zip(outputs.iter_mut()) {
                    let Some(mut s) = self.inner.start(desc)? else {
                        return Ok(None);
                    };
                    s.update(inp)?;
                    let n = s.finish_into(dst)?;
                    assert_eq!(n, desc.result_bytes);
                }
                Ok(Some(()))
            }
        }

        let p = FastTestProvider {
            inner: TestProvider { fail_suite: None },
            starts: AtomicUsize::new(0),
            oneshots: AtomicUsize::new(0),
            batches: AtomicUsize::new(0),
            probes: AtomicUsize::new(0),
        };
        assert!(HashAlgorithm::Sha512.is_supported(Some(&p)).unwrap());
        assert!(HashAlgorithm::Blake3_256.is_supported(Some(&p)).unwrap());
        assert_eq!(p.starts.load(Ordering::Relaxed), 0);
        assert_eq!(p.probes.load(Ordering::Relaxed), 2);

        let d1 = HashAlgorithm::Sha512
            .try_digest(b"hello", Some(&p))
            .unwrap();
        let d2 = HashAlgorithm::Sha512
            .try_digest(b"world", Some(&p))
            .unwrap();
        assert_eq!(p.starts.load(Ordering::Relaxed), 0);
        assert_eq!(p.oneshots.load(Ordering::Relaxed), 2);

        let batch = HashAlgorithm::Sha512
            .try_digest_many(&[b"hello", b"world"], Some(&p))
            .unwrap();
        assert_eq!(batch, alloc::vec![d1, d2]);
        assert_eq!(p.starts.load(Ordering::Relaxed), 0);
        assert_eq!(p.batches.load(Ordering::Relaxed), 1);

        // Built-in fallback on try_digest_many when provider declines BLAKE3.
        let b_batch = HashAlgorithm::Blake3_256
            .try_digest_many(&[b"hello", b"world"], Some(&p))
            .unwrap();
        assert_eq!(
            b_batch,
            alloc::vec![Digest::blake3_256(b"hello"), Digest::blake3_256(b"world")]
        );
    }
}
