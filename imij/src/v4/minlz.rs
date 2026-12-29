//! Pure safe-Rust MinLZ v1.1 block codec adapter backed by the external `mlz` crate.
//!
//! Only the single-block layer (Literal, Classic LZ77, and MinLZ v1.1 SIMD blocks
//! with PivCo-Huffman literal streams) is used by IMI; `.mz` stream framing, CRC,
//! and index records are out of scope.

#[cfg(feature = "encode")]
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

/// Maximum uncompressed MinLZ block size (8 MiB).
pub const MAX_BLOCK_SIZE: usize = mlz::MAX_BLOCK_SIZE;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    Corrupt(&'static str),
    TooLarge,
    Unsupported,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(msg) => write!(f, "minlz corrupt: {msg}"),
            Error::TooLarge => write!(f, "minlz block too large"),
            Error::Unsupported => write!(f, "minlz unsupported block type"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

#[inline]
fn map_mlz_error(err: mlz::Error) -> Error {
    match err {
        mlz::Error::InputTooLarge { .. }
        | mlz::Error::BlockSizeLimitExceeded { .. }
        | mlz::Error::OutputLimitExceeded { .. }
        | mlz::Error::AllocationFailed => Error::TooLarge,
        mlz::Error::UnsupportedBlockFormat(_) | mlz::Error::UnsupportedFeature(_) => {
            Error::Unsupported
        }
        mlz::Error::CorruptData(msg) => Error::Corrupt(msg),
        mlz::Error::InvalidHeader => Error::Corrupt("invalid minlz block header"),
        mlz::Error::TrailingData => Error::Corrupt("minlz trailing data"),
        mlz::Error::InsufficientSpace { .. } => Error::Corrupt("output slice too short"),
        _ => Error::Corrupt("minlz decode failed"),
    }
}

/// Returns the declared uncompressed length of a MinLZ v1.1 block without decoding.
pub fn decoded_len(src: &[u8]) -> Result<usize, Error> {
    mlz::decoded_block_len(src).map_err(map_mlz_error)
}

#[cfg(feature = "__fuzz")]
fn active_simd_tier() -> &'static str {
    use archmage::SimdToken;
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    if archmage::X64V4xToken::summon().is_some() {
        return "avx512";
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if archmage::X64V3Token::summon().is_some() {
        return "avx2";
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if archmage::NeonToken::summon().is_some() {
        return "neon";
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if archmage::Wasm128Token::summon().is_some() {
        return "wasm128";
    }
    "scalar"
}

/// Reusable Pure safe-Rust MinLZ v1.1 block decoder (zero heap allocations for
/// Classic/Literal blocks; lazily allocates SIMD stream scratch once on first
/// SIMD block).
pub struct Decoder {
    inner: mlz::BlockDecoder,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            inner: mlz::BlockDecoder::new(),
        }
    }

    #[cfg(feature = "__fuzz")]
    pub fn active_tier(&self) -> &'static str {
        active_simd_tier()
    }

    /// Decodes a MinLZ v1.1 block (classic, literal, or SIMD) into `dst`, replacing
    /// its contents. Reuses `dst`'s allocation; on error, `dst` is cleared.
    pub fn decode(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
        self.inner
            .decode_reuse_vec(src, dst, None)
            .map_err(|e| map_mlz_error(*e.error()))
    }

    /// Decodes a MinLZ v1.1 block directly into a caller-provided slice `dst`.
    /// Returns the number of bytes written (`<= dst.len()`).
    pub fn decode_into(&mut self, dst: &mut [u8], src: &[u8]) -> Result<usize, Error> {
        self.inner
            .decode_into(src, dst, None)
            .map(|o| o.output_written())
            .map_err(|e| map_mlz_error(*e.error()))
    }
}

pub(crate) mod encode {
    use alloc::vec::Vec;
    use how_far::Pulse;

    use crate::Error;

    pub(crate) use mlz::Level;

    /// Spare bytes past `max_encoded_block_len`, matching `mlz`.
    const ENCODE_SLACK: usize = 16;

    /// Wire-exact tuning knobs for MinLZ v1.1 SIMD block encoding.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct SimdKnobs {
        pub(crate) no_overlap: bool,
        pub(crate) split_cost: bool,
        pub(crate) long_runs: bool,
        pub(crate) shape_tables: bool,
        pub(crate) small_chunks: bool,
        pub(crate) literals_only: bool,
        pub(crate) op_cost: u8,
    }

    impl SimdKnobs {
        #[inline]
        const fn to_mlz_options(self, tight_chunk_limit: bool) -> mlz::SimdOptions {
            mlz::SimdOptions::new()
                .with_no_overlap(self.no_overlap)
                .with_split_cost(self.split_cost)
                .with_long_runs(self.long_runs)
                .with_shape_tables(self.shape_tables)
                .with_small_chunks(self.small_chunks)
                .with_literals_only(self.literals_only)
                .with_op_cost_clamped(self.op_cost)
                .with_tight_chunk_limit(tight_chunk_limit)
        }
    }

    #[cfg(feature = "encode")]
    #[inline]
    pub(crate) fn encoded_reserve_len(n: usize) -> Option<usize> {
        mlz::max_encoded_block_len(n)?.checked_add(ENCODE_SLACK)
    }

    #[inline]
    fn map_encode_error(err: mlz::Error) -> Error {
        match err {
            mlz::Error::Stopped(_) => Error::Cancelled,
            mlz::Error::InputTooLarge { .. }
            | mlz::Error::BlockSizeLimitExceeded { .. }
            | mlz::Error::OutputLimitExceeded { .. }
            | mlz::Error::AllocationFailed => Error::TooLarge,
            _ => Error::InvalidInput("MinLZ block encode failed"),
        }
    }

    /// Reusable Pure safe-Rust MinLZ v1.1 block encoder.
    pub(crate) struct Encoder {
        inner: mlz::BlockEncoder,
        simd_knobs: SimdKnobs,
    }

    impl Default for Encoder {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Encoder {
        pub(crate) fn new() -> Self {
            Self {
                inner: mlz::BlockEncoder::new(Level::FastestSimd),
                simd_knobs: SimdKnobs::default(),
            }
        }

        #[cfg(feature = "encode")]
        pub(crate) fn set_simd_knobs(&mut self, knobs: SimdKnobs) {
            self.simd_knobs = knobs;
        }

        fn encode_inner(
            &mut self,
            dst: &mut Vec<u8>,
            src: &[u8],
            level: Level,
            tight: bool,
            pulse: Option<&dyn Pulse>,
        ) -> Result<(), Error> {
            self.inner.set_level(level);
            self.inner
                .set_simd_options(self.simd_knobs.to_mlz_options(tight));
            self.inner
                .encode_append(src, dst, pulse)
                .map(|_| ())
                .map_err(|e| map_encode_error(*e.error()))
        }

        /// Appends one MinLZ v1.1 block with tightened SIMD `chunk_limit` and
        /// cooperative `how_far::Pulse` cancellation.
        #[cfg(feature = "encode")]
        pub(crate) fn encode_block_tight_pulse(
            &mut self,
            dst: &mut Vec<u8>,
            src: &[u8],
            level: Level,
            pulse: &dyn Pulse,
        ) -> Result<(), Error> {
            self.encode_inner(dst, src, level, true, Some(pulse))
        }

        /// Appends one MinLZ v1.1 block with tightened SIMD `chunk_limit`.
        pub(crate) fn encode_block_tight<F>(
            &mut self,
            dst: &mut Vec<u8>,
            src: &[u8],
            level: Level,
            mut check: F,
        ) -> Result<(), Error>
        where
            F: FnMut() -> Result<(), Error>,
        {
            check()?;
            self.encode_inner(dst, src, level, true, None)
        }

        /// Appends one MinLZ v1.1 block without tightening `chunk_limit` or
        /// polling cancellation (parity-oracle path).
        #[cfg(feature = "encode")]
        pub(crate) fn encode_block_no_cancel(
            &mut self,
            dst: &mut Vec<u8>,
            src: &[u8],
            level: Level,
        ) -> Result<(), Error> {
            self.encode_inner(dst, src, level, false, None)
        }
    }
}

/// Standalone PivCo-Huffman block codec exposed for `__fuzz` targets.
#[cfg(feature = "__fuzz")]
pub(crate) mod pivco {
    use alloc::vec::Vec;

    pub use mlz::pivco::{MAX_BLOCK_SIZE, MAX_CODE_LEN, Table, build_lengths};

    pub type Error = super::Error;

    pub fn table_from_lengths(lens: &[u8; 256]) -> Result<Table, Error> {
        Table::from_lengths(lens).map_err(|e| super::map_mlz_error(*e.error()))
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Tier {
        Auto,
        Scalar,
        #[cfg(target_arch = "x86_64")]
        Avx2,
        #[cfg(target_arch = "x86_64")]
        Avx512,
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Neon,
    }

    #[derive(Default)]
    pub struct Encoder {
        inner: mlz::pivco::Encoder,
    }

    impl Encoder {
        pub fn encode_vec(&mut self, src: &[u8], t: &Table) -> Result<Vec<u8>, Error> {
            self.inner
                .encode_to_vec(src, t, None)
                .map_err(|e| super::map_mlz_error(*e.error()))
        }
    }

    pub struct Decoder {
        inner: mlz::pivco::Decoder,
    }

    impl Decoder {
        pub fn with_tier(_tier: Tier) -> Self {
            // `mlz::pivco::Decoder` dynamically dispatches via `archmage` tokens;
            // tier-permutation tests exercise every tier through `for_each_token_permutation`.
            Self {
                inner: mlz::pivco::Decoder::new(),
            }
        }

        pub fn decode(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> Result<(), Error> {
            self.inner
                .decode_into(src, dst, t, None)
                .map_err(|e| super::map_mlz_error(*e.error()))
        }
    }
}

/// Hidden parity-test hook implemented as an associated constructor on the
/// public Fast-LZ preset type. Keeping the trait in this crate-private module
/// makes it unnameable downstream while still letting the oracle call its
/// methods on the returned trait object; this avoids exposing the unreleased
/// encoder as supported public API.
#[cfg(feature = "encode")]
#[doc(hidden)]
pub trait MinlzParityHook {
    fn minlz_encode_block(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: i32,
    ) -> Result<(), crate::Error>;
    fn minlz_decode_block(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), crate::Error>;
}

#[cfg(feature = "encode")]
struct MinlzParityHookImpl {
    encoder: encode::Encoder,
    decoder: Decoder,
}

#[cfg(feature = "encode")]
impl MinlzParityHook for MinlzParityHookImpl {
    fn minlz_encode_block(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: i32,
    ) -> Result<(), crate::Error> {
        let level = match level {
            -1 => encode::Level::SuperFast,
            1 => encode::Level::Fastest,
            4 => encode::Level::SuperFastSimd,
            5 => encode::Level::FastestSimd,
            _ => return Err(crate::Error::InvalidInput("unsupported MinLZ parity level")),
        };
        self.encoder.encode_block_no_cancel(dst, src, level)
    }

    fn minlz_decode_block(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), crate::Error> {
        self.decoder
            .decode(dst, src)
            .map_err(|_| crate::Error::Corrupt("safe MinLZ decode failed"))
    }
}

#[cfg(feature = "encode")]
impl crate::v4::FastLzPreset {
    /// Returns the hidden MinLZ parity-test hook. Not a supported API.
    #[doc(hidden)]
    pub fn minlz_parity_hook() -> Box<dyn MinlzParityHook> {
        Box::new(MinlzParityHookImpl {
            encoder: encode::Encoder::new(),
            decoder: Decoder::new(),
        })
    }
}
