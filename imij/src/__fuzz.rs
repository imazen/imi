//! Fuzz and corruption-test entry points. **Not a public API**: unstable,
//! doc-hidden, compiled only with the `__fuzz` feature (never default).
//!
//! Exposes the untrusted-input decoders below the container so `fuzz/` and
//! `imij/tests/lz_corruption*.rs` can reach them directly:
//! - [`minlz`]: one raw MinLZ v1.1 block (classic, literal or SIMD).
//! - [`FastLzGroup`]: one `Feature::FastLz` group payload with the same
//!   geometry admission the file decoder applies.
//!
//! These wrappers add no validation of their own; they only forward.

use crate::{Channels, Error, SampleType};

/// Raw MinLZ v1.1 block decoding (the vendored pure-safe decoder).
pub mod minlz {
    pub use crate::v4::minlz::{Decoder, Error, MAX_BLOCK_SIZE, decoded_len};

    /// Name of the SIMD execution tier a fresh [`Decoder`] selects now
    /// (follows archmage token availability, including test-time disables).
    pub fn active_tier() -> &'static str {
        Decoder::new().active_tier()
    }
}

/// One fast-LZ group decoder with reusable scratch, as a decode worker holds it.
#[derive(Default)]
pub struct FastLzGroup {
    scratch: crate::v4::fast_lz::FastLzScratch,
}

impl FastLzGroup {
    /// A fresh decoder (scratch allocated lazily on first use).
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes one group payload (`filter u8 · stream`) of `width × rows`
    /// pixels into `output` rows of `stride` bytes. Returns the number of
    /// row callbacks the decoder made (a decoder that writes a row must have
    /// polled for it first).
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        width: usize,
        rows: usize,
        channels: Channels,
        sample: SampleType,
        payload: &[u8],
        output: &mut [u8],
        stride: usize,
    ) -> Result<usize, Error> {
        let mut polled = 0usize;
        crate::v4::fast_lz::decode_group(
            (width, rows),
            channels,
            sample,
            payload,
            output,
            stride,
            &mut self.scratch,
            &mut || {
                polled += 1;
                Ok(())
            },
        )?;
        Ok(polled)
    }

    /// Planned `(working bytes, work units)` the file decoder admits for one
    /// group of this geometry before decoding it.
    pub fn execution_cost(width: u64, rows: u64, bpp: u64) -> Result<(u128, u128), Error> {
        crate::v4::fast_lz::execution_cost(width.into(), rows.into(), bpp.into())
    }

    /// The largest raw (unfiltered) group the decoder admits.
    pub const MAX_RAW_BYTES: usize = crate::v4::fast_lz::MAX_FAST_LZ_GROUP_RAW_BYTES;
}

/// PivCo Huffman blocks (the literal coder inside MinLZ SIMD blocks):
/// tables from code lengths, the encoder, and the decoder at a forced tier.
pub mod pivco {
    use crate::v4::minlz::pivco::{Decoder, Encoder, build_lengths};
    pub use crate::v4::minlz::pivco::{Error, MAX_BLOCK_SIZE, MAX_CODE_LEN, Table, Tier};
    use alloc::vec::Vec;

    /// A table from 256 code lengths (`Err` unless a complete prefix code).
    pub fn table(lens: &[u8; 256]) -> Result<Table, Error> {
        let mut t = Table::default();
        t.set_lengths(lens)?;
        Ok(t)
    }

    /// Length-limited Huffman code lengths for a histogram (`false` when none).
    pub fn huffman_lengths(hist: &[u64; 256], lens: &mut [u8; 256]) -> bool {
        build_lengths(hist, lens)
    }

    /// Encodes `src` (1..=65535 bytes) with `t`.
    pub fn encode(src: &[u8], t: &Table) -> Result<Vec<u8>, Error> {
        Encoder::default().encode_vec(src, t)
    }

    /// Decodes `src` into exactly `dst.len()` symbols at `tier`.
    pub fn decode(dst: &mut [u8], src: &[u8], t: &Table, tier: Tier) -> Result<(), Error> {
        Decoder::with_tier(tier).decode(dst, src, t)
    }

    /// Every tier this build can name (unavailable ones fall back to scalar).
    pub fn tiers() -> Vec<Tier> {
        alloc::vec![
            Tier::Auto,
            Tier::Scalar,
            #[cfg(target_arch = "x86_64")]
            Tier::Avx2,
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon,
        ]
    }
}
