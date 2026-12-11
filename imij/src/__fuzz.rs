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
