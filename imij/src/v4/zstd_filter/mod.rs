//! Reversible V4 numeric filters over bounded single-segment Zstd frames.

mod dict;
#[cfg(feature = "encode")]
mod encode;
mod palette;
pub(crate) mod rowmix;
#[cfg(feature = "encode")]
mod selector;
pub(crate) mod simd;
#[cfg(all(test, feature = "encode"))]
mod tests;

use crate::{Channels, Error, SampleType};
#[cfg(feature = "encode")]
use crate::{ImageRef, Metadata, put_varint};
#[cfg(feature = "encode")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "encode")]
use how_far::Pulse;

pub(crate) use dict::{MAX_SHARED_BLOB_BYTES, SharedZstdContext, ZstdFilterScratch};
#[cfg(all(feature = "encode", feature = "lab"))]
pub use dict::{ZstdVerifyStats, reset_zstd_verify_stats, zstd_verify_stats};
#[cfg(feature = "encode")]
pub(crate) use encode::{BaselineGroups, attach_dictionary, emit_compact, encode_direct};
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub use encode::{encode_lossless_hybrid_zstd, encode_lossless_zstd_filter};
pub(crate) use palette::{
    check_indices, packed_bpp, packed_row_bytes, validate_packed_indices,
    write_palette3_packed_rows,
};
#[cfg(feature = "encode")]
pub(crate) use palette::{
    make_palette_first_seen, make_rgba_palette, sort_palette_luminance,
    sort_rgba_palette_luminance, write_packed_palette3, write_palette_row_mix_into,
};
#[cfg(feature = "encode")]
pub(crate) use rowmix::write_packed_bytes_rowmix_body;
pub(crate) use rowmix::{row_mode2, row_modes2_bytes, validate_row_modes2};
#[cfg(feature = "encode")]
use selector::Candidate;
#[cfg(feature = "encode")]
pub(crate) use selector::{select_group_candidate_rect, select_group_candidate_rect_with_mode};

#[cfg(feature = "encode")]
pub(crate) use super::fast_lz::max_group_rows;
pub(crate) use super::fast_lz::{
    MAX_FAST_LZ_GROUP_RAW_BYTES as MAX_ZSTD_GROUP_RAW_BYTES, group_fits,
};

use super::fast_lz::{self, registry};
#[cfg(feature = "encode")]
use fast_lz::*;
const BAD_FILTER: Error = Error::Corrupt("V4 Zstd filter group");

/// Select reversible filters for a bounded V4 group.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ZstdFilterProfile {
    /// Raw, packed palette, and the SIMD row filters.
    FastSimd,
    /// Screen every compatible intra filter, including seven-predictor rows.
    Full,
    /// Raw byte stream only (skips 2D spatial predictors on non-image `U8` planes).
    RawBytes,
}

#[cfg(feature = "encode")]
fn check_cancel(pulse: &dyn Pulse) -> Result<(), Error> {
    pulse.check().map_err(|_| Error::Cancelled)
}

#[inline]
pub(crate) const fn is_1b_sample(sample: SampleType) -> bool {
    match sample {
        SampleType::U8 => true,
        #[cfg(feature = "extended")]
        SampleType::I8 => true,
        _ => false,
    }
}

pub(crate) fn supports_filter_format(channels: Channels, sample: SampleType) -> bool {
    super::fast_lz::supports_format(channels, sample)
}

pub(crate) fn execution_cost(width: u128, rows: u128, bpp: u128) -> Result<(u128, u128), Error> {
    let dimensions = || {
        let width = usize::try_from(width).ok()?;
        let rows = usize::try_from(rows).ok()?;
        let bpp = usize::try_from(bpp).ok()?;
        group_fits(width, rows, bpp).then_some(())
    };
    dimensions().ok_or(Error::TooLarge)?;
    // The filtered packet includes row selectors and palette headers, bounded
    // by the single-frame cap.
    let filtered = fast_lz::expanded_bound(width, rows, bpp);
    Ok((
        3 * filtered + width * bpp * 2 + 32 * 1024,
        12 * filtered + 128 + rows,
    ))
}

fn check_extent(
    width: usize,
    rows: usize,
    bpp: usize,
    stride: usize,
    len: usize,
) -> Result<(), Error> {
    let row = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let extent = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row))
        .ok_or(Error::TooLarge)?;
    if stride < row || len < extent {
        return Err(Error::InvalidInput("V4 Zstd filter raster extent"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_filter_group(
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    inter: bool,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let bpp = channels.count() * sample.bytes();
    if !supports_filter_format(channels, sample) {
        return Err(BAD_FILTER);
    }
    if !group_fits(width, rows, bpp) {
        return Err(Error::TooLarge);
    }
    check_extent(width, rows, bpp, stride, output.len())?;
    let (&header, frame) = bytes.split_first().ok_or(BAD_FILTER)?;
    if header & super::METHOD_MASK != super::ZSTD {
        return Err(BAD_FILTER);
    }
    let (spec, cap) = registry::admit(header, width, rows, channels, sample, inter)?;
    let min = if spec.expanded_len.is_none() { cap } else { 1 };
    scratch.decompress_bounded(frame, min, cap, shared)?;
    spec.reconstruct(
        &scratch.data,
        width,
        rows,
        channels,
        sample,
        output,
        stride,
        &mut scratch.filter,
        check_row,
    )
}

#[cfg(all(feature = "__fuzz", feature = "encode"))]
pub(crate) mod study;
