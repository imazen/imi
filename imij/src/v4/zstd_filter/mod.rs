//! Reversible V4 numeric filters over bounded single-segment Zstd frames.

mod dict;
#[cfg(feature = "encode")]
mod encode;
mod palette;
mod rowmix;
#[cfg(feature = "encode")]
mod selector;
pub(crate) mod simd;
#[cfg(all(test, feature = "encode"))]
mod tests;

use crate::{ByteReader, Channels, Error, SampleType};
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
pub(crate) use encode::{
    BaselineGroups, attach_dictionary, emit_compact, encode_direct, prefix_tag,
};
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

const FILTER_LIMIT: usize = 524_288;
pub(crate) const MAX_ZSTD_GROUP_RAW_BYTES: usize = (2 << 20) - 4096;

const KIND_RAW_PLANES: u8 = 0;
const KIND_PALETTE_PACKED: u8 = 1;
const KIND_PALETTE_ROW_MIX: u8 = 2;
const KIND_SG_SUB_PLANES: u8 = 3;
const KIND_SG_ROWMIX_PLANES: u8 = 4;
const KIND_PACKED_ROWMIX: u8 = 5;
const KIND_SG_ROWMIX6_PLANES: u8 = 6;
const KIND_PACKED_ROWMIX6: u8 = 7;
const KIND_GRAY8: u8 = 8;
const KIND_RGBA8: u8 = 9;
const KIND_WIDE16_SPLIT: u8 = 10;
pub(crate) const KIND_TEMP_SUB: u8 = 11;
pub(crate) const KIND_TEMP_SUB_SG_PLANAR: u8 = 12;
pub(crate) const KIND_TEMP_SPAN8_UP: u8 = 13;
pub(crate) const KIND_TEMP_SPAN8_DELTA: u8 = 14;
pub(crate) const KIND_GENERIC_SPLIT: u8 = 15;

const GENERIC_RAW: u8 = 0;
const GENERIC_BYTE_PLANES: u8 = 1;
const GENERIC_BYTE_PLANES_ROWMIX: u8 = 2;

const GRAY_SUB_RAW: u8 = 0;
const GRAY_SUB_ROWMIX: u8 = 1;
const RGBA_SUB_OPAQUE_RGB: u8 = 0;
const RGBA_SUB_PALETTE: u8 = 1;
const RGBA_SUB_4PLANE_ROWMIX: u8 = 2;
const RGBA_SUB_PACKED_ROWMIX: u8 = 3;

const BAD_FILTER: Error = Error::Corrupt("V4 Zstd filter group");

/// Select reversible filters for a bounded V4 group.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ZstdFilterProfile {
    /// Raw, packed palette, and the SIMD row filters.
    FastSimd,
    /// Also consider the sorted palette and seven-predictor rows.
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

#[inline]
pub(crate) const fn is_2b_sample(sample: SampleType) -> bool {
    match sample {
        SampleType::U16 | SampleType::F16 => true,
        #[cfg(feature = "extended")]
        SampleType::I16 => true,
        _ => false,
    }
}

pub(crate) fn supports_filter_format(channels: Channels, sample: SampleType) -> bool {
    super::fast_lz::supports_format(channels, sample)
}

#[cfg(feature = "encode")]
pub(crate) fn max_group_rows(width: usize, bpp: usize) -> usize {
    if width == 0 {
        return 0;
    }
    width
        .checked_mul(bpp)
        .and_then(|bytes| bytes.checked_add(16))
        .map_or(0, |bytes| {
            (MAX_ZSTD_GROUP_RAW_BYTES / bytes)
                .min(FILTER_LIMIT / width)
                .max(1)
        })
}

pub(crate) fn group_fits(width: usize, rows: usize, bpp: usize) -> bool {
    width != 0
        && rows != 0
        && width.checked_mul(rows).is_some_and(|n| n <= FILTER_LIMIT)
        && width
            .checked_mul(bpp)
            .and_then(|n| n.checked_add(16))
            .and_then(|n| n.checked_mul(rows))
            .is_some_and(|n| n <= MAX_ZSTD_GROUP_RAW_BYTES)
}

pub(crate) fn execution_cost(width: u128, rows: u128, bpp: u128) -> Result<(u128, u128), Error> {
    let dimensions = || {
        let width = usize::try_from(width).ok()?;
        let rows = usize::try_from(rows).ok()?;
        let bpp = usize::try_from(bpp).ok()?;
        group_fits(width, rows, bpp).then_some(())
    };
    dimensions().ok_or(Error::TooLarge)?;
    let raw = width * rows * bpp;
    // The filtered packet includes row selectors and palette headers, bounded
    // by the single-frame cap.
    let filtered = (raw + raw.div_ceil(2) + 16 * rows).min(MAX_ZSTD_GROUP_RAW_BYTES as u128);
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
fn decode_inter_kind(
    kind: u8,
    reader: &mut ByteReader<'_>,
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    use super::inter_delta;
    let bpp = channels.count() * sample.bytes();
    match kind {
        KIND_TEMP_SUB => {
            if !supports_filter_format(channels, sample) {
                return Err(BAD_FILTER);
            }
            let expected = width
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(bpp))
                .ok_or(Error::TooLarge)?;
            let frame = reader.bytes(reader.remaining())?;
            let data = scratch.decompress_exact(frame, expected, shared)?;
            inter_delta::inverse_temp_sub(data, width, rows, bpp, output, stride, check_row)
        }
        KIND_TEMP_SUB_SG_PLANAR => {
            if !inter_delta::supports_temp_sub_sg_planar(channels, sample) {
                return Err(BAD_FILTER);
            }
            let expected = width
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(channels.count()))
                .ok_or(Error::TooLarge)?;
            let frame = reader.bytes(reader.remaining())?;
            let data = scratch.decompress_exact(frame, expected, shared)?;
            inter_delta::inverse_temp_sub_sg_planar(
                data, width, rows, channels, output, stride, check_row,
            )
        }
        KIND_TEMP_SPAN8_UP | KIND_TEMP_SPAN8_DELTA => {
            let use_delta = kind == KIND_TEMP_SPAN8_DELTA;
            if !inter_delta::supports_temp_span8(channels, sample) {
                return Err(BAD_FILTER);
            }
            let lower = rows.div_ceil(8);
            let upper = inter_delta::temp_span8_len_cap(width, rows, channels, sample)
                .ok_or(Error::TooLarge)?
                .min(MAX_ZSTD_GROUP_RAW_BYTES);
            let frame = reader.bytes(reader.remaining())?;
            let data = scratch.decompress_bounded(frame, lower, upper, shared)?;
            let expected = inter_delta::temp_span8_expanded_len(
                data, width, rows, channels, sample, use_delta,
            )?;
            if data.len() != expected {
                return Err(BAD_FILTER);
            }
            inter_delta::inverse_temp_span8(
                data, width, rows, channels, sample, use_delta, output, stride, check_row,
            )
        }
        _ => Err(BAD_FILTER),
    }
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
    let mut reader = ByteReader::new(bytes);
    let kind = reader.u8()?;
    if matches!(
        kind,
        KIND_TEMP_SUB | KIND_TEMP_SUB_SG_PLANAR | KIND_TEMP_SPAN8_UP | KIND_TEMP_SPAN8_DELTA
    ) {
        if !inter {
            return Err(BAD_FILTER);
        }
        return decode_inter_kind(
            kind,
            &mut reader,
            (width, rows),
            channels,
            sample,
            output,
            stride,
            scratch,
            shared,
            check_row,
        );
    }
    if kind == KIND_GENERIC_SPLIT {
        return rowmix::decode_generic_split(
            (width, rows),
            channels,
            sample,
            &mut reader,
            output,
            stride,
            scratch,
            shared,
            check_row,
        );
    }
    if channels.count() == 3 && is_1b_sample(sample) {
        rowmix::decode_rgb8_body(
            kind,
            &mut reader,
            (width, rows),
            output,
            stride,
            scratch,
            shared,
            check_row,
        )
    } else {
        rowmix::decode_other(
            (width, rows),
            channels,
            sample,
            kind,
            &mut reader,
            output,
            stride,
            scratch,
            shared,
            check_row,
        )
    }
}
