//! V4 Adaptive `NorthOnly` profiles (`P_NCTX_U8` / `P_NCTX_U16`): independent
//! 16-lane rANS groups with north-row activity contexts and inline frequency
//! tables under `H_ADAPTIVE_MODELS` / Tag 0.

use crate::rans::{MISSING_ENTRY, NL as LANES, RANS_L as LOWER, Words, lane_widths};
use crate::{Channels, Error, SampleType};
use alloc::vec::Vec;

mod decode;
#[cfg(feature = "encode")]
mod encode;
mod pixels;
mod simd;
mod wire;

#[cfg(any(test, feature = "__fuzz"))]
pub(crate) use decode::decode_group;
pub(crate) use decode::{Scratch, decode_group_after_select};
#[cfg(all(test, feature = "encode"))]
pub(crate) use encode::encode_group_no_const_slot;
#[cfg(feature = "encode")]
pub(crate) use encode::{
    build_nctx_head, encode_direct, encode_direct_with_checksum, encode_group,
    encode_group_with_const_slot, write_nctx_model_def,
};

pub(crate) const CONTEXTS: usize = 4;
pub(crate) const SCALE_BITS: u32 = 9;
pub(crate) const SCALE: usize = 1 << SCALE_BITS;
pub(crate) const TABLE_SIZE: usize = CONTEXTS * SCALE;
pub(crate) const MAX_INLINE_TABLE_BYTES: usize = 16_384;
const BAD: Error = Error::Corrupt("V4 north-context rANS group");
const MAX_PADDED_SAMPLES: u128 = 2 << 20;
pub(crate) const MAX_GROUP_WIDTH: usize = 32_768;
const SUB_GREEN: u8 = 1;

pub(crate) fn supports_format(channels: Channels, sample: SampleType) -> bool {
    matches!(channels, Channels::Gray | Channels::Rgb | Channels::Rgba)
        && matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F16)
}

#[cfg(feature = "encode")]
pub(crate) fn max_group_rows(width: usize, channels: usize) -> usize {
    let padded = width.div_ceil(LANES) * LANES;
    MAX_PADDED_SAMPLES as usize / (padded * channels)
}

// One row of residuals, context indices and two predictor rows per slot.
// The reusable lookup tables are independent of raster dimensions.
pub(crate) fn execution_cost(
    width: u128,
    rows: u128,
    channels: usize,
    bps: usize,
) -> Result<(u128, u128), Error> {
    if width == 0 || width > MAX_GROUP_WIDTH as u128 || rows == 0 {
        return Err(BAD);
    }
    let padded = width.div_ceil(LANES as u128) * LANES as u128;
    let slots = channels as u128;
    let samples = padded
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(slots))
        .ok_or(BAD)?;
    if samples > MAX_PADDED_SAMPLES {
        return Err(BAD);
    }
    let tables = slots * (TABLE_SIZE as u128);
    let row_scratch = padded * slots * (3 * bps as u128 + 2);
    let work = tables + samples * (2 + bps as u128) + rows;
    Ok((4 * tables + row_scratch, work))
}

fn resize<T: Copy>(values: &mut Vec<T>, n: usize, value: T) -> Result<(), Error> {
    values
        .try_reserve_exact(n.saturating_sub(values.len()))
        .map_err(|_| Error::TooLarge)?;
    values.resize(n, value);
    Ok(())
}

#[cfg(all(test, feature = "encode"))]
mod tests;
