//! Self-describing byte-plane filter (`FILTER_BYTE_PLANES_SMART`).
//!
//! Splits pixels into `N = channels * sample_bytes` little-endian wire byte
//! planes (`1..=32`) and codes each plane independently using the most compact
//! reversible mode:
//! - `0` (`Raw`): `[0][bytes[count]]`
//! - `1` (`Constant`): `[1][val]`
//! - `2` (`Copy`): `[2][src]` (`src < p`)
//! - `3` (`MaskPack`): `[3][base][mask][packed]` (`bits = popcnt(mask) in 1..=7`,
//!   `base & mask == 0`, zero high padding bits in the final byte)
//! - `4` (`DictPack`): `[4][n - 1][vals[n]][packed]` (`2 <= n <= 128`, strictly
//!   ascending `vals`, `bits = ceil_log2(n) in 1..=7`, zero high padding bits,
//!   every code `< n`)
//! - `5` (`SubN`): `[5][bytes[count]]` (row 0 literal, `y > 0` vertical delta)
//!
//! No outer length table is needed: every plane's exact byte length is uniquely
//! determined by `(width, rows, mode, header)`.

use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::super::zstd_filter;
use super::BAD_FAST_LZ;
use super::packed::{interleave2_u8_row, interleave4_u8_row};
use super::registry::{FilterScratch, ensure_zeroed};
use crate::{Channels, Error, SampleType};

const MODE_RAW: u8 = 0;
const MODE_CONSTANT: u8 = 1;
const MODE_COPY: u8 = 2;
const MODE_MASK_PACK: u8 = 3;
const MODE_DICT_PACK: u8 = 4;
const MODE_SUB_N: u8 = 5;

const MAX_PLANES: usize = 32;

/// Worst-case expanded body length (`N * (count + 131)`).
/// Every plane mode fits within `count + 131` bytes (`DictPack` max is
/// `2 + 128 + ceil(count * 7 / 8) <= count + 131`).
pub(crate) fn smart_planes_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    let n = channels.count().checked_mul(sample.bytes())?;
    let count = width.checked_mul(rows)?;
    let per_plane = count.checked_add(131)?;
    n.checked_mul(per_plane)
}

#[inline]
fn expand_mask_code(code: u8, base: u8, mask: u8) -> u8 {
    let mut value = base;
    let mut from = 0u8;
    for to in 0..8u8 {
        if (mask & (1u8 << to)) != 0 {
            value |= ((code >> from) & 1) << to;
            from += 1;
        }
    }
    value
}

#[cfg(feature = "encode")]
#[inline]
fn compact_mask_val(v: u8, mask: u8) -> u8 {
    let mut code = 0u8;
    let mut to = 0u8;
    for from in 0..8u8 {
        if (mask & (1u8 << from)) != 0 {
            code |= ((v >> from) & 1) << to;
            to += 1;
        }
    }
    code
}

#[inline]
fn ceil_log2_n(n: usize) -> u8 {
    (usize::BITS - (n - 1).leading_zeros()) as u8
}

/// Validates every plane header and returns the exact expanded byte length.
pub(crate) fn smart_planes_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    let n = channels.count() * sample.bytes();
    if n == 0 || n > MAX_PLANES {
        return Err(BAD_FAST_LZ);
    }
    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let mut pos = 0usize;
    for p in 0..n {
        let mode = *data.get(pos).ok_or(BAD_FAST_LZ)?;
        pos += 1;
        match mode {
            MODE_RAW | MODE_SUB_N => {
                let end = pos.checked_add(count).ok_or(Error::TooLarge)?;
                if end > data.len() {
                    return Err(BAD_FAST_LZ);
                }
                pos = end;
            }
            MODE_CONSTANT => {
                if pos >= data.len() {
                    return Err(BAD_FAST_LZ);
                }
                pos += 1;
            }
            MODE_COPY => {
                let src = usize::from(*data.get(pos).ok_or(BAD_FAST_LZ)?);
                if src >= p {
                    return Err(BAD_FAST_LZ);
                }
                pos += 1;
            }
            MODE_MASK_PACK => {
                let base = *data.get(pos).ok_or(BAD_FAST_LZ)?;
                let mask = *data.get(pos + 1).ok_or(BAD_FAST_LZ)?;
                pos += 2;
                let bits = mask.count_ones() as usize;
                if !(1..=7).contains(&bits) || (base & mask) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                let total_bits = count.checked_mul(bits).ok_or(Error::TooLarge)?;
                let packed_len = total_bits.div_ceil(8);
                let end = pos.checked_add(packed_len).ok_or(Error::TooLarge)?;
                if end > data.len() {
                    return Err(BAD_FAST_LZ);
                }
                let rem = total_bits & 7;
                if rem != 0 && (data[end - 1] >> rem) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                pos = end;
            }
            MODE_DICT_PACK => {
                let entries = usize::from(*data.get(pos).ok_or(BAD_FAST_LZ)?) + 1;
                pos += 1;
                if !(2..=128).contains(&entries) {
                    return Err(BAD_FAST_LZ);
                }
                let vals_end = pos.checked_add(entries).ok_or(Error::TooLarge)?;
                let vals = data.get(pos..vals_end).ok_or(BAD_FAST_LZ)?;
                if vals.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(BAD_FAST_LZ);
                }
                pos = vals_end;
                let bits = usize::from(ceil_log2_n(entries));
                let total_bits = count.checked_mul(bits).ok_or(Error::TooLarge)?;
                let packed_len = total_bits.div_ceil(8);
                let end = pos.checked_add(packed_len).ok_or(Error::TooLarge)?;
                if end > data.len() {
                    return Err(BAD_FAST_LZ);
                }
                let rem = total_bits & 7;
                if rem != 0 && (data[end - 1] >> rem) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                pos = end;
            }
            _ => return Err(BAD_FAST_LZ),
        }
    }
    Ok(pos)
}

#[inline]
fn unpack8<const B: usize>(
    data: &[u8],
    out: &mut [u8],
    lut: &[u8; 256],
    limit: u16,
) -> Result<usize, Error> {
    let groups = (data.len() / B).min(out.len() / 8);
    let mask = (1u64 << B) - 1;
    for (src, dst) in data
        .as_chunks::<B>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
        .take(groups)
    {
        let mut word_bytes = [0u8; 8];
        word_bytes[..B].copy_from_slice(src);
        let word = u64::from_le_bytes(word_bytes);
        for (i, v) in dst.iter_mut().enumerate() {
            let code = ((word >> (i * B)) & mask) as usize;
            if code >= limit as usize {
                return Err(BAD_FAST_LZ);
            }
            *v = lut[code];
        }
    }
    Ok(groups * 8)
}

#[derive(Clone, Copy)]
enum PlaneKind {
    Raw {
        start: usize,
    },
    Constant(u8),
    Copy(usize),
    SubN {
        start: usize,
    },
    Packed {
        bits: u8,
        lut_idx: u8,
        limit: u16,
        offset: usize,
        end: usize,
        acc: u16,
        pending: u8,
    },
}

#[inline]
fn interleave_row(
    planes: &[u8],
    width: usize,
    channels: usize,
    sample_bytes: usize,
    dst: &mut [u8],
) {
    let n = channels * sample_bytes;
    #[cfg(target_endian = "little")]
    {
        let _ = (channels, sample_bytes);
        match n {
            1 => dst.copy_from_slice(&planes[..width]),
            2 => {
                let (p0, p1) = planes.split_at(width);
                interleave2_u8_row(p0, p1, dst);
            }
            3 => {
                let (p0, rest) = planes.split_at(width);
                let (p1, p2) = rest.split_at(width);
                let (mut e0, mut e1, mut e2) = ([], [], []);
                zstd_filter::simd::rowmix_3plane(
                    zstd_filter::simd::ROW_NONE,
                    false,
                    false,
                    p0,
                    p1,
                    p2,
                    &mut e0,
                    &mut e1,
                    &mut e2,
                    dst,
                );
            }
            4 => {
                let (p0, r1) = planes.split_at(width);
                let (p1, r2) = r1.split_at(width);
                let (p2, p3) = r2.split_at(width);
                interleave4_u8_row(p0, p1, p2, p3, dst);
            }
            6 => {
                let p0 = &planes[..width];
                let p1 = &planes[width..2 * width];
                let p2 = &planes[2 * width..3 * width];
                let p3 = &planes[3 * width..4 * width];
                let p4 = &planes[4 * width..5 * width];
                let p5 = &planes[5 * width..6 * width];
                for (x, px) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    *px = [p0[x], p1[x], p2[x], p3[x], p4[x], p5[x]];
                }
            }
            8 => {
                let p0 = &planes[..width];
                let p1 = &planes[width..2 * width];
                let p2 = &planes[2 * width..3 * width];
                let p3 = &planes[3 * width..4 * width];
                let p4 = &planes[4 * width..5 * width];
                let p5 = &planes[5 * width..6 * width];
                let p6 = &planes[6 * width..7 * width];
                let p7 = &planes[7 * width..8 * width];
                for (x, px) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    *px = [p0[x], p1[x], p2[x], p3[x], p4[x], p5[x], p6[x], p7[x]];
                }
            }
            _ => {
                for (x, px) in dst.chunks_exact_mut(n).enumerate() {
                    for (p, byte) in px.iter_mut().enumerate() {
                        *byte = planes[p * width + x];
                    }
                }
            }
        }
    }
    #[cfg(target_endian = "big")]
    {
        for (x, px) in dst.chunks_exact_mut(n).enumerate() {
            for c in 0..channels {
                for b_le in 0..sample_bytes {
                    let p = c * sample_bytes + b_le;
                    let mem_byte = c * sample_bytes + (sample_bytes - 1 - b_le);
                    px[mem_byte] = planes[p * width + x];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_smart_planes(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let ch = channels.count();
    let sb = sample.bytes();
    let n = ch * sb;
    if n == 0 || n > MAX_PLANES {
        return Err(BAD_FAST_LZ);
    }
    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let row_bytes = width * n;

    let mut kinds = [PlaneKind::Constant(0); MAX_PLANES];
    let mut luts: Vec<[u8; 256]> = Vec::new();
    let mut pos = 0usize;

    for p in 0..n {
        let mode = *raw.get(pos).ok_or(BAD_FAST_LZ)?;
        pos += 1;
        kinds[p] = match mode {
            MODE_RAW => {
                let end = pos.checked_add(count).ok_or(Error::TooLarge)?;
                if end > raw.len() {
                    return Err(BAD_FAST_LZ);
                }
                let start = pos;
                pos = end;
                PlaneKind::Raw { start }
            }
            MODE_CONSTANT => {
                let val = *raw.get(pos).ok_or(BAD_FAST_LZ)?;
                pos += 1;
                PlaneKind::Constant(val)
            }
            MODE_COPY => {
                let src = usize::from(*raw.get(pos).ok_or(BAD_FAST_LZ)?);
                if src >= p {
                    return Err(BAD_FAST_LZ);
                }
                pos += 1;
                PlaneKind::Copy(src)
            }
            MODE_MASK_PACK => {
                let base = *raw.get(pos).ok_or(BAD_FAST_LZ)?;
                let mask = *raw.get(pos + 1).ok_or(BAD_FAST_LZ)?;
                pos += 2;
                let bits = mask.count_ones() as u8;
                if !(1..=7).contains(&bits) || (base & mask) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                let total_bits = count
                    .checked_mul(usize::from(bits))
                    .ok_or(Error::TooLarge)?;
                let packed_len = total_bits.div_ceil(8);
                let end = pos.checked_add(packed_len).ok_or(Error::TooLarge)?;
                if end > raw.len() {
                    return Err(BAD_FAST_LZ);
                }
                let rem = total_bits & 7;
                if rem != 0 && (raw[end - 1] >> rem) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                let lut_idx = luts.len() as u8;
                luts.try_reserve(1).map_err(|_| Error::TooLarge)?;
                luts.push(core::array::from_fn(|v| {
                    expand_mask_code(v as u8, base, mask)
                }));
                let offset = pos;
                pos = end;
                PlaneKind::Packed {
                    bits,
                    lut_idx,
                    limit: 1u16 << bits,
                    offset,
                    end,
                    acc: 0,
                    pending: 0,
                }
            }
            MODE_DICT_PACK => {
                let entries = usize::from(*raw.get(pos).ok_or(BAD_FAST_LZ)?) + 1;
                pos += 1;
                if !(2..=128).contains(&entries) {
                    return Err(BAD_FAST_LZ);
                }
                let vals_end = pos.checked_add(entries).ok_or(Error::TooLarge)?;
                let vals = raw.get(pos..vals_end).ok_or(BAD_FAST_LZ)?;
                if vals.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(BAD_FAST_LZ);
                }
                pos = vals_end;
                let bits = ceil_log2_n(entries);
                let total_bits = count
                    .checked_mul(usize::from(bits))
                    .ok_or(Error::TooLarge)?;
                let packed_len = total_bits.div_ceil(8);
                let end = pos.checked_add(packed_len).ok_or(Error::TooLarge)?;
                if end > raw.len() {
                    return Err(BAD_FAST_LZ);
                }
                let rem = total_bits & 7;
                if rem != 0 && (raw[end - 1] >> rem) != 0 {
                    return Err(BAD_FAST_LZ);
                }
                let mut lut = [0u8; 256];
                lut[..entries].copy_from_slice(vals);
                let lut_idx = luts.len() as u8;
                luts.try_reserve(1).map_err(|_| Error::TooLarge)?;
                luts.push(lut);
                let offset = pos;
                pos = end;
                PlaneKind::Packed {
                    bits,
                    lut_idx,
                    limit: entries as u16,
                    offset,
                    end,
                    acc: 0,
                    pending: 0,
                }
            }
            MODE_SUB_N => {
                let end = pos.checked_add(count).ok_or(Error::TooLarge)?;
                if end > raw.len() {
                    return Err(BAD_FAST_LZ);
                }
                let start = pos;
                pos = end;
                PlaneKind::SubN { start }
            }
            _ => return Err(BAD_FAST_LZ),
        };
    }
    if pos != raw.len() {
        return Err(BAD_FAST_LZ);
    }

    ensure_zeroed(&mut scratch.prev8, row_bytes, 0)?;
    let row_planes = &mut scratch.prev8[..row_bytes];

    // Pre-fill constant planes once; they stay intact across all rows.
    for (p, kind) in kinds[..n].iter().enumerate() {
        if let PlaneKind::Constant(v) = *kind {
            row_planes[p * width..(p + 1) * width].fill(v);
        }
    }

    for y in 0..rows {
        check_row()?;
        let row_off = y * width;
        for (p, kind) in kinds[..n].iter_mut().enumerate() {
            match kind {
                PlaneKind::Constant(_) => {}
                PlaneKind::Raw { start } => {
                    row_planes[p * width..(p + 1) * width]
                        .copy_from_slice(&raw[*start + row_off..][..width]);
                }
                PlaneKind::Copy(src) => {
                    let (before, rest) = row_planes.split_at_mut(p * width);
                    rest[..width].copy_from_slice(&before[*src * width..(*src + 1) * width]);
                }
                PlaneKind::SubN { start } => {
                    let dst = &mut row_planes[p * width..(p + 1) * width];
                    let src = &raw[*start + row_off..][..width];
                    if y == 0 {
                        dst.copy_from_slice(src);
                    } else {
                        zstd_filter::simd::add_row(dst, src);
                    }
                }
                PlaneKind::Packed {
                    bits,
                    lut_idx,
                    limit,
                    offset,
                    end,
                    acc,
                    pending,
                } => {
                    let dest = &mut row_planes[p * width..(p + 1) * width];
                    let lut = &luts[usize::from(*lut_idx)];
                    let done = if *pending == 0 {
                        let bytes = &raw[*offset..*end];
                        match *bits {
                            1 => unpack8::<1>(bytes, dest, lut, *limit)?,
                            2 => unpack8::<2>(bytes, dest, lut, *limit)?,
                            3 => unpack8::<3>(bytes, dest, lut, *limit)?,
                            4 => unpack8::<4>(bytes, dest, lut, *limit)?,
                            5 => unpack8::<5>(bytes, dest, lut, *limit)?,
                            6 => unpack8::<6>(bytes, dest, lut, *limit)?,
                            7 => unpack8::<7>(bytes, dest, lut, *limit)?,
                            _ => return Err(BAD_FAST_LZ),
                        }
                    } else {
                        0
                    };
                    *offset += (done / 8) * usize::from(*bits);
                    let code_mask = (1u16 << *bits) - 1;
                    for v in &mut dest[done..] {
                        if *pending < *bits {
                            let b = *raw.get(*offset).ok_or(BAD_FAST_LZ)?;
                            *acc |= u16::from(b) << *pending;
                            *offset += 1;
                            *pending += 8;
                        }
                        let code = *acc & code_mask;
                        if code >= *limit {
                            return Err(BAD_FAST_LZ);
                        }
                        *v = lut[code as usize];
                        *acc >>= *bits;
                        *pending -= *bits;
                    }
                }
            }
        }
        interleave_row(
            row_planes,
            width,
            ch,
            sb,
            &mut output[y * stride..][..row_bytes],
        );
    }

    Ok(())
}

// =============================================================================
// Forward Encoder
// =============================================================================

/// Plane-level score balancing zero-order entropy with raw byte count (`+ len/4`)
/// so LZ77-only backends (`misa77::Light`/`MinLZ`) favor bit/dict packing when
/// bit-depth is narrow (`<= 4` bits) while smooth high bytes still pick `SubN`.
#[cfg(feature = "encode")]
fn plane_cost(data: &[u8]) -> u64 {
    if data.is_empty() {
        return 0;
    }
    let mut counts = [0u32; 256];
    for &b in data {
        counts[usize::from(b)] += 1;
    }
    let n = data.len() as f64;
    let mut bits = 0.0;
    for &count in &counts {
        if count != 0 {
            let c = f64::from(count);
            bits += c * libm::log2(n / c);
        }
    }
    (bits / 8.0) as u64 + (data.len() as u64) / 4
}

#[cfg(feature = "encode")]
fn pack_codes_into(data: &[u8], map: &[u8; 256], bits: u8, out: &mut Vec<u8>) {
    let mut acc = 0u16;
    let mut used = 0u8;
    for &v in data {
        acc |= u16::from(map[usize::from(v)]) << used;
        used += bits;
        if used >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            used -= 8;
        }
    }
    if used != 0 {
        out.push(acc as u8);
    }
}

/// Zero-allocation fast structural pre-screen: returns `true` iff at least one
/// LE byte plane might use `Constant`, `Copy`, `MaskPack`, or `DictPack`.
#[cfg(feature = "encode")]
fn has_potential_structural_planes(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    let ch = channels.count();
    let sb = sample.bytes();
    let n = ch * sb;
    let row_bytes = width * n;

    let mut and = [0xFFu8; MAX_PLANES];
    let mut or = [0u8; MAX_PLANES];
    let mut fp = [0u64; MAX_PLANES];
    let mut seen = [[0u64; 4]; MAX_PLANES];

    for y in 0..rows {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let row = &pixels[y * stride..][..row_bytes];
        #[cfg(target_endian = "little")]
        for px in row.chunks_exact(n) {
            for p in 0..n {
                let v = px[p];
                and[p] &= v;
                or[p] |= v;
                fp[p] = fp[p]
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(u64::from(v));
                seen[p][usize::from(v >> 6)] |= 1u64 << (v & 63);
            }
        }
        #[cfg(target_endian = "big")]
        for px in row.chunks_exact(n) {
            for c in 0..ch {
                for b_le in 0..sb {
                    let p = c * sb + b_le;
                    let v = px[c * sb + (sb - 1 - b_le)];
                    and[p] &= v;
                    or[p] |= v;
                    fp[p] = fp[p]
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(u64::from(v));
                    seen[p][usize::from(v >> 6)] |= 1u64 << (v & 63);
                }
            }
        }
    }

    for p in 0..n {
        let mask = and[p] ^ or[p];
        if mask.count_ones() <= 7 {
            return Ok(true);
        }
        let distinct = seen[p][0].count_ones()
            + seen[p][1].count_ones()
            + seen[p][2].count_ones()
            + seen[p][3].count_ones();
        if distinct <= 128 {
            return Ok(true);
        }
        if fp[..p].contains(&fp[p]) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn encode_smart_planes_inner(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    require_structural: bool,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    let ch = channels.count();
    let sb = sample.bytes();
    let n = ch * sb;
    if n == 0 || n > MAX_PLANES {
        return Err(Error::InvalidInput("V4 smart byte-planes format"));
    }
    if require_structural
        && !has_potential_structural_planes(pixels, stride, width, rows, channels, sample, pulse)?
    {
        return Ok(false);
    }

    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let row_bytes = width.checked_mul(n).ok_or(Error::TooLarge)?;

    let mut originals: Vec<Vec<u8>> = Vec::new();
    originals
        .try_reserve_exact(n.saturating_sub(1))
        .map_err(|_| Error::TooLarge)?;
    let mut orig_fps = [0u64; MAX_PLANES];
    let mut subn_buf = Vec::new();
    let mut pack_buf = Vec::new();
    let mut structural_win = false;

    out.clear();
    let est = smart_planes_len_cap(width, rows, channels, sample).ok_or(Error::TooLarge)?;
    let reserve = est.min(count.saturating_mul(n).saturating_add(n * 4));
    if out.capacity() < reserve {
        *out = Vec::new();
        out.try_reserve_exact(reserve)
            .map_err(|_| Error::TooLarge)?;
    }

    for p in 0..n {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let mut data = Vec::new();
        data.try_reserve_exact(count).map_err(|_| Error::TooLarge)?;

        let mut and = 0xFFu8;
        let mut or = 0u8;
        let mut fp = 0u64;
        let mut seen = [false; 256];
        let c = p / sb;
        let b_le = p % sb;
        let mem_off = if cfg!(target_endian = "big") {
            c * sb + (sb - 1 - b_le)
        } else {
            p
        };

        for y in 0..rows {
            let row = &pixels[y * stride..][..row_bytes];
            for px in row.chunks_exact(n) {
                let v = px[mem_off];
                data.push(v);
                and &= v;
                or |= v;
                fp = fp
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(u64::from(v));
                seen[usize::from(v)] = true;
            }
        }

        let mask = and ^ or;
        let mask_bits = mask.count_ones() as u8;
        if mask_bits == 0 {
            out.try_reserve(2).map_err(|_| Error::TooLarge)?;
            out.extend_from_slice(&[MODE_CONSTANT, and]);
            structural_win = true;
            if p + 1 < n {
                originals.push(Vec::new());
            }
            continue;
        }

        if let Some(src) = (0..originals.len())
            .find(|&q| !originals[q].is_empty() && orig_fps[q] == fp && originals[q] == data)
        {
            out.try_reserve(2).map_err(|_| Error::TooLarge)?;
            out.extend_from_slice(&[MODE_COPY, src as u8]);
            structural_win = true;
            if p + 1 < n {
                originals.push(Vec::new());
            }
            continue;
        }

        // Compare Raw vs SubN (vertical delta) on the full-byte plane.
        let raw_score = plane_cost(&data);
        let mut use_subn = false;
        let mut best_unpacked_score = raw_score;
        if rows > 1 {
            subn_buf.clear();
            if subn_buf.capacity() < count {
                subn_buf = Vec::new();
                subn_buf
                    .try_reserve_exact(count)
                    .map_err(|_| Error::TooLarge)?;
            }
            subn_buf.extend_from_slice(&data[..width]);
            for y in 1..rows {
                let cur = &data[y * width..(y + 1) * width];
                let prev = &data[(y - 1) * width..y * width];
                for (&cv, &pv) in cur.iter().zip(prev) {
                    subn_buf.push(cv.wrapping_sub(pv));
                }
            }
            let subn_score = plane_cost(&subn_buf);
            if subn_score < best_unpacked_score {
                use_subn = true;
                best_unpacked_score = subn_score;
            }
        }

        // Evaluate MaskPack (1..=7 bits) and DictPack (2..=128 distinct values).
        let mut values = [0u8; 128];
        let mut nvalues = 0usize;
        let mut dict_ok = true;
        for (v, &present) in seen.iter().enumerate() {
            if present {
                if nvalues == 128 {
                    dict_ok = false;
                    break;
                }
                values[nvalues] = v as u8;
                nvalues += 1;
            }
        }
        let mask_len = if (1..=7).contains(&mask_bits) {
            Some(
                3usize
                    + count
                        .checked_mul(usize::from(mask_bits))
                        .ok_or(Error::TooLarge)?
                        .div_ceil(8),
            )
        } else {
            None
        };
        let dict_bits = if dict_ok && (2..=128).contains(&nvalues) {
            ceil_log2_n(nvalues)
        } else {
            8
        };
        let dict_len = if dict_bits <= 7 {
            Some(
                2usize
                    + nvalues
                    + count
                        .checked_mul(usize::from(dict_bits))
                        .ok_or(Error::TooLarge)?
                        .div_ceil(8),
            )
        } else {
            None
        };

        // Pick the shorter packed representation (ties go to MaskPack).
        let packed_choice = match (mask_len, dict_len) {
            (Some(ml), Some(dl)) if dl < ml => Some((MODE_DICT_PACK, dl)),
            (Some(ml), _) => Some((MODE_MASK_PACK, ml)),
            (None, Some(dl)) => Some((MODE_DICT_PACK, dl)),
            (None, None) => None,
        };

        let mut picked_packed = false;
        if let Some((pmode, plen)) = packed_choice
            && plen < count + 1
        {
            pack_buf.clear();
            if pack_buf.capacity() < plen {
                pack_buf = Vec::new();
                pack_buf
                    .try_reserve_exact(plen)
                    .map_err(|_| Error::TooLarge)?;
            }
            if pmode == MODE_MASK_PACK {
                pack_buf.extend_from_slice(&[MODE_MASK_PACK, and, mask]);
                let codes: [u8; 256] = core::array::from_fn(|v| compact_mask_val(v as u8, mask));
                pack_codes_into(&data, &codes, mask_bits, &mut pack_buf);
            } else {
                pack_buf.extend_from_slice(&[MODE_DICT_PACK, (nvalues - 1) as u8]);
                pack_buf.extend_from_slice(&values[..nvalues]);
                let mut indices = [0u8; 256];
                for (i, &v) in values[..nvalues].iter().enumerate() {
                    indices[usize::from(v)] = i as u8;
                }
                pack_codes_into(&data, &indices, dict_bits, &mut pack_buf);
            }
            let pscore = plane_cost(&pack_buf);
            if pscore < best_unpacked_score {
                out.try_reserve(pack_buf.len())
                    .map_err(|_| Error::TooLarge)?;
                out.extend_from_slice(&pack_buf);
                structural_win = true;
                picked_packed = true;
            }
        }

        if !picked_packed {
            out.try_reserve(1 + count).map_err(|_| Error::TooLarge)?;
            if use_subn {
                out.push(MODE_SUB_N);
                out.extend_from_slice(&subn_buf);
            } else {
                out.push(MODE_RAW);
                out.extend_from_slice(&data);
            }
        }

        if p + 1 < n {
            orig_fps[p] = fp;
            originals.push(data);
        }
    }

    if require_structural && !structural_win {
        out.clear();
        return Ok(false);
    }
    Ok(true)
}

/// Content-gated forward transform for automatic search (`SampledFast`,
/// `SampledAll`, `FullSearch`, default `ExactSearch`, `Zstd`). Returns
/// `Ok(false)` without writing `out` when no byte plane achieves structural
/// savings (`Constant`, `Copy`, `MaskPack`, or `DictPack`).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward_smart_planes(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    encode_smart_planes_inner(
        pixels, stride, width, rows, channels, sample, true, out, pulse,
    )
}

/// Unconditional registry `ForwardFn` for explicit/exhaustive search and tests.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_smart_planes(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let _ = encode_smart_planes_inner(
        pixels, stride, width, rows, channels, sample, false, out, pulse,
    )?;
    Ok(())
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    use how_far::NoPulse;

    fn roundtrip_body(
        body: &[u8],
        width: usize,
        rows: usize,
        channels: Channels,
        sample: SampleType,
        expected: &[u8],
    ) {
        let exact = smart_planes_expanded_len(body, width, rows, channels, sample).unwrap();
        assert_eq!(exact, body.len());
        let cap = smart_planes_len_cap(width, rows, channels, sample).unwrap();
        assert!(body.len() <= cap);
        let rb = width * channels.count() * sample.bytes();
        let stride = rb + 11;
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut out = vec![0xA5u8; stride * rows];
            let mut scratch = FilterScratch::default();
            let mut polls = 0usize;
            inverse_smart_planes(
                body,
                width,
                rows,
                channels,
                sample,
                &mut out,
                stride,
                &mut scratch,
                &mut || {
                    polls += 1;
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("inverse failed on {perm}: {e:?}"));
            assert_eq!(polls, rows);
            for y in 0..rows {
                assert_eq!(
                    &out[y * stride..y * stride + rb],
                    &expected[y * rb..(y + 1) * rb],
                    "row {y} on {perm}"
                );
                assert!(
                    out[y * stride + rb..(y + 1) * stride]
                        .iter()
                        .all(|&b| b == 0xA5)
                );
            }
        });
        assert!(report.permutations_run >= 1);
    }

    #[test]
    fn all_six_modes_roundtrip_and_beat_raw_across_sparse_formats() {
        // 1. 10-bit high-aligned RGB16 (low byte has only top 2 bits varying -> MaskPack).
        let (w, h) = (35usize, 13usize);
        let mut rgb16_10hi = Vec::with_capacity(w * h * 6);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let v10 = ((x * 29 + y * 53 + c * 197) & 0x3FF) as u16;
                    rgb16_10hi.extend_from_slice(&(v10 << 6).to_ne_bytes());
                }
            }
        }
        let mut body = Vec::new();
        assert!(
            try_forward_smart_planes(
                &rgb16_10hi,
                w * 6,
                w,
                h,
                Channels::Rgb,
                SampleType::U16,
                &mut body,
                &NoPulse,
            )
            .unwrap()
        );
        assert!(body.len() < rgb16_10hi.len());
        roundtrip_body(&body, w, h, Channels::Rgb, SampleType::U16, &rgb16_10hi);

        // 2. Replicated 8-bit in 16-bit (`hi == lo` -> Copy mode!).
        let mut rgb16_rep = Vec::with_capacity(w * h * 6);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 7 + y * 13) as u8;
                let g = (x * 11 + y * 5) as u8;
                let b = (x * 3 + y * 17) as u8;
                for v in [r, g, b] {
                    rgb16_rep.extend_from_slice(&u16::from_le_bytes([v, v]).to_ne_bytes());
                }
            }
        }
        body.clear();
        assert!(
            try_forward_smart_planes(
                &rgb16_rep,
                w * 6,
                w,
                h,
                Channels::Rgb,
                SampleType::U16,
                &mut body,
                &NoPulse,
            )
            .unwrap()
        );
        assert!(body.len() < rgb16_rep.len() * 6 / 10);
        roundtrip_body(&body, w, h, Channels::Rgb, SampleType::U16, &rgb16_rep);

        // 3. Replicated 4-bit Gray8 (`0x00, 0x11, ..., 0xFF` -> DictPack, 16 values, 4 bits!).
        let gray4: Vec<u8> = (0..w * h)
            .map(|i| {
                let n = ((i * 7 + i / w * 3) & 0xF) as u8;
                (n << 4) | n
            })
            .collect();
        body.clear();
        assert!(
            try_forward_smart_planes(
                &gray4,
                w,
                w,
                h,
                Channels::Gray,
                SampleType::U8,
                &mut body,
                &NoPulse,
            )
            .unwrap()
        );
        assert_eq!(body[0], MODE_DICT_PACK);
        roundtrip_body(&body, w, h, Channels::Gray, SampleType::U8, &gray4);

        // 4. Opaque RGBA8 (`Constant(255)` alpha + `SubN` RGB).
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[(x * 3) as u8, (y * 5) as u8, (x + y) as u8, 255]);
            }
        }
        body.clear();
        assert!(
            try_forward_smart_planes(
                &rgba,
                w * 4,
                w,
                h,
                Channels::Rgba,
                SampleType::U8,
                &mut body,
                &NoPulse,
            )
            .unwrap()
        );
        roundtrip_body(&body, w, h, Channels::Rgba, SampleType::U8, &rgba);

        // 5. Synthetic manual body exercising Raw + Constant + Copy + MaskPack + DictPack + SubN.
        let (mw, mh) = (9usize, 3usize); // count = 27 (non-multiple-of-8 tail!)
        let mut manual_px = Vec::with_capacity(mw * mh * 6);
        let p0: Vec<u8> = (0..27).map(|i| (i * 19 + 3) as u8).collect();
        let p1 = vec![0x7Au8; 27];
        let p2 = p0.clone();
        let p3: Vec<u8> = (0..27)
            .map(|i| 0x02 | (((i & 1) as u8) << 5) | (((i >> 1) & 1) as u8) << 7)
            .collect();
        let dict_vals = [10u8, 42, 199];
        let p4: Vec<u8> = (0..27).map(|i| dict_vals[i % 3]).collect();
        let p5: Vec<u8> = (0..27)
            .map(|i| ((i / mw) * 11 + (i % mw) * 3) as u8)
            .collect();
        for i in 0..27 {
            let s0 = u16::from_le_bytes([p0[i], p1[i]]).to_ne_bytes();
            let s1 = u16::from_le_bytes([p2[i], p3[i]]).to_ne_bytes();
            let s2 = u16::from_le_bytes([p4[i], p5[i]]).to_ne_bytes();
            manual_px.extend_from_slice(&s0);
            manual_px.extend_from_slice(&s1);
            manual_px.extend_from_slice(&s2);
        }
        let mut manual_body = Vec::new();
        // p0: Raw
        manual_body.push(MODE_RAW);
        manual_body.extend_from_slice(&p0);
        // p1: Constant(0x7A)
        manual_body.extend_from_slice(&[MODE_CONSTANT, 0x7A]);
        // p2: Copy(0)
        manual_body.extend_from_slice(&[MODE_COPY, 0]);
        // p3: MaskPack(base=0x02, mask=0xA0)
        manual_body.extend_from_slice(&[MODE_MASK_PACK, 0x02, 0xA0]);
        let mcodes: [u8; 256] = core::array::from_fn(|v| compact_mask_val(v as u8, 0xA0));
        pack_codes_into(&p3, &mcodes, 2, &mut manual_body);
        // p4: DictPack([10, 42, 199])
        manual_body.extend_from_slice(&[MODE_DICT_PACK, 2, 10, 42, 199]);
        let mut dmap = [0u8; 256];
        for (idx, &v) in dict_vals.iter().enumerate() {
            dmap[usize::from(v)] = idx as u8;
        }
        pack_codes_into(&p4, &dmap, 2, &mut manual_body);
        // p5: SubN
        manual_body.push(MODE_SUB_N);
        manual_body.extend_from_slice(&p5[..mw]);
        for y in 1..mh {
            for x in 0..mw {
                manual_body.push(p5[y * mw + x].wrapping_sub(p5[(y - 1) * mw + x]));
            }
        }
        roundtrip_body(
            &manual_body,
            mw,
            mh,
            Channels::Rgb,
            SampleType::U16,
            &manual_px,
        );
    }

    #[test]
    fn canonical_violations_are_rejected_as_corrupt() {
        let mut scratch = FilterScratch::default();
        let mut out = [0u8; 16];
        let check = |body: &[u8], w: usize, h: usize, ch: Channels, st: SampleType| {
            let mut s = FilterScratch::default();
            let mut dst = vec![0u8; w * h * ch.count() * st.bytes()];
            assert!(matches!(
                inverse_smart_planes(
                    body,
                    w,
                    h,
                    ch,
                    st,
                    &mut dst,
                    w * ch.count() * st.bytes(),
                    &mut s,
                    &mut || Ok(())
                ),
                Err(Error::Corrupt(_))
            ));
        };
        // Unknown mode 6.
        check(&[6, 0], 1, 1, Channels::Gray, SampleType::U8);
        // Copy referencing self or future plane.
        check(&[MODE_COPY, 0], 1, 1, Channels::Gray, SampleType::U8);
        check(
            &[MODE_CONSTANT, 0, MODE_COPY, 1],
            1,
            1,
            Channels::Gray,
            SampleType::U16,
        );
        // MaskPack bits == 0 or bits == 8 or base & mask != 0 or nonzero pad bit.
        check(
            &[MODE_MASK_PACK, 0, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_MASK_PACK, 0, 0xFF, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_MASK_PACK, 1, 1, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_MASK_PACK, 0, 1, 0x80],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        // DictPack n == 1, n == 129, unsorted vals, duplicate vals, nonzero pad, OOB code.
        check(
            &[MODE_DICT_PACK, 0, 5, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        let mut d129 = vec![MODE_DICT_PACK, 128];
        d129.extend(0u8..129);
        d129.push(0);
        check(&d129, 1, 1, Channels::Gray, SampleType::U8);
        check(
            &[MODE_DICT_PACK, 1, 20, 10, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_DICT_PACK, 1, 10, 10, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_DICT_PACK, 2, 10, 20, 30, 0x04],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        // Code 3 >= n=3 in both tail (w=1) and unpack8 fast path (w=9).
        check(
            &[MODE_DICT_PACK, 2, 10, 20, 30, 0x03],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        check(
            &[MODE_DICT_PACK, 2, 10, 20, 30, 0xFF, 0xFF, 0x03],
            9,
            1,
            Channels::Gray,
            SampleType::U8,
        );
        // Trailing byte.
        let err = inverse_smart_planes(
            &[MODE_CONSTANT, 7, 0],
            1,
            1,
            Channels::Gray,
            SampleType::U8,
            &mut out[..1],
            1,
            &mut scratch,
            &mut || Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Corrupt(_)));
    }
}
