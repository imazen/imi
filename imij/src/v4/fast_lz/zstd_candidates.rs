//! Provisional Zstd-group survivor filters exposed through the shared fast-LZ
//! registry. The byte layouts are self-contained: no Zstd-group kind byte,
//! flags byte, or explicit expanded-length varint is carried here.

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::super::zstd_filter;
use super::registry::{FilterScratch, ensure_zeroed};
use crate::{Channels, Error, SampleType};

const BAD_ZSTD_CANDIDATE: Error = Error::Corrupt("V4 shared Zstd-candidate filter");

#[inline]
fn pixel_len(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Option<usize> {
    width
        .checked_mul(rows)?
        .checked_mul(channels.count())?
        .checked_mul(sample.bytes())
}

/// Exact packed row-mix body length (`2-bit row modes · filtered packed rows`).
pub(crate) fn packed_rowmix_len(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    zstd_filter::row_modes2_bytes(rows).checked_add(pixel_len(width, rows, channels, sample)?)
}

/// Worst-case packed palette body length. The exact length is palette-size
/// dependent and is parsed from the expanded prefix before inversion.
pub(crate) fn packed_palette_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    let _ = (channels, sample);
    width.checked_mul(rows)?.checked_add(1 + 256 * 3)
}

/// Block2D requires at least one 8×8 block and coordinates within i16/u16 range.
pub(crate) fn block2d_admits_geometry(width: usize, rows: usize) -> bool {
    (8..=32767).contains(&width) && (8..=32767).contains(&rows)
}

/// Worst-case block2d body length. The exact length is operation dependent and
/// is parsed from the expanded prefix before inversion.
pub(crate) fn block2d_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    let px = pixel_len(width, rows, channels, sample)?;
    let bx_cnt = width.div_ceil(8);
    let by_cnt = rows.div_ceil(8);
    let nblocks = bx_cnt.checked_mul(by_cnt)?;
    let ops_len = nblocks.div_ceil(4);
    ops_len
        .checked_add(nblocks.checked_mul(4)?)?
        .checked_add(px)
}

/// Exact expanded packed-palette length from its self-describing header.
pub(crate) fn packed_palette_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
) -> Result<usize, Error> {
    let &len0 = data.first().ok_or(BAD_ZSTD_CANDIDATE)?;
    let palette_len = usize::from(len0) + 1;
    let bpp = zstd_filter::packed_bpp(palette_len);
    let payload = zstd_filter::packed_row_bytes(width, bpp)
        .checked_mul(rows)
        .ok_or(Error::TooLarge)?;
    (1 + palette_len * 3)
        .checked_add(payload)
        .ok_or(Error::TooLarge)
}

/// Exact expanded block2d length implied by its operation stream.
pub(crate) fn block2d_expanded_len(data: &[u8], width: usize, rows: usize) -> Result<usize, Error> {
    zstd_filter::block2d_data_len(data, width, rows)
}

#[cfg(feature = "encode")]
fn forward_packed_rowmix<const CH: usize, const SG: bool>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    if channels.count() != CH || sample != SampleType::U8 {
        return Err(Error::InvalidInput("V4 packed row-mix format"));
    }
    let row_bytes = width.checked_mul(CH).ok_or(Error::TooLarge)?;
    let len = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    let mut packed = Vec::new();
    packed.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    packed.resize(len, 0);
    for y in 0..rows {
        let src = &pixels[y * stride..][..row_bytes];
        let dst = &mut packed[y * row_bytes..(y + 1) * row_bytes];
        if SG {
            for (s, d) in src
                .as_chunks::<CH>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<CH>().0)
            {
                d[0] = s[0].wrapping_sub(s[1]);
                d[1] = s[1];
                d[2] = s[2].wrapping_sub(s[1]);
                if CH == 4 {
                    d[3] = s[3];
                }
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
    zstd_filter::write_packed_bytes_rowmix_body(&packed, width, rows, CH, out)
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_packed_rowmix_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    match channels {
        Channels::Rgb => {
            forward_packed_rowmix::<3, false>(pixels, stride, width, rows, channels, sample, out)
        }
        Channels::Rgba => {
            forward_packed_rowmix::<4, false>(pixels, stride, width, rows, channels, sample, out)
        }
        _ => Err(Error::InvalidInput("V4 packed row-mix format")),
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_packed_rowmix_sg_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    match channels {
        Channels::Rgb => {
            forward_packed_rowmix::<3, true>(pixels, stride, width, rows, channels, sample, out)
        }
        Channels::Rgba => {
            forward_packed_rowmix::<4, true>(pixels, stride, width, rows, channels, sample, out)
        }
        _ => Err(Error::InvalidInput("V4 packed row-mix format")),
    }
}

fn inverse_packed_rowmix<const CH: usize, const SG: bool>(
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
    if channels.count() != CH || sample != SampleType::U8 {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let row_bytes = width * CH;
    let modes_len = zstd_filter::row_modes2_bytes(rows);
    if raw.len() != modes_len + row_bytes * rows {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let (modes, payload) = raw.split_at(modes_len);
    zstd_filter::validate_row_modes2(modes, rows, false)?;
    ensure_zeroed(&mut scratch.prev8, row_bytes, 0)?;
    for y in 0..rows {
        check_row()?;
        let base = y * row_bytes;
        let mode = zstd_filter::row_mode2(modes, y);
        zstd_filter::simd::packed_rowmix_row(
            mode,
            CH,
            SG,
            &payload[base..base + row_bytes],
            &mut scratch.prev8,
            &mut output[y * stride..][..row_bytes],
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_packed_rowmix_u8(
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
    match channels {
        Channels::Rgb => inverse_packed_rowmix::<3, false>(
            raw, width, rows, channels, sample, output, stride, scratch, check_row,
        ),
        Channels::Rgba => inverse_packed_rowmix::<4, false>(
            raw, width, rows, channels, sample, output, stride, scratch, check_row,
        ),
        _ => Err(BAD_ZSTD_CANDIDATE),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_packed_rowmix_sg_u8(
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
    match channels {
        Channels::Rgb => inverse_packed_rowmix::<3, true>(
            raw, width, rows, channels, sample, output, stride, scratch, check_row,
        ),
        Channels::Rgba => inverse_packed_rowmix::<4, true>(
            raw, width, rows, channels, sample, output, stride, scratch, check_row,
        ),
        _ => Err(BAD_ZSTD_CANDIDATE),
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_packed_palette_rgb8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    if channels != Channels::Rgb || sample != SampleType::U8 {
        return Err(Error::InvalidInput("V4 packed palette format"));
    }
    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let mut px = Vec::new();
    px.try_reserve_exact(count).map_err(|_| Error::TooLarge)?;
    for y in 0..rows {
        let row = &pixels[y * stride..][..width * 3];
        for &[r, g, b] in row.as_chunks::<3>().0 {
            px.push(u32::from_le_bytes([r, g, b, 0]));
        }
    }
    let (palette, indices) = zstd_filter::make_palette_first_seen(&px)
        .ok_or(Error::InvalidInput("V4 packed palette color count"))?;
    zstd_filter::write_packed_palette3(&palette, &indices, width, rows, out)
}

pub(crate) fn inverse_packed_palette_rgb8(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if channels != Channels::Rgb || sample != SampleType::U8 {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let exact = packed_palette_expanded_len(raw, width, rows)?;
    if raw.len() != exact {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let palette_len = usize::from(raw[0]) + 1;
    let header = 1 + palette_len * 3;
    let mut palette = [[0u8; 3]; 256];
    for (dst, &src) in palette[..palette_len]
        .iter_mut()
        .zip(raw[1..header].as_chunks::<3>().0)
    {
        *dst = src;
    }
    let bpp = zstd_filter::packed_bpp(palette_len);
    let packed = &raw[header..];
    zstd_filter::validate_packed_indices(packed, width, bpp, palette_len)?;
    zstd_filter::write_palette3_packed_rows(
        packed, &palette, bpp, width, rows, output, stride, check_row,
    )
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_block2d_rgb8_inner(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    require_hits: bool,
    fast_window: bool,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    if channels != Channels::Rgb
        || sample != SampleType::U8
        || !block2d_admits_geometry(width, rows)
    {
        return Err(Error::InvalidInput("V4 block2d format"));
    }
    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let mut px = Vec::new();
    px.try_reserve_exact(count).map_err(|_| Error::TooLarge)?;
    for y in 0..rows {
        let row = &pixels[y * stride..][..width * 3];
        for &[r, g, b] in row.as_chunks::<3>().0 {
            px.push(u32::from_le_bytes([r, g, b, 0]));
        }
    }
    let body = if fast_window {
        zstd_filter::try_build_block2d_body_fast(&px, width, rows, require_hits, pulse)?
    } else {
        zstd_filter::try_build_block2d_body(&px, width, rows, require_hits, pulse)?
    }
    .ok_or(Error::InvalidInput("V4 block2d encode"))?;
    out.clear();
    if out.capacity() < body.len() {
        *out = Vec::new();
        out.try_reserve_exact(body.len())
            .map_err(|_| Error::TooLarge)?;
    }
    out.extend_from_slice(&body);
    Ok(())
}

/// Explicit forward Block2D (emits even with zero copy/solid hits for study/fuzz).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_block2d_rgb8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    forward_block2d_rgb8_inner(
        pixels, stride, width, rows, channels, sample, out, false, false, pulse,
    )
}

/// Encode-selection forward Block2D (requires >=10% solid/copy block hits).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_block2d_rgb8_encode(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    forward_block2d_rgb8_inner(
        pixels, stride, width, rows, channels, sample, out, true, false, pulse,
    )
}

/// Fast-window encode-selection forward Block2D for `UltraFast` / `Light`.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_block2d_rgb8_encode_fast(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    forward_block2d_rgb8_inner(
        pixels, stride, width, rows, channels, sample, out, true, true, pulse,
    )
}

pub(crate) fn inverse_block2d_rgb8(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if channels != Channels::Rgb || sample != SampleType::U8 {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    zstd_filter::decode_block2d_data(raw, width, rows, output, stride, check_row)
}
