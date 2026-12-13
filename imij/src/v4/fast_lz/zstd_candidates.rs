//! Provisional Zstd-group survivor filters exposed through the shared fast-LZ
//! registry. The byte layouts are self-contained: no Zstd-group kind byte,
//! flags byte, or explicit expanded-length varint is carried here.

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "wasm32"
))]
use archmage::prelude::*;

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::super::zstd_filter;
use super::FILTER_ZSTD_OPAQUE_RGBA_RGB;
use super::registry::{FilterScratch, ensure_zeroed, lookup};
#[cfg(feature = "encode")]
use super::{
    FILTER_PLANAR_RGB8, FILTER_ZSTD_BLOCK2D, FILTER_ZSTD_PALETTE, FILTER_ZSTD_PALETTE_ROWMIX,
    FILTER_ZSTD_RAW_PLANES, FILTER_ZSTD_ROWMIX, FILTER_ZSTD_ROWMIX_SG, MAX_FAST_LZ_GROUP_RAW_BYTES,
};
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
    _channels: Channels,
    _sample: SampleType,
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
pub(crate) fn block2d_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    _channels: Channels,
    _sample: SampleType,
) -> Result<usize, Error> {
    zstd_filter::block2d_data_len(data, width, rows)
}

/// Worst-case palette-rowmix body length (`len0 · entries · row modes · indices`).
pub(crate) fn palette_rowmix_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    _sample: SampleType,
) -> Option<usize> {
    let header = 1usize.checked_add(256usize.checked_mul(channels.count())?)?;
    let modes = zstd_filter::row_modes2_bytes(rows);
    let pixels = width.checked_mul(rows)?;
    header.checked_add(modes)?.checked_add(pixels)
}

/// Exact expanded palette-rowmix body length from its self-describing header.
pub(crate) fn palette_rowmix_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    _sample: SampleType,
) -> Result<usize, Error> {
    let &len0 = data.first().ok_or(BAD_ZSTD_CANDIDATE)?;
    let palette_len = usize::from(len0) + 1;
    let header = 1usize
        .checked_add(
            palette_len
                .checked_mul(channels.count())
                .ok_or(Error::TooLarge)?,
        )
        .ok_or(Error::TooLarge)?;
    if palette_len == 1 {
        return Ok(header);
    }
    let modes = zstd_filter::row_modes2_bytes(rows);
    let pixels = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    header
        .checked_add(modes)
        .and_then(|n| n.checked_add(pixels))
        .ok_or(Error::TooLarge)
}

/// Worst-case opaque-RGBA-as-RGB body length (`inner_id · inner_rgb8_body`).
pub(crate) fn opaque_rgba_rgb_len_cap(
    width: usize,
    rows: usize,
    _channels: Channels,
    _sample: SampleType,
) -> Option<usize> {
    let px_rgb = pixel_len(width, rows, Channels::Rgb, SampleType::U8)?;
    let planar = px_rgb.checked_add(super::super::planar_pred::pred_bytes(3, rows))?;
    let pal = palette_rowmix_len_cap(width, rows, Channels::Rgb, SampleType::U8)?;
    let mut inner_max = planar.max(pal);
    if block2d_admits_geometry(width, rows) {
        inner_max = inner_max.max(block2d_len_cap(width, rows, Channels::Rgb, SampleType::U8)?);
    }
    1usize.checked_add(inner_max)
}

/// Exact expanded opaque-RGBA-as-RGB length derived from the inner RGB8 filter id.
pub(crate) fn opaque_rgba_rgb_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    if channels != Channels::Rgba || sample != SampleType::U8 {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let (&inner_id, inner_data) = data.split_first().ok_or(BAD_ZSTD_CANDIDATE)?;
    if inner_id == FILTER_ZSTD_OPAQUE_RGBA_RGB {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let inner = lookup(inner_id).ok_or(BAD_ZSTD_CANDIDATE)?;
    if !inner.admits(Channels::Rgb, SampleType::U8) || !(inner.admits_geometry)(width, rows) {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let inner_len = if let Some(parse_len) = inner.expanded_len {
        parse_len(inner_data, width, rows, Channels::Rgb, SampleType::U8)?
    } else {
        (inner.raw_len)(width, rows, Channels::Rgb, SampleType::U8).ok_or(Error::TooLarge)?
    };
    1usize.checked_add(inner_len).ok_or(Error::TooLarge)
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
    let exact = packed_palette_expanded_len(raw, width, rows, channels, sample)?;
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

// =============================================================================
// Study candidate 20: FILTER_ZSTD_RAW_PLANES (multi-channel 8-bit raw planes)
// =============================================================================

#[inline]
fn interleave2_u8_scalar(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    for ((&a, &b), d) in p0.iter().zip(p1).zip(dst.as_chunks_mut::<2>().0) {
        *d = [a, b];
    }
}

#[inline]
fn interleave4_u8_scalar(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    for (i, d) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *d = [p0[i], p1[i], p2[i], p3[i]];
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn interleave2_u8_v3(_t: X64V3Token, p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (d32, dt) = dst.as_chunks_mut::<32>();
    for ((a, b), d) in a16.iter().zip(b16).zip(d32) {
        let va = _mm_loadu_si128(a);
        let vb = _mm_loadu_si128(b);
        let out = [_mm_unpacklo_epi8(va, vb), _mm_unpackhi_epi8(va, vb)];
        for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(out) {
            _mm_storeu_si128(chunk, o);
        }
    }
    interleave2_u8_scalar(at, bt, dt);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn interleave2_u8_neon(_t: NeonToken, p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (d32, dt) = dst.as_chunks_mut::<32>();
    for ((a, b), d) in a16.iter().zip(b16).zip(d32) {
        vst2q_u8(d, uint8x16x2_t(vld1q_u8(a), vld1q_u8(b)));
    }
    interleave2_u8_scalar(at, bt, dt);
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn interleave2_u8_wasm(_t: Wasm128Token, p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (d32, dt) = dst.as_chunks_mut::<32>();
    for ((a, b), d) in a16.iter().zip(b16).zip(d32) {
        let va = v128_load(a);
        let vb = v128_load(b);
        let lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(va, vb);
        let hi =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(va, vb);
        for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip([lo, hi]) {
            v128_store(chunk, o);
        }
    }
    interleave2_u8_scalar(at, bt, dt);
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn interleave4_u8_v3(_t: X64V3Token, p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (c16, ct) = p2.as_chunks::<16>();
    let (e16, et) = p3.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for (i, d) in d64.iter_mut().enumerate() {
        let v0 = _mm_loadu_si128(&a16[i]);
        let v1 = _mm_loadu_si128(&b16[i]);
        let v2 = _mm_loadu_si128(&c16[i]);
        let v3 = _mm_loadu_si128(&e16[i]);
        let lo01 = _mm_unpacklo_epi8(v0, v1);
        let hi01 = _mm_unpackhi_epi8(v0, v1);
        let lo23 = _mm_unpacklo_epi8(v2, v3);
        let hi23 = _mm_unpackhi_epi8(v2, v3);
        let out = [
            _mm_unpacklo_epi16(lo01, lo23),
            _mm_unpackhi_epi16(lo01, lo23),
            _mm_unpacklo_epi16(hi01, hi23),
            _mm_unpackhi_epi16(hi01, hi23),
        ];
        for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(out) {
            _mm_storeu_si128(chunk, o);
        }
    }
    interleave4_u8_scalar(at, bt, ct, et, dt);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn interleave4_u8_neon(_t: NeonToken, p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (c16, ct) = p2.as_chunks::<16>();
    let (e16, et) = p3.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for (i, d) in d64.iter_mut().enumerate() {
        vst4q_u8(
            d,
            uint8x16x4_t(
                vld1q_u8(&a16[i]),
                vld1q_u8(&b16[i]),
                vld1q_u8(&c16[i]),
                vld1q_u8(&e16[i]),
            ),
        );
    }
    interleave4_u8_scalar(at, bt, ct, et, dt);
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn interleave4_u8_wasm(
    _t: Wasm128Token,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    dst: &mut [u8],
) {
    let (a16, at) = p0.as_chunks::<16>();
    let (b16, bt) = p1.as_chunks::<16>();
    let (c16, ct) = p2.as_chunks::<16>();
    let (e16, et) = p3.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for (i, d) in d64.iter_mut().enumerate() {
        let v0 = v128_load(&a16[i]);
        let v1 = v128_load(&b16[i]);
        let v2 = v128_load(&c16[i]);
        let v3 = v128_load(&e16[i]);
        let lo01 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(v0, v1);
        let hi01 =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(v0, v1);
        let lo23 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(v2, v3);
        let hi23 =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(v2, v3);
        let out = [
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(lo01, lo23),
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(hi01, hi23),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(hi01, hi23),
        ];
        for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(out) {
            v128_store(chunk, o);
        }
    }
    interleave4_u8_scalar(at, bt, ct, et, dt);
}

fn interleave2_u8_row(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        interleave2_u8_v3(t, p0, p1, dst);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        interleave2_u8_neon(t, p0, p1, dst);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        interleave2_u8_wasm(t, p0, p1, dst);
        return;
    }
    interleave2_u8_scalar(p0, p1, dst);
}

fn interleave4_u8_row(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        interleave4_u8_v3(t, p0, p1, p2, p3, dst);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        interleave4_u8_neon(t, p0, p1, p2, p3, dst);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        interleave4_u8_wasm(t, p0, p1, p2, p3, dst);
        return;
    }
    interleave4_u8_scalar(p0, p1, p2, p3, dst);
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_raw_planes_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let ch = channels.count();
    let sample_ok = match sample {
        SampleType::U8 => true,
        #[cfg(feature = "extended")]
        SampleType::I8 => true,
        _ => false,
    };
    if !(2..=4).contains(&ch) || !sample_ok {
        return Err(Error::InvalidInput("V4 raw-planes format"));
    }
    let plane_len = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let total = plane_len.checked_mul(ch).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.resize(total, 0);
    let row_bytes = width * ch;
    match ch {
        2 => {
            let (p0, p1) = out.split_at_mut(plane_len);
            for y in 0..rows {
                let src = pixels[y * stride..][..row_bytes].as_chunks::<2>().0;
                let off = y * width;
                for (x, &[a, b]) in src.iter().enumerate() {
                    p0[off + x] = a;
                    p1[off + x] = b;
                }
            }
        }
        3 => {
            let (p0, rest) = out.split_at_mut(plane_len);
            let (p1, p2) = rest.split_at_mut(plane_len);
            for y in 0..rows {
                let src = pixels[y * stride..][..row_bytes].as_chunks::<3>().0;
                let off = y * width;
                for (x, &[a, b, c]) in src.iter().enumerate() {
                    p0[off + x] = a;
                    p1[off + x] = b;
                    p2[off + x] = c;
                }
            }
        }
        _ => {
            let (p0, r1) = out.split_at_mut(plane_len);
            let (p1, r2) = r1.split_at_mut(plane_len);
            let (p2, p3) = r2.split_at_mut(plane_len);
            for y in 0..rows {
                let src = pixels[y * stride..][..row_bytes].as_chunks::<4>().0;
                let off = y * width;
                for (x, &[a, b, c, d]) in src.iter().enumerate() {
                    p0[off + x] = a;
                    p1[off + x] = b;
                    p2[off + x] = c;
                    p3[off + x] = d;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn inverse_raw_planes_u8(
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
    let ch = channels.count();
    let sample_ok = match sample {
        SampleType::U8 => true,
        #[cfg(feature = "extended")]
        SampleType::I8 => true,
        _ => false,
    };
    if !(2..=4).contains(&ch) || !sample_ok {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let plane_len = width * rows;
    if raw.len() != plane_len * ch {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let row_bytes = width * ch;
    match ch {
        2 => {
            let (p0, p1) = raw.split_at(plane_len);
            for y in 0..rows {
                check_row()?;
                let off = y * width;
                interleave2_u8_row(
                    &p0[off..off + width],
                    &p1[off..off + width],
                    &mut output[y * stride..][..row_bytes],
                );
            }
        }
        3 => {
            let (p0, rest) = raw.split_at(plane_len);
            let (p1, p2) = rest.split_at(plane_len);
            let mut e0 = [];
            let mut e1 = [];
            let mut e2 = [];
            for y in 0..rows {
                check_row()?;
                let off = y * width;
                zstd_filter::simd::rowmix_3plane(
                    zstd_filter::simd::ROW_NONE,
                    false,
                    false,
                    &p0[off..off + width],
                    &p1[off..off + width],
                    &p2[off..off + width],
                    &mut e0,
                    &mut e1,
                    &mut e2,
                    &mut output[y * stride..][..row_bytes],
                );
            }
        }
        _ => {
            let (p0, r1) = raw.split_at(plane_len);
            let (p1, r2) = r1.split_at(plane_len);
            let (p2, p3) = r2.split_at(plane_len);
            for y in 0..rows {
                check_row()?;
                let off = y * width;
                interleave4_u8_row(
                    &p0[off..off + width],
                    &p1[off..off + width],
                    &p2[off..off + width],
                    &p3[off..off + width],
                    &mut output[y * stride..][..row_bytes],
                );
            }
        }
    }
    Ok(())
}

// =============================================================================
// Study candidate 21: FILTER_ZSTD_OPAQUE_RGBA_RGB (opaque RGBA8 -> inner RGB8)
// =============================================================================

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_opaque_rgba_rgb(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    if channels != Channels::Rgba || sample != SampleType::U8 {
        return Err(Error::InvalidInput("V4 opaque-RGBA format"));
    }
    let rgba_row = width.checked_mul(4).ok_or(Error::TooLarge)?;
    let rgb_row = width.checked_mul(3).ok_or(Error::TooLarge)?;
    let rgb_len = rgb_row.checked_mul(rows).ok_or(Error::TooLarge)?;
    for y in 0..rows {
        let row = &pixels[y * stride..][..rgba_row];
        if !row.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
            return Err(Error::InvalidInput(
                "V4 opaque-RGBA filter requires alpha == 255",
            ));
        }
    }
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(rgb_len)
        .map_err(|_| Error::TooLarge)?;
    for y in 0..rows {
        let row = &pixels[y * stride..][..rgba_row];
        for &[r, g, b, _] in row.as_chunks::<4>().0 {
            rgb.extend_from_slice(&[r, g, b]);
        }
    }

    // Score the admitted RGB8 study filters and wrap the best inner body as
    // `[inner_id][inner_body]`.
    const INNER_CANDS: [u8; 7] = [
        FILTER_PLANAR_RGB8,
        FILTER_ZSTD_ROWMIX_SG,
        FILTER_ZSTD_ROWMIX,
        FILTER_ZSTD_PALETTE,
        FILTER_ZSTD_PALETTE_ROWMIX,
        FILTER_ZSTD_BLOCK2D,
        FILTER_ZSTD_RAW_PLANES,
    ];
    let mut best_id: Option<u8> = None;
    let mut best_cost = u64::MAX;
    let mut best_body = Vec::new();
    let mut cand = Vec::new();
    for inner_id in INNER_CANDS {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let Some(spec) = lookup(inner_id) else {
            continue;
        };
        if !spec.admits(Channels::Rgb, SampleType::U8) || !(spec.admits_geometry)(width, rows) {
            continue;
        }
        let fwd = spec.selection_forward.unwrap_or(spec.forward);
        if fwd(
            &rgb,
            rgb_row,
            width,
            rows,
            Channels::Rgb,
            SampleType::U8,
            &mut cand,
            pulse,
        )
        .is_err()
        {
            continue;
        }
        if cand.len().saturating_add(1) > MAX_FAST_LZ_GROUP_RAW_BYTES {
            continue;
        }
        let cost = super::estimated_filter_cost(&cand);
        if best_id.is_none() || cost < best_cost {
            best_id = Some(inner_id);
            best_cost = cost;
            core::mem::swap(&mut best_body, &mut cand);
        }
    }
    let inner_id = best_id.ok_or(Error::InvalidInput("V4 opaque-RGBA no inner candidate"))?;
    let total = 1usize.checked_add(best_body.len()).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.push(inner_id);
    out.extend_from_slice(&best_body);
    Ok(())
}

pub(crate) fn inverse_opaque_rgba_rgb(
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
    let exact = opaque_rgba_rgb_expanded_len(raw, width, rows, channels, sample)?;
    if raw.len() != exact {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let inner_id = raw[0];
    let inner = lookup(inner_id).ok_or(BAD_ZSTD_CANDIDATE)?;
    (inner.inverse)(
        &raw[1..],
        width,
        rows,
        Channels::Rgb,
        SampleType::U8,
        output,
        stride,
        scratch,
        check_row,
    )?;
    let rgba_row = width * 4;
    for y in 0..rows {
        zstd_filter::simd::expand_rgb_to_rgba255_inplace(
            &mut output[y * stride..][..rgba_row],
            width,
        );
    }
    Ok(())
}

// =============================================================================
// Study candidate 22: FILTER_ZSTD_PALETTE_ROWMIX (RGB8 / RGBA8)
// =============================================================================

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_palette_rowmix_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    if sample != SampleType::U8 || !matches!(channels, Channels::Rgb | Channels::Rgba) {
        return Err(Error::InvalidInput("V4 palette row-mix format"));
    }
    let count = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    match channels {
        Channels::Rgb => {
            let mut px = Vec::new();
            px.try_reserve_exact(count).map_err(|_| Error::TooLarge)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 3];
                for &[r, g, b] in row.as_chunks::<3>().0 {
                    px.push(u32::from_le_bytes([r, g, b, 0]));
                }
            }
            let (palette, indices) = zstd_filter::make_palette_first_seen(&px)
                .ok_or(Error::InvalidInput("V4 palette row-mix color count"))?;
            let (sorted, remapped) = zstd_filter::sort_palette_luminance(&palette, &indices);
            let header = 1 + sorted.len() * 3;
            let body_len = if sorted.len() == 1 {
                0
            } else {
                zstd_filter::row_modes2_bytes(rows)
                    .checked_add(count)
                    .ok_or(Error::TooLarge)?
            };
            let total = header.checked_add(body_len).ok_or(Error::TooLarge)?;
            out.clear();
            if out.capacity() < total {
                *out = Vec::new();
                out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
            }
            out.resize(total, 0);
            out[0] = (sorted.len() - 1) as u8;
            let mut pos = 1;
            for &[r, g, b] in &sorted {
                out[pos..pos + 3].copy_from_slice(&[r, g, b]);
                pos += 3;
            }
            if sorted.len() > 1 {
                zstd_filter::write_palette_row_mix_into(&remapped, width, rows, &mut out[pos..])?;
            }
            Ok(())
        }
        Channels::Rgba => {
            let (palette, indices) = zstd_filter::make_rgba_palette(pixels, width, rows, stride)
                .ok_or(Error::InvalidInput("V4 palette row-mix color count"))?;
            let (sorted, remapped) = zstd_filter::sort_rgba_palette_luminance(&palette, &indices);
            let header = 1 + sorted.len() * 4;
            let body_len = if sorted.len() == 1 {
                0
            } else {
                zstd_filter::row_modes2_bytes(rows)
                    .checked_add(count)
                    .ok_or(Error::TooLarge)?
            };
            let total = header.checked_add(body_len).ok_or(Error::TooLarge)?;
            out.clear();
            if out.capacity() < total {
                *out = Vec::new();
                out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
            }
            out.resize(total, 0);
            out[0] = (sorted.len() - 1) as u8;
            let mut pos = 1;
            for &rgba in &sorted {
                out[pos..pos + 4].copy_from_slice(&rgba);
                pos += 4;
            }
            if sorted.len() > 1 {
                zstd_filter::write_palette_row_mix_into(&remapped, width, rows, &mut out[pos..])?;
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn inverse_palette_rowmix_ch<const CH: usize>(
    raw: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let palette_len = usize::from(raw[0]) + 1;
    let header = 1 + palette_len * CH;
    let mut palette = [[0u8; CH]; 256];
    for (dst, &src) in palette[..palette_len]
        .iter_mut()
        .zip(raw[1..header].as_chunks::<CH>().0)
    {
        *dst = src;
    }
    let row_bytes = width * CH;
    if palette_len == 1 {
        let c = palette[0];
        for y in 0..rows {
            check_row()?;
            output[y * stride..][..row_bytes]
                .as_chunks_mut::<CH>()
                .0
                .fill(c);
        }
        return Ok(());
    }
    let modes_len = zstd_filter::row_modes2_bytes(rows);
    let (modes, payload) = raw[header..].split_at(modes_len);
    zstd_filter::validate_row_modes2(modes, rows, true)?;
    ensure_zeroed(&mut scratch.prev8, width * 2, 0)?;
    for y in 0..rows {
        check_row()?;
        let (a, b) = scratch.prev8[..width * 2].split_at_mut(width);
        let (prev, cur) = if (y & 1) == 0 { (a, b) } else { (b, a) };
        cur.copy_from_slice(&payload[y * width..(y + 1) * width]);
        match zstd_filter::row_mode2(modes, y) {
            zstd_filter::simd::PAL_NONE => {}
            zstd_filter::simd::PAL_SUB => zstd_filter::simd::sub_row_inplace(cur),
            zstd_filter::simd::PAL_XOR_UP => zstd_filter::simd::xor_row(cur, prev),
            _ => zstd_filter::simd::add_row(cur, prev),
        }
        zstd_filter::check_indices(cur, palette_len)?;
        let dst = output[y * stride..][..row_bytes].as_chunks_mut::<CH>().0;
        for (d, &idx) in dst.iter_mut().zip(cur.iter()) {
            *d = palette[idx as usize];
        }
    }
    Ok(())
}

pub(crate) fn inverse_palette_rowmix_u8(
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
    if sample != SampleType::U8 || !matches!(channels, Channels::Rgb | Channels::Rgba) {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    let exact = palette_rowmix_expanded_len(raw, width, rows, channels, sample)?;
    if raw.len() != exact {
        return Err(BAD_ZSTD_CANDIDATE);
    }
    match channels {
        Channels::Rgb => {
            inverse_palette_rowmix_ch::<3>(raw, width, rows, output, stride, scratch, check_row)
        }
        Channels::Rgba => {
            inverse_palette_rowmix_ch::<4>(raw, width, rows, output, stride, scratch, check_row)
        }
        _ => unreachable!(),
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    #[test]
    fn raw_planes_interleave2_and_interleave4_match_scalar_across_tiers() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s >> 32) as u8
        };
        let p0: Vec<u8> = (0..67).map(|_| next()).collect();
        let p1: Vec<u8> = (0..67).map(|_| next()).collect();
        let p2: Vec<u8> = (0..67).map(|_| next()).collect();
        let p3: Vec<u8> = (0..67).map(|_| next()).collect();
        for w in [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 67] {
            let mut want2 = vec![0u8; w * 2];
            let mut want4 = vec![0u8; w * 4];
            interleave2_u8_scalar(&p0[..w], &p1[..w], &mut want2);
            interleave4_u8_scalar(&p0[..w], &p1[..w], &p2[..w], &p3[..w], &mut want4);
            let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let mut got2 = vec![0xAAu8; w * 2];
                let mut got4 = vec![0xAAu8; w * 4];
                interleave2_u8_row(&p0[..w], &p1[..w], &mut got2);
                interleave4_u8_row(&p0[..w], &p1[..w], &p2[..w], &p3[..w], &mut got4);
                assert_eq!(got2, want2, "interleave2 w={w} {perm}");
                assert_eq!(got4, want4, "interleave4 w={w} {perm}");
            });
            assert!(report.permutations_run >= 1);
        }
    }
}
