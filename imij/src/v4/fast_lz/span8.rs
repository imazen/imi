//! Fast sequential 8-pixel span / whole-row exact-repeat filter
//! (`FILTER_SPAN8_SKIP = 22`, RGB8 and RGBA8).
//!
//! Designed for instant LZ77 tiers (`UltraFast` / `Light`) on screenshots,
//! documents, and UI captures without 2D block search or hash tables:
//!
//! - Whole-row exact copy from `y - 1` (`1` bit per row; row 0 must be `0`).
//! - Per `8`-pixel horizontal span on non-copied rows (`2` bits per span):
//!   - `0 = SOLID`: all pixels in the span equal one packed pixel (`CH` bytes
//!     in `solids`).
//!   - `1 = COPY_UP1`: span equals row `y - 1` at the same `x` (forbidden on
//!     `y == 0`; `0` payload bytes).
//!   - `2 = COPY_LEFT8`: span equals `[x - 8 .. x - 8 + sw]` on the same row
//!     (forbidden on `x == 0`; `0` payload bytes).
//!   - `3 = LITERAL`: `sw` raw packed pixels (`sw * CH` bytes in `literals`).
//!
//! Body layout (self-describing, zero explicit length headers):
//! `[row_flags][ops][solids][literals]`
//!
//! Decode streams sequentially row-by-row directly in `output` (reading row
//! `y - 1` from `output`), requiring zero row scratch (`uses_row_scratch =
//! false`), zero color arithmetic, and zero unsafe code.

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::registry::FilterScratch;
use crate::{Channels, Error, SampleType};

const BAD_SPAN8: Error = Error::Corrupt("V4 fast-LZ span8-skip filter");

const OP_SOLID: u8 = 0;
const OP_COPY_UP1: u8 = 1;
const OP_COPY_LEFT8: u8 = 2;
const OP_LITERAL: u8 = 3;

#[inline]
fn validate_tail_bits(last: u8, used_bits: usize) -> Result<(), Error> {
    if used_bits != 0 && (last & !((1u8 << used_bits) - 1)) != 0 {
        return Err(BAD_SPAN8);
    }
    Ok(())
}

/// Worst-case expanded body length for `FILTER_SPAN8_SKIP` (every row coded
/// and every span literal).
pub(crate) fn span8_skip_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    let bpp = channels.count() * sample.bytes();
    if !super::supports_format(channels, sample) || !(1..=4).contains(&bpp) {
        return None;
    }
    let row_flags = rows.div_ceil(8);
    let ops = rows.checked_mul(width.div_ceil(8))?.div_ceil(4);
    let pixels = width.checked_mul(rows)?.checked_mul(bpp)?;
    row_flags.checked_add(ops)?.checked_add(pixels)
}

/// Counts `OP_SOLID` spans and total `OP_LITERAL` pixels across `ops` using
/// word-at-a-time SWAR `u64` popcount.
///
/// Caller must have already validated `ops.len() == total_ops.div_ceil(4)` and
/// `validate_tail_bits(ops[ops_len - 1], (total_ops & 3) * 2)`.
#[inline]
fn count_span8_ops(
    ops: &[u8],
    coded_rows: usize,
    sp_cnt: usize,
    total_ops: usize,
    last_sw: usize,
) -> Result<(usize, usize), Error> {
    if total_ops == 0 {
        return Ok((0, 0));
    }
    const ODD_MASK: u64 = 0x5555_5555_5555_5555;
    let mut solid_cnt = 0usize;
    let mut lit_spans = 0usize;

    let (chunks, rem) = ops.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        lit_spans += (w & (w >> 1) & ODD_MASK).count_ones() as usize;
        let nw = !w;
        solid_cnt += (nw & (nw >> 1) & ODD_MASK).count_ones() as usize;
    }
    for &b in rem {
        lit_spans += (b & (b >> 1) & 0x55).count_ones() as usize;
        let nb = !b;
        solid_cnt += (nb & (nb >> 1) & 0x55).count_ones() as usize;
    }
    // Unused trailing 2-bit slots in the last byte were validated to be `00`
    // (`OP_SOLID`); subtract them from `solid_cnt`.
    let pad_ops = ops.len() * 4 - total_ops;
    solid_cnt = solid_cnt.checked_sub(pad_ops).ok_or(BAD_SPAN8)?;

    let lit_px = if last_sw == 8 {
        lit_spans.checked_mul(8).ok_or(Error::TooLarge)?
    } else {
        let mut tail_lits = 0usize;
        let mut tail_idx = sp_cnt - 1;
        for _ in 0..coded_rows {
            if ((ops[tail_idx >> 2] >> ((tail_idx & 3) * 2)) & 3) == OP_LITERAL {
                tail_lits += 1;
            }
            tail_idx += sp_cnt;
        }
        let full_px = lit_spans.checked_mul(8).ok_or(Error::TooLarge)?;
        full_px - tail_lits * (8 - last_sw)
    };
    Ok((solid_cnt, lit_px))
}

/// Parses and validates the exact expanded length of a `FILTER_SPAN8_SKIP`
/// payload from its `row_flags` and `ops` prefix.
pub(crate) fn span8_skip_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    let bpp = channels.count() * sample.bytes();
    if width == 0
        || rows == 0
        || !super::supports_format(channels, sample)
        || !(1..=4).contains(&bpp)
    {
        return Err(BAD_SPAN8);
    }
    let row_flags_len = rows.div_ceil(8);
    if data.len() < row_flags_len {
        return Err(BAD_SPAN8);
    }
    let row_flags = &data[..row_flags_len];
    if (row_flags[0] & 1) != 0 {
        return Err(BAD_SPAN8);
    }
    validate_tail_bits(row_flags[row_flags_len - 1], rows & 7)?;

    let copied_rows: usize = row_flags.iter().map(|b| b.count_ones() as usize).sum();
    let coded_rows = rows.checked_sub(copied_rows).ok_or(BAD_SPAN8)?;
    let sp_cnt = width.div_ceil(8);
    let total_ops = coded_rows.checked_mul(sp_cnt).ok_or(Error::TooLarge)?;
    let ops_len = total_ops.div_ceil(4);
    let ops_end = row_flags_len.checked_add(ops_len).ok_or(Error::TooLarge)?;
    if data.len() < ops_end {
        return Err(BAD_SPAN8);
    }
    let ops = &data[row_flags_len..ops_end];
    if ops_len != 0 {
        validate_tail_bits(ops[ops_len - 1], (total_ops & 3) * 2)?;
    }

    let last_sw = width - (sp_cnt - 1) * 8;
    let (solid_cnt, lit_px) = count_span8_ops(ops, coded_rows, sp_cnt, total_ops, last_sw)?;
    let payload_bytes = solid_cnt
        .checked_add(lit_px)
        .and_then(|n| n.checked_mul(bpp))
        .ok_or(Error::TooLarge)?;
    ops_end.checked_add(payload_bytes).ok_or(Error::TooLarge)
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn encode_span8_ch<const CH: usize>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    require_hits: bool,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    if width == 0 || rows == 0 {
        return Err(Error::InvalidInput("V4 span8-skip empty group"));
    }
    let row_bytes = width.checked_mul(CH).ok_or(Error::TooLarge)?;
    let sp_cnt = width.div_ceil(8);
    let total_spans = sp_cnt.checked_mul(rows).ok_or(Error::TooLarge)?;
    let min_hits = if require_hits {
        total_spans.div_ceil(8)
    } else {
        0
    };
    let row_flags_len = rows.div_ceil(8);

    let mut row_flags = Vec::new();
    row_flags
        .try_reserve_exact(row_flags_len)
        .map_err(|_| Error::TooLarge)?;
    row_flags.resize(row_flags_len, 0);

    let mut ops = Vec::new();
    ops.try_reserve_exact(total_spans.div_ceil(4))
        .map_err(|_| Error::TooLarge)?;
    let mut solids = Vec::new();
    let mut literals = Vec::new();

    let mut hits = 0usize;
    let mut op_acc = 0u8;
    let mut op_shift = 0u32;

    for y in 0..rows {
        if require_hits {
            let remaining = (rows - y) * sp_cnt;
            if hits + remaining < min_hits {
                return Ok(false);
            }
        }
        pulse.check().map_err(|_| Error::Cancelled)?;
        let cur = &pixels[y * stride..][..row_bytes];
        let prev_row = (y > 0).then(|| &pixels[(y - 1) * stride..][..row_bytes]);
        if let Some(prev) = prev_row
            && cur == prev
        {
            row_flags[y >> 3] |= 1u8 << (y & 7);
            hits += sp_cnt;
            continue;
        }

        for sx in 0..sp_cnt {
            let x = sx * 8;
            let sw = 8.min(width - x);
            let span = &cur[x * CH..(x + sw) * CH];
            let px_chunks = span.as_chunks::<CH>().0;
            let first = px_chunks[0];
            let code = if px_chunks[1..].iter().all(|&p| p == first) {
                if solids.capacity() - solids.len() < CH {
                    solids.try_reserve(CH).map_err(|_| Error::TooLarge)?;
                }
                solids.extend_from_slice(&first);
                hits += 1;
                OP_SOLID
            } else if let Some(prev) = prev_row
                && span == &prev[x * CH..(x + sw) * CH]
            {
                hits += 1;
                OP_COPY_UP1
            } else if x >= 8 && span == &cur[(x - 8) * CH..(x - 8 + sw) * CH] {
                hits += 1;
                OP_COPY_LEFT8
            } else {
                if literals.capacity() - literals.len() < span.len() {
                    literals
                        .try_reserve(span.len())
                        .map_err(|_| Error::TooLarge)?;
                }
                literals.extend_from_slice(span);
                OP_LITERAL
            };
            op_acc |= code << op_shift;
            op_shift += 2;
            if op_shift == 8 {
                ops.push(op_acc);
                op_acc = 0;
                op_shift = 0;
            }
        }
    }
    if op_shift != 0 {
        ops.push(op_acc);
    }
    if require_hits && hits < min_hits {
        return Ok(false);
    }

    let total = row_flags
        .len()
        .checked_add(ops.len())
        .and_then(|n| n.checked_add(solids.len()))
        .and_then(|n| n.checked_add(literals.len()))
        .ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.extend_from_slice(&row_flags);
    out.extend_from_slice(&ops);
    out.extend_from_slice(&solids);
    out.extend_from_slice(&literals);
    Ok(true)
}

/// Content-gated forward `FILTER_SPAN8_SKIP` used by `SampledFast`: returns
/// `Ok(false)` quickly on photographic inputs with `< 12.5%` solid/copy spans.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward_span8_skip_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    if !super::supports_format(channels, sample) {
        return Ok(false);
    }
    match channels.count() * sample.bytes() {
        1 => encode_span8_ch::<1>(pixels, stride, width, rows, true, out, pulse),
        2 => encode_span8_ch::<2>(pixels, stride, width, rows, true, out, pulse),
        3 => encode_span8_ch::<3>(pixels, stride, width, rows, true, out, pulse),
        4 => encode_span8_ch::<4>(pixels, stride, width, rows, true, out, pulse),
        _ => Ok(false),
    }
}

/// Unconditional registry forward hook for `FILTER_SPAN8_SKIP`.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_span8_skip_u8(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    if !super::supports_format(channels, sample) {
        return Err(Error::InvalidInput("V4 span8-skip format"));
    }
    let ok = match channels.count() * sample.bytes() {
        1 => encode_span8_ch::<1>(pixels, stride, width, rows, false, out, pulse)?,
        2 => encode_span8_ch::<2>(pixels, stride, width, rows, false, out, pulse)?,
        3 => encode_span8_ch::<3>(pixels, stride, width, rows, false, out, pulse)?,
        4 => encode_span8_ch::<4>(pixels, stride, width, rows, false, out, pulse)?,
        _ => return Err(Error::InvalidInput("V4 span8-skip format")),
    };
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidInput("V4 span8-skip declined"))
    }
}

#[inline(always)]
fn fill_solid_px<const CH: usize>(dst: &mut [u8], px: &[u8]) {
    if CH == 1 {
        dst.fill(px[0]);
    } else {
        let p: [u8; CH] = px[..CH].try_into().unwrap();
        dst.as_chunks_mut::<CH>().0.fill(p);
    }
}

#[inline]
fn fill_solid_dyn(dst: &mut [u8], px: &[u8], bpp: usize) {
    match bpp {
        1 => fill_solid_px::<1>(dst, px),
        2 => fill_solid_px::<2>(dst, px),
        3 => fill_solid_px::<3>(dst, px),
        _ => fill_solid_px::<4>(dst, px),
    }
}

pub(crate) fn inverse_span8_skip_u8(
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
    let bpp = channels.count() * sample.bytes();
    if width == 0
        || rows == 0
        || !super::supports_format(channels, sample)
        || !(1..=4).contains(&bpp)
    {
        return Err(BAD_SPAN8);
    }
    let row_flags_len = rows.div_ceil(8);
    if raw.len() < row_flags_len {
        return Err(BAD_SPAN8);
    }
    let row_flags = &raw[..row_flags_len];
    if (row_flags[0] & 1) != 0 {
        return Err(BAD_SPAN8);
    }
    validate_tail_bits(row_flags[row_flags_len - 1], rows & 7)?;

    let copied_rows: usize = row_flags.iter().map(|b| b.count_ones() as usize).sum();
    let coded_rows = rows.checked_sub(copied_rows).ok_or(BAD_SPAN8)?;
    let sp_cnt = width.div_ceil(8);
    let total_ops = coded_rows.checked_mul(sp_cnt).ok_or(Error::TooLarge)?;
    let ops_len = total_ops.div_ceil(4);
    let ops_end = row_flags_len.checked_add(ops_len).ok_or(Error::TooLarge)?;
    if raw.len() < ops_end {
        return Err(BAD_SPAN8);
    }
    let ops = &raw[row_flags_len..ops_end];
    if ops_len != 0 {
        validate_tail_bits(ops[ops_len - 1], (total_ops & 3) * 2)?;
    }

    let last_sw = width - (sp_cnt - 1) * 8;
    let (solid_cnt, lit_px) = count_span8_ops(ops, coded_rows, sp_cnt, total_ops, last_sw)?;
    let solids_bytes = solid_cnt.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let lits_bytes = lit_px.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let expected = ops_end
        .checked_add(solids_bytes)
        .and_then(|n| n.checked_add(lits_bytes))
        .ok_or(Error::TooLarge)?;
    if raw.len() != expected {
        return Err(BAD_SPAN8);
    }

    let solids = &raw[ops_end..ops_end + solids_bytes];
    let literals = &raw[ops_end + solids_bytes..expected];
    let row_bytes = width * bpp;
    let full_spans = width / 8;
    let span_bytes = 8 * bpp;

    let mut solid_pos = 0usize;
    let mut lit_pos = 0usize;
    let mut op_idx = 0usize;

    for y in 0..rows {
        check_row()?;
        let (prev_row, cur_row) = if y == 0 {
            (&[][..], &mut output[..row_bytes])
        } else {
            let (above, cur_all) = output.split_at_mut(y * stride);
            (
                &above[(y - 1) * stride..(y - 1) * stride + row_bytes],
                &mut cur_all[..row_bytes],
            )
        };
        if ((row_flags[y >> 3] >> (y & 7)) & 1) != 0 {
            cur_row.copy_from_slice(prev_row);
            continue;
        }
        let mut span = 0usize;
        while span < sp_cnt {
            // Fast byte-aligned interior: coalesce uniform 4-span runs (`0x00`,
            // `0x55`, `0xAA`, `0xFF`) across full 8-pixel spans, and unpack
            // mixed bytes directly from a register.
            if (op_idx & 3) == 0 && span + 4 <= full_spans {
                let mut bi = op_idx >> 2;
                let end_bi = bi + (full_spans - span) / 4;
                while bi < end_bi {
                    let b = ops[bi];
                    if b == 0xFF {
                        let s0 = bi;
                        bi += 1;
                        while bi < end_bi && ops[bi] == 0xFF {
                            bi += 1;
                        }
                        let n = (bi - s0) * 4;
                        let off = span * span_bytes;
                        let len = n * span_bytes;
                        cur_row[off..off + len].copy_from_slice(&literals[lit_pos..lit_pos + len]);
                        lit_pos += len;
                        span += n;
                    } else if b == 0x55 {
                        if y == 0 {
                            return Err(BAD_SPAN8);
                        }
                        let s0 = bi;
                        bi += 1;
                        while bi < end_bi && ops[bi] == 0x55 {
                            bi += 1;
                        }
                        let n = (bi - s0) * 4;
                        let off = span * span_bytes;
                        let len = n * span_bytes;
                        cur_row[off..off + len].copy_from_slice(&prev_row[off..off + len]);
                        span += n;
                    } else if b == 0x00 {
                        let s0 = bi;
                        bi += 1;
                        while bi < end_bi && ops[bi] == 0x00 {
                            bi += 1;
                        }
                        let n = (bi - s0) * 4;
                        let mut off = span * span_bytes;
                        let mut sp = solid_pos;
                        match bpp {
                            1 => {
                                for &px in &solids[sp..sp + n] {
                                    cur_row[off..off + 8].fill(px);
                                    off += 8;
                                }
                                sp += n;
                            }
                            2 => {
                                for px in solids[sp..sp + n * 2].as_chunks::<2>().0 {
                                    cur_row[off..off + 16].as_chunks_mut::<2>().0.fill(*px);
                                    off += 16;
                                }
                                sp += n * 2;
                            }
                            3 => {
                                for px in solids[sp..sp + n * 3].as_chunks::<3>().0 {
                                    cur_row[off..off + 24].as_chunks_mut::<3>().0.fill(*px);
                                    off += 24;
                                }
                                sp += n * 3;
                            }
                            _ => {
                                for px in solids[sp..sp + n * 4].as_chunks::<4>().0 {
                                    cur_row[off..off + 32].as_chunks_mut::<4>().0.fill(*px);
                                    off += 32;
                                }
                                sp += n * 4;
                            }
                        }
                        solid_pos = sp;
                        span += n;
                    } else if b == 0xAA {
                        if span == 0 {
                            return Err(BAD_SPAN8);
                        }
                        let s0 = bi;
                        bi += 1;
                        while bi < end_bi && ops[bi] == 0xAA {
                            bi += 1;
                        }
                        let n = (bi - s0) * 4;
                        let off = span * span_bytes;
                        let mut pat = [0u8; 32];
                        pat[..span_bytes].copy_from_slice(&cur_row[off - span_bytes..off]);
                        for dst in cur_row[off..off + n * span_bytes].chunks_exact_mut(span_bytes) {
                            dst.copy_from_slice(&pat[..span_bytes]);
                        }
                        span += n;
                    } else {
                        bi += 1;
                        let mut rem = b;
                        for _ in 0..4 {
                            let off = span * span_bytes;
                            match rem & 3 {
                                OP_SOLID => {
                                    fill_solid_dyn(
                                        &mut cur_row[off..off + span_bytes],
                                        &solids[solid_pos..solid_pos + bpp],
                                        bpp,
                                    );
                                    solid_pos += bpp;
                                }
                                OP_COPY_UP1 => {
                                    if y == 0 {
                                        return Err(BAD_SPAN8);
                                    }
                                    cur_row[off..off + span_bytes]
                                        .copy_from_slice(&prev_row[off..off + span_bytes]);
                                }
                                OP_COPY_LEFT8 => {
                                    if span == 0 {
                                        return Err(BAD_SPAN8);
                                    }
                                    cur_row.copy_within(off - span_bytes..off, off);
                                }
                                _ => {
                                    cur_row[off..off + span_bytes]
                                        .copy_from_slice(&literals[lit_pos..lit_pos + span_bytes]);
                                    lit_pos += span_bytes;
                                }
                            }
                            rem >>= 2;
                            span += 1;
                        }
                    }
                }
                op_idx = bi << 2;
                continue;
            }
            let op = (ops[op_idx >> 2] >> ((op_idx & 3) * 2)) & 3;
            let start = span * 8;
            let off = start * bpp;
            let len = (width - start).min(8) * bpp;
            match op {
                OP_SOLID => {
                    fill_solid_dyn(
                        &mut cur_row[off..off + len],
                        &solids[solid_pos..solid_pos + bpp],
                        bpp,
                    );
                    solid_pos += bpp;
                }
                OP_COPY_UP1 => {
                    if y == 0 {
                        return Err(BAD_SPAN8);
                    }
                    cur_row[off..off + len].copy_from_slice(&prev_row[off..off + len]);
                }
                OP_COPY_LEFT8 => {
                    if span == 0 {
                        return Err(BAD_SPAN8);
                    }
                    cur_row.copy_within(off - span_bytes..off - span_bytes + len, off);
                }
                _ => {
                    cur_row[off..off + len].copy_from_slice(&literals[lit_pos..lit_pos + len]);
                    lit_pos += len;
                }
            }
            span += 1;
            op_idx += 1;
        }
    }

    if solid_pos != solids.len() || lit_pos != literals.len() || op_idx != total_ops {
        return Err(BAD_SPAN8);
    }
    Ok(())
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn span8_skip_roundtrips_all_ops_and_rejects_malformed() {
        for ch in [Channels::Rgb, Channels::Rgba] {
            let bpp = ch.count();
            for &(w, h) in &[(1usize, 1usize), (7, 5), (8, 8), (19, 17), (35, 24)] {
                let mut px = vec![0u8; w * h * bpp];
                for y in 0..h {
                    if y == 3 || y == 11 {
                        // Whole-row exact repeat.
                        let (a, b) = px.split_at_mut(y * w * bpp);
                        b[..w * bpp].copy_from_slice(&a[(y - 1) * w * bpp..]);
                        continue;
                    }
                    for x in 0..w {
                        let off = (y * w + x) * bpp;
                        if x < 8 && y != 2 {
                            // Solid span
                            px[off] = 42;
                            px[off + 1] = 84;
                            px[off + 2] = 126;
                            if bpp == 4 {
                                px[off + 3] = 255;
                            }
                        } else if (8..16).contains(&x) && y == 2 {
                            // Copy-left8 of literal span [0..8]
                            let src = (y * w + (x - 8)) * bpp;
                            px.copy_within(src..src + bpp, off);
                        } else if y == 6 && x >= 8 {
                            // Copy-up1 of row 5
                            let src = ((y - 1) * w + x) * bpp;
                            px.copy_within(src..src + bpp, off);
                        } else {
                            // Literal varying pixels
                            px[off] = (x * 13 + y * 7) as u8;
                            px[off + 1] = (x * 29 + y * 3) as u8;
                            px[off + 2] = (x * 5 + y * 19) as u8;
                            if bpp == 4 {
                                px[off + 3] = if (x + y) & 1 == 0 { 255 } else { 180 };
                            }
                        }
                    }
                }
                let mut body = Vec::new();
                forward_span8_skip_u8(
                    &px,
                    w * bpp,
                    w,
                    h,
                    ch,
                    SampleType::U8,
                    &mut body,
                    &how_far::NoPulse,
                )
                .unwrap();
                let cap = span8_skip_len_cap(w, h, ch, SampleType::U8).unwrap();
                assert!(body.len() <= cap);
                assert_eq!(
                    span8_skip_expanded_len(&body, w, h, ch, SampleType::U8).unwrap(),
                    body.len()
                );

                let stride = w * bpp + 11;
                let mut out = vec![0x5au8; stride * h];
                let mut scratch = FilterScratch::default();
                let mut polls = 0usize;
                inverse_span8_skip_u8(
                    &body,
                    w,
                    h,
                    ch,
                    SampleType::U8,
                    &mut out,
                    stride,
                    &mut scratch,
                    &mut || {
                        polls += 1;
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(polls, h);
                for y in 0..h {
                    assert_eq!(
                        &out[y * stride..y * stride + w * bpp],
                        &px[y * w * bpp..(y + 1) * w * bpp]
                    );
                    assert!(
                        out[y * stride + w * bpp..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0x5a)
                    );
                }

                // Malformed: row 0 copy flag set, trailing byte, truncated byte.
                let mut bad_r0 = body.clone();
                bad_r0[0] |= 1;
                assert!(
                    inverse_span8_skip_u8(
                        &bad_r0,
                        w,
                        h,
                        ch,
                        SampleType::U8,
                        &mut out,
                        stride,
                        &mut scratch,
                        &mut || Ok(())
                    )
                    .is_err()
                );
                let mut long = body.clone();
                long.push(0);
                assert!(
                    inverse_span8_skip_u8(
                        &long,
                        w,
                        h,
                        ch,
                        SampleType::U8,
                        &mut out,
                        stride,
                        &mut scratch,
                        &mut || Ok(())
                    )
                    .is_err()
                );
                assert!(
                    inverse_span8_skip_u8(
                        &body[..body.len() - 1],
                        w,
                        h,
                        ch,
                        SampleType::U8,
                        &mut out,
                        stride,
                        &mut scratch,
                        &mut || Ok(())
                    )
                    .is_err()
                );
            }
        }

        // Row 0 COPY_UP1 and x == 0 COPY_LEFT8 must both be rejected as Corrupt.
        let mut out = vec![0u8; 16 * 2 * 3];
        let mut scratch = FilterScratch::default();
        // 16x2 RGB8: row_flags=[0], ops: row0=[UP1, SOLID], row1=[SOLID, SOLID] -> 3 solids = 9 B.
        let bad_up1 = [
            0u8,
            (OP_COPY_UP1) | (OP_SOLID << 2) | (OP_SOLID << 4) | (OP_SOLID << 6),
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
        ];
        assert!(
            inverse_span8_skip_u8(
                &bad_up1,
                16,
                2,
                Channels::Rgb,
                SampleType::U8,
                &mut out,
                48,
                &mut scratch,
                &mut || Ok(())
            )
            .is_err()
        );
        // Row 0 x == 0 COPY_LEFT8
        let bad_left = [
            0u8,
            (OP_COPY_LEFT8) | (OP_SOLID << 2) | (OP_SOLID << 4) | (OP_SOLID << 6),
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
        ];
        assert!(
            inverse_span8_skip_u8(
                &bad_left,
                16,
                2,
                Channels::Rgb,
                SampleType::U8,
                &mut out,
                48,
                &mut scratch,
                &mut || Ok(())
            )
            .is_err()
        );

        // Coalesced byte-aligned runs (`0xFF`, `0x55`, `0x00`, `0xAA`), odd
        // unaligned widths, and invalid `0x55` on row 0 / `0xAA` at `x == 0`.
        for ch in [Channels::Rgb, Channels::Rgba] {
            let bpp = ch.count();
            for &(w, h) in &[(128usize, 6usize), (131, 7), (137, 5), (40, 9), (7, 5)] {
                let stride = w * bpp + 5;
                let mut px = vec![0u8; stride * h];
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * bpp;
                        let c = match y {
                            // Row 0: 32px solid (0x00), 64px literal (0xFF), rest solid.
                            0 if x < 32 => [10u8, 20, 30, 255],
                            0 if x < 96 => [
                                ((x * 5 + 1) & 0xff) as u8,
                                ((x * 11 + 3) & 0xff) as u8,
                                ((x * 17 + 7) & 0xff) as u8,
                                240,
                            ],
                            0 => [40, 50, 60, 255],
                            // Row 1: exact COPY_UP1 over >= 64px (0x55), then literal.
                            1 if x < 96 => [
                                px[x * bpp],
                                px[x * bpp + 1],
                                px[x * bpp + 2],
                                if bpp == 4 { px[x * bpp + 3] } else { 255 },
                            ],
                            1 => [((x * 13) & 0xff) as u8, 99, 201, 180],
                            // Row 2: 8px non-solid seed, then 88px repeating 8px pattern (0xAA).
                            2 if x < 96 => {
                                let k = x & 7;
                                [(k * 29) as u8, (k * 41 + 5) as u8, (k * 53 + 9) as u8, 222]
                            }
                            2 => [77, 88, 99, 255],
                            // Row 3: exact row copy from row 2.
                            3 => {
                                let p = 2 * stride + x * bpp;
                                [
                                    px[p],
                                    px[p + 1],
                                    px[p + 2],
                                    if bpp == 4 { px[p + 3] } else { 255 },
                                ]
                            }
                            // Remaining rows: mixed patterns across every 2-bit op.
                            _ => {
                                if (x / 8) % 3 == 0 {
                                    [15, 25, 35, 255]
                                } else {
                                    [
                                        ((x * 3 + y * 7) & 0xff) as u8,
                                        ((x * 11 + y * 13) & 0xff) as u8,
                                        ((x * 19 + y * 23) & 0xff) as u8,
                                        250,
                                    ]
                                }
                            }
                        };
                        px[off..off + bpp].copy_from_slice(&c[..bpp]);
                    }
                }
                let mut body = Vec::new();
                forward_span8_skip_u8(
                    &px,
                    stride,
                    w,
                    h,
                    ch,
                    SampleType::U8,
                    &mut body,
                    &how_far::NoPulse,
                )
                .unwrap();
                assert_eq!(
                    span8_skip_expanded_len(&body, w, h, ch, SampleType::U8).unwrap(),
                    body.len()
                );
                let mut out = vec![0xA5u8; stride * h];
                let mut scratch = FilterScratch::default();
                inverse_span8_skip_u8(
                    &body,
                    w,
                    h,
                    ch,
                    SampleType::U8,
                    &mut out,
                    stride,
                    &mut scratch,
                    &mut || Ok(()),
                )
                .unwrap();
                for y in 0..h {
                    assert_eq!(
                        &out[y * stride..y * stride + w * bpp],
                        &px[y * stride..y * stride + w * bpp],
                        "coalesced mismatch ch={ch:?} {w}x{h} row={y}"
                    );
                }
            }
        }

        // Coalesced `0x55` (all COPY_UP1) on row 0 and `0xAA` (all COPY_LEFT8)
        // at `x == 0` must both fail closed.
        let mut out32 = vec![0u8; 32 * 3];
        let mut scratch = FilterScratch::default();
        assert!(
            inverse_span8_skip_u8(
                &[0u8, 0x55],
                32,
                1,
                Channels::Rgb,
                SampleType::U8,
                &mut out32,
                96,
                &mut scratch,
                &mut || Ok(()),
            )
            .is_err()
        );
        assert!(
            inverse_span8_skip_u8(
                &[0u8, 0xAA],
                32,
                1,
                Channels::Rgb,
                SampleType::U8,
                &mut out32,
                96,
                &mut scratch,
                &mut || Ok(()),
            )
            .is_err()
        );
    }
}
