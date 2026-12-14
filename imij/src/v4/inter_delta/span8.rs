//! `TempSpan8Up` (T2 = 25, T1 = 13) and `TempSpan8Delta` (T2 = 26, T1 = 14)
//! generic in-place codecs for `Gray8`, `Scalar U8`, `RGB8`, and `RGBA8`.

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::{
    BAD_INTER, OP_KEEP_PREV, OP_LITERAL, OP_SOLID, OP_UP_OR_DELTA, simd::add_inplace,
    supports_temp_span8,
};
use crate::{Channels, Error, SampleType};

// =============================================================================
// 3 & 4. TempSpan8Up (T2=25, T1=13) & TempSpan8Delta (T2=26, T1=14)
//        Supports Gray8 / Scalar U8 / RGB8 / RGBA8 (ch ∈ {1, 3, 4}, U8)
// =============================================================================

#[inline]
fn validate_tail_bits(last: u8, used_bits: usize) -> Result<(), Error> {
    if used_bits != 0 && (last & !((1u8 << used_bits) - 1)) != 0 {
        return Err(BAD_INTER);
    }
    Ok(())
}

/// Worst-case expanded body length for `TempSpan8Up` and `TempSpan8Delta`
/// (every row coded and every span literal/delta).
pub(crate) fn temp_span8_len_cap(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    if !supports_temp_span8(channels, sample) || width == 0 || rows == 0 {
        return None;
    }
    let bpp = channels.count() * sample.bytes();
    let row_flags = rows.div_ceil(8);
    let ops = rows.checked_mul(width.div_ceil(8))?.div_ceil(4);
    let pixels = width.checked_mul(rows)?.checked_mul(bpp)?;
    row_flags.checked_add(ops)?.checked_add(pixels)
}

/// SWAR `u64` popcount over packed 2-bit `TempSpan8` opcodes.
///
/// Unused trailing 2-bit slots in the last byte MUST already be validated as
/// `00` (`OP_KEEP_PREV`), which contributes zero to `solid`, `delta`, and `lit`.
#[inline]
fn count_temp_span8_ops(
    ops: &[u8],
    coded_rows: usize,
    sp_cnt: usize,
    last_sw: usize,
    use_delta: bool,
) -> Result<(usize, usize, usize), Error> {
    if ops.is_empty() {
        return Ok((0, 0, 0));
    }
    const ODD_MASK: u64 = 0x5555_5555_5555_5555;
    let mut solid_cnt = 0usize;
    let mut delta_spans = 0usize;
    let mut lit_spans = 0usize;

    let (chunks, rem) = ops.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        let lo = w & ODD_MASK;
        let hi = (w >> 1) & ODD_MASK;
        // 01 = SOLID, 10 = UP/DELTA, 11 = LITERAL
        solid_cnt += (lo & !hi).count_ones() as usize;
        if use_delta {
            delta_spans += (!lo & hi).count_ones() as usize;
        }
        lit_spans += (lo & hi).count_ones() as usize;
    }
    for &b in rem {
        let lo = b & 0x55;
        let hi = (b >> 1) & 0x55;
        solid_cnt += (lo & !hi).count_ones() as usize;
        if use_delta {
            delta_spans += (!lo & hi).count_ones() as usize;
        }
        lit_spans += (lo & hi).count_ones() as usize;
    }

    let (delta_px, lit_px) = if last_sw == 8 {
        (
            delta_spans.checked_mul(8).ok_or(Error::TooLarge)?,
            lit_spans.checked_mul(8).ok_or(Error::TooLarge)?,
        )
    } else {
        let mut tail_deltas = 0usize;
        let mut tail_lits = 0usize;
        let mut tail_idx = sp_cnt - 1;
        for _ in 0..coded_rows {
            let op = (ops[tail_idx >> 2] >> ((tail_idx & 3) * 2)) & 3;
            if op == OP_LITERAL {
                tail_lits += 1;
            } else if use_delta && op == OP_UP_OR_DELTA {
                tail_deltas += 1;
            }
            tail_idx += sp_cnt;
        }
        let d_full = delta_spans.checked_mul(8).ok_or(Error::TooLarge)?;
        let l_full = lit_spans.checked_mul(8).ok_or(Error::TooLarge)?;
        let diff = 8 - last_sw;
        (d_full - tail_deltas * diff, l_full - tail_lits * diff)
    };
    Ok((solid_cnt, delta_px, lit_px))
}

struct ParsedTempSpan8<'a> {
    row_flags: &'a [u8],
    ops: &'a [u8],
    solids: &'a [u8],
    deltas: &'a [u8],
    literals: &'a [u8],
    expected_len: usize,
}

fn parse_temp_span8<'a>(
    data: &'a [u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    use_delta: bool,
    require_exact_len: bool,
) -> Result<ParsedTempSpan8<'a>, Error> {
    if width == 0 || rows == 0 || !supports_temp_span8(channels, sample) {
        return Err(BAD_INTER);
    }
    let bpp = channels.count() * sample.bytes();
    let row_flags_len = rows.div_ceil(8);
    if data.len() < row_flags_len {
        return Err(BAD_INTER);
    }
    let row_flags = &data[..row_flags_len];
    // Bit 0 (y == 0) IS allowed to be 1 (row 0 unchanged from prev).
    // Unused trailing bits in the final row_flags byte MUST be 0.
    validate_tail_bits(row_flags[row_flags_len - 1], rows & 7)?;

    let kept_rows: usize = row_flags.iter().map(|b| b.count_ones() as usize).sum();
    let coded_rows = rows.checked_sub(kept_rows).ok_or(BAD_INTER)?;
    let sp_cnt = width.div_ceil(8);
    let total_ops = coded_rows.checked_mul(sp_cnt).ok_or(Error::TooLarge)?;
    let ops_len = total_ops.div_ceil(4);
    let ops_end = row_flags_len.checked_add(ops_len).ok_or(Error::TooLarge)?;
    if data.len() < ops_end {
        return Err(BAD_INTER);
    }
    let ops = &data[row_flags_len..ops_end];
    if ops_len != 0 {
        validate_tail_bits(ops[ops_len - 1], (total_ops & 3) * 2)?;
    }

    // For TempSpan8Up, OP_COPY_UP1 (2) is forbidden on y == 0 when row 0 is coded.
    if !use_delta && (row_flags[0] & 1) == 0 {
        for sx in 0..sp_cnt {
            if ((ops[sx >> 2] >> ((sx & 3) * 2)) & 3) == OP_UP_OR_DELTA {
                return Err(BAD_INTER);
            }
        }
    }

    let last_sw = width - (sp_cnt - 1) * 8;
    let (solid_cnt, delta_px, lit_px) =
        count_temp_span8_ops(ops, coded_rows, sp_cnt, last_sw, use_delta)?;
    let solids_bytes = solid_cnt.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let deltas_bytes = delta_px.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let lits_bytes = lit_px.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let solids_end = ops_end.checked_add(solids_bytes).ok_or(Error::TooLarge)?;
    let deltas_end = solids_end
        .checked_add(deltas_bytes)
        .ok_or(Error::TooLarge)?;
    let expected_len = deltas_end.checked_add(lits_bytes).ok_or(Error::TooLarge)?;

    if require_exact_len && data.len() != expected_len {
        return Err(BAD_INTER);
    }
    let (solids, deltas, literals) = if data.len() >= expected_len {
        (
            &data[ops_end..solids_end],
            &data[solids_end..deltas_end],
            &data[deltas_end..expected_len],
        )
    } else {
        (&[][..], &[][..], &[][..])
    };
    Ok(ParsedTempSpan8 {
        row_flags,
        ops,
        solids,
        deltas,
        literals,
        expected_len,
    })
}

/// Parses and validates the canonical expanded body length (including unused
/// tail bits and `y == 0` `OP_COPY_UP1` prohibition) before mutating `output`.
pub(crate) fn temp_span8_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    use_delta: bool,
) -> Result<usize, Error> {
    parse_temp_span8(data, width, rows, channels, sample, use_delta, false).map(|p| p.expected_len)
}

#[inline]
fn fill_solid_ch<const CH: usize>(dst: &mut [u8], px: &[u8]) {
    if CH == 1 {
        dst.fill(px[0]);
    } else {
        let p: [u8; CH] = px[..CH].try_into().unwrap();
        for chunk in dst.as_chunks_mut::<CH>().0 {
            *chunk = p;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_span8_ch<const CH: usize, const SPAN: usize, const USE_DELTA: bool>(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let parsed = parse_temp_span8(raw, width, rows, channels, sample, USE_DELTA, true)?;
    let row_flags = parsed.row_flags;
    let ops = parsed.ops;
    let solids = parsed.solids;
    let deltas = parsed.deltas;
    let literals = parsed.literals;

    let sp_cnt = width.div_ceil(8);
    let full_spans = width / 8;

    let mut op_idx = 0usize;
    let mut s_pos = 0usize;
    let mut d_pos = 0usize;
    let mut l_pos = 0usize;

    for y in 0..rows {
        check_row()?;
        if (row_flags[y >> 3] >> (y & 7)) & 1 != 0 {
            continue;
        }
        let row_off = y * stride;
        let mut sx = 0usize;

        // Align `op_idx` to a byte boundary before bulk 4-span fast paths.
        while sx < full_spans && (op_idx & 3) != 0 {
            let op = (ops[op_idx >> 2] >> ((op_idx & 3) * 2)) & 3;
            op_idx += 1;
            let byte_off = sx * SPAN;
            match op {
                OP_KEEP_PREV => {}
                OP_SOLID => {
                    fill_solid_ch::<CH>(
                        &mut output[row_off + byte_off..row_off + byte_off + SPAN],
                        &solids[s_pos..s_pos + CH],
                    );
                    s_pos += CH;
                }
                OP_UP_OR_DELTA => {
                    if USE_DELTA {
                        add_inplace(
                            &mut output[row_off + byte_off..row_off + byte_off + SPAN],
                            &deltas[d_pos..d_pos + SPAN],
                        );
                        d_pos += SPAN;
                    } else {
                        if y == 0 {
                            return Err(BAD_INTER);
                        }
                        let prev_off = (y - 1) * stride;
                        output.copy_within(
                            prev_off + byte_off..prev_off + byte_off + SPAN,
                            row_off + byte_off,
                        );
                    }
                }
                _ => {
                    output[row_off + byte_off..row_off + byte_off + SPAN]
                        .copy_from_slice(&literals[l_pos..l_pos + SPAN]);
                    l_pos += SPAN;
                }
            }
            sx += 1;
        }

        // Bulk 4-span byte fast paths with consecutive-run coalescing.
        while sx + 4 <= full_spans {
            let byte = ops[op_idx >> 2];
            if byte == 0x00 {
                let mut run = 1usize;
                let max_run = (full_spans - sx) / 4;
                let base_b = op_idx >> 2;
                while run < max_run && ops[base_b + run] == 0x00 {
                    run += 1;
                }
                sx += run * 4;
                op_idx += run * 4;
                continue;
            }
            if byte == 0xFF {
                let mut run = 1usize;
                let max_run = (full_spans - sx) / 4;
                let base_b = op_idx >> 2;
                while run < max_run && ops[base_b + run] == 0xFF {
                    run += 1;
                }
                let byte_off = sx * SPAN;
                let run_bytes = run * 4 * SPAN;
                output[row_off + byte_off..row_off + byte_off + run_bytes]
                    .copy_from_slice(&literals[l_pos..l_pos + run_bytes]);
                l_pos += run_bytes;
                sx += run * 4;
                op_idx += run * 4;
                continue;
            }
            if byte == 0xAA {
                let mut run = 1usize;
                let max_run = (full_spans - sx) / 4;
                let base_b = op_idx >> 2;
                while run < max_run && ops[base_b + run] == 0xAA {
                    run += 1;
                }
                let byte_off = sx * SPAN;
                let run_bytes = run * 4 * SPAN;
                if USE_DELTA {
                    add_inplace(
                        &mut output[row_off + byte_off..row_off + byte_off + run_bytes],
                        &deltas[d_pos..d_pos + run_bytes],
                    );
                    d_pos += run_bytes;
                } else {
                    if y == 0 {
                        return Err(BAD_INTER);
                    }
                    let prev_off = (y - 1) * stride;
                    output.copy_within(
                        prev_off + byte_off..prev_off + byte_off + run_bytes,
                        row_off + byte_off,
                    );
                }
                sx += run * 4;
                op_idx += run * 4;
                continue;
            }
            if byte == 0x55 {
                for k in 0..4 {
                    let byte_off = (sx + k) * SPAN;
                    fill_solid_ch::<CH>(
                        &mut output[row_off + byte_off..row_off + byte_off + SPAN],
                        &solids[s_pos..s_pos + CH],
                    );
                    s_pos += CH;
                }
                sx += 4;
                op_idx += 4;
                continue;
            }

            // Mixed 4-op byte.
            for k in 0..4 {
                let op = (byte >> (k * 2)) & 3;
                let byte_off = (sx + k) * SPAN;
                match op {
                    OP_KEEP_PREV => {}
                    OP_SOLID => {
                        fill_solid_ch::<CH>(
                            &mut output[row_off + byte_off..row_off + byte_off + SPAN],
                            &solids[s_pos..s_pos + CH],
                        );
                        s_pos += CH;
                    }
                    OP_UP_OR_DELTA => {
                        if USE_DELTA {
                            add_inplace(
                                &mut output[row_off + byte_off..row_off + byte_off + SPAN],
                                &deltas[d_pos..d_pos + SPAN],
                            );
                            d_pos += SPAN;
                        } else {
                            if y == 0 {
                                return Err(BAD_INTER);
                            }
                            let prev_off = (y - 1) * stride;
                            output.copy_within(
                                prev_off + byte_off..prev_off + byte_off + SPAN,
                                row_off + byte_off,
                            );
                        }
                    }
                    _ => {
                        output[row_off + byte_off..row_off + byte_off + SPAN]
                            .copy_from_slice(&literals[l_pos..l_pos + SPAN]);
                        l_pos += SPAN;
                    }
                }
            }
            sx += 4;
            op_idx += 4;
        }

        // Remaining full spans + optional partial tail span.
        while sx < sp_cnt {
            let op = (ops[op_idx >> 2] >> ((op_idx & 3) * 2)) & 3;
            op_idx += 1;
            let x = sx * 8;
            let sw = 8.min(width - x);
            let byte_off = x * CH;
            let bytes = sw * CH;
            match op {
                OP_KEEP_PREV => {}
                OP_SOLID => {
                    fill_solid_ch::<CH>(
                        &mut output[row_off + byte_off..row_off + byte_off + bytes],
                        &solids[s_pos..s_pos + CH],
                    );
                    s_pos += CH;
                }
                OP_UP_OR_DELTA => {
                    if USE_DELTA {
                        add_inplace(
                            &mut output[row_off + byte_off..row_off + byte_off + bytes],
                            &deltas[d_pos..d_pos + bytes],
                        );
                        d_pos += bytes;
                    } else {
                        if y == 0 {
                            return Err(BAD_INTER);
                        }
                        let prev_off = (y - 1) * stride;
                        output.copy_within(
                            prev_off + byte_off..prev_off + byte_off + bytes,
                            row_off + byte_off,
                        );
                    }
                }
                _ => {
                    output[row_off + byte_off..row_off + byte_off + bytes]
                        .copy_from_slice(&literals[l_pos..l_pos + bytes]);
                    l_pos += bytes;
                }
            }
            sx += 1;
        }
    }

    if s_pos != solids.len() || d_pos != deltas.len() || l_pos != literals.len() {
        return Err(BAD_INTER);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_temp_span8(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    use_delta: bool,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if !supports_temp_span8(channels, sample) {
        return Err(BAD_INTER);
    }
    let bpp = channels.count() * sample.bytes();
    match (bpp, use_delta) {
        (1, false) => inverse_temp_span8_ch::<1, 8, false>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (1, true) => inverse_temp_span8_ch::<1, 8, true>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (2, false) => inverse_temp_span8_ch::<2, 16, false>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (2, true) => inverse_temp_span8_ch::<2, 16, true>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (3, false) => inverse_temp_span8_ch::<3, 24, false>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (3, true) => inverse_temp_span8_ch::<3, 24, true>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (4, false) => inverse_temp_span8_ch::<4, 32, false>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        (4, true) => inverse_temp_span8_ch::<4, 32, true>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        _ => Err(BAD_INTER),
    }
}

#[cfg(feature = "encode")]
#[inline]
fn is_solid_ch<const CH: usize>(span: &[u8]) -> bool {
    if CH == 1 {
        let first = span[0];
        span[1..].iter().all(|&b| b == first)
    } else {
        let px = span.as_chunks::<CH>().0;
        let first = px[0];
        px[1..].iter().all(|&p| p == first)
    }
}

#[cfg(feature = "encode")]
#[inline]
fn prefer_delta_over_literal<const CH: usize>(
    cur_row: &[u8],
    off: usize,
    c_span: &[u8],
    p_span: &[u8],
) -> bool {
    let mut temp_cost = 0u32;
    let mut spat_cost = 0u32;
    if off >= CH {
        let left = &cur_row[off - CH..off - CH + c_span.len()];
        for ((&c, &p), &l) in c_span.iter().zip(p_span).zip(left) {
            temp_cost += u32::from(c.wrapping_sub(p).cast_signed().unsigned_abs());
            spat_cost += u32::from(c.wrapping_sub(l).cast_signed().unsigned_abs());
        }
    } else if c_span.len() > CH {
        for ((&c, &p), &l) in c_span[CH..]
            .iter()
            .zip(&p_span[CH..])
            .zip(&c_span[..c_span.len() - CH])
        {
            temp_cost += u32::from(c.wrapping_sub(p).cast_signed().unsigned_abs());
            spat_cost += u32::from(c.wrapping_sub(l).cast_signed().unsigned_abs());
        }
    } else {
        for (&c, &p) in c_span.iter().zip(p_span) {
            temp_cost += u32::from(c.wrapping_sub(p).cast_signed().unsigned_abs());
            spat_cost += u32::from(c);
        }
    }
    temp_cost < spat_cost
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_temp_span8_ch<const CH: usize, const USE_DELTA: bool>(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<usize, Error> {
    if width == 0 || rows == 0 {
        return Err(Error::InvalidInput("V4 temp-span8 empty group"));
    }
    let row_bytes = width.checked_mul(CH).ok_or(Error::TooLarge)?;
    let sp_cnt = width.div_ceil(8);
    let total_spans = sp_cnt.checked_mul(rows).ok_or(Error::TooLarge)?;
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
    let mut deltas = Vec::new();
    let mut literals = Vec::new();

    let mut coded_rows = 0usize;
    let mut op_acc = 0u8;
    let mut op_shift = 0u32;

    for y in 0..rows {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let cur_row = &cur[y * cur_stride..][..row_bytes];
        let prev_row = &prev[y * prev_stride..][..row_bytes];
        if cur_row == prev_row {
            row_flags[y >> 3] |= 1u8 << (y & 7);
            continue;
        }
        coded_rows += 1;
        let up_row = (y > 0).then(|| &cur[(y - 1) * cur_stride..][..row_bytes]);

        for sx in 0..sp_cnt {
            let x = sx * 8;
            let sw = 8.min(width - x);
            let off = x * CH;
            let len = sw * CH;
            let c_span = &cur_row[off..off + len];
            let p_span = &prev_row[off..off + len];
            let code = if c_span == p_span {
                OP_KEEP_PREV
            } else if is_solid_ch::<CH>(c_span) {
                if solids.capacity() - solids.len() < CH {
                    solids.try_reserve(CH).map_err(|_| Error::TooLarge)?;
                }
                solids.extend_from_slice(&c_span[..CH]);
                OP_SOLID
            } else if !USE_DELTA && up_row.is_some_and(|up| c_span == &up[off..off + len]) {
                OP_UP_OR_DELTA
            } else if USE_DELTA && prefer_delta_over_literal::<CH>(cur_row, off, c_span, p_span) {
                if deltas.capacity() - deltas.len() < len {
                    deltas.try_reserve(len).map_err(|_| Error::TooLarge)?;
                }
                for (&c, &p) in c_span.iter().zip(p_span) {
                    deltas.push(c.wrapping_sub(p));
                }
                OP_UP_OR_DELTA
            } else {
                if literals.capacity() - literals.len() < len {
                    literals.try_reserve(len).map_err(|_| Error::TooLarge)?;
                }
                literals.extend_from_slice(c_span);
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

    let total = row_flags
        .len()
        .checked_add(ops.len())
        .and_then(|n| n.checked_add(solids.len()))
        .and_then(|n| n.checked_add(deltas.len()))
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
    if USE_DELTA {
        out.extend_from_slice(&deltas);
    }
    out.extend_from_slice(&literals);
    Ok(coded_rows)
}

/// Forward-encodes `TempSpan8Up` (`use_delta == false`) or `TempSpan8Delta`
/// (`use_delta == true`), returning the number of coded (non-skipped) rows.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_temp_span8(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    use_delta: bool,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<usize, Error> {
    if !supports_temp_span8(channels, sample) {
        return Err(Error::InvalidInput("V4 temp-span8 unsupported format"));
    }
    let bpp = channels.count() * sample.bytes();
    match (bpp, use_delta) {
        (1, false) => forward_temp_span8_ch::<1, false>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (1, true) => forward_temp_span8_ch::<1, true>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (2, false) => forward_temp_span8_ch::<2, false>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (2, true) => forward_temp_span8_ch::<2, true>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (3, false) => forward_temp_span8_ch::<3, false>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (3, true) => forward_temp_span8_ch::<3, true>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (4, false) => forward_temp_span8_ch::<4, false>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        (4, true) => forward_temp_span8_ch::<4, true>(
            cur,
            cur_stride,
            prev,
            prev_stride,
            width,
            rows,
            out,
            pulse,
        ),
        _ => Err(Error::InvalidInput("V4 temp-span8 unsupported format")),
    }
}
