#[cfg(feature = "encode")]
use super::rowmix::{residual_cost, set_row_mode2};
use super::rowmix::{row_mode2, row_modes2_bytes, validate_row_modes2};
use super::*;
#[cfg(feature = "encode")]
use simd::PAL_UP;
use simd::{PAL_NONE, PAL_SUB, PAL_XOR_UP};

#[inline]
pub(crate) fn packed_bpp(palette_len: usize) -> usize {
    match palette_len {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

#[inline]
pub(crate) fn packed_row_bytes(width: usize, bpp: usize) -> usize {
    match bpp {
        0 => 0,
        1 => width.div_ceil(8),
        2 => width.div_ceil(4),
        4 => width.div_ceil(2),
        _ => width,
    }
}

#[cfg(feature = "encode")]
pub(crate) fn make_palette_first_seen(pixels: &[u32]) -> Option<(Vec<[u8; 3]>, Vec<u8>)> {
    let mut keys = [u32::MAX; 512];
    let mut vals = [0u8; 512];
    let mut palette = Vec::new();
    let mut indices = Vec::new();
    indices.try_reserve_exact(pixels.len()).ok()?;
    for &p in pixels {
        let mut slot = ((p.wrapping_mul(0x9e37_79b1)) >> 23) as usize & 511;
        loop {
            let k = keys[slot];
            if k == p {
                indices.push(vals[slot]);
                break;
            }
            if k == u32::MAX {
                if palette.len() >= 256 {
                    return None;
                }
                let idx = palette.len() as u8;
                keys[slot] = p;
                vals[slot] = idx;
                let [r, g, b, _] = p.to_le_bytes();
                palette.push([r, g, b]);
                indices.push(idx);
                break;
            }
            slot = (slot + 1) & 511;
        }
    }
    Some((palette, indices))
}

#[cfg(feature = "encode")]
pub(crate) fn sort_palette_luminance(
    palette: &[[u8; 3]],
    indices: &[u8],
) -> (Vec<[u8; 3]>, Vec<u8>) {
    let n = palette.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| {
        let [r, g, b] = palette[i];
        let luma = 77u32 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b);
        (luma, g, r, b)
    });
    let mut sorted = Vec::with_capacity(n);
    let mut remap = [0u8; 256];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        sorted.push(palette[old_idx]);
        remap[old_idx] = new_idx as u8;
    }
    let remapped = indices.iter().map(|&idx| remap[idx as usize]).collect();
    (sorted, remapped)
}

#[cfg(feature = "encode")]
pub(crate) fn sort_rgba_palette_luminance(
    palette: &[[u8; 4]],
    indices: &[u8],
) -> (Vec<[u8; 4]>, Vec<u8>) {
    let n = palette.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| {
        let [r, g, b, a] = palette[i];
        let luma = 77u32 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b);
        (a, luma, g, r, b)
    });
    let mut sorted = Vec::with_capacity(n);
    let mut remap = [0u8; 256];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        sorted.push(palette[old_idx]);
        remap[old_idx] = new_idx as u8;
    }
    let remapped = indices.iter().map(|&idx| remap[idx as usize]).collect();
    (sorted, remapped)
}

#[cfg(feature = "encode")]
pub(crate) fn make_rgba_palette(
    rows_bytes: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Option<(Vec<[u8; 4]>, Vec<u8>)> {
    // Open-addressed 512-slot table storing `(key, idx)` with a `used` bitset
    // (since all 2^32 RGBA values including u32::MAX are valid).
    let mut keys = [0u32; 512];
    let mut used = [false; 512];
    let mut vals = [0u8; 512];
    let mut palette = Vec::new();
    let mut indices = Vec::new();
    indices.try_reserve_exact(width * height).ok()?;
    for y in 0..height {
        let row = &rows_bytes[y * stride..][..width * 4];
        for &px in row.as_chunks::<4>().0 {
            let p = u32::from_le_bytes(px);
            let mut slot = ((p.wrapping_mul(0x9e37_79b1)) >> 23) as usize & 511;
            loop {
                if !used[slot] {
                    if palette.len() >= 256 {
                        return None;
                    }
                    let idx = palette.len() as u8;
                    used[slot] = true;
                    keys[slot] = p;
                    vals[slot] = idx;
                    palette.push(px);
                    indices.push(idx);
                    break;
                }
                if keys[slot] == p {
                    indices.push(vals[slot]);
                    break;
                }
                slot = (slot + 1) & 511;
            }
        }
    }
    Some((palette, indices))
}

#[cfg(feature = "encode")]
fn make_palette_header(kind: u8, palette: &[[u8; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + palette.len() * 3);
    out.push(kind);
    out.push((palette.len() - 1) as u8);
    for &[r, g, b] in palette {
        out.extend_from_slice(&[r, g, b]);
    }
    out
}

#[cfg(feature = "encode")]
fn write_packed_indices(indices: &[u8], width: usize, bpp: usize, packed: &mut [u8]) {
    let row_bytes = packed_row_bytes(width, bpp);
    for (src_row, dst_row) in indices
        .chunks_exact(width)
        .zip(packed.chunks_exact_mut(row_bytes))
    {
        match bpp {
            1 => {
                for (dst, chunk) in dst_row.iter_mut().zip(src_row.chunks(8)) {
                    let mut byte = 0u8;
                    for (bit, &idx) in chunk.iter().enumerate() {
                        byte |= (idx & 1) << bit;
                    }
                    *dst = byte;
                }
            }
            2 => {
                for (dst, chunk) in dst_row.iter_mut().zip(src_row.chunks(4)) {
                    let mut byte = 0u8;
                    for (slot, &idx) in chunk.iter().enumerate() {
                        byte |= (idx & 3) << (slot * 2);
                    }
                    *dst = byte;
                }
            }
            4 => {
                for (dst, chunk) in dst_row.iter_mut().zip(src_row.chunks(2)) {
                    let lo = chunk[0] & 0x0f;
                    let hi = chunk.get(1).copied().unwrap_or(0) & 0x0f;
                    *dst = lo | (hi << 4);
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Packed-index palette body using the shared-registry layout
/// (`palette-len-minus-one · RGB entries · packed indices`), reusing `out`.
#[cfg(feature = "encode")]
pub(crate) fn write_packed_palette3(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let bpp = packed_bpp(palette.len());
    let payload_len = if bpp == 8 {
        indices.len()
    } else {
        packed_row_bytes(width, bpp)
            .checked_mul(height)
            .ok_or(Error::TooLarge)?
    };
    let total = (1 + palette.len() * 3)
        .checked_add(payload_len)
        .ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.resize(total, 0);
    out[0] = (palette.len() - 1) as u8;
    let mut pos = 1;
    for &[r, g, b] in palette {
        out[pos..pos + 3].copy_from_slice(&[r, g, b]);
        pos += 3;
    }
    if bpp == 8 {
        out[pos..].copy_from_slice(indices);
    } else if bpp != 0 {
        write_packed_indices(indices, width, bpp, &mut out[pos..]);
    }
    Ok(())
}

#[cfg(feature = "encode")]
pub(super) fn build_palette_packed(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let header = make_palette_header(KIND_PALETTE_PACKED, palette);
    let bpp = packed_bpp(palette.len());
    if bpp == 0 {
        return Candidate {
            header,
            body: Vec::new(),
        };
    }
    if bpp == 8 {
        return Candidate {
            header,
            body: indices.to_vec(),
        };
    }
    let row_bytes = packed_row_bytes(width, bpp);
    let mut packed = vec![0u8; row_bytes * height];
    write_packed_indices(indices, width, bpp, &mut packed);
    Candidate {
        header,
        body: packed,
    }
}

#[cfg(feature = "encode")]
pub(crate) fn write_palette_row_mix_into(
    indices: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), Error> {
    let modes_len = row_modes2_bytes(height);
    let (modes, out) = dst.split_at_mut(modes_len);
    modes.fill(0);
    let mut sub_row = Vec::new();
    sub_row
        .try_reserve_exact(width)
        .map_err(|_| Error::TooLarge)?;
    sub_row.resize(width, 0);
    let mut xor_row = Vec::new();
    xor_row
        .try_reserve_exact(width)
        .map_err(|_| Error::TooLarge)?;
    xor_row.resize(width, 0);
    let mut up_row = Vec::new();
    up_row
        .try_reserve_exact(width)
        .map_err(|_| Error::TooLarge)?;
    up_row.resize(width, 0);

    for y in 0..height {
        let cur = y * width;
        let sr = &indices[cur..cur + width];
        let mut p = 0u8;
        for x in 0..width {
            sub_row[x] = sr[x].wrapping_sub(p);
            p = sr[x];
        }
        let c_none = residual_cost(sr);
        let c_sub = residual_cost(&sub_row);
        let mut best_mode = if c_sub < c_none { PAL_SUB } else { PAL_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let pr = &indices[cur - width..cur];
            for x in 0..width {
                xor_row[x] = sr[x] ^ pr[x];
                up_row[x] = sr[x].wrapping_sub(pr[x]);
            }
            let c_xor = residual_cost(&xor_row);
            if c_xor < best_cost {
                best_cost = c_xor;
                best_mode = PAL_XOR_UP;
            }
            let c_up = residual_cost(&up_row);
            if c_up < best_cost {
                best_mode = PAL_UP;
            }
        }
        set_row_mode2(modes, y, best_mode);
        let chosen = match best_mode {
            PAL_NONE => sr,
            PAL_XOR_UP => &xor_row,
            PAL_SUB => &sub_row,
            _ => &up_row,
        };
        out[cur..cur + width].copy_from_slice(chosen);
    }
    Ok(())
}

#[cfg(feature = "encode")]
pub(super) fn build_palette_row_mix_body(indices: &[u8], width: usize, height: usize) -> Vec<u8> {
    let modes_len = row_modes2_bytes(height);
    let mut body = vec![0u8; modes_len + indices.len()];
    write_palette_row_mix_into(indices, width, height, &mut body)
        .expect("bounded palette row-mix allocation");
    body
}

#[cfg(feature = "encode")]
pub(super) fn build_palette_row_mix(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let (sorted, remapped) = sort_palette_luminance(palette, indices);
    let header = make_palette_header(KIND_PALETTE_ROW_MIX, &sorted);
    if sorted.len() == 1 {
        return Candidate {
            header,
            body: Vec::new(),
        };
    }
    let body = build_palette_row_mix_body(&remapped, width, height);
    Candidate { header, body }
}

pub(crate) fn parse_palette3(r: &mut ByteReader<'_>) -> Result<([[u8; 3]; 256], usize), Error> {
    let palette_len = r.u8()? as usize + 1;
    let raw = r.bytes(palette_len * 3)?;
    let mut palette = [[0u8; 3]; 256];
    for (dst, &src) in palette[..palette_len]
        .iter_mut()
        .zip(raw.as_chunks::<3>().0)
    {
        *dst = src;
    }
    Ok((palette, palette_len))
}

fn parse_palette4(r: &mut ByteReader<'_>) -> Result<([[u8; 4]; 256], usize), Error> {
    let palette_len = r.u8()? as usize + 1;
    let raw = r.bytes(palette_len * 4)?;
    let mut palette = [[0u8; 4]; 256];
    for (dst, &src) in palette[..palette_len]
        .iter_mut()
        .zip(raw.as_chunks::<4>().0)
    {
        *dst = src;
    }
    Ok((palette, palette_len))
}

#[inline]
pub(crate) fn check_indices(indices: &[u8], palette_len: usize) -> Result<(), Error> {
    if palette_len == 256 {
        return Ok(());
    }
    let max_idx = indices.iter().copied().fold(0u8, u8::max);
    if max_idx as usize >= palette_len {
        return Err(BAD_FILTER);
    }
    Ok(())
}

pub(crate) fn validate_packed_indices(
    packed: &[u8],
    width: usize,
    bpp: usize,
    palette_len: usize,
) -> Result<(), Error> {
    let row_bytes = packed_row_bytes(width, bpp);
    let max_val = (palette_len - 1) as u8;
    match bpp {
        1 => {
            let rem = width & 7;
            if rem != 0 {
                let unused = !((1u8 << rem) - 1);
                for row in packed.chunks_exact(row_bytes) {
                    if (row[row_bytes - 1] & unused) != 0 {
                        return Err(BAD_FILTER);
                    }
                }
            }
        }
        2 => {
            let rem = width & 3;
            let unused = if rem != 0 {
                !((1u8 << (rem * 2)) - 1)
            } else {
                0
            };
            let check_val = palette_len < 4;
            for row in packed.chunks_exact(row_bytes) {
                if unused != 0 && (row[row_bytes - 1] & unused) != 0 {
                    return Err(BAD_FILTER);
                }
                if check_val {
                    for &b in row {
                        if (b & 3) > max_val
                            || ((b >> 2) & 3) > max_val
                            || ((b >> 4) & 3) > max_val
                            || (b >> 6) > max_val
                        {
                            return Err(BAD_FILTER);
                        }
                    }
                }
            }
        }
        4 => {
            let odd = (width & 1) != 0;
            let check_val = palette_len < 16;
            for row in packed.chunks_exact(row_bytes) {
                if odd && (row[row_bytes - 1] & 0xf0) != 0 {
                    return Err(BAD_FILTER);
                }
                if check_val {
                    for &b in row {
                        if (b & 0x0f) > max_val || (b >> 4) > max_val {
                            return Err(BAD_FILTER);
                        }
                    }
                }
            }
        }
        _ => check_indices(packed, palette_len)?,
    }
    Ok(())
}

fn write_palette3_byte_rows(
    indices: &[u8],
    palette: &[[u8; 3]; 256],
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let row_bytes = width * 3;
    for y in 0..height {
        check_row()?;
        let src = &indices[y * width..][..width];
        let dst = output[y * stride..][..row_bytes].as_chunks_mut::<3>().0;
        for (d, &idx) in dst.iter_mut().zip(src) {
            *d = palette[idx as usize];
        }
    }
    Ok(())
}

fn write_palette4_byte_rows(
    indices: &[u8],
    palette: &[[u8; 4]; 256],
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let row_bytes = width * 4;
    for y in 0..height {
        check_row()?;
        let src = &indices[y * width..][..width];
        let dst = output[y * stride..][..row_bytes].as_chunks_mut::<4>().0;
        for (d, &idx) in dst.iter_mut().zip(src) {
            *d = palette[idx as usize];
        }
    }
    Ok(())
}

pub(crate) fn write_palette3_packed_rows(
    packed: &[u8],
    palette: &[[u8; 3]; 256],
    bpp: usize,
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let out_row_bytes = width * 3;
    match bpp {
        0 => {
            let c = palette[0];
            for y in 0..height {
                check_row()?;
                let dst = output[y * stride..][..out_row_bytes].as_chunks_mut::<3>().0;
                dst.fill(c);
            }
        }
        1 => {
            let mut lut = [[0u8; 24]; 256];
            for (byte, entry) in lut.iter_mut().enumerate() {
                for bit in 0..8 {
                    let c = palette[(byte >> bit) & 1];
                    entry[bit * 3..bit * 3 + 3].copy_from_slice(&c);
                }
            }
            let src_row_bytes = packed_row_bytes(width, 1);
            let full = width / 8;
            let tail = width % 8;
            for y in 0..height {
                check_row()?;
                let src = &packed[y * src_row_bytes..][..src_row_bytes];
                let dst = &mut output[y * stride..][..out_row_bytes];
                let (d_full, d_tail) = dst.split_at_mut(full * 24);
                for (&b, chunk) in src[..full].iter().zip(d_full.as_chunks_mut::<24>().0) {
                    *chunk = lut[b as usize];
                }
                if tail != 0 {
                    d_tail.copy_from_slice(&lut[src[full] as usize][..tail * 3]);
                }
            }
        }
        2 => {
            let mut lut = [[0u8; 12]; 256];
            for (byte, entry) in lut.iter_mut().enumerate() {
                for slot in 0..4 {
                    let c = palette[(byte >> (slot * 2)) & 3];
                    entry[slot * 3..slot * 3 + 3].copy_from_slice(&c);
                }
            }
            let src_row_bytes = packed_row_bytes(width, 2);
            let full = width / 4;
            let tail = width % 4;
            for y in 0..height {
                check_row()?;
                let src = &packed[y * src_row_bytes..][..src_row_bytes];
                let dst = &mut output[y * stride..][..out_row_bytes];
                let (d_full, d_tail) = dst.split_at_mut(full * 12);
                for (&b, chunk) in src[..full].iter().zip(d_full.as_chunks_mut::<12>().0) {
                    *chunk = lut[b as usize];
                }
                if tail != 0 {
                    d_tail.copy_from_slice(&lut[src[full] as usize][..tail * 3]);
                }
            }
        }
        4 => {
            let mut lut = [[0u8; 6]; 256];
            for (byte, entry) in lut.iter_mut().enumerate() {
                let c0 = palette[byte & 0x0f];
                let c1 = palette[byte >> 4];
                entry[0..3].copy_from_slice(&c0);
                entry[3..6].copy_from_slice(&c1);
            }
            let src_row_bytes = packed_row_bytes(width, 4);
            let full = width / 2;
            let tail = width & 1;
            for y in 0..height {
                check_row()?;
                let src = &packed[y * src_row_bytes..][..src_row_bytes];
                let dst = &mut output[y * stride..][..out_row_bytes];
                let (d_full, d_tail) = dst.split_at_mut(full * 6);
                for (&b, chunk) in src[..full].iter().zip(d_full.as_chunks_mut::<6>().0) {
                    *chunk = lut[b as usize];
                }
                if tail != 0 {
                    d_tail.copy_from_slice(&lut[src[full] as usize][..3]);
                }
            }
        }
        _ => write_palette3_byte_rows(packed, palette, width, height, output, stride, check_row)?,
    }
    Ok(())
}

fn reconstruct_palette_row_mix(modes: &[u8], indices: &mut [u8], width: usize, height: usize) {
    for y in 0..height {
        let mode = row_mode2(modes, y);
        let start = y * width;
        match mode {
            PAL_NONE => {}
            PAL_SUB => simd::sub_row_inplace(&mut indices[start..start + width]),
            PAL_XOR_UP => {
                let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                simd::xor_row(cur, prev);
            }
            _ => {
                let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                simd::add_row(cur, prev);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_rgb_palette(
    kind: u8,
    r: &mut ByteReader<'_>,
    (width, height): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let pixels = width * height;
    match kind {
        KIND_PALETTE_PACKED => {
            let (palette, palette_len) = parse_palette3(r)?;
            let bpp = packed_bpp(palette_len);
            if bpp == 0 {
                if r.remaining() != 0 {
                    return Err(BAD_FILTER);
                }
                return write_palette3_packed_rows(
                    &[],
                    &palette,
                    0,
                    width,
                    height,
                    output,
                    stride,
                    check_row,
                );
            }
            let frame = r.bytes(r.remaining())?;
            let expected = packed_row_bytes(width, bpp) * height;
            let packed = scratch.decompress_exact(frame, expected, shared)?;
            validate_packed_indices(packed, width, bpp, palette_len)?;
            write_palette3_packed_rows(
                packed, &palette, bpp, width, height, output, stride, check_row,
            )
        }
        KIND_PALETTE_ROW_MIX => {
            let (palette, palette_len) = parse_palette3(r)?;
            if palette_len == 1 {
                if r.remaining() != 0 {
                    return Err(BAD_FILTER);
                }
                return write_palette3_packed_rows(
                    &[],
                    &palette,
                    0,
                    width,
                    height,
                    output,
                    stride,
                    check_row,
                );
            }
            let modes_len = row_modes2_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, modes_len + pixels, shared)?;
            let (modes, indices) = data.split_at_mut(modes_len);
            validate_row_modes2(modes, height, true)?;
            reconstruct_palette_row_mix(modes, indices, width, height);
            check_indices(indices, palette_len)?;
            write_palette3_byte_rows(indices, &palette, width, height, output, stride, check_row)
        }
        _ => Err(BAD_FILTER),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_rgba_palette(
    r: &mut ByteReader<'_>,
    (width, height): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let pixels = width * height;

    let (palette, palette_len) = parse_palette4(r)?;
    if palette_len == 1 {
        if r.remaining() != 0 {
            return Err(BAD_FILTER);
        }
        let c = palette[0];
        for y in 0..height {
            check_row()?;
            output[y * stride..][..width * 4]
                .as_chunks_mut::<4>()
                .0
                .fill(c);
        }
        return Ok(());
    }
    let modes_len = row_modes2_bytes(height);
    let frame = r.bytes(r.remaining())?;
    let data = scratch.decompress_exact(frame, modes_len + pixels, shared)?;
    let (modes, indices) = data.split_at_mut(modes_len);
    validate_row_modes2(modes, height, true)?;
    reconstruct_palette_row_mix(modes, indices, width, height);
    check_indices(indices, palette_len)?;
    write_palette4_byte_rows(indices, &palette, width, height, output, stride, check_row)
}
