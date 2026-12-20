use super::*;
use simd::{PAL_UP, PAL_XOR_UP, ROW_MED, ROW_SUB};
#[cfg(feature = "encode")]
use simd::{ROW_GRAD, ROW_NONE, ROW_UP, med_u8};

#[cfg(feature = "encode")]
mod formats;
use crate::v4::fast_lz::{
    BYTE_PLANES, MIX_PLANES, PACKED_MED, PACKED_SG_MED, SG_PLANES, SG_PLANES_MED, SG_SUB,
    SG16_PLANES,
};
#[cfg(feature = "encode")]
pub(super) use formats::{build_byte_planes, build_four_planes_rowmix, build_wide16_split};
#[inline]
pub(crate) fn row_modes2_bytes(height: usize) -> usize {
    height.div_ceil(4)
}

#[inline]
pub(crate) fn row_mode2(modes: &[u8], y: usize) -> u8 {
    (modes[y >> 2] >> ((y & 3) * 2)) & 3
}

#[cfg(feature = "encode")]
#[inline]
pub(super) fn set_row_mode2(modes: &mut [u8], y: usize, mode: u8) {
    modes[y >> 2] |= (mode & 3) << ((y & 3) * 2);
}

#[inline]
pub(crate) fn validate_row_modes2(
    modes: &[u8],
    height: usize,
    palette_mode: bool,
) -> Result<(), Error> {
    if modes.is_empty() {
        return Err(BAD_FILTER);
    }
    let m0 = row_mode2(modes, 0);
    if palette_mode {
        // Row 0 cannot use vertical modes (PAL_XOR_UP = 1 or PAL_UP = 3).
        if m0 == PAL_XOR_UP || m0 == PAL_UP {
            return Err(BAD_FILTER);
        }
    } else {
        // Both predictor tables require a previous row for codes 2 and 3.
        if m0 > ROW_SUB {
            return Err(BAD_FILTER);
        }
    }
    let rem = height & 3;
    if rem != 0 {
        let unused = !((1u8 << (rem * 2)) - 1);
        if (modes[modes.len() - 1] & unused) != 0 {
            return Err(BAD_FILTER);
        }
    }
    Ok(())
}

#[cfg(feature = "encode")]
#[inline]
pub(super) fn residual_cost(row: &[u8]) -> u64 {
    let Some((&first, rest)) = row.split_first() else {
        return 0;
    };
    let mut prev = first;
    let mut cost = u64::from(first.cast_signed().unsigned_abs());
    for &b in rest {
        cost += u64::from(b.cast_signed().unsigned_abs());
        if b != prev {
            cost += 3;
            prev = b;
        }
    }
    cost
}

#[cfg(feature = "encode")]
pub(super) fn split_sg_planes(pixels: &[u32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = pixels.len();
    let mut g = Vec::with_capacity(n);
    let mut dr = Vec::with_capacity(n);
    let mut db = Vec::with_capacity(n);
    for &p in pixels {
        let [rv, gv, bv, _] = p.to_le_bytes();
        g.push(gv);
        dr.push(rv.wrapping_sub(gv));
        db.push(bv.wrapping_sub(gv));
    }
    (g, dr, db)
}

#[cfg(feature = "encode")]
pub(super) fn build_three_planes_sub(
    kind: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let n = width * height;
    let mut body = vec![0u8; n * 3];
    let (o0, rest) = body.split_at_mut(n);
    let (o1, o2) = rest.split_at_mut(n);
    for (src, dst) in [(p0, o0), (p1, o1), (p2, o2)] {
        for (sr, dr) in src.chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
            let mut prev = 0u8;
            for (&s, d) in sr.iter().zip(dr.iter_mut()) {
                *d = s.wrapping_sub(prev);
                prev = s;
            }
        }
    }
    Candidate { filter: kind, body }
}

#[cfg(feature = "encode")]
fn filter_row_plane(mode: u8, cur: &[u8], prev: Option<&[u8]>, dst: &mut [u8]) {
    match mode {
        ROW_NONE => dst.copy_from_slice(cur),
        ROW_SUB => {
            let mut p = 0u8;
            for (&s, d) in cur.iter().zip(dst.iter_mut()) {
                *d = s.wrapping_sub(p);
                p = s;
            }
        }
        ROW_UP => {
            let prev = prev.unwrap();
            for ((&s, &pr), d) in cur.iter().zip(prev).zip(dst.iter_mut()) {
                *d = s.wrapping_sub(pr);
            }
        }
        ROW_GRAD => {
            let prev = prev.unwrap();
            let mut prev_u = 0u8;
            for ((&s, &pr), d) in cur.iter().zip(prev).zip(dst.iter_mut()) {
                let u = s.wrapping_sub(pr);
                *d = u.wrapping_sub(prev_u);
                prev_u = u;
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
pub(super) fn build_three_planes_rowmix(
    filter: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let modes_len = row_modes2_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; modes_len + n * 3];
    let (modes, payload) = body.split_at_mut(modes_len);

    let mut sub0 = vec![0u8; width];
    let mut sub1 = vec![0u8; width];
    let mut sub2 = vec![0u8; width];
    let mut up0 = vec![0u8; width];
    let mut up1 = vec![0u8; width];
    let mut up2 = vec![0u8; width];
    let mut grd0 = vec![0u8; width];
    let mut grd1 = vec![0u8; width];
    let mut grd2 = vec![0u8; width];

    for y in 0..height {
        let cur = y * width;
        let r0 = &p0[cur..cur + width];
        let r1 = &p1[cur..cur + width];
        let r2 = &p2[cur..cur + width];
        filter_row_plane(ROW_SUB, r0, None, &mut sub0);
        filter_row_plane(ROW_SUB, r1, None, &mut sub1);
        filter_row_plane(ROW_SUB, r2, None, &mut sub2);

        let c_none = residual_cost(r0) + residual_cost(r1) + residual_cost(r2);
        let c_sub = residual_cost(&sub0) + residual_cost(&sub1) + residual_cost(&sub2);
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);

        if y > 0 {
            let prev = cur - width;
            let pr0 = &p0[prev..prev + width];
            let pr1 = &p1[prev..prev + width];
            let pr2 = &p2[prev..prev + width];
            filter_row_plane(ROW_UP, r0, Some(pr0), &mut up0);
            filter_row_plane(ROW_UP, r1, Some(pr1), &mut up1);
            filter_row_plane(ROW_UP, r2, Some(pr2), &mut up2);
            let c_up = residual_cost(&up0) + residual_cost(&up1) + residual_cost(&up2);
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            filter_row_plane(ROW_GRAD, r0, Some(pr0), &mut grd0);
            filter_row_plane(ROW_GRAD, r1, Some(pr1), &mut grd1);
            filter_row_plane(ROW_GRAD, r2, Some(pr2), &mut grd2);
            let c_grd = residual_cost(&grd0) + residual_cost(&grd1) + residual_cost(&grd2);
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        let (b0, b1, b2): (&[u8], &[u8], &[u8]) = match best_mode {
            ROW_NONE => (r0, r1, r2),
            ROW_SUB => (&sub0, &sub1, &sub2),
            ROW_UP => (&up0, &up1, &up2),
            _ => (&grd0, &grd1, &grd2),
        };
        payload[cur..cur + width].copy_from_slice(b0);
        payload[n + cur..n + cur + width].copy_from_slice(b1);
        payload[2 * n + cur..2 * n + cur + width].copy_from_slice(b2);
    }

    Candidate { filter, body }
}

#[cfg(feature = "encode")]
pub(super) fn build_packed_rgb_none(
    pixels: &[u32],
    width: usize,
    height: usize,
    sg: bool,
) -> Candidate {
    let modes_len = row_modes2_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; modes_len + n * 3];
    let dst = &mut body[modes_len..];
    if sg {
        for (chunk, &p) in dst.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
            let [r, g, b, _] = p.to_le_bytes();
            *chunk = [r.wrapping_sub(g), g, b.wrapping_sub(g)];
        }
    } else {
        for (chunk, &p) in dst.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
            let [r, g, b, _] = p.to_le_bytes();
            *chunk = [r, g, b];
        }
    }
    Candidate {
        filter: FILTER_ROWMIX + u8::from(sg),
        body,
    }
}

#[cfg(feature = "encode")]
pub(super) fn build_packed_rgb_up(
    pixels: &[u32],
    width: usize,
    height: usize,
    sg: bool,
) -> Candidate {
    let modes_len = row_modes2_bytes(height);
    let row_bytes = width * 3;
    let mut body = vec![0u8; modes_len + row_bytes * height];
    let (modes, payload) = body.split_at_mut(modes_len);
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    for y in 0..height {
        let src = &pixels[y * width..(y + 1) * width];
        if sg {
            for (chunk, &p) in cur.as_chunks_mut::<3>().0.iter_mut().zip(src) {
                let [r, g, b, _] = p.to_le_bytes();
                *chunk = [r.wrapping_sub(g), g, b.wrapping_sub(g)];
            }
        } else {
            for (chunk, &p) in cur.as_chunks_mut::<3>().0.iter_mut().zip(src) {
                let [r, g, b, _] = p.to_le_bytes();
                *chunk = [r, g, b];
            }
        }
        let dst = &mut payload[y * row_bytes..(y + 1) * row_bytes];
        if y == 0 {
            set_row_mode2(modes, 0, ROW_NONE);
            dst.copy_from_slice(&cur);
        } else {
            set_row_mode2(modes, y, ROW_UP);
            for ((d, &c), &p) in dst.iter_mut().zip(&cur).zip(&prev) {
                *d = c.wrapping_sub(p);
            }
        }
        core::mem::swap(&mut prev, &mut cur);
    }
    Candidate {
        filter: FILTER_ROWMIX + u8::from(sg),
        body,
    }
}

/// Rowwise packed-byte row-mix filter body (`2-bit row modes · filtered rows`).
/// Reuses `out` so caller-side fast-LZ encoding does not allocate per group.
#[cfg(feature = "encode")]
pub(crate) fn write_packed_bytes_rowmix_body(
    packed: &[u8],
    width: usize,
    height: usize,
    bpp: usize,
    out_vec: &mut Vec<u8>,
) -> Result<(), Error> {
    let row_bytes = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let modes_len = row_modes2_bytes(height);
    let total = height
        .checked_mul(row_bytes)
        .and_then(|n| modes_len.checked_add(n))
        .ok_or(Error::TooLarge)?;
    out_vec.clear();
    if out_vec.capacity() < total {
        *out_vec = Vec::new();
        out_vec
            .try_reserve_exact(total)
            .map_err(|_| Error::TooLarge)?;
    }
    out_vec.resize(total, 0);
    let (modes, out) = out_vec.split_at_mut(modes_len);

    let mut sub_row = Vec::new();
    sub_row
        .try_reserve_exact(row_bytes)
        .map_err(|_| Error::TooLarge)?;
    sub_row.resize(row_bytes, 0);
    let mut up_row = Vec::new();
    up_row
        .try_reserve_exact(row_bytes)
        .map_err(|_| Error::TooLarge)?;
    up_row.resize(row_bytes, 0);
    let mut grd_row = Vec::new();
    grd_row
        .try_reserve_exact(row_bytes)
        .map_err(|_| Error::TooLarge)?;
    grd_row.resize(row_bytes, 0);

    for y in 0..height {
        let off = y * row_bytes;
        let cur = &packed[off..off + row_bytes];
        for i in 0..row_bytes {
            let left = if i >= bpp { cur[i - bpp] } else { 0 };
            sub_row[i] = cur[i].wrapping_sub(left);
        }
        let c_none = residual_cost(cur);
        let c_sub = residual_cost(&sub_row);
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let prev = &packed[off - row_bytes..off];
            for i in 0..row_bytes {
                up_row[i] = cur[i].wrapping_sub(prev[i]);
            }
            let c_up = residual_cost(&up_row);
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            for i in 0..row_bytes {
                let left_u = if i >= bpp { up_row[i - bpp] } else { 0 };
                grd_row[i] = up_row[i].wrapping_sub(left_u);
            }
            let c_grd = residual_cost(&grd_row);
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        let chosen = match best_mode {
            ROW_NONE => cur,
            ROW_SUB => &sub_row,
            ROW_UP => &up_row,
            _ => &grd_row,
        };
        out[off..off + row_bytes].copy_from_slice(chosen);
    }
    Ok(())
}

#[cfg(feature = "encode")]
pub(super) fn build_gray8_rowmix(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Candidate {
    let modes_len = row_modes2_bytes(height);
    let mut body = vec![0u8; modes_len + width * height];
    let (modes, out) = body.split_at_mut(modes_len);
    let mut sub_row = vec![0u8; width];
    let mut up_row = vec![0u8; width];
    let mut grd_row = vec![0u8; width];

    for y in 0..height {
        let cur = &pixels[y * stride..][..width];
        filter_row_plane(ROW_SUB, cur, None, &mut sub_row);
        let c_none = residual_cost(cur);
        let c_sub = residual_cost(&sub_row);
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let prev = &pixels[(y - 1) * stride..][..width];
            filter_row_plane(ROW_UP, cur, Some(prev), &mut up_row);
            let c_up = residual_cost(&up_row);
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            filter_row_plane(ROW_GRAD, cur, Some(prev), &mut grd_row);
            let c_grd = residual_cost(&grd_row);
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        let chosen = match best_mode {
            ROW_NONE => cur,
            ROW_SUB => &sub_row,
            ROW_UP => &up_row,
            _ => &grd_row,
        };
        out[y * width..(y + 1) * width].copy_from_slice(chosen);
    }
    Candidate {
        filter: MIX_PLANES,
        body,
    }
}

/// Score all three lanes together. Planar rows restart both prediction and
/// the residual cost at each plane boundary. Packed rows step by one pixel.
#[cfg(feature = "encode")]
fn write_med_rows<const ID: u8>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let planar = ID == SG_PLANES_MED;
    let row = width.checked_mul(3).ok_or(Error::TooLarge)?;
    let span = if planar { width } else { row };
    let step = if planar { 1 } else { 3 };
    let prefix = row_modes2_bytes(height);
    let len = row
        .checked_mul(height)
        .and_then(|n| n.checked_add(prefix))
        .ok_or(Error::TooLarge)?;
    registry::ensure_zeroed(out, len, 0)?;
    let (modes, data) = out.split_at_mut(prefix);
    let mut scratch = Vec::new();
    registry::ensure_zeroed(&mut scratch, row.checked_mul(3).ok_or(Error::TooLarge)?, 0)?;
    let (mut prev, rest) = scratch.split_at_mut(row);
    let (mut cur, trial) = rest.split_at_mut(row);
    for y in 0..height {
        check_cancel(pulse)?;
        let src = &pixels[y * stride..][..row];
        if planar {
            for (x, &[r, g, b]) in src.as_chunks::<3>().0.iter().enumerate() {
                cur[x] = g;
                cur[width + x] = r.wrapping_sub(g);
                cur[2 * width + x] = b.wrapping_sub(g);
            }
        } else if ID == PACKED_SG_MED {
            for (&[r, g, b], px) in src
                .as_chunks::<3>()
                .0
                .iter()
                .zip(cur.as_chunks_mut::<3>().0)
            {
                *px = [r.wrapping_sub(g), g, b.wrapping_sub(g)];
            }
        } else {
            cur.copy_from_slice(src);
        }

        let mut best = (u64::MAX, ROW_NONE);
        let last = if y == 0 { ROW_SUB } else { ROW_MED };
        for mode in ROW_NONE..=last {
            let mut cost = 0;
            for ((lane, above), dst) in cur
                .chunks_exact(span)
                .zip(prev.chunks_exact(span))
                .zip(trial.chunks_exact_mut(span))
            {
                for i in 0..span {
                    let w = if i < step { 0 } else { lane[i - step] };
                    let nw = if i < step { 0 } else { above[i - step] };
                    let pred = match mode {
                        ROW_NONE => 0,
                        ROW_SUB => w,
                        ROW_UP => above[i],
                        _ => med_u8(w, above[i], nw),
                    };
                    dst[i] = lane[i].wrapping_sub(pred);
                }
                cost += residual_cost(dst);
            }
            if cost < best.0 {
                best = (cost, mode);
                for (plane, bytes) in data
                    .chunks_exact_mut(span * height)
                    .zip(trial.chunks_exact(span))
                {
                    plane[y * span..][..span].copy_from_slice(bytes);
                }
            }
        }
        set_row_mode2(modes, y, best.1);
        core::mem::swap(&mut cur, &mut prev);
    }
    Ok(())
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward<const ID: u8>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let ch = channels.count();
    let candidate = match ID {
        SG_PLANES_MED | PACKED_MED | PACKED_SG_MED => {
            return write_med_rows::<ID>(pixels, stride, width, height, out, pulse);
        }
        SG16_PLANES => build_wide16_split(pixels, width, height, stride, ch, true),
        MIX_PLANES if ch == 1 && sample.bytes() == 1 => {
            build_gray8_rowmix(pixels, width, height, stride)
        }
        MIX_PLANES if sample.bytes() == 2 => {
            build_wide16_split(pixels, width, height, stride, ch, false)
        }
        BYTE_PLANES | MIX_PLANES => {
            build_byte_planes::<ID>(pixels, width, height, stride, channels, sample, pulse)?
        }
        _ => {
            let mut words = Vec::new();
            words
                .try_reserve_exact(width * height)
                .map_err(|_| Error::TooLarge)?;
            for y in 0..height {
                check_cancel(pulse)?;
                for px in pixels[y * stride..][..width * ch].chunks_exact(ch) {
                    words.push(u32::from_le_bytes([
                        px[0],
                        px[1],
                        px[2],
                        *px.get(3).unwrap_or(&0),
                    ]));
                }
            }
            let (g, r, b) = split_sg_planes(&words);
            match ID {
                SG_SUB => build_three_planes_sub(ID, &g, &r, &b, width, height),
                SG_PLANES if ch == 4 => {
                    let a: Vec<u8> = words.iter().map(|p| p.to_le_bytes()[3]).collect();
                    build_four_planes_rowmix(ID, &g, &r, &b, &a, width, height)
                }
                _ => build_three_planes_rowmix(ID, &g, &r, &b, width, height),
            }
        }
    };
    *out = candidate.body;
    Ok(())
}

/// Shared packed RGB row-predictor reconstruction used by both the MED pair
/// (filters 8/9) and the Gradient row-mix pair (filters 15/16).
#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_packed_rows(
    data: &[u8],
    width: usize,
    height: usize,
    bpp: usize,
    sg: bool,
    med: bool,
    output: &mut [u8],
    stride: usize,
    scratch: &mut registry::FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
    bad_filter: Error,
) -> Result<(), Error> {
    let row_bytes = width * bpp;
    let modes_len = row_modes2_bytes(height);
    if data.len() != modes_len + row_bytes * height {
        return Err(bad_filter);
    }
    let (modes, payload) = data.split_at(modes_len);
    validate_row_modes2(modes, height, false).map_err(|_| bad_filter)?;
    registry::ensure_zeroed(&mut scratch.prev8, row_bytes, 0)?;
    let ring = &mut scratch.prev8[..];
    for y in 0..height {
        check_row()?;
        let base = y * row_bytes;
        let mode = row_mode2(modes, y);
        let src = &payload[base..base + row_bytes];
        let dst = &mut output[y * stride..][..row_bytes];
        if med && mode == ROW_MED {
            simd::packed_med_rgb(sg, src, ring, dst);
        } else {
            simd::packed_rowmix_row(mode, bpp, sg, src, ring, dst);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse<const ID: u8>(
    data: &[u8],
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut registry::FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let nch = channels.count();
    let sb = sample.bytes();
    let bpp = nch * sb;
    let pixels = width * height;
    let row_bytes = width * bpp;
    if matches!(ID, PACKED_MED | PACKED_SG_MED) {
        return inverse_packed_rows(
            data,
            width,
            height,
            bpp,
            ID == PACKED_SG_MED,
            true,
            output,
            stride,
            scratch,
            check_row,
            BAD_FILTER,
        );
    }
    if ID == BYTE_PLANES {
        for y in 0..height {
            check_row()?;
            let off = y * width;
            let dst = &mut output[y * stride..][..row_bytes];
            if simd::merge_words(&data[off..], width, pixels, nch, sb, false, dst) {
                continue;
            }
            for lane in 0..sb {
                let mem_byte = if cfg!(target_endian = "big") {
                    lane
                } else {
                    sb - 1 - lane
                };
                for c in 0..nch {
                    let pl = lane * nch + c;
                    let src = &data[pl * pixels + off..][..width];
                    let byte_off = c * sb + mem_byte;
                    for (x, &v) in src.iter().enumerate() {
                        dst[x * bpp + byte_off] = v;
                    }
                }
            }
        }

        return Ok(());
    }
    registry::ensure_zeroed(&mut scratch.prev8, row_bytes, 0)?;
    let ring = &mut scratch.prev8[..];
    let modes_len = if ID == SG_SUB {
        0
    } else {
        row_modes2_bytes(height)
    };
    let (modes, planes) = data.split_at(modes_len);
    if ID != SG_SUB {
        validate_row_modes2(modes, height, false)?;
    }
    match ID {
        SG_SUB | SG_PLANES | SG_PLANES_MED if nch == 3 => {
            let (p0, rest) = planes.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = if ID == SG_SUB {
                    ROW_SUB
                } else {
                    row_mode2(modes, y)
                };
                let dst = &mut output[y * stride..][..row_bytes];
                let (a, b, c) = (
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                );
                if ID == SG_PLANES_MED {
                    simd::med_3plane(mode, a, b, c, prev0, prev1, prev2, dst);
                } else {
                    simd::rowmix_3plane(
                        mode,
                        true,
                        ID != SG_SUB,
                        a,
                        b,
                        c,
                        prev0,
                        prev1,
                        prev2,
                        dst,
                    );
                }
            }
            Ok(())
        }
        SG_PLANES => {
            let sg = true;
            let (p0, r1) = planes.split_at(pixels);
            let (p1, r2) = r1.split_at(pixels);
            let (p2, p3) = r2.split_at(pixels);
            let (prev0, rr1) = ring.split_at_mut(width);
            let (prev1, rr2) = rr1.split_at_mut(width);
            let (prev2, prev3) = rr2.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = row_mode2(modes, y);
                simd::rowmix_4plane_sg(
                    mode,
                    sg,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    &p3[start..start + width],
                    prev0,
                    prev1,
                    prev2,
                    prev3,
                    &mut output[y * stride..][..width * 4],
                );
            }
            Ok(())
        }

        MIX_PLANES if bpp == 1 => {
            for y in 0..height {
                check_row()?;
                let mode = row_mode2(modes, y);
                simd::rowmix_1plane(
                    mode,
                    &planes[y * width..][..width],
                    ring,
                    &mut output[y * stride..][..width],
                );
            }
            Ok(())
        }

        SG16_PLANES | MIX_PLANES => {
            let payload = planes;
            let mut empty = [];
            for y in 0..height {
                check_row()?;
                let mode = row_mode2(modes, y);
                let off = y * width;
                for pl in 0..bpp {
                    let src = &payload[pl * pixels + off..][..width];
                    let prev = &mut ring[pl * width..][..width];
                    simd::rowmix_1plane(mode, src, prev, &mut empty);
                }
                let dst = &mut output[y * stride..][..row_bytes];
                if simd::merge_words(ring, width, width, nch, sb, ID == SG16_PLANES, dst) {
                    continue;
                }
                if ID == SG16_PLANES {
                    let nplanes = bpp;
                    let lo_base = nch * width;
                    for x in 0..width {
                        let g = u16::from_le_bytes([ring[lo_base + x], ring[x]]);
                        let dr = u16::from_le_bytes([ring[lo_base + width + x], ring[width + x]]);
                        let db = u16::from_le_bytes([
                            ring[lo_base + 2 * width + x],
                            ring[2 * width + x],
                        ]);
                        let r = dr.wrapping_add(g).to_ne_bytes();
                        let gb = g.to_ne_bytes();
                        let b = db.wrapping_add(g).to_ne_bytes();
                        let p = x * nplanes;
                        dst[p] = r[0];
                        dst[p + 1] = r[1];
                        dst[p + 2] = gb[0];
                        dst[p + 3] = gb[1];
                        dst[p + 4] = b[0];
                        dst[p + 5] = b[1];
                        if nch == 4 {
                            let a = u16::from_be_bytes([
                                ring[3 * width + x],
                                ring[lo_base + 3 * width + x],
                            ]);
                            dst[p + 6..p + 8].copy_from_slice(&a.to_ne_bytes());
                        }
                    }
                } else {
                    for lane in 0..sb {
                        let mem_byte = if cfg!(target_endian = "big") {
                            lane
                        } else {
                            sb - 1 - lane
                        };
                        for c in 0..nch {
                            let pl = lane * nch + c;
                            let src = &ring[pl * width..][..width];
                            let byte_off = c * sb + mem_byte;
                            for (x, &v) in src.iter().enumerate() {
                                dst[x * bpp + byte_off] = v;
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Err(BAD_FILTER),
    }
}
