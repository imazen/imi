use super::*;

#[cfg(feature = "encode")]
pub(in crate::v4::zstd_filter) fn build_wide16_split(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    channels: usize,
    sg16: bool,
) -> Candidate {
    let n = width * height;
    let nplanes = channels * 2;
    let mut planes = vec![vec![0u8; n]; nplanes];
    let row_bytes = width * channels * 2;
    for y in 0..height {
        let row = &pixels[y * stride..][..row_bytes];
        let base = y * width;
        for x in 0..width {
            let p = x * channels * 2;
            if sg16 && channels >= 3 {
                let r = u16::from_ne_bytes([row[p], row[p + 1]]);
                let g = u16::from_ne_bytes([row[p + 2], row[p + 3]]);
                let b = u16::from_ne_bytes([row[p + 4], row[p + 5]]);
                let dr = r.wrapping_sub(g);
                let db = b.wrapping_sub(g);
                // Store [G, dR, dB, (A)] grouped by byte significance:
                // all MSB planes first, then all LSB planes.
                let [gl, gh] = g.to_le_bytes();
                let [rl, rh] = dr.to_le_bytes();
                let [bl, bh] = db.to_le_bytes();
                planes[0][base + x] = gh;
                planes[1][base + x] = rh;
                planes[2][base + x] = bh;
                planes[channels][base + x] = gl;
                planes[channels + 1][base + x] = rl;
                planes[channels + 2][base + x] = bl;
                if channels == 4 {
                    let [hi, lo] = u16::from_ne_bytes([row[p + 6], row[p + 7]]).to_be_bytes();
                    planes[3][base + x] = hi;
                    planes[7][base + x] = lo;
                }
            } else {
                for c in 0..channels {
                    let i = p + c * 2;
                    let [hi, lo] = u16::from_ne_bytes([row[i], row[i + 1]]).to_be_bytes();
                    planes[c][base + x] = hi;
                    planes[channels + c][base + x] = lo;
                }
            }
        }
    }

    let modes_len = row_modes2_bytes(height);
    let mut body = vec![0u8; modes_len + nplanes * n];
    let (modes, out) = body.split_at_mut(modes_len);
    let mut sub_tmp = vec![vec![0u8; width]; nplanes];
    let mut up_tmp = vec![vec![0u8; width]; nplanes];
    let mut grd_tmp = vec![vec![0u8; width]; nplanes];

    for y in 0..height {
        let off = y * width;
        let mut c_none = 0u64;
        let mut c_sub = 0u64;
        for pl in 0..nplanes {
            let cur = &planes[pl][off..off + width];
            filter_row_plane(ROW_SUB, cur, None, &mut sub_tmp[pl]);
            c_none += residual_cost(cur);
            c_sub += residual_cost(&sub_tmp[pl]);
        }
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let mut c_up = 0u64;
            let mut c_grd = 0u64;
            for pl in 0..nplanes {
                let cur = &planes[pl][off..off + width];
                let prev = &planes[pl][off - width..off];
                filter_row_plane(ROW_UP, cur, Some(prev), &mut up_tmp[pl]);
                filter_row_plane(ROW_GRAD, cur, Some(prev), &mut grd_tmp[pl]);
                c_up += residual_cost(&up_tmp[pl]);
                c_grd += residual_cost(&grd_tmp[pl]);
            }
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        for pl in 0..nplanes {
            let chosen = match best_mode {
                ROW_NONE => &planes[pl][off..off + width],
                ROW_SUB => &sub_tmp[pl],
                ROW_UP => &up_tmp[pl],
                _ => &grd_tmp[pl],
            };
            out[pl * n + off..pl * n + off + width].copy_from_slice(chosen);
        }
    }

    Candidate {
        header: vec![KIND_WIDE16_SPLIT, u8::from(sg16)],
        body,
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(in crate::v4::zstd_filter) fn build_four_planes_rowmix(
    header: Vec<u8>,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let modes_len = row_modes2_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; modes_len + n * 4];
    let (modes, out) = body.split_at_mut(modes_len);
    let planes = [p0, p1, p2, p3];
    let mut sub = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut up = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut grd = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];

    for y in 0..height {
        let cur = y * width;
        let mut c_none = 0u64;
        let mut c_sub = 0u64;
        for pl in 0..4 {
            let r = &planes[pl][cur..cur + width];
            filter_row_plane(ROW_SUB, r, None, &mut sub[pl]);
            c_none += residual_cost(r);
            c_sub += residual_cost(&sub[pl]);
        }
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let mut c_up = 0u64;
            let mut c_grd = 0u64;
            for pl in 0..4 {
                let r = &planes[pl][cur..cur + width];
                let pr = &planes[pl][cur - width..cur];
                filter_row_plane(ROW_UP, r, Some(pr), &mut up[pl]);
                filter_row_plane(ROW_GRAD, r, Some(pr), &mut grd[pl]);
                c_up += residual_cost(&up[pl]);
                c_grd += residual_cost(&grd[pl]);
            }
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        for pl in 0..4 {
            let chosen = match best_mode {
                ROW_NONE => &planes[pl][cur..cur + width],
                ROW_SUB => &sub[pl],
                ROW_UP => &up[pl],
                _ => &grd[pl],
            };
            out[pl * n + cur..pl * n + cur + width].copy_from_slice(chosen);
        }
    }
    Candidate { header, body }
}
#[cfg(feature = "encode")]
pub(in crate::v4::zstd_filter) fn build_generic_split_candidates(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<Vec<Candidate>, Error> {
    let nch = channels.count();
    let sb = sample.bytes();
    let bpp = nch * sb;
    let row_bytes = width * bpp;
    let n = width * height;
    let total = n * bpp;

    let mut raw = Vec::new();
    raw.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    let mut byte_planes = Vec::new();
    byte_planes
        .try_reserve_exact(total)
        .map_err(|_| Error::TooLarge)?;
    byte_planes.resize(total, 0);

    for y in 0..height {
        check_cancel(pulse)?;
        let row = &pixels[y * stride..][..row_bytes];
        raw.extend_from_slice(row);
        let off = y * width;
        for lane in 0..sb {
            let mem_byte = if cfg!(target_endian = "big") {
                lane
            } else {
                sb - 1 - lane
            };
            for c in 0..nch {
                let pl = lane * nch + c;
                let dst = &mut byte_planes[pl * n + off..pl * n + off + width];
                let byte_off = c * sb + mem_byte;
                for (x, d) in dst.iter_mut().enumerate() {
                    *d = row[x * bpp + byte_off];
                }
            }
        }
    }

    let modes_len = row_modes2_bytes(height);
    let mut rowmix_body = Vec::new();
    rowmix_body
        .try_reserve_exact(modes_len + total)
        .map_err(|_| Error::TooLarge)?;
    rowmix_body.resize(modes_len + total, 0);
    let (modes, out) = rowmix_body.split_at_mut(modes_len);
    let mut sub_tmp = vec![vec![0u8; width]; bpp];
    let mut up_tmp = vec![vec![0u8; width]; bpp];
    let mut grd_tmp = vec![vec![0u8; width]; bpp];

    for y in 0..height {
        check_cancel(pulse)?;
        let off = y * width;
        let mut c_none = 0u64;
        let mut c_sub = 0u64;
        for pl in 0..bpp {
            let cur = &byte_planes[pl * n + off..pl * n + off + width];
            filter_row_plane(ROW_SUB, cur, None, &mut sub_tmp[pl]);
            c_none += residual_cost(cur);
            c_sub += residual_cost(&sub_tmp[pl]);
        }
        let mut best_mode = if c_sub < c_none { ROW_SUB } else { ROW_NONE };
        let mut best_cost = c_none.min(c_sub);
        if y > 0 {
            let mut c_up = 0u64;
            let mut c_grd = 0u64;
            for pl in 0..bpp {
                let cur = &byte_planes[pl * n + off..pl * n + off + width];
                let prev = &byte_planes[pl * n + off - width..pl * n + off];
                filter_row_plane(ROW_UP, cur, Some(prev), &mut up_tmp[pl]);
                filter_row_plane(ROW_GRAD, cur, Some(prev), &mut grd_tmp[pl]);
                c_up += residual_cost(&up_tmp[pl]);
                c_grd += residual_cost(&grd_tmp[pl]);
            }
            if c_up < best_cost {
                best_cost = c_up;
                best_mode = ROW_UP;
            }
            if c_grd < best_cost {
                best_mode = ROW_GRAD;
            }
        }
        set_row_mode2(modes, y, best_mode);
        for pl in 0..bpp {
            let chosen = match best_mode {
                ROW_NONE => &byte_planes[pl * n + off..pl * n + off + width],
                ROW_SUB => &sub_tmp[pl],
                ROW_UP => &up_tmp[pl],
                _ => &grd_tmp[pl],
            };
            out[pl * n + off..pl * n + off + width].copy_from_slice(chosen);
        }
    }

    Ok(vec![
        Candidate {
            header: vec![KIND_GENERIC_SPLIT, GENERIC_RAW],
            body: raw,
        },
        Candidate {
            header: vec![KIND_GENERIC_SPLIT, GENERIC_BYTE_PLANES],
            body: byte_planes,
        },
        Candidate {
            header: vec![KIND_GENERIC_SPLIT, GENERIC_BYTE_PLANES_ROWMIX],
            body: rowmix_body,
        },
    ])
}

#[allow(clippy::too_many_arguments)]
pub(in crate::v4::zstd_filter) fn decode_generic_split(
    (width, height): (usize, usize),
    channels: Channels,
    sample: SampleType,
    r: &mut ByteReader<'_>,
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let flags = r.u8()?;
    let nch = channels.count();
    let sb = sample.bytes();
    let bpp = nch * sb;
    let pixels = width * height;
    let row_bytes = width * bpp;
    match flags {
        GENERIC_RAW => {
            let expected = pixels.checked_mul(bpp).ok_or(Error::TooLarge)?;
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, expected, shared)?;
            for y in 0..height {
                check_row()?;
                output[y * stride..][..row_bytes]
                    .copy_from_slice(&data[y * row_bytes..][..row_bytes]);
            }
            Ok(())
        }
        GENERIC_BYTE_PLANES => {
            let expected = pixels.checked_mul(bpp).ok_or(Error::TooLarge)?;
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, expected, shared)?;
            for y in 0..height {
                check_row()?;
                let off = y * width;
                let dst = &mut output[y * stride..][..row_bytes];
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
            Ok(())
        }
        GENERIC_BYTE_PLANES_ROWMIX => {
            let modes_len = row_modes2_bytes(height);
            let expected = modes_len
                .checked_add(pixels.checked_mul(bpp).ok_or(Error::TooLarge)?)
                .ok_or(Error::TooLarge)?;
            let frame = r.bytes(r.remaining())?;
            let (data, ring) =
                scratch.decompress_exact_with_ring(frame, expected, row_bytes, shared)?;
            let (modes, payload) = data.split_at(modes_len);
            validate_row_modes2(modes, height, false)?;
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
            Ok(())
        }
        _ => Err(BAD_FILTER),
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::v4::zstd_filter) fn decode_other(
    (width, height): (usize, usize),
    channels: Channels,
    sample: SampleType,
    kind: u8,
    r: &mut ByteReader<'_>,
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let pixels = width * height;
    let nch = channels.count();
    if nch == 1 && is_1b_sample(sample) && kind == KIND_GRAY8 {
        match r.u8()? {
            GRAY_SUB_RAW => {
                let frame = r.bytes(r.remaining())?;
                let data = scratch.decompress_exact(frame, pixels, shared)?;
                for y in 0..height {
                    check_row()?;
                    output[y * stride..][..width].copy_from_slice(&data[y * width..][..width]);
                }
                Ok(())
            }
            GRAY_SUB_ROWMIX => {
                let modes_len = row_modes2_bytes(height);
                let frame = r.bytes(r.remaining())?;
                let (data, ring) =
                    scratch.decompress_exact_with_ring(frame, modes_len + pixels, width, shared)?;
                let (modes, payload) = data.split_at(modes_len);
                validate_row_modes2(modes, height, false)?;
                for y in 0..height {
                    check_row()?;
                    let mode = row_mode2(modes, y);
                    simd::rowmix_1plane(
                        mode,
                        &payload[y * width..][..width],
                        ring,
                        &mut output[y * stride..][..width],
                    );
                }
                Ok(())
            }
            _ => Err(BAD_FILTER),
        }
    } else if nch == 4 && is_1b_sample(sample) {
        if kind != KIND_RGBA8 {
            return Err(BAD_FILTER);
        }
        let subkind = r.u8()?;
        match subkind {
            RGBA_SUB_OPAQUE_RGB => {
                if !channels.has_alpha() || sample != SampleType::U8 {
                    return Err(BAD_FILTER);
                }
                let rgb_kind = r.u8()?;
                decode_rgb8_body(
                    rgb_kind,
                    r,
                    (width, height),
                    output,
                    stride,
                    scratch,
                    shared,
                    check_row,
                )?;
                for y in 0..height {
                    simd::expand_rgb_to_rgba255_inplace(
                        &mut output[y * stride..][..width * 4],
                        width,
                    );
                }
                Ok(())
            }
            RGBA_SUB_PALETTE => palette::decode_rgba_palette(
                r,
                (width, height),
                output,
                stride,
                scratch,
                shared,
                check_row,
            ),
            RGBA_SUB_4PLANE_ROWMIX => {
                let flags = r.u8()?;
                if flags & !1 != 0 {
                    return Err(BAD_FILTER);
                }
                let sg = flags & 1 != 0;
                let modes_len = row_modes2_bytes(height);
                let frame = r.bytes(r.remaining())?;
                let (data, ring) = scratch.decompress_exact_with_ring(
                    frame,
                    modes_len + pixels * 4,
                    width * 4,
                    shared,
                )?;
                let (modes, planes) = data.split_at(modes_len);
                validate_row_modes2(modes, height, false)?;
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
            RGBA_SUB_PACKED_ROWMIX => {
                let flags = r.u8()?;
                if flags & !1 != 0 {
                    return Err(BAD_FILTER);
                }
                let sg = flags & 1 != 0;
                let out_row_bytes = width * 4;
                let modes_len = row_modes2_bytes(height);
                let frame = r.bytes(r.remaining())?;
                let (data, ring) = scratch.decompress_exact_with_ring(
                    frame,
                    modes_len + pixels * 4,
                    out_row_bytes,
                    shared,
                )?;
                let (modes, payload) = data.split_at(modes_len);
                validate_row_modes2(modes, height, false)?;
                for y in 0..height {
                    check_row()?;
                    let base = y * out_row_bytes;
                    let mode = row_mode2(modes, y);
                    simd::packed_rowmix_row(
                        mode,
                        4,
                        sg,
                        &payload[base..base + out_row_bytes],
                        ring,
                        &mut output[y * stride..][..out_row_bytes],
                    );
                }
                Ok(())
            }
            _ => Err(BAD_FILTER),
        }
    } else if is_2b_sample(sample) {
        if kind != KIND_WIDE16_SPLIT {
            return Err(BAD_FILTER);
        }
        let flags = r.u8()?;
        if flags & !1 != 0 || (flags & 1 != 0 && nch < 3) {
            return Err(BAD_FILTER);
        }
        let sg16 = flags & 1 != 0;
        let nplanes = nch * 2;
        let modes_len = row_modes2_bytes(height);
        let frame = r.bytes(r.remaining())?;
        let (data, ring) = scratch.decompress_exact_with_ring(
            frame,
            modes_len + pixels * nplanes,
            width * nplanes,
            shared,
        )?;
        let (modes, payload) = data.split_at(modes_len);
        validate_row_modes2(modes, height, false)?;
        let row_bytes = width * nplanes;
        let mut empty = [];
        for y in 0..height {
            check_row()?;
            let mode = row_mode2(modes, y);
            let off = y * width;
            for pl in 0..nplanes {
                let src = &payload[pl * pixels + off..][..width];
                let prev = &mut ring[pl * width..][..width];
                simd::rowmix_1plane(mode, src, prev, &mut empty);
            }
            let dst = &mut output[y * stride..][..row_bytes];
            let lo_base = nch * width;
            if sg16 {
                for x in 0..width {
                    let g = u16::from_le_bytes([ring[lo_base + x], ring[x]]);
                    let dr = u16::from_le_bytes([ring[lo_base + width + x], ring[width + x]]);
                    let db =
                        u16::from_le_bytes([ring[lo_base + 2 * width + x], ring[2 * width + x]]);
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
                for x in 0..width {
                    let p = x * nplanes;
                    for c in 0..nch {
                        let word = u16::from_be_bytes([
                            ring[c * width + x],
                            ring[lo_base + c * width + x],
                        ]);
                        let i = p + c * 2;
                        dst[i..i + 2].copy_from_slice(&word.to_ne_bytes());
                    }
                }
            }
        }
        Ok(())
    } else {
        Err(BAD_FILTER)
    }
}
