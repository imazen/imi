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
        filter: if sg16 { SG16_PLANES } else { MIX_PLANES },
        body,
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(in crate::v4::zstd_filter) fn build_four_planes_rowmix(
    filter: u8,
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
    Candidate { filter, body }
}
#[cfg(feature = "encode")]
pub(in crate::v4::zstd_filter) fn build_byte_planes<const ID: u8>(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<Candidate, Error> {
    let nch = channels.count();
    let sb = sample.bytes();
    let bpp = nch * sb;
    let row_bytes = width * bpp;
    let n = width * height;
    let total = n * bpp;

    let mut byte_planes = Vec::new();
    byte_planes
        .try_reserve_exact(total)
        .map_err(|_| Error::TooLarge)?;
    byte_planes.resize(total, 0);

    for y in 0..height {
        check_cancel(pulse)?;
        let row = &pixels[y * stride..][..row_bytes];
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

    if ID == BYTE_PLANES {
        return Ok(Candidate {
            filter: ID,
            body: byte_planes,
        });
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

    Ok(Candidate {
        filter: ID,
        body: rowmix_body,
    })
}
