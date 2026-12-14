//! Tag 1 (Zstd filter groups) clean-room decoder (SPEC_V4.md §12.2).

use crate::common::*;

// =========================================================================
// SPEC_V4.md §12.2.2 & §12.2.3: SharedZstdContext & single-segment frame
// =========================================================================

pub(crate) struct SharedDict {
    dict_bytes: Vec<u8>,
    dict_id: u32,
}

pub(crate) fn parse_shared_zstd_context(blob: &[u8]) -> Result<SharedDict, OracleErr> {
    let mut r = Cursor::new(blob);
    let flags = r.u8()?;
    if flags != 0x01 {
        return Err(corrupt("SharedZstdContext flags != 0x01"));
    }
    let dict_len = r.uvar_usize()?;
    if !(8..=MAX_SHARED_DICT).contains(&dict_len) {
        return Err(corrupt("SharedZstdContext dict_len out of range"));
    }
    let dict = r.bytes(dict_len)?;
    if r.remaining() != 0 {
        return Err(corrupt("SharedZstdContext trailing bytes"));
    }
    if dict[..4] != [0x37, 0xa4, 0x30, 0xec] {
        return Err(corrupt("SharedZstdContext bad RFC 8878 magic"));
    }
    // Validate RFC 8878 §5 formatted dictionary eagerly at setup.
    zenzstd::Decompressor::new()
        .with_dictionary_bytes(dict)
        .map_err(|_| corrupt("SharedZstdContext invalid RFC 8878 dictionary"))?;
    let dict_id = u32::from_le_bytes(dict[4..8].try_into().unwrap());
    if dict_id == 0 {
        return Err(corrupt("SharedZstdContext Dictionary_ID == 0"));
    }
    Ok(SharedDict {
        dict_bytes: dict.to_vec(),
        dict_id,
    })
}

fn decompress_zstd_single_segment(
    frame: &[u8],
    expected: usize,
    shared: Option<&SharedDict>,
) -> Result<Vec<u8>, OracleErr> {
    decompress_zstd_bounded(frame, expected, expected, shared)
}

fn decompress_zstd_bounded(
    frame: &[u8],
    lower: usize,
    upper: usize,
    shared: Option<&SharedDict>,
) -> Result<Vec<u8>, OracleErr> {
    let mut r = Cursor::new(frame);
    let magic = r.bytes(4)?;
    if magic != [0x28, 0xb5, 0x2f, 0xfd] {
        return Err(corrupt("bad Zstd magic"));
    }
    let d = r.u8()?;
    if (d & 0x3c) != 0x20 {
        return Err(corrupt("Zstd frame header descriptor violates §12.2.3"));
    }
    let did_flag = d & 3;
    let did_len = match did_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let mut frame_dict_id = 0u32;
    for (i, &b) in r.bytes(did_len)?.iter().enumerate() {
        frame_dict_id |= u32::from(b) << (8 * i);
    }
    if did_flag != 0 {
        if frame_dict_id == 0 {
            return Err(corrupt("Zstd dict_id_flag != 0 with dict_id == 0"));
        }
        let ctx = shared.ok_or(corrupt("Zstd dict_id_flag != 0 without SharedZstdContext"))?;
        if frame_dict_id != ctx.dict_id {
            return Err(corrupt("Zstd dict_id mismatch"));
        }
    }
    let fcs: u64 = match d >> 6 {
        0 => u64::from(r.u8()?),
        1 => u64::from(u16::from_le_bytes(r.bytes(2)?.try_into().unwrap())) + 256,
        2 => u64::from(u32::from_le_bytes(r.bytes(4)?.try_into().unwrap())),
        _ => u64::from_le_bytes(r.bytes(8)?.try_into().unwrap()),
    };
    if fcs < lower as u64 || fcs > upper as u64 || fcs > MAX_GROUP_RAW as u64 {
        return Err(corrupt("Zstd Frame_Content_Size mismatch"));
    }
    let expected = fcs as usize;
    if frame.len() > expected + expected / 256 + 96 {
        return Err(corrupt("Zstd frame exceeds envelope cap"));
    }
    let max_blk = expected.min(MAX_ZSTD_BLOCK);
    loop {
        let hdr_b = r.bytes(3)?;
        let v = u32::from_le_bytes([hdr_b[0], hdr_b[1], hdr_b[2], 0]);
        let last = (v & 1) != 0;
        let btype = (v >> 1) & 3;
        let span = (v >> 3) as usize;
        if span > max_blk || btype == 3 {
            return Err(corrupt("Zstd bad block header"));
        }
        r.bytes(if btype == 1 { 1 } else { span })?;
        if last {
            break;
        }
    }
    if r.remaining() != 0 {
        return Err(corrupt("Zstd trailing bytes after last block"));
    }

    let mut dec = if did_flag != 0 {
        let ctx = shared.unwrap();
        zenzstd::Decompressor::new()
            .with_dictionary_bytes(&ctx.dict_bytes)
            .map_err(|_| corrupt("Zstd dict load failed"))?
    } else {
        zenzstd::Decompressor::new()
    };
    let mut out = vec![0u8; expected];
    let res = dec
        .decompress(frame, &mut out, zenzstd::Unstoppable)
        .map_err(|_| corrupt("Zstd decompression failed"))?;
    if res.input_consumed() != frame.len() || res.output_written() != expected {
        return Err(corrupt("Zstd consumed/written mismatch"));
    }
    Ok(out)
}

// =========================================================================
// SPEC_V4.md §12.2.5: Tag 1 Zstd filter group decoder (kinds 0..=10)
// =========================================================================

fn decode_t1_rgb8(
    kind: u8,
    r: &mut Cursor<'_>,
    w: usize,
    h: usize,
    shared: Option<&SharedDict>,
) -> Result<Vec<u8>, OracleErr> {
    let n = w * h;
    let mut out = vec![0u8; n * 3];
    match kind {
        0 => {
            let data = decompress_zstd_single_segment(r.rest(), 3 * n, shared)?;
            for i in 0..n {
                out[i * 3] = data[i];
                out[i * 3 + 1] = data[n + i];
                out[i * 3 + 2] = data[2 * n + i];
            }
            Ok(out)
        }
        1 => {
            let c = usize::from(r.u8()?) + 1;
            let pal = r.bytes(c * 3)?;
            if c == 1 {
                if r.remaining() != 0 {
                    return Err(corrupt("Tag 1 kind 1 C=1 trailing bytes"));
                }
                for px in out.as_chunks_mut::<3>().0 {
                    px.copy_from_slice(&pal[0..3]);
                }
                return Ok(out);
            }
            let bpp = packed_bpp(c);
            let expected = packed_row_bytes(w, bpp) * h;
            let packed = decompress_zstd_single_segment(r.rest(), expected, shared)?;
            let idxs = unpack_palette_indices(&packed, w, h, c)?;
            for (i, &idx) in idxs.iter().enumerate() {
                let p = usize::from(idx) * 3;
                out[i * 3..i * 3 + 3].copy_from_slice(&pal[p..p + 3]);
            }
            Ok(out)
        }
        2 => {
            let c = usize::from(r.u8()?) + 1;
            let pal = r.bytes(c * 3)?;
            if c == 1 {
                if r.remaining() != 0 {
                    return Err(corrupt("Tag 1 kind 2 C=1 trailing bytes"));
                }
                for px in out.as_chunks_mut::<3>().0 {
                    px.copy_from_slice(&pal[0..3]);
                }
                return Ok(out);
            }
            let data = decompress_zstd_single_segment(r.rest(), h.div_ceil(4) + n, shared)?;
            let idxs = invert_palette_rowmix(&data, w, h, c)?;
            for (i, &idx) in idxs.iter().enumerate() {
                let p = usize::from(idx) * 3;
                out[i * 3..i * 3 + 3].copy_from_slice(&pal[p..p + 3]);
            }
            Ok(out)
        }
        3 => {
            let data = decompress_zstd_single_segment(r.rest(), 3 * n, shared)?;
            let zeros = vec![0u8; w];
            for y in 0..h {
                let g = invert_plane_row_u8(1, &data[y * w..(y + 1) * w], &zeros);
                let dr = invert_plane_row_u8(1, &data[n + y * w..n + (y + 1) * w], &zeros);
                let db = invert_plane_row_u8(1, &data[2 * n + y * w..2 * n + (y + 1) * w], &zeros);
                for x in 0..w {
                    let o = (y * w + x) * 3;
                    out[o] = dr[x].wrapping_add(g[x]);
                    out[o + 1] = g[x];
                    out[o + 2] = db[x].wrapping_add(g[x]);
                }
            }
            Ok(out)
        }
        4 | 6 => {
            let is_m4 = kind == 6;
            let mlen = if is_m4 { h.div_ceil(2) } else { h.div_ceil(4) };
            let data = decompress_zstd_single_segment(r.rest(), mlen + 3 * n, shared)?;
            let modes = if is_m4 {
                parse_m4(&data[..mlen], h)?
            } else {
                parse_m2(&data[..mlen], h, false)?
            };
            let pl = &data[mlen..];
            let (mut pg, mut pdr, mut pdb) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
            for y in 0..h {
                let m = modes[y];
                pg = invert_plane_row_u8(m, &pl[y * w..(y + 1) * w], &pg);
                pdr = invert_plane_row_u8(m, &pl[n + y * w..n + (y + 1) * w], &pdr);
                pdb = invert_plane_row_u8(m, &pl[2 * n + y * w..2 * n + (y + 1) * w], &pdb);
                for x in 0..w {
                    let o = (y * w + x) * 3;
                    out[o] = pdr[x].wrapping_add(pg[x]);
                    out[o + 1] = pg[x];
                    out[o + 2] = pdb[x].wrapping_add(pg[x]);
                }
            }
            Ok(out)
        }
        5 | 7 => {
            let flags = r.u8()?;
            if flags > 1 {
                return Err(corrupt("Tag 1 PackedRowMix invalid flags"));
            }
            let sg = flags == 1;
            let is_m4 = kind == 7;
            let mlen = if is_m4 { h.div_ceil(2) } else { h.div_ceil(4) };
            let data = decompress_zstd_single_segment(r.rest(), mlen + 3 * n, shared)?;
            let modes = if is_m4 {
                parse_m4(&data[..mlen], h)?
            } else {
                parse_m2(&data[..mlen], h, false)?
            };
            let body = &data[mlen..];
            let rb = w * 3;
            let mut prev = vec![0u8; rb];
            for y in 0..h {
                prev = invert_packed_row_u8(modes[y], 3, &body[y * rb..(y + 1) * rb], &prev);
                let dst = &mut out[y * rb..(y + 1) * rb];
                if sg {
                    for x in 0..w {
                        let (dr, g, db) = (prev[x * 3], prev[x * 3 + 1], prev[x * 3 + 2]);
                        dst[x * 3] = dr.wrapping_add(g);
                        dst[x * 3 + 1] = g;
                        dst[x * 3 + 2] = db.wrapping_add(g);
                    }
                } else {
                    dst.copy_from_slice(&prev);
                }
            }
            Ok(out)
        }
        _ => Err(corrupt("Tag 1 invalid RGB8 kind")),
    }
}

pub(crate) fn decode_t1_group(
    w: usize,
    h: usize,
    ch_code: u8,
    st_code: u8,
    body: &[u8],
    shared: Option<&SharedDict>,
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, OracleErr> {
    let ch = channel_count(ch_code)?;
    let sb = sample_bytes(st_code)?;
    let bpp = ch * sb;
    if !t1_group_fits(w, h, bpp) {
        return Err(too_large("Tag 1 group_fits exceeded"));
    }
    let mut r = Cursor::new(body);
    let kind = r.u8()?;
    let n = w * h;
    match kind {
        11 => {
            let prev = prev.ok_or(corrupt("Tag 1 kind 11 TempSub requires inter == true"))?;
            if !t1_supports_format(ch_code, st_code) {
                return Err(corrupt("Tag 1 kind 11 unsupported format"));
            }
            let data = decompress_zstd_single_segment(r.rest(), n * bpp, shared)?;
            return decode_temp_sub_inplace(&data, prev, w, h, bpp);
        }
        12 => {
            let prev = prev.ok_or(corrupt(
                "Tag 1 kind 12 TempSubSgPlanar requires inter == true",
            ))?;
            if !matches!(ch, 3 | 4) || !is_1b_sample(st_code) {
                return Err(corrupt("Tag 1 kind 12 requires 3/4-ch 1-byte format"));
            }
            let data = decompress_zstd_single_segment(r.rest(), n * ch, shared)?;
            return decode_temp_sub_sg_planar_inplace(&data, prev, w, h, ch);
        }
        13 | 14 => {
            let prev = prev.ok_or(corrupt("Tag 1 TempSpan8 requires inter == true"))?;
            if !t1_supports_format(ch_code, st_code) || !(1..=4).contains(&bpp) {
                return Err(corrupt("Tag 1 TempSpan8 requires bpp in 1..=4"));
            }
            let use_delta = kind == 14;
            let lower = h.div_ceil(8);
            let upper = temp_span8_cap(w, h, bpp).min(MAX_GROUP_RAW);
            let data = decompress_zstd_bounded(r.rest(), lower, upper, shared)?;
            return decode_temp_span8_inplace(&data, prev, w, h, bpp, use_delta);
        }
        15 => {
            if !t1_supports_format(ch_code, st_code) {
                return Err(corrupt("Tag 1 kind 15 unsupported format"));
            }
            let flags = r.u8()?;
            match flags {
                0 => {
                    return decompress_zstd_single_segment(r.rest(), n * bpp, shared);
                }
                1 => {
                    let data = decompress_zstd_single_segment(r.rest(), n * bpp, shared)?;
                    let mut out = vec![0u8; n * bpp];
                    for y in 0..h {
                        for x in 0..w {
                            let idx = y * w + x;
                            for lane in 0..sb {
                                let mem_byte = if cfg!(target_endian = "big") {
                                    lane
                                } else {
                                    sb - 1 - lane
                                };
                                for c in 0..ch {
                                    let pl = lane * ch + c;
                                    out[idx * bpp + c * sb + mem_byte] = data[pl * n + idx];
                                }
                            }
                        }
                    }
                    return Ok(out);
                }
                2 => {
                    let mlen = h.div_ceil(4);
                    let data = decompress_zstd_single_segment(r.rest(), mlen + n * bpp, shared)?;
                    let modes = parse_m2(&data[..mlen], h, false)?;
                    let pl_data = &data[mlen..];
                    let mut prev_rows = vec![vec![0u8; w]; bpp];
                    let mut out = vec![0u8; n * bpp];
                    for y in 0..h {
                        let m = modes[y];
                        for (pl, prev_row) in prev_rows.iter_mut().enumerate() {
                            *prev_row = invert_plane_row_u8(
                                m,
                                &pl_data[pl * n + y * w..pl * n + (y + 1) * w],
                                prev_row,
                            );
                        }
                        let row_out = &mut out[y * w * bpp..(y + 1) * w * bpp];
                        for (x, px_out) in row_out.chunks_exact_mut(bpp).enumerate() {
                            for lane in 0..sb {
                                let mem_byte = if cfg!(target_endian = "big") {
                                    lane
                                } else {
                                    sb - 1 - lane
                                };
                                for c in 0..ch {
                                    let pl = lane * ch + c;
                                    px_out[c * sb + mem_byte] = prev_rows[pl][x];
                                }
                            }
                        }
                    }
                    return Ok(out);
                }
                _ => return Err(corrupt("Tag 1 kind 15 invalid flags")),
            }
        }
        _ => {}
    }
    if ch == 3 && is_1b_sample(st_code) {
        decode_t1_rgb8(kind, &mut r, w, h, shared)
    } else if ch == 1 && is_1b_sample(st_code) {
        if kind != 8 {
            return Err(corrupt("Tag 1 1-ch 1-byte requires kind 8"));
        }
        match r.u8()? {
            0 => decompress_zstd_single_segment(r.rest(), n, shared),
            1 => {
                let mlen = h.div_ceil(4);
                let data = decompress_zstd_single_segment(r.rest(), mlen + n, shared)?;
                let modes = parse_m2(&data[..mlen], h, false)?;
                let body = &data[mlen..];
                let mut prev = vec![0u8; w];
                let mut out = vec![0u8; n];
                for y in 0..h {
                    prev = invert_plane_row_u8(modes[y], &body[y * w..(y + 1) * w], &prev);
                    out[y * w..(y + 1) * w].copy_from_slice(&prev);
                }
                Ok(out)
            }
            _ => Err(corrupt("Tag 1 Gray8 invalid subkind")),
        }
    } else if ch == 4 && is_1b_sample(st_code) {
        if kind != 9 {
            return Err(corrupt("Tag 1 4-ch 1-byte requires kind 9"));
        }
        match r.u8()? {
            0 => {
                if !channels_has_alpha(ch_code) || st_code != 0 {
                    return Err(corrupt("Tag 1 OpaqueRgb requires 4-ch alpha U8"));
                }
                let rgb_kind = r.u8()?;
                let rgb = decode_t1_rgb8(rgb_kind, &mut r, w, h, shared)?;
                let mut out = Vec::with_capacity(n * 4);
                for px in rgb.as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                Ok(out)
            }
            1 => {
                let c = usize::from(r.u8()?) + 1;
                let pal = r.bytes(c * 4)?;
                let mut out = vec![0u8; n * 4];
                if c == 1 {
                    if r.remaining() != 0 {
                        return Err(corrupt("Tag 1 RGBA8 palette C=1 trailing bytes"));
                    }
                    for px in out.as_chunks_mut::<4>().0 {
                        px.copy_from_slice(&pal[0..4]);
                    }
                    return Ok(out);
                }
                let data = decompress_zstd_single_segment(r.rest(), h.div_ceil(4) + n, shared)?;
                let idxs = invert_palette_rowmix(&data, w, h, c)?;
                for (i, &idx) in idxs.iter().enumerate() {
                    let p = usize::from(idx) * 4;
                    out[i * 4..i * 4 + 4].copy_from_slice(&pal[p..p + 4]);
                }
                Ok(out)
            }
            2 => {
                let flags = r.u8()?;
                if flags > 1 {
                    return Err(corrupt("Tag 1 RGBA8 4-plane invalid flags"));
                }
                let sg = flags == 1;
                let mlen = h.div_ceil(4);
                let data = decompress_zstd_single_segment(r.rest(), mlen + 4 * n, shared)?;
                let modes = parse_m2(&data[..mlen], h, false)?;
                let pl = &data[mlen..];
                let mut prev = [vec![0u8; w], vec![0u8; w], vec![0u8; w], vec![0u8; w]];
                let mut out = vec![0u8; n * 4];
                for y in 0..h {
                    let m = modes[y];
                    for p in 0..4 {
                        prev[p] = invert_plane_row_u8(
                            m,
                            &pl[p * n + y * w..p * n + (y + 1) * w],
                            &prev[p],
                        );
                    }
                    for (x, px) in out[y * w * 4..(y + 1) * w * 4]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        if sg {
                            let g = prev[0][x];
                            px[0] = prev[1][x].wrapping_add(g);
                            px[1] = g;
                            px[2] = prev[2][x].wrapping_add(g);
                            px[3] = prev[3][x];
                        } else {
                            px[0] = prev[0][x];
                            px[1] = prev[1][x];
                            px[2] = prev[2][x];
                            px[3] = prev[3][x];
                        }
                    }
                }
                Ok(out)
            }
            3 => {
                let flags = r.u8()?;
                if flags > 1 {
                    return Err(corrupt("Tag 1 RGBA8 packed invalid flags"));
                }
                let sg = flags == 1;
                let mlen = h.div_ceil(4);
                let data = decompress_zstd_single_segment(r.rest(), mlen + 4 * n, shared)?;
                let modes = parse_m2(&data[..mlen], h, false)?;
                let body = &data[mlen..];
                let rb = w * 4;
                let mut prev = vec![0u8; rb];
                let mut out = vec![0u8; n * 4];
                for y in 0..h {
                    prev = invert_packed_row_u8(modes[y], 4, &body[y * rb..(y + 1) * rb], &prev);
                    let dst = &mut out[y * rb..(y + 1) * rb];
                    if sg {
                        for x in 0..w {
                            let (dr, g, db, a) = (
                                prev[x * 4],
                                prev[x * 4 + 1],
                                prev[x * 4 + 2],
                                prev[x * 4 + 3],
                            );
                            dst[x * 4] = dr.wrapping_add(g);
                            dst[x * 4 + 1] = g;
                            dst[x * 4 + 2] = db.wrapping_add(g);
                            dst[x * 4 + 3] = a;
                        }
                    } else {
                        dst.copy_from_slice(&prev);
                    }
                }
                Ok(out)
            }
            _ => Err(corrupt("Tag 1 RGBA8 invalid subkind")),
        }
    } else if is_2b_sample(st_code) {
        if kind != 10 {
            return Err(corrupt("Tag 1 16-bit requires kind 10"));
        }
        let flags = r.u8()?;
        if flags > 1 || (flags == 1 && ch < 3) {
            return Err(corrupt("Tag 1 Wide16Split invalid flags"));
        }
        let sg16 = flags == 1;
        let nplanes = ch * 2;
        let mlen = h.div_ceil(4);
        let data = decompress_zstd_single_segment(r.rest(), mlen + nplanes * n, shared)?;
        let modes = parse_m2(&data[..mlen], h, false)?;
        let pl = &data[mlen..];
        let mut prev = vec![vec![0u8; w]; nplanes];
        let mut out = vec![0u8; n * ch * 2];
        for y in 0..h {
            let m = modes[y];
            for p in 0..nplanes {
                prev[p] = invert_plane_row_u8(m, &pl[p * n + y * w..p * n + (y + 1) * w], &prev[p]);
            }
            for (x, px) in out[y * w * ch * 2..(y + 1) * w * ch * 2]
                .chunks_exact_mut(ch * 2)
                .enumerate()
            {
                if sg16 {
                    let g = u16::from_be_bytes([prev[0][x], prev[ch][x]]);
                    let dr = u16::from_be_bytes([prev[1][x], prev[ch + 1][x]]);
                    let db = u16::from_be_bytes([prev[2][x], prev[ch + 2][x]]);
                    px[0..2].copy_from_slice(&dr.wrapping_add(g).to_le_bytes());
                    px[2..4].copy_from_slice(&g.to_le_bytes());
                    px[4..6].copy_from_slice(&db.wrapping_add(g).to_le_bytes());
                    if ch == 4 {
                        let a = u16::from_be_bytes([prev[3][x], prev[ch + 3][x]]);
                        px[6..8].copy_from_slice(&a.to_le_bytes());
                    }
                } else {
                    for c in 0..ch {
                        let word = u16::from_be_bytes([prev[c][x], prev[ch + c][x]]);
                        px[c * 2..c * 2 + 2].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
        Ok(out)
    } else {
        Err(corrupt("Tag 1 unsupported format"))
    }
}
