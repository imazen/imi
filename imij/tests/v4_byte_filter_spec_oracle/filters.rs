//! Independent byte filter inverses and block decoding.

use crate::common::*;

// =========================================================================
// Clean-room MinLZ v1.1 Literal & Classic block decoder (MinLZ SPEC.md)
// =========================================================================

fn decode_minlz_block(src: &[u8], max_cap: usize) -> Result<Vec<u8>, OracleErr> {
    if src.is_empty() {
        return Err(corrupt("MinLZ empty block"));
    }
    if src[0] != 0x00 {
        return Err(corrupt("MinLZ missing 0x00 block prefix"));
    }
    if src.len() == 1 {
        return Ok(Vec::new());
    }
    // Standard Go/MinLZ uvarint (up to 10 bytes)
    let mut r = Cursor::new(&src[1..]);
    let mut v = 0u64;
    let mut s = 0u32;
    let mut done = false;
    for i in 0..10 {
        let b = r.u8()?;
        if i == 9 && b > 1 {
            return Err(corrupt("MinLZ bad varint"));
        }
        v |= u64::from(b & 0x7f) << s;
        if b < 0x80 {
            done = true;
            break;
        }
        s += 7;
    }
    if !done {
        return Err(corrupt("MinLZ truncated varint"));
    }
    if v >= (1 << 24) {
        // External MinLZ v1.1 SIMD block (SPEC_SIMD.md + PivCo Huffman).
        #[cfg(feature = "encode")]
        {
            let mut hook = imij::FastLzPreset::minlz_parity_hook();
            let mut out = Vec::new();
            hook.minlz_decode_block(&mut out, src)
                .map_err(|_| corrupt("MinLZ SIMD block decode failed"))?;
            if out.len() > max_cap {
                return Err(corrupt("MinLZ SIMD decoded > max_cap"));
            }
            return Ok(out);
        }
        #[cfg(not(feature = "encode"))]
        return Err(corrupt(
            "MinLZ SIMD block requires encode hook in test build",
        ));
    }
    let dlen = usize::try_from(v).map_err(|_| corrupt("MinLZ dlen overflow"))?;
    let body = r.rest();
    if body.is_empty() {
        return Err(corrupt("MinLZ empty block body"));
    }
    if dlen == 0 {
        if body.len() > max_cap {
            return Err(corrupt("MinLZ literal > max_cap"));
        }
        return Ok(body.to_vec());
    }
    if dlen > max_cap || dlen < body.len() {
        return Err(corrupt("MinLZ classic dlen out of range"));
    }
    // Clean-room MinLZ v1.1 classic block interpreter (SPEC.md).
    let mut dst = vec![0u8; dlen];
    let mut d = 0usize;
    let mut bi = 0usize;
    let mut offset = 1usize;
    while bi < body.len() {
        let tag = body[bi];
        let length: usize;
        match tag & 3 {
            0 => {
                let x = tag >> 3;
                length = if x < 29 {
                    bi += 1;
                    usize::from(x) + 1
                } else if x == 29 {
                    if bi + 2 > body.len() {
                        return Err(corrupt("MinLZ truncated lit/rep"));
                    }
                    let l = usize::from(body[bi + 1]) + 30;
                    bi += 2;
                    l
                } else if x == 30 {
                    if bi + 3 > body.len() {
                        return Err(corrupt("MinLZ truncated lit/rep 2"));
                    }
                    let l = usize::from(u16::from_le_bytes([body[bi + 1], body[bi + 2]])) + 30;
                    bi += 3;
                    l
                } else {
                    if bi + 4 > body.len() {
                        return Err(corrupt("MinLZ truncated lit/rep 3"));
                    }
                    let l = (usize::from(body[bi + 1])
                        | (usize::from(body[bi + 2]) << 8)
                        | (usize::from(body[bi + 3]) << 16))
                        + 30;
                    bi += 4;
                    l
                };
                if (tag & 4) == 0 {
                    if length > dlen - d || bi + length > body.len() {
                        return Err(corrupt("MinLZ literal OOB"));
                    }
                    dst[d..d + length].copy_from_slice(&body[bi..bi + length]);
                    d += length;
                    bi += length;
                    continue;
                }
            }
            1 => {
                if bi + 2 > body.len() {
                    return Err(corrupt("MinLZ truncated copy1"));
                }
                let lo16 = u16::from_le_bytes([body[bi], body[bi + 1]]);
                let lf = usize::from((body[bi] >> 2) & 15);
                offset = usize::from(lo16 >> 6) + 1;
                bi += 2;
                length = if lf == 15 {
                    if bi >= body.len() {
                        return Err(corrupt("MinLZ truncated copy1 len"));
                    }
                    let l = usize::from(body[bi]) + 18;
                    bi += 1;
                    l
                } else {
                    lf + 4
                };
            }
            2 => {
                if bi + 3 > body.len() {
                    return Err(corrupt("MinLZ truncated copy2"));
                }
                let raw = usize::from(body[bi] >> 2);
                offset = usize::from(u16::from_le_bytes([body[bi + 1], body[bi + 2]])) + 64;
                bi += 3;
                length = if raw <= 60 {
                    raw + 4
                } else if raw == 61 {
                    if bi >= body.len() {
                        return Err(corrupt("MinLZ truncated copy2 len1"));
                    }
                    let l = usize::from(body[bi]) + 64;
                    bi += 1;
                    l
                } else if raw == 62 {
                    if bi + 2 > body.len() {
                        return Err(corrupt("MinLZ truncated copy2 len2"));
                    }
                    let l = usize::from(u16::from_le_bytes([body[bi], body[bi + 1]])) + 64;
                    bi += 2;
                    l
                } else {
                    if bi + 3 > body.len() {
                        return Err(corrupt("MinLZ truncated copy2 len3"));
                    }
                    let l = (usize::from(body[bi])
                        | (usize::from(body[bi + 1]) << 8)
                        | (usize::from(body[bi + 2]) << 16))
                        + 64;
                    bi += 3;
                    l
                };
            }
            _ => {
                if bi + 4 > body.len() {
                    return Err(corrupt("MinLZ truncated copy3"));
                }
                let val = u32::from_le_bytes(body[bi..bi + 4].try_into().unwrap());
                let is_copy3 = (val & 4) != 0;
                let mut lit_len = ((val >> 3) & 3) as usize;
                if !is_copy3 {
                    length = 4 + (((val >> 5) & 7) as usize);
                    offset = ((val >> 8) & 0xffff) as usize + 64;
                    bi += 3;
                    lit_len += 1;
                } else {
                    bi += 4;
                    let lt = (val >> 5) & 63;
                    offset = (val >> 11) as usize + 65_536;
                    length = if lt <= 60 {
                        lt as usize + 4
                    } else if lt == 61 {
                        if bi >= body.len() {
                            return Err(corrupt("MinLZ truncated copy3 len1"));
                        }
                        let l = usize::from(body[bi]) + 64;
                        bi += 1;
                        l
                    } else if lt == 62 {
                        if bi + 2 > body.len() {
                            return Err(corrupt("MinLZ truncated copy3 len2"));
                        }
                        let l = usize::from(u16::from_le_bytes([body[bi], body[bi + 1]])) + 64;
                        bi += 2;
                        l
                    } else {
                        if bi + 3 > body.len() {
                            return Err(corrupt("MinLZ truncated copy3 len3"));
                        }
                        let l = (usize::from(body[bi])
                            | (usize::from(body[bi + 1]) << 8)
                            | (usize::from(body[bi + 2]) << 16))
                            + 64;
                        bi += 3;
                        l
                    };
                }
                if lit_len > 0 {
                    if lit_len > dlen - d || bi + lit_len > body.len() {
                        return Err(corrupt("MinLZ fused lit OOB"));
                    }
                    dst[d..d + lit_len].copy_from_slice(&body[bi..bi + lit_len]);
                    d += lit_len;
                    bi += lit_len;
                }
            }
        }
        if offset == 0 || d < offset || length > dlen - d {
            return Err(corrupt("MinLZ match OOB"));
        }
        for _ in 0..length {
            dst[d] = dst[d - offset];
            d += 1;
        }
    }
    if d != dlen {
        return Err(corrupt("MinLZ output len != dlen"));
    }
    Ok(dst)
}

// =========================================================================
// SPEC_V4.md §12.3: Fast-LZ filter registry & clean-room inverses
// =========================================================================

fn filter_is_inter_only(fid: u8) -> bool {
    matches!(fid, 21..=24)
}

fn filter_admits(fid: u8, ch_code: u8, st_code: u8) -> bool {
    let Ok(ch) = channel_count(ch_code) else {
        return false;
    };
    let Ok(sb) = sample_bytes(st_code) else {
        return false;
    };
    let bpp = ch * sb;
    let ch_all = matches!(ch_code, 1..=10);
    let ch_multi = ch >= 2;
    let s_1b = is_1b_sample(st_code);
    let s_2b = is_2b_sample(st_code);
    let s_narrow = s_1b || s_2b;
    let s_wide = cfg!(feature = "extended") && matches!(st_code, 3..=5 | 8..=10);
    let s_all = s_narrow || s_wide;
    match fid {
        0 | 10 | 11 | 21 => ch_all && s_all,
        1 | 3 => matches!(ch, 1 | 3 | 4) && s_1b,
        2 | 4 => matches!(ch, 1 | 3 | 4) && s_2b,
        5 | 7 | 8 | 15 => ch == 3 && s_1b,
        6 => ch >= 3 && s_1b,
        9 => ch_all && sb > 1 && s_all,
        12 | 13 => cfg!(feature = "extended") && ch_all && s_wide,
        14 | 19 | 22 => matches!(ch, 3 | 4) && s_1b,
        16 => ch_all && s_narrow,
        17 => ch_multi && s_1b,
        18 => ch == 4 && channels_has_alpha(ch_code) && st_code == 0,
        20 | 23 | 24 => ch_all && s_all && (1..=4).contains(&bpp),
        _ => false,
    }
}

fn is_variable(fid: u8) -> bool {
    matches!(fid, 11 | 15 | 18 | 19 | 20 | 23 | 24)
}

fn raw_len_cap(fid: u8, w: usize, h: usize, ch: usize, sb: usize) -> usize {
    let px = w * h * ch * sb;
    let raw = match fid {
        0..=2 | 5 | 9 | 12 | 17 | 21 | 22 => px,
        3 | 4 | 16 => (ch * h).div_ceil(4) + px,
        6..=8 | 10 | 13 | 14 => h.div_ceil(4) + px,
        11 => (ch * sb) * (w * h + 131),
        15 => 1 + 256 * 3 + w * h,
        18 => {
            let rgb_px = w * h * 3;
            let planar = (3 * h).div_ceil(4) + rgb_px;
            let pal = 1 + 256 * 3 + h.div_ceil(4) + w * h;
            let span8 = h.div_ceil(8) + (h * w.div_ceil(8)).div_ceil(4) + rgb_px;
            let smart = 3 * (w * h + 131);
            1 + planar.max(pal).max(span8).max(smart)
        }
        19 => 1 + 256 * ch + h.div_ceil(4) + w * h,
        20 | 23 | 24 => temp_span8_cap(w, h, ch * sb),
        _ => unreachable!(),
    };
    raw.min(MAX_GROUP_RAW)
}

fn unzigzag16(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}
fn unzigzag32(z: u32) -> u32 {
    (z >> 1) ^ 0u32.wrapping_sub(z & 1)
}
fn unzigzag64(z: u64) -> u64 {
    (z >> 1) ^ 0u64.wrapping_sub(z & 1)
}

fn unordered32(v: u32, st: u8) -> u32 {
    match st {
        3 => v,
        4 => v ^ 0x8000_0000,
        5 => {
            if (v & 0x8000_0000) != 0 {
                v ^ 0x8000_0000
            } else {
                !v
            }
        }
        _ => unreachable!(),
    }
}

fn unordered64(v: u64, st: u8) -> u64 {
    match st {
        8 => v,
        9 => v ^ 0x8000_0000_0000_0000,
        10 => {
            if (v & 0x8000_0000_0000_0000) != 0 {
                v ^ 0x8000_0000_0000_0000
            } else {
                !v
            }
        }
        _ => unreachable!(),
    }
}

fn validate_planar_preds(packed: &[u8], planes: usize, h: usize) -> Result<Vec<u8>, OracleErr> {
    let total = planes * h;
    let need = total.div_ceil(4);
    if packed.len() != need || h == 0 {
        return Err(corrupt("planar pred prefix len"));
    }
    let rem = total & 3;
    if rem != 0 && (packed[need - 1] >> (rem * 2)) != 0 {
        return Err(corrupt("planar pred nonzero tail bits"));
    }
    let ids: Vec<u8> = (0..total)
        .map(|i| (packed[i >> 2] >> ((i & 3) * 2)) & 3)
        .collect();
    for p in 0..planes {
        if (ids[p * h] & 2) != 0 {
            return Err(corrupt("planar pred row 0 vertical mode"));
        }
    }
    Ok(ids)
}

fn inverse_filter(
    fid: u8,
    raw: &[u8],
    w: usize,
    h: usize,
    ch_code: u8,
    st_code: u8,
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, OracleErr> {
    if !filter_admits(fid, ch_code, st_code) {
        return Err(corrupt("filter format mismatch"));
    }
    let ch = channel_count(ch_code)?;
    let sb = sample_bytes(st_code)?;
    let n = w * h;
    let px_bytes = n * ch * sb;
    match fid {
        0 => {
            if raw.len() != px_bytes {
                return Err(corrupt("filter 0 RAW len"));
            }
            Ok(raw.to_vec())
        }
        1 => {
            if raw.len() != px_bytes {
                return Err(corrupt("PGD8 len"));
            }
            let sg = ch >= 3;
            let mut prev = vec![vec![0u8; w]; ch];
            let mut out = vec![0u8; px_bytes];
            for y in 0..h {
                for p in 0..ch {
                    for x in 0..w {
                        prev[p][x] = prev[p][x].wrapping_add(raw[p * n + y * w + x]);
                    }
                }
                for (x, px) in out[y * w * ch..(y + 1) * w * ch]
                    .chunks_exact_mut(ch)
                    .enumerate()
                {
                    if sg {
                        let g = prev[0][x];
                        px[0] = prev[1][x].wrapping_add(g);
                        px[1] = g;
                        px[2] = prev[2][x].wrapping_add(g);
                        if ch == 4 {
                            px[3] = prev[3][x];
                        }
                    } else {
                        px[0] = prev[0][x];
                    }
                }
            }
            Ok(out)
        }
        2 => {
            if raw.len() != px_bytes {
                return Err(corrupt("PGD16 len"));
            }
            let sg = ch >= 3;
            let (hi_blk, lo_blk) = raw.split_at(n * ch);
            let mut prev = vec![vec![0u16; w]; ch];
            let mut out = vec![0u8; px_bytes];
            for y in 0..h {
                for p in 0..ch {
                    for x in 0..w {
                        let d = u16::from_be_bytes([
                            hi_blk[p * n + y * w + x],
                            lo_blk[p * n + y * w + x],
                        ]);
                        prev[p][x] = prev[p][x].wrapping_add(d);
                    }
                }
                for (x, px) in out[y * w * ch * 2..(y + 1) * w * ch * 2]
                    .chunks_exact_mut(ch * 2)
                    .enumerate()
                {
                    if sg {
                        let g = prev[0][x];
                        px[0..2].copy_from_slice(&prev[1][x].wrapping_add(g).to_le_bytes());
                        px[2..4].copy_from_slice(&g.to_le_bytes());
                        px[4..6].copy_from_slice(&prev[2][x].wrapping_add(g).to_le_bytes());
                        if ch == 4 {
                            px[6..8].copy_from_slice(&prev[3][x].to_le_bytes());
                        }
                    } else {
                        px[0..2].copy_from_slice(&prev[0][x].to_le_bytes());
                    }
                }
            }
            Ok(out)
        }
        3 | 4 | 16 => {
            let np = (ch * h).div_ceil(4);
            if raw.len() != np + px_bytes {
                return Err(corrupt("planar len mismatch"));
            }
            let ids = validate_planar_preds(&raw[..np], ch, h)?;
            let body = &raw[np..];
            let sg = fid != 16 && ch >= 3;
            let sign_flip = fid == 16 && matches!(st_code, 6 | 7);
            let mut out = vec![0u8; px_bytes];
            if sb == 1 {
                let xm = if sign_flip { 0x80u8 } else { 0u8 };
                let mut prev = vec![vec![0u8; w]; ch];
                for y in 0..h {
                    for p in 0..ch {
                        let m = ids[p * h + y];
                        prev[p] = invert_plane_row_u8(
                            m,
                            &body[p * n + y * w..p * n + (y + 1) * w],
                            &prev[p],
                        );
                    }
                    for (x, px) in out[y * w * ch..(y + 1) * w * ch]
                        .chunks_exact_mut(ch)
                        .enumerate()
                    {
                        if sg {
                            let g = prev[0][x];
                            px[0] = prev[1][x].wrapping_add(g);
                            px[1] = g;
                            px[2] = prev[2][x].wrapping_add(g);
                            if ch == 4 {
                                px[3] = prev[3][x];
                            }
                        } else {
                            for p in 0..ch {
                                px[p] = prev[p][x] ^ xm;
                            }
                        }
                    }
                }
            } else {
                let xm = if sign_flip { 0x8000u16 } else { 0u16 };
                let (hi_blk, lo_blk) = body.split_at(n * ch);
                let mut prev = vec![vec![0u16; w]; ch];
                for y in 0..h {
                    for p in 0..ch {
                        let m = ids[p * h + y];
                        let mut cur = vec![0u16; w];
                        let (mut wv, mut nw) = (0u16, 0u16);
                        for x in 0..w {
                            let z = u16::from_be_bytes([
                                hi_blk[p * n + y * w + x],
                                lo_blk[p * n + y * w + x],
                            ]);
                            let r = unzigzag16(z);
                            let nv = prev[p][x];
                            let pred = match m {
                                0 => 0,
                                1 => wv,
                                2 => nv,
                                3 => wv.wrapping_add(nv).wrapping_sub(nw),
                                _ => unreachable!(),
                            };
                            let v = r.wrapping_add(pred);
                            cur[x] = v;
                            wv = v;
                            nw = nv;
                        }
                        prev[p] = cur;
                    }
                    for (x, px) in out[y * w * ch * 2..(y + 1) * w * ch * 2]
                        .chunks_exact_mut(ch * 2)
                        .enumerate()
                    {
                        if sg {
                            let g = prev[0][x];
                            px[0..2].copy_from_slice(&prev[1][x].wrapping_add(g).to_le_bytes());
                            px[2..4].copy_from_slice(&g.to_le_bytes());
                            px[4..6].copy_from_slice(&prev[2][x].wrapping_add(g).to_le_bytes());
                            if ch == 4 {
                                px[6..8].copy_from_slice(&prev[3][x].to_le_bytes());
                            }
                        } else {
                            for p in 0..ch {
                                px[p * 2..p * 2 + 2]
                                    .copy_from_slice(&(prev[p][x] ^ xm).to_le_bytes());
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
        11 => {
            let n_planes = ch * sb;
            let mut pos = 0usize;
            let mut planes: Vec<Vec<u8>> = Vec::with_capacity(n_planes);
            for p in 0..n_planes {
                let mode = *raw.get(pos).ok_or(corrupt("smart planes truncated mode"))?;
                pos += 1;
                let plane = match mode {
                    0 => {
                        let slice = raw
                            .get(pos..pos + n)
                            .ok_or(corrupt("smart planes truncated raw"))?;
                        pos += n;
                        slice.to_vec()
                    }
                    1 => {
                        let v = *raw
                            .get(pos)
                            .ok_or(corrupt("smart planes truncated const"))?;
                        pos += 1;
                        vec![v; n]
                    }
                    2 => {
                        let src = usize::from(
                            *raw.get(pos).ok_or(corrupt("smart planes truncated copy"))?,
                        );
                        pos += 1;
                        if src >= p {
                            return Err(corrupt("smart planes copy src >= p"));
                        }
                        planes[src].clone()
                    }
                    3 => {
                        let base = *raw.get(pos).ok_or(corrupt("smart planes truncated base"))?;
                        let mask = *raw
                            .get(pos + 1)
                            .ok_or(corrupt("smart planes truncated mask"))?;
                        pos += 2;
                        let bits = mask.count_ones() as usize;
                        if !(1..=7).contains(&bits) || (base & mask) != 0 {
                            return Err(corrupt("smart planes invalid mask"));
                        }
                        let total_bits = n * bits;
                        let packed_len = total_bits.div_ceil(8);
                        let packed = raw
                            .get(pos..pos + packed_len)
                            .ok_or(corrupt("smart planes truncated mask packed"))?;
                        pos += packed_len;
                        let rem = total_bits & 7;
                        if rem != 0 && (packed[packed_len - 1] >> rem) != 0 {
                            return Err(corrupt("smart planes mask nonzero tail bits"));
                        }
                        let mut out_p = Vec::with_capacity(n);
                        let (mut acc, mut avail, mut idx) = (0u16, 0usize, 0usize);
                        let cmask = (1u16 << bits) - 1;
                        for _ in 0..n {
                            if avail < bits {
                                acc |= u16::from(packed[idx]) << avail;
                                idx += 1;
                                avail += 8;
                            }
                            let code = (acc & cmask) as u8;
                            acc >>= bits;
                            avail -= bits;
                            let mut val = base;
                            let mut from = 0u8;
                            for to in 0..8u8 {
                                if (mask & (1u8 << to)) != 0 {
                                    val |= ((code >> from) & 1) << to;
                                    from += 1;
                                }
                            }
                            out_p.push(val);
                        }
                        out_p
                    }
                    4 => {
                        let entries = usize::from(
                            *raw.get(pos)
                                .ok_or(corrupt("smart planes truncated dict len"))?,
                        ) + 1;
                        pos += 1;
                        if !(2..=128).contains(&entries) {
                            return Err(corrupt("smart planes dict entries out of range"));
                        }
                        let vals = raw
                            .get(pos..pos + entries)
                            .ok_or(corrupt("smart planes truncated dict vals"))?;
                        pos += entries;
                        if vals.windows(2).any(|w| w[0] >= w[1]) {
                            return Err(corrupt("smart planes dict vals not strictly ascending"));
                        }
                        let bits = (usize::BITS - (entries - 1).leading_zeros()) as usize;
                        let total_bits = n * bits;
                        let packed_len = total_bits.div_ceil(8);
                        let packed = raw
                            .get(pos..pos + packed_len)
                            .ok_or(corrupt("smart planes truncated dict packed"))?;
                        pos += packed_len;
                        let rem = total_bits & 7;
                        if rem != 0 && (packed[packed_len - 1] >> rem) != 0 {
                            return Err(corrupt("smart planes dict nonzero tail bits"));
                        }
                        let mut out_p = Vec::with_capacity(n);
                        let (mut acc, mut avail, mut idx) = (0u16, 0usize, 0usize);
                        let cmask = (1u16 << bits) - 1;
                        for _ in 0..n {
                            if avail < bits {
                                acc |= u16::from(packed[idx]) << avail;
                                idx += 1;
                                avail += 8;
                            }
                            let code = (acc & cmask) as usize;
                            acc >>= bits;
                            avail -= bits;
                            if code >= entries {
                                return Err(corrupt("smart planes dict code >= entries"));
                            }
                            out_p.push(vals[code]);
                        }
                        out_p
                    }
                    5 => {
                        let slice = raw
                            .get(pos..pos + n)
                            .ok_or(corrupt("smart planes truncated subn"))?;
                        pos += n;
                        let mut out_p = slice.to_vec();
                        for y in 1..h {
                            for x in 0..w {
                                out_p[y * w + x] =
                                    out_p[y * w + x].wrapping_add(out_p[(y - 1) * w + x]);
                            }
                        }
                        out_p
                    }
                    _ => return Err(corrupt("smart planes unknown mode")),
                };
                planes.push(plane);
            }
            if pos != raw.len() {
                return Err(corrupt("smart planes trailing bytes"));
            }
            let mut out = vec![0u8; px_bytes];
            for i in 0..n {
                for p in 0..n_planes {
                    out[i * n_planes + p] = planes[p][i];
                }
            }
            Ok(out)
        }
        12 => {
            if raw.len() != px_bytes {
                return Err(corrupt("ORDERED_WIDE len"));
            }
            let nwords = n * ch;
            let mut out = vec![0u8; px_bytes];
            if sb == 4 {
                let mut col0 = [0u32; 4];
                for y in 0..h {
                    let mut west = [0u32; 4];
                    for x in 0..w {
                        for c in 0..ch {
                            let idx = (y * w + x) * ch + c;
                            let z = u32::from_be_bytes([
                                raw[idx],
                                raw[nwords + idx],
                                raw[2 * nwords + idx],
                                raw[3 * nwords + idx],
                            ]);
                            let pred = if x > 0 {
                                west[c]
                            } else if y > 0 {
                                col0[c]
                            } else {
                                0
                            };
                            let ord = pred.wrapping_add(unzigzag32(z));
                            west[c] = ord;
                            if x == 0 {
                                col0[c] = ord;
                            }
                            out[idx * 4..idx * 4 + 4]
                                .copy_from_slice(&unordered32(ord, st_code).to_le_bytes());
                        }
                    }
                }
            } else {
                let mut col0 = [0u64; 4];
                for y in 0..h {
                    let mut west = [0u64; 4];
                    for x in 0..w {
                        for c in 0..ch {
                            let idx = (y * w + x) * ch + c;
                            let mut zb = [0u8; 8];
                            for k in 0..8 {
                                zb[k] = raw[k * nwords + idx];
                            }
                            let z = u64::from_be_bytes(zb);
                            let pred = if x > 0 {
                                west[c]
                            } else if y > 0 {
                                col0[c]
                            } else {
                                0
                            };
                            let ord = pred.wrapping_add(unzigzag64(z));
                            west[c] = ord;
                            if x == 0 {
                                col0[c] = ord;
                            }
                            out[idx * 8..idx * 8 + 8]
                                .copy_from_slice(&unordered64(ord, st_code).to_le_bytes());
                        }
                    }
                }
            }
            Ok(out)
        }
        13 => {
            let np = h.div_ceil(4);
            if raw.len() != np + px_bytes {
                return Err(corrupt("PLANAR_WIDE len"));
            }
            let modes = validate_planar_preds(&raw[..np], 1, h)?;
            let body = &raw[np..];
            let nwords = n * ch;
            let mut out = vec![0u8; px_bytes];
            if sb == 4 {
                let mut prev = vec![0u32; w * ch];
                for (y, &m) in modes.iter().enumerate() {
                    let mut cur = vec![0u32; w * ch];
                    let (mut west, mut nw) = ([0u32; 4], [0u32; 4]);
                    for x in 0..w {
                        for c in 0..ch {
                            let idx = (y * w + x) * ch + c;
                            let z = u32::from_be_bytes([
                                body[idx],
                                body[nwords + idx],
                                body[2 * nwords + idx],
                                body[3 * nwords + idx],
                            ]);
                            let nv = prev[x * ch + c];
                            let pred = match m {
                                0 => 0,
                                1 => west[c],
                                2 => nv,
                                3 => west[c].wrapping_add(nv).wrapping_sub(nw[c]),
                                _ => unreachable!(),
                            };
                            let ord = pred.wrapping_add(unzigzag32(z));
                            west[c] = ord;
                            nw[c] = nv;
                            cur[x * ch + c] = ord;
                            out[idx * 4..idx * 4 + 4]
                                .copy_from_slice(&unordered32(ord, st_code).to_le_bytes());
                        }
                    }
                    prev = cur;
                }
            } else {
                let mut prev = vec![0u64; w * ch];
                for (y, &m) in modes.iter().enumerate() {
                    let mut cur = vec![0u64; w * ch];
                    let (mut west, mut nw) = ([0u64; 4], [0u64; 4]);
                    for x in 0..w {
                        for c in 0..ch {
                            let idx = (y * w + x) * ch + c;
                            let mut zb = [0u8; 8];
                            for k in 0..8 {
                                zb[k] = body[k * nwords + idx];
                            }
                            let z = u64::from_be_bytes(zb);
                            let nv = prev[x * ch + c];
                            let pred = match m {
                                0 => 0,
                                1 => west[c],
                                2 => nv,
                                3 => west[c].wrapping_add(nv).wrapping_sub(nw[c]),
                                _ => unreachable!(),
                            };
                            let ord = pred.wrapping_add(unzigzag64(z));
                            west[c] = ord;
                            nw[c] = nv;
                            cur[x * ch + c] = ord;
                            out[idx * 8..idx * 8 + 8]
                                .copy_from_slice(&unordered64(ord, st_code).to_le_bytes());
                        }
                    }
                    prev = cur;
                }
            }
            Ok(out)
        }
        14 => {
            let mlen = h.div_ceil(4);
            if raw.len() != mlen + px_bytes {
                return Err(corrupt("ROWMIX_SG len"));
            }
            let modes = parse_m2(&raw[..mlen], h, false)?;
            let body = &raw[mlen..];
            let rb = w * ch;
            let mut prev = vec![0u8; rb];
            let mut out = vec![0u8; px_bytes];
            for y in 0..h {
                prev = invert_packed_row_u8(modes[y], ch, &body[y * rb..(y + 1) * rb], &prev);
                let dst = &mut out[y * rb..(y + 1) * rb];
                for x in 0..w {
                    let (dr, g, db) = (prev[x * ch], prev[x * ch + 1], prev[x * ch + 2]);
                    dst[x * ch] = dr.wrapping_add(g);
                    dst[x * ch + 1] = g;
                    dst[x * ch + 2] = db.wrapping_add(g);
                    if ch == 4 {
                        dst[x * ch + 3] = prev[x * ch + 3];
                    }
                }
            }
            Ok(out)
        }
        15 => {
            let &len0 = raw.first().ok_or(corrupt("filter 15 empty"))?;
            let c = usize::from(len0) + 1;
            let hdr = 1 + c * 3;
            let bpp = packed_bpp(c);
            let expected = hdr + packed_row_bytes(w, bpp) * h;
            if raw.len() != expected {
                return Err(corrupt("filter 15 exact length mismatch"));
            }
            let pal = &raw[1..hdr];
            let mut out = vec![0u8; n * 3];
            if c == 1 {
                for px in out.as_chunks_mut::<3>().0 {
                    px.copy_from_slice(&pal[0..3]);
                }
                return Ok(out);
            }
            let idxs = unpack_palette_indices(&raw[hdr..], w, h, c)?;
            for (i, &idx) in idxs.iter().enumerate() {
                let p = usize::from(idx) * 3;
                out[i * 3..i * 3 + 3].copy_from_slice(&pal[p..p + 3]);
            }
            Ok(out)
        }
        17 => {
            if raw.len() != px_bytes {
                return Err(corrupt("filter 17 len"));
            }
            let mut out = vec![0u8; px_bytes];
            for i in 0..n {
                for p in 0..ch {
                    out[i * ch + p] = raw[p * n + i];
                }
            }
            Ok(out)
        }
        18 => {
            let (&inner_id, inner_raw) = raw.split_first().ok_or(corrupt("filter 18 empty"))?;
            if inner_id == 18 || filter_is_inter_only(inner_id) || !filter_admits(inner_id, 3, 0) {
                return Err(corrupt("filter 18 bad inner_id"));
            }
            let rgb = inverse_filter(inner_id, inner_raw, w, h, 3, 0, None)?;
            let mut out = Vec::with_capacity(n * 4);
            for px in rgb.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            Ok(out)
        }
        19 => {
            let &len0 = raw.first().ok_or(corrupt("filter 19 empty"))?;
            let c = usize::from(len0) + 1;
            let hdr = 1 + c * ch;
            let mut out = vec![0u8; n * ch];
            if c == 1 {
                if raw.len() != hdr {
                    return Err(corrupt("filter 19 C=1 exact length mismatch"));
                }
                let pal0 = &raw[1..hdr];
                for px in out.chunks_exact_mut(ch) {
                    px.copy_from_slice(pal0);
                }
                return Ok(out);
            }
            let expected = hdr + h.div_ceil(4) + n;
            if raw.len() != expected {
                return Err(corrupt("filter 19 exact length mismatch"));
            }
            let pal = &raw[1..hdr];
            let idxs = invert_palette_rowmix(&raw[hdr..], w, h, c)?;
            for (i, &idx) in idxs.iter().enumerate() {
                let p = usize::from(idx) * ch;
                out[i * ch..i * ch + ch].copy_from_slice(&pal[p..p + ch]);
            }
            Ok(out)
        }
        20 => {
            let bpp = ch * sb;
            let rf_len = h.div_ceil(8);
            if raw.len() < rf_len {
                return Err(corrupt("filter 22 short row_flags"));
            }
            let rf = &raw[..rf_len];
            if (rf[0] & 1) != 0 {
                return Err(corrupt("filter 22 row 0 copy bit set"));
            }
            if (h & 7) != 0 && (rf[rf_len - 1] >> (h & 7)) != 0 {
                return Err(corrupt("filter 22 row_flags tail bits nonzero"));
            }
            let copied: usize = rf.iter().map(|b| b.count_ones() as usize).sum();
            let coded_rows = h - copied;
            let sp_cnt = w.div_ceil(8);
            let total_ops = coded_rows * sp_cnt;
            let ops_len = total_ops.div_ceil(4);
            let ops_end = rf_len + ops_len;
            if raw.len() < ops_end {
                return Err(corrupt("filter 22 short ops"));
            }
            let ops = &raw[rf_len..ops_end];
            if (total_ops & 3) != 0 && (ops[ops_len - 1] >> ((total_ops & 3) * 2)) != 0 {
                return Err(corrupt("filter 22 ops tail bits nonzero"));
            }
            let mut solid_cnt = 0usize;
            let mut lit_px = 0usize;
            for row_i in 0..coded_rows {
                for sx in 0..sp_cnt {
                    let oi = row_i * sp_cnt + sx;
                    let code = (ops[oi >> 2] >> ((oi & 3) * 2)) & 3;
                    let sw = 8.min(w - sx * 8);
                    if code == 0 {
                        solid_cnt += 1;
                    } else if code == 3 {
                        lit_px += sw;
                    }
                }
            }
            let solids_bytes = solid_cnt * bpp;
            let lits_bytes = lit_px * bpp;
            if raw.len() != ops_end + solids_bytes + lits_bytes {
                return Err(corrupt("filter 22 exact length mismatch"));
            }
            let solids = &raw[ops_end..ops_end + solids_bytes];
            let lits = &raw[ops_end + solids_bytes..];
            let rb = w * bpp;
            let mut out = vec![0u8; h * rb];
            let (mut oi, mut sp, mut lp) = (0usize, 0usize, 0usize);
            for y in 0..h {
                if ((rf[y >> 3] >> (y & 7)) & 1) != 0 {
                    let prev = out[(y - 1) * rb..y * rb].to_vec();
                    out[y * rb..(y + 1) * rb].copy_from_slice(&prev);
                    continue;
                }
                for sx in 0..sp_cnt {
                    let code = (ops[oi >> 2] >> ((oi & 3) * 2)) & 3;
                    oi += 1;
                    let x = sx * 8;
                    let sw = 8.min(w - x);
                    let dst_start = y * rb + x * bpp;
                    match code {
                        0 => {
                            let px = &solids[sp..sp + bpp];
                            sp += bpp;
                            for k in 0..sw {
                                out[dst_start + k * bpp..dst_start + (k + 1) * bpp]
                                    .copy_from_slice(px);
                            }
                        }
                        1 => {
                            if y == 0 {
                                return Err(corrupt("filter 22 COPY_UP1 on row 0"));
                            }
                            let src_start = (y - 1) * rb + x * bpp;
                            let tmp = out[src_start..src_start + sw * bpp].to_vec();
                            out[dst_start..dst_start + sw * bpp].copy_from_slice(&tmp);
                        }
                        2 => {
                            if sx == 0 {
                                return Err(corrupt("filter 22 COPY_LEFT8 at x == 0"));
                            }
                            let src_start = y * rb + (x - 8) * bpp;
                            let tmp = out[src_start..src_start + sw * bpp].to_vec();
                            out[dst_start..dst_start + sw * bpp].copy_from_slice(&tmp);
                        }
                        _ => {
                            out[dst_start..dst_start + sw * bpp]
                                .copy_from_slice(&lits[lp..lp + sw * bpp]);
                            lp += sw * bpp;
                        }
                    }
                }
            }
            assert_eq!(sp, solids.len());
            assert_eq!(lp, lits.len());
            Ok(out)
        }
        21 => {
            let prev = prev.ok_or(corrupt("filter 21 TempSub requires inter == true"))?;
            decode_temp_sub_inplace(raw, prev, w, h, ch * sb)
        }
        22 => {
            let prev = prev.ok_or(corrupt("filter 22 TempSubSgPlanar requires inter == true"))?;
            decode_temp_sub_sg_planar_inplace(raw, prev, w, h, ch)
        }
        23 | 24 => {
            let prev = prev.ok_or(corrupt("filter 23/24 TempSpan8 requires inter == true"))?;
            decode_temp_span8_inplace(raw, prev, w, h, ch * sb, fid == 24)
        }
        5..=10 => {
            let (prefix, modes) = match fid {
                5 => (0, vec![1; h]),
                9 => (0, vec![0; h]),
                _ => {
                    let l = h.div_ceil(4);
                    (l, parse_m2(raw.get(..l).ok_or(corrupt("M2"))?, h, false)?)
                }
            };
            if raw.len() != prefix + px_bytes {
                return Err(corrupt("wrong row body size"));
            }
            let data = &raw[prefix..];
            let mut out = vec![0; px_bytes];
            let mut prev = vec![0; w * ch * sb];
            for (y, &mode) in modes.iter().enumerate() {
                // Only code 3 changes from Gradient to MED in the edge table.
                let mode = match (fid, mode) {
                    (7 | 8, 3) => 4,
                    _ => mode,
                };
                let dst = &mut out[y * w * ch * sb..][..w * ch * sb];
                if fid == 8 {
                    prev = invert_packed_row_u8(mode, ch, &data[y * w * ch..][..w * ch], &prev);
                    dst.copy_from_slice(&prev);
                    for p in dst.as_chunks_mut::<3>().0 {
                        p[0] = p[0].wrapping_add(p[1]);
                        p[2] = p[2].wrapping_add(p[1]);
                    }
                } else {
                    for pl in 0..ch * sb {
                        let row = &mut prev[pl * w..][..w];
                        let residual = &data[pl * n + y * w..][..w];
                        row.copy_from_slice(&invert_plane_row_u8(mode, residual, row));
                        for (x, &v) in row.iter().enumerate() {
                            dst[x * ch * sb + (pl % ch) * sb + sb - 1 - pl / ch] = v;
                        }
                    }
                    if matches!(fid, 5..=7) {
                        for p in dst.chunks_exact_mut(ch * sb) {
                            let g = p[0];
                            p[0] = p[1].wrapping_add(g);
                            p[1] = g;
                            p[2] = p[2].wrapping_add(g);
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Err(corrupt("unknown filter")),
    }
}

pub(crate) fn decode_group(
    w: usize,
    h: usize,
    ch_code: u8,
    st_code: u8,
    body: &[u8],
    shared: Option<&super::zstd::SharedDict>,
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, OracleErr> {
    let ch = channel_count(ch_code)?;
    let sb = sample_bytes(st_code)?;
    let (&header, payload) = body.split_first().ok_or(corrupt("missing header"))?;
    let filter = header >> 3;
    let codec = header & 7;
    if !group_fits(w, h, ch * sb) {
        return Err(too_large("geometry"));
    }
    if (filter_is_inter_only(filter) && prev.is_none()) || !filter_admits(filter, ch_code, st_code)
    {
        return Err(corrupt("unknown, inter-only, or mismatched filter"));
    }
    let max_cap = raw_len_cap(filter, w, h, ch, sb);
    let raw = if codec == 2 {
        super::zstd::decompress_zstd_bounded(
            payload,
            if is_variable(filter) { 1 } else { max_cap },
            max_cap,
            shared,
        )?
    } else if codec == 4 {
        let exact = usize::try_from(
            misa77::decompressed_size(payload).map_err(|_| corrupt("misa77 bad header"))?,
        )
        .map_err(|_| corrupt("misa77 size overflow"))?;
        if is_variable(filter) {
            if exact > max_cap {
                return Err(corrupt("misa77 variable exact > max_cap"));
            }
        } else if exact != max_cap {
            return Err(corrupt("misa77 fixed exact != max_cap"));
        }
        let mut dec = misa77::Decompressor::new().with_max_output_size(Some(MAX_GROUP_RAW));
        let mut buf = vec![0u8; exact];
        let outcome = dec
            .decompress(payload, &mut buf, misa77::Unstoppable)
            .map_err(|_| corrupt("misa77 decompress failed"))?;
        if outcome.input_consumed != payload.len() || outcome.output_written != exact {
            return Err(corrupt("misa77 trailing bytes or short write"));
        }
        buf
    } else {
        let buf = decode_minlz_block(payload, max_cap)?;
        if !is_variable(filter) && buf.len() != max_cap {
            return Err(corrupt("MinLZ fixed len != max_cap"));
        }
        buf
    };
    inverse_filter(filter, &raw, w, h, ch_code, st_code, prev)
}
