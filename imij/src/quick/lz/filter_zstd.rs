//! Direct reversible RGB8 filters over single-segment Zstd group frames.
//!
//! Shares the private V4 LZ-Zstd lab head bit with `MODE = 3` (`lz.rs`), using
//! group mode byte `FILTER_MODE = 4` so existing `MODE = 3` files stay byte-for-byte
//! unchanged while direct-Zstd filters avoid per-pixel match replay and history
//! buffers.

#[cfg(feature = "lab-zstd")]
use alloc::vec;
#[cfg(feature = "lab-zstd")]
use alloc::vec::Vec;

use archmage::prelude::*;

use super::zstd_group;
use crate::recon::RGB8_SHUF;
use crate::{ByteReader, Error};

pub(super) const FILTER_MODE: u8 = 4;

const KIND_RAW_PLANES: u8 = 0;
const KIND_PALETTE_BYTE: u8 = 1;
const KIND_PALETTE_PACKED: u8 = 2;
const KIND_PALETTE_ROW_XOR: u8 = 3;
const KIND_UP_PLANES: u8 = 4;
const KIND_SG_PLANES: u8 = 5;
const KIND_SG_UP_PLANES: u8 = 6;
const KIND_SG_SUB_PLANES: u8 = 7;

const BAD_FILTER: Error = Error::Corrupt("experimental LZ Zstd filter group");

/// Reversible direct-Zstd preprocessing strategy for V4 RGB8 lab groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZstdFilter {
    /// Unfiltered planar `[R][G][B]` -> Zstd (control).
    RawPlanes,
    /// Exact per-group palette (<=256 colors) with 1-byte indices -> Zstd;
    /// falls back to `RawPlanes` when a group exceeds 256 colors.
    PaletteByte,
    /// Exact per-group palette (<=256 colors) with 0/1/2/4/8-bit packed rows -> Zstd;
    /// falls back to `RawPlanes` when a group exceeds 256 colors.
    PalettePacked,
    /// Exact per-group palette (<=256 colors) with 1-byte indices and per-row
    /// `{None, XOR-Up}` -> Zstd; falls back to `RawPlanes` when >256 colors.
    PaletteRowXor,
    /// Per-row `{None, Up}` vertical difference on `[R][G][B]` planes -> Zstd.
    UpPlanes,
    /// Unconditional row-wise `Up` vertical difference on `[R][G][B]` planes -> Zstd.
    UpAllPlanes,
    /// Modular Subtract-Green (`G, R-G, B-G`) on planar streams -> Zstd.
    SubtractGreenPlanes,
    /// Modular Subtract-Green + per-row `{None, Up}` (zero horizontal dependency) -> Zstd.
    SubtractGreenUpPlanes,
    /// Modular Subtract-Green + horizontal left-delta (`Sub`, Zpng-style) -> Zstd.
    SubtractGreenSubPlanes,
    /// Per-group smallest among all zero-horizontal-dependency filters
    /// (`RawPlanes`, `Palette*`, `UpPlanes`, `SubtractGreenPlanes`, `SubtractGreenUpPlanes`).
    AutoNoSub,
    /// Per-group smallest among all filters including `SubtractGreenSubPlanes`.
    AutoAll,
}

#[inline]
fn row_mask_bytes(height: usize) -> usize {
    height.div_ceil(8)
}

#[inline]
fn row_bit(mask: &[u8], y: usize) -> bool {
    (mask[y >> 3] >> (y & 7)) & 1 != 0
}

#[inline]
fn validate_row_mask(mask: &[u8], height: usize) -> Result<(), Error> {
    if mask.is_empty() || (mask[0] & 1) != 0 {
        return Err(BAD_FILTER);
    }
    let rem = height & 7;
    if rem != 0 {
        let unused = !((1u8 << rem) - 1);
        if (mask[mask.len() - 1] & unused) != 0 {
            return Err(BAD_FILTER);
        }
    }
    Ok(())
}

#[inline]
fn packed_bpp(palette_len: usize) -> usize {
    match palette_len {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

#[inline]
fn packed_row_bytes(width: usize, bpp: usize) -> usize {
    match bpp {
        0 => 0,
        1 => width.div_ceil(8),
        2 => width.div_ceil(4),
        4 => width.div_ceil(2),
        _ => width,
    }
}

// ---- Encoder ----------------------------------------------------------------

#[cfg(feature = "lab-zstd")]
fn make_palette_first_seen(pixels: &[u32]) -> Option<(Vec<[u8; 3]>, Vec<u8>)> {
    // Open-addressed 512-slot table on packed RGB24 (top byte is always 0,
    // so u32::MAX is a disjoint empty sentinel).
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

#[cfg(feature = "lab-zstd")]
#[inline]
fn horizontal_roughness(row: &[u8]) -> u64 {
    let Some((&first, rest)) = row.split_first() else {
        return 0;
    };
    let mut prev = first;
    let mut score = 0u64;
    for &b in rest {
        if b != prev {
            let d = b.wrapping_sub(prev).cast_signed().unsigned_abs();
            score += 4 + u64::from(d);
            prev = b;
        }
    }
    score
}

#[cfg(feature = "lab-zstd")]
#[inline]
fn horizontal_runs(row: &[u8]) -> u64 {
    let Some((&first, rest)) = row.split_first() else {
        return 0;
    };
    let mut prev = first;
    let mut runs = 0u64;
    for &b in rest {
        if b != prev {
            runs += 1;
            prev = b;
        }
    }
    runs
}

#[cfg(feature = "lab-zstd")]
fn split_rgb_planes(pixels: &[u32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = pixels.len();
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for &p in pixels {
        let [rv, gv, bv, _] = p.to_le_bytes();
        r.push(rv);
        g.push(gv);
        b.push(bv);
    }
    (r, g, b)
}

#[cfg(feature = "lab-zstd")]
fn split_sg_planes(pixels: &[u32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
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

#[cfg(feature = "lab-zstd")]
fn encode_three_planes_raw(
    kind: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    level: i32,
) -> Result<Vec<u8>, Error> {
    let mut raw = Vec::with_capacity(p0.len() * 3);
    raw.extend_from_slice(p0);
    raw.extend_from_slice(p1);
    raw.extend_from_slice(p2);
    let mut out = vec![FILTER_MODE, kind];
    zstd_group::compress_raw(&mut out, &raw, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
fn encode_three_planes_up(
    kind: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
    force_all_up: bool,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let mask_len = row_mask_bytes(height);
    let n = width * height;
    let mut raw = vec![0u8; mask_len + n * 3];
    let (mask, planes) = raw.split_at_mut(mask_len);
    let (o0, rest) = planes.split_at_mut(n);
    let (o1, o2) = rest.split_at_mut(n);

    // Row 0 is always None.
    o0[..width].copy_from_slice(&p0[..width]);
    o1[..width].copy_from_slice(&p1[..width]);
    o2[..width].copy_from_slice(&p2[..width]);

    let mut tmp0 = vec![0u8; width];
    let mut tmp1 = vec![0u8; width];
    let mut tmp2 = vec![0u8; width];

    for y in 1..height {
        let cur = y * width;
        let prev = cur - width;
        let r0 = &p0[cur..cur + width];
        let r1 = &p1[cur..cur + width];
        let r2 = &p2[cur..cur + width];
        let pr0 = &p0[prev..prev + width];
        let pr1 = &p1[prev..prev + width];
        let pr2 = &p2[prev..prev + width];
        for x in 0..width {
            tmp0[x] = r0[x].wrapping_sub(pr0[x]);
            tmp1[x] = r1[x].wrapping_sub(pr1[x]);
            tmp2[x] = r2[x].wrapping_sub(pr2[x]);
        }
        let use_up = if force_all_up {
            true
        } else {
            let raw_cost =
                horizontal_roughness(r0) + horizontal_roughness(r1) + horizontal_roughness(r2);
            let up_cost = horizontal_roughness(&tmp0)
                + horizontal_roughness(&tmp1)
                + horizontal_roughness(&tmp2);
            up_cost < raw_cost
        };
        if use_up {
            mask[y >> 3] |= 1u8 << (y & 7);
            o0[cur..cur + width].copy_from_slice(&tmp0);
            o1[cur..cur + width].copy_from_slice(&tmp1);
            o2[cur..cur + width].copy_from_slice(&tmp2);
        } else {
            o0[cur..cur + width].copy_from_slice(r0);
            o1[cur..cur + width].copy_from_slice(r1);
            o2[cur..cur + width].copy_from_slice(r2);
        }
    }

    let mut out = vec![FILTER_MODE, kind];
    zstd_group::compress_raw(&mut out, &raw, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
fn encode_three_planes_sub(
    kind: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let n = width * height;
    let mut raw = vec![0u8; n * 3];
    let (o0, rest) = raw.split_at_mut(n);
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
    let mut out = vec![FILTER_MODE, kind];
    zstd_group::compress_raw(&mut out, &raw, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
fn write_palette_header(out: &mut Vec<u8>, kind: u8, palette: &[[u8; 3]]) {
    out.push(FILTER_MODE);
    out.push(kind);
    out.push((palette.len() - 1) as u8);
    for &[r, g, b] in palette {
        out.extend_from_slice(&[r, g, b]);
    }
}

#[cfg(feature = "lab-zstd")]
fn encode_palette_byte(palette: &[[u8; 3]], indices: &[u8], level: i32) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(3 + palette.len() * 3 + 64);
    write_palette_header(&mut out, KIND_PALETTE_BYTE, palette);
    zstd_group::compress_raw(&mut out, indices, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
fn encode_palette_packed(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(3 + palette.len() * 3 + 64);
    write_palette_header(&mut out, KIND_PALETTE_PACKED, palette);
    let bpp = packed_bpp(palette.len());
    if bpp == 0 {
        return Ok(out);
    }
    if bpp == 8 {
        zstd_group::compress_raw(&mut out, indices, level)?;
        return Ok(out);
    }
    let row_bytes = packed_row_bytes(width, bpp);
    let mut packed = vec![0u8; row_bytes * height];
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
    zstd_group::compress_raw(&mut out, &packed, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
fn encode_palette_row_xor(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let mask_len = row_mask_bytes(height);
    let mut raw = vec![0u8; mask_len + indices.len()];
    let (mask, body) = raw.split_at_mut(mask_len);
    body[..width].copy_from_slice(&indices[..width]);
    let mut xrow = vec![0u8; width];
    for y in 1..height {
        let cur = y * width;
        let prev = cur - width;
        let sr = &indices[cur..cur + width];
        let pr = &indices[prev..prev + width];
        let mut x_zeros = 0usize;
        let mut r_zeros = 0usize;
        for x in 0..width {
            let xv = sr[x] ^ pr[x];
            xrow[x] = xv;
            x_zeros += usize::from(xv == 0);
            r_zeros += usize::from(sr[x] == 0);
        }
        let xr = horizontal_runs(&xrow);
        let rr = horizontal_runs(sr);
        if xr < rr || (xr == rr && x_zeros > r_zeros) {
            mask[y >> 3] |= 1u8 << (y & 7);
            body[cur..cur + width].copy_from_slice(&xrow);
        } else {
            body[cur..cur + width].copy_from_slice(sr);
        }
    }
    let mut out = Vec::with_capacity(3 + palette.len() * 3 + 64);
    write_palette_header(&mut out, KIND_PALETTE_ROW_XOR, palette);
    zstd_group::compress_raw(&mut out, &raw, level)?;
    Ok(out)
}

#[cfg(feature = "lab-zstd")]
pub(super) fn encode_group(
    pixels: &[u32],
    width: usize,
    filter: ZstdFilter,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let height = pixels.len() / width;
    match filter {
        ZstdFilter::RawPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            encode_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b, level)
        }
        ZstdFilter::PaletteByte => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                encode_palette_byte(&palette, &indices, level)
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                encode_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b, level)
            }
        }
        ZstdFilter::PalettePacked => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                encode_palette_packed(&palette, &indices, width, height, level)
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                encode_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b, level)
            }
        }
        ZstdFilter::PaletteRowXor => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                encode_palette_row_xor(&palette, &indices, width, height, level)
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                encode_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b, level)
            }
        }
        ZstdFilter::UpPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            encode_three_planes_up(KIND_UP_PLANES, &r, &g, &b, width, height, false, level)
        }
        ZstdFilter::UpAllPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            encode_three_planes_up(KIND_UP_PLANES, &r, &g, &b, width, height, true, level)
        }
        ZstdFilter::SubtractGreenPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            encode_three_planes_raw(KIND_SG_PLANES, &g, &dr, &db, level)
        }
        ZstdFilter::SubtractGreenUpPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            encode_three_planes_up(KIND_SG_UP_PLANES, &g, &dr, &db, width, height, false, level)
        }
        ZstdFilter::SubtractGreenSubPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            encode_three_planes_sub(KIND_SG_SUB_PLANES, &g, &dr, &db, width, height, level)
        }
        ZstdFilter::AutoNoSub | ZstdFilter::AutoAll => {
            let include_sub = filter == ZstdFilter::AutoAll;
            let (r, g, b) = split_rgb_planes(pixels);
            let mut best = encode_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b, level)?;
            let mut try_cand = |cand: Vec<u8>| {
                if cand.len() < best.len() {
                    best = cand;
                }
            };
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                try_cand(encode_palette_packed(
                    &palette, &indices, width, height, level,
                )?);
                if palette.len() > 1 {
                    if packed_bpp(palette.len()) < 8 {
                        try_cand(encode_palette_byte(&palette, &indices, level)?);
                    }
                    try_cand(encode_palette_row_xor(
                        &palette, &indices, width, height, level,
                    )?);
                }
            }
            try_cand(encode_three_planes_up(
                KIND_UP_PLANES,
                &r,
                &g,
                &b,
                width,
                height,
                false,
                level,
            )?);
            let (sg, sdr, sdb) = split_sg_planes(pixels);
            try_cand(encode_three_planes_raw(
                KIND_SG_PLANES,
                &sg,
                &sdr,
                &sdb,
                level,
            )?);
            try_cand(encode_three_planes_up(
                KIND_SG_UP_PLANES,
                &sg,
                &sdr,
                &sdb,
                width,
                height,
                false,
                level,
            )?);
            if include_sub {
                try_cand(encode_three_planes_sub(
                    KIND_SG_SUB_PLANES,
                    &sg,
                    &sdr,
                    &sdb,
                    width,
                    height,
                    level,
                )?);
            }
            Ok(best)
        }
    }
}

// ---- SIMD x86-64-v3 reconstruction kernels ----------------------------------

#[rite(import_intrinsics)]
fn store_rgb16(_t: X64V3Token, r: __m128i, g: __m128i, b: __m128i, dst: &mut [u8; 48]) {
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &RGB8_SHUF[part];
        let v = _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(r, _mm_loadu_si128(&tb[0])),
                _mm_shuffle_epi8(g, _mm_loadu_si128(&tb[1])),
            ),
            _mm_shuffle_epi8(b, _mm_loadu_si128(&tb[2])),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        _mm_storeu_si128(d, v);
    }
}

#[arcane(import_intrinsics)]
fn add_row_v3(_t: X64V3Token, cur: &mut [u8], prev: &[u8]) {
    let (c32, ct) = cur.as_chunks_mut::<32>();
    let (p32, pt) = prev.as_chunks::<32>();
    for (c, p) in c32.iter_mut().zip(p32) {
        let v = _mm256_add_epi8(_mm256_loadu_si256(c), _mm256_loadu_si256(p));
        _mm256_storeu_si256(c, v);
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c = c.wrapping_add(p);
    }
}

#[arcane(import_intrinsics)]
fn xor_row_v3(_t: X64V3Token, cur: &mut [u8], prev: &[u8]) {
    let (c32, ct) = cur.as_chunks_mut::<32>();
    let (p32, pt) = prev.as_chunks::<32>();
    for (c, p) in c32.iter_mut().zip(p32) {
        let v = _mm256_xor_si256(_mm256_loadu_si256(c), _mm256_loadu_si256(p));
        _mm256_storeu_si256(c, v);
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c ^= p;
    }
}

#[arcane(import_intrinsics)]
fn write_rgb_row_v3(t: X64V3Token, r: &[u8], g: &[u8], b: &[u8], dst: &mut [u8]) {
    let (r16, rt) = r.as_chunks::<16>();
    let (g16, gt) = g.as_chunks::<16>();
    let (b16, bt) = b.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((rc, gc), bc), dc) in r16.iter().zip(g16).zip(b16).zip(d48) {
        store_rgb16(
            t,
            _mm_loadu_si128(rc),
            _mm_loadu_si128(gc),
            _mm_loadu_si128(bc),
            dc,
        );
    }
    for (((&rv, &gv), &bv), d) in rt
        .iter()
        .zip(gt)
        .zip(bt)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
    {
        *d = [rv, gv, bv];
    }
}

#[arcane(import_intrinsics)]
fn write_sg_row_v3(t: X64V3Token, g: &[u8], dr: &[u8], db: &[u8], dst: &mut [u8]) {
    let (g16, gt) = g.as_chunks::<16>();
    let (r16, rt) = dr.as_chunks::<16>();
    let (b16, bt) = db.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((gc, rc), bc), dc) in g16.iter().zip(r16).zip(b16).zip(d48) {
        let gv = _mm_loadu_si128(gc);
        let rv = _mm_add_epi8(_mm_loadu_si128(rc), gv);
        let bv = _mm_add_epi8(_mm_loadu_si128(bc), gv);
        store_rgb16(t, rv, gv, bv, dc);
    }
    for (((&gv, &rv), &bv), d) in gt
        .iter()
        .zip(rt)
        .zip(bt)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
    {
        *d = [rv.wrapping_add(gv), gv, bv.wrapping_add(gv)];
    }
}

#[rite(import_intrinsics)]
fn prefix_sum16(_t: X64V3Token, v: __m128i, carry: &mut __m128i, bcast15: __m128i) -> __m128i {
    let v = _mm_add_epi8(v, _mm_bslli_si128::<1>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<2>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<4>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<8>(v));
    let out = _mm_add_epi8(v, *carry);
    *carry = _mm_shuffle_epi8(out, bcast15);
    out
}

#[arcane(import_intrinsics)]
fn write_sg_sub_row_v3(t: X64V3Token, g_sub: &[u8], dr_sub: &[u8], db_sub: &[u8], dst: &mut [u8]) {
    let (g16, gt) = g_sub.as_chunks::<16>();
    let (r16, rt) = dr_sub.as_chunks::<16>();
    let (b16, bt) = db_sub.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    let mut cg = _mm_setzero_si128();
    let mut cr = _mm_setzero_si128();
    let mut cb = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);
    for (((gc, rc), bc), dc) in g16.iter().zip(r16).zip(b16).zip(d48) {
        let gv = prefix_sum16(t, _mm_loadu_si128(gc), &mut cg, bcast15);
        let drv = prefix_sum16(t, _mm_loadu_si128(rc), &mut cr, bcast15);
        let dbv = prefix_sum16(t, _mm_loadu_si128(bc), &mut cb, bcast15);
        let rv = _mm_add_epi8(drv, gv);
        let bv = _mm_add_epi8(dbv, gv);
        store_rgb16(t, rv, gv, bv, dc);
    }
    let mut ag = _mm_cvtsi128_si32(cg) as u8;
    let mut ar = _mm_cvtsi128_si32(cr) as u8;
    let mut ab = _mm_cvtsi128_si32(cb) as u8;
    for (((&gs, &rs), &bs), d) in gt
        .iter()
        .zip(rt)
        .zip(bt)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
    {
        ag = ag.wrapping_add(gs);
        ar = ar.wrapping_add(rs);
        ab = ab.wrapping_add(bs);
        *d = [ar.wrapping_add(ag), ag, ab.wrapping_add(ag)];
    }
}

// ---- Scalar fallbacks & row dispatch ----------------------------------------

#[inline]
fn add_row(cur: &mut [u8], prev: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        add_row_v3(t, cur, prev);
        return;
    }
    for (c, &p) in cur.iter_mut().zip(prev) {
        *c = c.wrapping_add(p);
    }
}

#[inline]
fn xor_row(cur: &mut [u8], prev: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        xor_row_v3(t, cur, prev);
        return;
    }
    for (c, &p) in cur.iter_mut().zip(prev) {
        *c ^= p;
    }
}

#[inline]
fn write_rgb_row(r: &[u8], g: &[u8], b: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        write_rgb_row_v3(t, r, g, b, dst);
        return;
    }
    for (((&rv, &gv), &bv), d) in r
        .iter()
        .zip(g)
        .zip(b)
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        *d = [rv, gv, bv];
    }
}

#[inline]
fn write_sg_row(g: &[u8], dr: &[u8], db: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        write_sg_row_v3(t, g, dr, db, dst);
        return;
    }
    for (((&gv, &rv), &bv), d) in g
        .iter()
        .zip(dr)
        .zip(db)
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        *d = [rv.wrapping_add(gv), gv, bv.wrapping_add(gv)];
    }
}

#[inline]
fn write_sg_sub_row(g_sub: &[u8], dr_sub: &[u8], db_sub: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        write_sg_sub_row_v3(t, g_sub, dr_sub, db_sub, dst);
        return;
    }
    let (mut ag, mut ar, mut ab) = (0u8, 0u8, 0u8);
    for (((&gs, &rs), &bs), d) in g_sub
        .iter()
        .zip(dr_sub)
        .zip(db_sub)
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        ag = ag.wrapping_add(gs);
        ar = ar.wrapping_add(rs);
        ab = ab.wrapping_add(bs);
        *d = [ar.wrapping_add(ag), ag, ab.wrapping_add(ag)];
    }
}

// ---- Decoder ----------------------------------------------------------------

fn parse_palette(r: &mut ByteReader<'_>) -> Result<([[u8; 3]; 256], usize), Error> {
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

#[inline]
fn check_indices(indices: &[u8], palette_len: usize) -> Result<(), Error> {
    if palette_len == 256 {
        return Ok(());
    }
    let max_idx = indices.iter().copied().fold(0u8, u8::max);
    if max_idx as usize >= palette_len {
        return Err(BAD_FILTER);
    }
    Ok(())
}

fn validate_packed_indices(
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

fn write_palette_byte_rows(
    indices: &[u8],
    palette: &[[u8; 3]; 256],
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    mut check_row: impl FnMut() -> Result<(), Error>,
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

fn write_palette_packed_rows(
    packed: &[u8],
    palette: &[[u8; 3]; 256],
    bpp: usize,
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    mut check_row: impl FnMut() -> Result<(), Error>,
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
        _ => write_palette_byte_rows(packed, palette, width, height, output, stride, check_row)?,
    }
    Ok(())
}

pub(super) fn decode(
    (width, height): (usize, usize),
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut zstd_group::Scratch,
    mut check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let mut r = ByteReader::new(bytes);
    if r.u8()? != FILTER_MODE {
        return Err(BAD_FILTER);
    }
    let kind = r.u8()?;
    let pixels = width * height;
    let out_row_bytes = width * 3;
    match kind {
        KIND_RAW_PLANES => {
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, pixels * 3)?;
            let (pr, rest) = data.split_at(pixels);
            let (pg, pb) = rest.split_at(pixels);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                write_rgb_row(
                    &pr[start..start + width],
                    &pg[start..start + width],
                    &pb[start..start + width],
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_SG_PLANES => {
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, pixels * 3)?;
            let (pg, rest) = data.split_at(pixels);
            let (pdr, pdb) = rest.split_at(pixels);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                write_sg_row(
                    &pg[start..start + width],
                    &pdr[start..start + width],
                    &pdb[start..start + width],
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_SG_SUB_PLANES => {
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, pixels * 3)?;
            let (pg, rest) = data.split_at(pixels);
            let (pdr, pdb) = rest.split_at(pixels);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                write_sg_sub_row(
                    &pg[start..start + width],
                    &pdr[start..start + width],
                    &pdb[start..start + width],
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_UP_PLANES | KIND_SG_UP_PLANES => {
            let mask_len = row_mask_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, mask_len + pixels * 3)?;
            let (mask, planes) = data.split_at_mut(mask_len);
            validate_row_mask(mask, height)?;
            let (p0, rest) = planes.split_at_mut(pixels);
            let (p1, p2) = rest.split_at_mut(pixels);
            let sg = kind == KIND_SG_UP_PLANES;
            for y in 0..height {
                check_row()?;
                let start = y * width;
                if y > 0 && row_bit(mask, y) {
                    let (prev0, cur0) = p0[start - width..start + width].split_at_mut(width);
                    let (prev1, cur1) = p1[start - width..start + width].split_at_mut(width);
                    let (prev2, cur2) = p2[start - width..start + width].split_at_mut(width);
                    add_row(cur0, prev0);
                    add_row(cur1, prev1);
                    add_row(cur2, prev2);
                }
                let dst = &mut output[y * stride..][..out_row_bytes];
                if sg {
                    write_sg_row(
                        &p0[start..start + width],
                        &p1[start..start + width],
                        &p2[start..start + width],
                        dst,
                    );
                } else {
                    write_rgb_row(
                        &p0[start..start + width],
                        &p1[start..start + width],
                        &p2[start..start + width],
                        dst,
                    );
                }
            }
            Ok(())
        }
        KIND_PALETTE_BYTE => {
            let (palette, palette_len) = parse_palette(&mut r)?;
            let frame = r.bytes(r.remaining())?;
            let indices = scratch.decompress_exact(frame, pixels)?;
            check_indices(indices, palette_len)?;
            write_palette_byte_rows(indices, &palette, width, height, output, stride, check_row)
        }
        KIND_PALETTE_PACKED => {
            let (palette, palette_len) = parse_palette(&mut r)?;
            let bpp = packed_bpp(palette_len);
            if bpp == 0 {
                if r.remaining() != 0 {
                    return Err(BAD_FILTER);
                }
                return write_palette_packed_rows(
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
            let packed = scratch.decompress_exact(frame, expected)?;
            validate_packed_indices(packed, width, bpp, palette_len)?;
            write_palette_packed_rows(
                packed, &palette, bpp, width, height, output, stride, check_row,
            )
        }
        KIND_PALETTE_ROW_XOR => {
            let (palette, palette_len) = parse_palette(&mut r)?;
            let mask_len = row_mask_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, mask_len + pixels)?;
            let (mask, indices) = data.split_at_mut(mask_len);
            validate_row_mask(mask, height)?;
            for y in 1..height {
                if row_bit(mask, y) {
                    let start = y * width;
                    let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                    xor_row(cur, prev);
                }
            }
            check_indices(indices, palette_len)?;
            write_palette_byte_rows(indices, &palette, width, height, output, stride, check_row)
        }
        _ => Err(BAD_FILTER),
    }
}
