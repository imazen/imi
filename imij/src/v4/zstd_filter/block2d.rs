//! 2D pixel-aligned `8×8` block/glyph copy filter (`KIND_BLOCK2D = 8`)
//! over a single-segment Zstd group frame.
//!
//! Targets clean rendered text (`document`), repeated UI icons/chrome
//! (`screen-web`), and sparse plots where WebP's 2D LZ77 beats 1D scanline
//! filters, while keeping decode block-granular (1 op per 64 pixels) with
//! zero per-pixel LZ match replay and zero extra history buffer.

#[cfg(feature = "encode")]
use alloc::vec::Vec;

use super::{SharedZstdContext, ZstdFilterScratch};
use crate::{ByteReader, Error};

const BW: usize = 8;
const BH: usize = 8;

const OP_SOLID: u8 = 0;
const OP_COPY2D: u8 = 1;
const OP_COPY2D_RES: u8 = 2;
#[cfg(feature = "encode")]
const OP_LITERAL: u8 = 3;

const BAD_BLOCK2D: Error = Error::Corrupt("V4 Zstd Block2D group");

#[inline(always)]
fn block_op(ops: &[u8], idx: usize) -> u8 {
    (ops[idx >> 2] >> ((idx & 3) * 2)) & 3
}

#[cfg(feature = "encode")]
#[inline(always)]
fn set_block_op(ops: &mut [u8], idx: usize, op: u8) {
    ops[idx >> 2] |= (op & 3) << ((idx & 3) * 2);
}

#[inline]
fn validate_ops_tail(ops: &[u8], nblocks: usize) -> Result<(), Error> {
    let rem = nblocks & 3;
    if rem != 0 {
        let unused = !((1u8 << (rem * 2)) - 1);
        if (ops[ops.len() - 1] & unused) != 0 {
            return Err(BAD_BLOCK2D);
        }
    }
    Ok(())
}

// =============================================================================
// Encoder
// =============================================================================

#[cfg(feature = "encode")]
#[inline]
fn hash_row8(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &p in &pixels[..8] {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(feature = "encode")]
#[inline]
fn row8_is_solid(pixels: &[u32]) -> bool {
    let p0 = pixels[0];
    pixels[1] == p0
        && pixels[2] == p0
        && pixels[3] == p0
        && pixels[4] == p0
        && pixels[5] == p0
        && pixels[6] == p0
        && pixels[7] == p0
}

#[cfg(feature = "encode")]
#[inline]
fn block8_exact_eq(
    pixels: &[u32],
    width: usize,
    ax: usize,
    ay: usize,
    bx: usize,
    by: usize,
) -> bool {
    for dy in 0..8 {
        let a = (ay + dy) * width + ax;
        let b = (by + dy) * width + bx;
        if pixels[a..a + 8] != pixels[b..b + 8] {
            return false;
        }
    }
    true
}

#[cfg(feature = "encode")]
#[inline]
fn block8_silhouette(pixels: &[u32], width: usize, x0: usize, y0: usize) -> u64 {
    let mut min_g = 255u8;
    let mut max_g = 0u8;
    for dy in 0..8 {
        let row = &pixels[(y0 + dy) * width + x0..][..8];
        for &p in row {
            let g = (p >> 8) as u8;
            min_g = min_g.min(g);
            max_g = max_g.max(g);
        }
    }
    let mid = ((u16::from(min_g) + u16::from(max_g)) >> 1) as u8;
    let mut mask = 0u64;
    for dy in 0..8 {
        let row = &pixels[(y0 + dy) * width + x0..][..8];
        for (dx, &p) in row.iter().enumerate() {
            if ((p >> 8) as u8) <= mid {
                mask |= 1u64 << (dy * 8 + dx);
            }
        }
    }
    mask
}

#[cfg(feature = "encode")]
#[inline]
fn block8_residual_sad(
    pixels: &[u32],
    width: usize,
    sx: usize,
    sy: usize,
    dx: usize,
    dy: usize,
) -> u32 {
    let mut sad = 0u32;
    for r in 0..8 {
        let srow = &pixels[(sy + r) * width + sx..][..8];
        let drow = &pixels[(dy + r) * width + dx..][..8];
        for (&sp, &dp) in srow.iter().zip(drow) {
            let [sr, sg, sb, _] = sp.to_le_bytes();
            let [dr, dg, db, _] = dp.to_le_bytes();
            let eg = dg.wrapping_sub(sg);
            let er = dr.wrapping_sub(sr).wrapping_sub(eg);
            let eb = db.wrapping_sub(sb).wrapping_sub(eg);
            sad += u32::from(eg.cast_signed().unsigned_abs())
                + u32::from(er.cast_signed().unsigned_abs())
                + u32::from(eb.cast_signed().unsigned_abs());
        }
    }
    sad
}

#[cfg(feature = "encode")]
#[inline]
fn block8_lit_sad(pixels: &[u32], width: usize, x0: usize, y0: usize) -> u32 {
    let mut sad = 0u32;
    for r in 0..8 {
        let row = &pixels[(y0 + r) * width + x0..][..8];
        let mut pg = 0u8;
        let mut pr = 0u8;
        let mut pb = 0u8;
        for &p in row {
            let [rv, gv, bv, _] = p.to_le_bytes();
            let dr = rv.wrapping_sub(gv);
            let db = bv.wrapping_sub(gv);
            sad += u32::from(gv.wrapping_sub(pg).cast_signed().unsigned_abs())
                + u32::from(dr.wrapping_sub(pr).cast_signed().unsigned_abs())
                + u32::from(db.wrapping_sub(pb).cast_signed().unsigned_abs());
            pg = gv;
            pr = dr;
            pb = db;
        }
    }
    sad
}

#[cfg(feature = "encode")]
fn try_vec_filled<T: Copy>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    v.resize(len, value);
    Ok(v)
}

/// Build the uncompressed body for `KIND_BLOCK2D` (RGB8 group).
///
/// Returns `Ok(None)` if dimensions are smaller than `8×8` or if the group has
/// too few solid/copied blocks for 2D block copy to beat scanline filters.
#[cfg(feature = "encode")]
pub(crate) fn try_build_block2d_body(
    pixels: &[u32],
    width: usize,
    height: usize,
    require_hits: bool,
) -> Result<Option<Vec<u8>>, Error> {
    if width < BW || height < BH || width > 32767 || height > 32767 {
        return Ok(None);
    }
    let bx_cnt = width.div_ceil(BW);
    let by_cnt = height.div_ceil(BH);
    let nblocks = bx_cnt.checked_mul(by_cnt).ok_or(Error::TooLarge)?;

    // Precompute 8-pixel horizontal row hashes and solidity flags in O(W*H).
    let w_lim = width - BW + 1;
    let rlen = height.checked_mul(w_lim).ok_or(Error::TooLarge)?;
    let mut rhash = try_vec_filled(rlen, 0u64)?;
    let mut rsolid = try_vec_filled(rlen, false)?;
    for y in 0..height {
        let row = &pixels[y * width..(y + 1) * width];
        let base = y * w_lim;
        for x in 0..w_lim {
            let s = &row[x..x + 8];
            let solid = row8_is_solid(s);
            rsolid[base + x] = solid;
            rhash[base + x] = if solid { 0 } else { hash_row8(s) };
        }
    }

    // 16K-bucket 4-way exact hash table + 8K-bucket 2-way silhouette table.
    const EXACT_BITS: usize = 14;
    const EXACT_MASK: usize = (1 << EXACT_BITS) - 1;
    const NEAR_BITS: usize = 13;
    const NEAR_MASK: usize = (1 << NEAR_BITS) - 1;
    let mut exact_ht = try_vec_filled(1 << EXACT_BITS, [(u16::MAX, u16::MAX); 4])?;
    let mut exact_pos = try_vec_filled(1 << EXACT_BITS, 0u8)?;
    let mut near_ht = try_vec_filled(1 << NEAR_BITS, [(u16::MAX, u16::MAX); 2])?;
    let mut near_pos = try_vec_filled(1 << NEAR_BITS, 0u8)?;

    let mut ops = try_vec_filled(nblocks.div_ceil(4), 0u8)?;
    let mut solid_g = Vec::new();
    let mut solid_dr = Vec::new();
    let mut solid_db = Vec::new();
    let mut dx_lo = Vec::new();
    let mut dx_hi = Vec::new();
    let mut dy_lo = Vec::new();
    let mut dy_hi = Vec::new();
    let mut lit_g = Vec::new();
    let mut lit_dr = Vec::new();
    let mut lit_db = Vec::new();

    let mut indexed_row_limit = 0usize;
    let mut hits = 0usize;

    let mut bidx = 0usize;
    for by_i in 0..by_cnt {
        let by = by_i * BH;
        let bh = BH.min(height - by);

        // Index all non-solid 8x8 windows strictly above `by` (so `src_y + 8 <= by`)
        // that haven't been indexed yet.
        while indexed_row_limit + BH <= by {
            let sy = indexed_row_limit;
            for sx in 0..w_lim {
                // Skip completely solid 8x8 windows (handled by OP_SOLID).
                let mut all_solid = true;
                let mut h = 0x517c_c1b7_2722_0a95u64;
                for r in 0..8 {
                    let idx = (sy + r) * w_lim + sx;
                    if !rsolid[idx] {
                        all_solid = false;
                    }
                    h = h.rotate_left(7) ^ rhash[idx];
                }
                if all_solid && pixels[sy * width + sx] == pixels[(sy + 7) * width + sx] {
                    continue;
                }
                let bucket = ((h ^ (h >> 23)) as usize) & EXACT_MASK;
                let slot = (exact_pos[bucket] as usize) & 3;
                exact_ht[bucket][slot] = (sx as u16, sy as u16);
                exact_pos[bucket] = exact_pos[bucket].wrapping_add(1);
                // Insert silhouette at 2px vertical / 2px horizontal cadence for fast near-match.
                if (sy & 1) == 0 && (sx & 1) == 0 {
                    let sil = block8_silhouette(pixels, width, sx, sy);
                    let nb = (((sil ^ (sil >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 51)
                        as usize
                        & NEAR_MASK;
                    let ns = (near_pos[nb] as usize) & 1;
                    near_ht[nb][ns] = (sx as u16, sy as u16);
                    near_pos[nb] = near_pos[nb].wrapping_add(1);
                }
            }
            indexed_row_limit += 1;
        }

        // Track same-row causal index for `src_y == by && src_x + 8 <= bx`.
        let mut same_row_x = 0usize;

        for bx_i in 0..bx_cnt {
            let bx = bx_i * BW;
            let bw = BW.min(width - bx);

            if bh == BH {
                while same_row_x + BW <= bx {
                    let sx = same_row_x;
                    let mut all_solid = true;
                    let mut h = 0x517c_c1b7_2722_0a95u64;
                    for r in 0..8 {
                        let idx = (by + r) * w_lim + sx;
                        if !rsolid[idx] {
                            all_solid = false;
                        }
                        h = h.rotate_left(7) ^ rhash[idx];
                    }
                    if !(all_solid && pixels[by * width + sx] == pixels[(by + 7) * width + sx]) {
                        let bucket = ((h ^ (h >> 23)) as usize) & EXACT_MASK;
                        let slot = (exact_pos[bucket] as usize) & 3;
                        exact_ht[bucket][slot] = (sx as u16, by as u16);
                        exact_pos[bucket] = exact_pos[bucket].wrapping_add(1);
                    }
                    same_row_x += 1;
                }
            }

            // 1. Check solid block.
            let first = pixels[by * width + bx];
            let mut is_solid = true;
            'sol: for r in 0..bh {
                let row = &pixels[(by + r) * width + bx..][..bw];
                for &p in row {
                    if p != first {
                        is_solid = false;
                        break 'sol;
                    }
                }
            }
            if is_solid {
                set_block_op(&mut ops, bidx, OP_SOLID);
                let [r, g, b, _] = first.to_le_bytes();
                solid_g.try_reserve(1).map_err(|_| Error::TooLarge)?;
                solid_dr.try_reserve(1).map_err(|_| Error::TooLarge)?;
                solid_db.try_reserve(1).map_err(|_| Error::TooLarge)?;
                solid_g.push(g);
                solid_dr.push(r.wrapping_sub(g));
                solid_db.push(b.wrapping_sub(g));
                hits += 1;
                bidx += 1;
                continue;
            }

            // 2. For full 8x8 blocks, try exact 2D match then near-match.
            let mut found_exact: Option<(usize, usize)> = None;
            let mut found_near: Option<(usize, usize)> = None;
            if bw == BW && bh == BH {
                let mut h = 0x517c_c1b7_2722_0a95u64;
                for r in 0..8 {
                    h = h.rotate_left(7) ^ rhash[(by + r) * w_lim + bx];
                }
                let bucket = ((h ^ (h >> 23)) as usize) & EXACT_MASK;
                for &(sx, sy) in &exact_ht[bucket] {
                    if sx == u16::MAX {
                        continue;
                    }
                    let (sx, sy) = (sx as usize, sy as usize);
                    if (sy + BH <= by || (sy == by && sx + BW <= bx))
                        && block8_exact_eq(pixels, width, sx, sy, bx, by)
                    {
                        found_exact = Some((sx, sy));
                        break;
                    }
                }
                if found_exact.is_none() {
                    let sil = block8_silhouette(pixels, width, bx, by);
                    let nb = (((sil ^ (sil >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 51)
                        as usize
                        & NEAR_MASK;
                    let lit_cost = block8_lit_sad(pixels, width, bx, by);
                    let mut best_sad = (lit_cost * 7) / 10;
                    for &(sx, sy) in &near_ht[nb] {
                        if sx == u16::MAX {
                            continue;
                        }
                        let (sx, sy) = (sx as usize, sy as usize);
                        if sy + BH <= by || (sy == by && sx + BW <= bx) {
                            let sad = block8_residual_sad(pixels, width, sx, sy, bx, by);
                            if sad < best_sad {
                                best_sad = sad;
                                found_near = Some((sx, sy));
                            }
                        }
                    }
                }
            }

            if let Some((sx, sy)) = found_exact {
                set_block_op(&mut ops, bidx, OP_COPY2D);
                let dx = (bx as i32 - sx as i32) as i16;
                let dy = (by - sy) as u16;
                let [dl, dh] = dx.to_le_bytes();
                let [yl, yh] = dy.to_le_bytes();
                dx_lo.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dx_hi.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dy_lo.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dy_hi.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dx_lo.push(dl);
                dx_hi.push(dh);
                dy_lo.push(yl);
                dy_hi.push(yh);
                hits += 1;
            } else if let Some((sx, sy)) = found_near {
                set_block_op(&mut ops, bidx, OP_COPY2D_RES);
                let dx = (bx as i32 - sx as i32) as i16;
                let dy = (by - sy) as u16;
                let [dl, dh] = dx.to_le_bytes();
                let [yl, yh] = dy.to_le_bytes();
                dx_lo.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dx_hi.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dy_lo.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dy_hi.try_reserve(1).map_err(|_| Error::TooLarge)?;
                dx_lo.push(dl);
                dx_hi.push(dh);
                dy_lo.push(yl);
                dy_hi.push(yh);
                let bpx = bw * bh;
                lit_g.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                lit_dr.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                lit_db.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                for r in 0..bh {
                    let srow = &pixels[(sy + r) * width + sx..][..bw];
                    let drow = &pixels[(by + r) * width + bx..][..bw];
                    for (&sp, &dp) in srow.iter().zip(drow) {
                        let [sr, sg, sb, _] = sp.to_le_bytes();
                        let [dr, dg, db, _] = dp.to_le_bytes();
                        let eg = dg.wrapping_sub(sg);
                        lit_g.push(eg);
                        lit_dr.push(dr.wrapping_sub(sr).wrapping_sub(eg));
                        lit_db.push(db.wrapping_sub(sb).wrapping_sub(eg));
                    }
                }
                hits += 1;
            } else {
                set_block_op(&mut ops, bidx, OP_LITERAL);
                let bpx = bw * bh;
                lit_g.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                lit_dr.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                lit_db.try_reserve(bpx).map_err(|_| Error::TooLarge)?;
                for r in 0..bh {
                    let row = &pixels[(by + r) * width + bx..][..bw];
                    for &p in row {
                        let [rv, gv, bv, _] = p.to_le_bytes();
                        lit_g.push(gv);
                        lit_dr.push(rv.wrapping_sub(gv));
                        lit_db.push(bv.wrapping_sub(gv));
                    }
                }
            }
            bidx += 1;
        }
    }

    // Only emit a candidate if block2d actually found solid or 2D copy structure.
    if require_hits && hits * 10 < nblocks {
        return Ok(None);
    }

    let total = ops
        .len()
        .checked_add(solid_g.len().checked_mul(3).ok_or(Error::TooLarge)?)
        .and_then(|n| n.checked_add(dx_lo.len().checked_mul(4)?))
        .and_then(|n| n.checked_add(lit_g.len().checked_mul(3)?))
        .ok_or(Error::TooLarge)?;
    let mut body = Vec::new();
    body.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    body.extend_from_slice(&ops);
    body.extend_from_slice(&solid_g);
    body.extend_from_slice(&solid_dr);
    body.extend_from_slice(&solid_db);
    body.extend_from_slice(&dx_lo);
    body.extend_from_slice(&dx_hi);
    body.extend_from_slice(&dy_lo);
    body.extend_from_slice(&dy_hi);
    body.extend_from_slice(&lit_g);
    body.extend_from_slice(&lit_dr);
    body.extend_from_slice(&lit_db);
    Ok(Some(body))
}

/// Convenience wrapper for bounded Zstd-filter candidate selection.
#[cfg(feature = "encode")]
pub(crate) fn build_block2d_body(
    pixels: &[u32],
    width: usize,
    height: usize,
    require_hits: bool,
) -> Option<Vec<u8>> {
    try_build_block2d_body(pixels, width, height, require_hits)
        .ok()
        .flatten()
}

// =============================================================================
// Decoder
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_block2d(
    r: &mut ByteReader<'_>,
    (width, height): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut ZstdFilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if width < BW || height < BH || width > 32767 || height > 32767 {
        return Err(BAD_BLOCK2D);
    }
    let bx_cnt = width.div_ceil(BW);
    let by_cnt = height.div_ceil(BH);
    let nblocks = bx_cnt * by_cnt;
    let ops_len = nblocks.div_ceil(4);
    let expected_raw_len = r.var_usize()?;
    let max_body = ops_len + nblocks * 4 + width * height * 3;
    if expected_raw_len < ops_len || expected_raw_len > max_body {
        return Err(BAD_BLOCK2D);
    }
    let frame = r.bytes(r.remaining())?;
    let data = scratch.decompress_exact(frame, expected_raw_len, shared)?;

    decode_block2d_data(data, width, height, output, stride, check_row)
}

/// Exact expanded block2d data length implied by its operation stream.
/// The shared fast-LZ registry uses this cap before decompressing a variable-length
/// body; the ordinary bounded-Zstd caller still decompresses to its explicit length.
pub(crate) fn block2d_data_len(data: &[u8], width: usize, height: usize) -> Result<usize, Error> {
    let c = block2d_counts(data, width, height)?;
    Ok(c.exact_len)
}

struct Block2dCounts {
    ops_len: usize,
    n_solid: usize,
    n_copy: usize,
    n_lit_px: usize,
    exact_len: usize,
}

fn block2d_counts(data: &[u8], width: usize, height: usize) -> Result<Block2dCounts, Error> {
    if width < BW || height < BH || width > 32767 || height > 32767 {
        return Err(BAD_BLOCK2D);
    }
    let bx_cnt = width.div_ceil(BW);
    let by_cnt = height.div_ceil(BH);
    let nblocks = bx_cnt.checked_mul(by_cnt).ok_or(Error::TooLarge)?;
    let ops_len = nblocks.div_ceil(4);
    if data.len() < ops_len {
        return Err(BAD_BLOCK2D);
    }
    let ops = &data[..ops_len];
    validate_ops_tail(ops, nblocks)?;

    let mut n_solid = 0usize;
    let mut n_copy = 0usize;
    let mut n_lit_px = 0usize;
    let mut bidx = 0usize;
    for by_i in 0..by_cnt {
        let bh = BH.min(height - by_i * BH);
        for bx_i in 0..bx_cnt {
            let bw = BW.min(width - bx_i * BW);
            match block_op(ops, bidx) {
                OP_SOLID => n_solid += 1,
                OP_COPY2D => n_copy += 1,
                OP_COPY2D_RES => {
                    n_copy += 1;
                    n_lit_px = n_lit_px.checked_add(bw * bh).ok_or(Error::TooLarge)?;
                }
                _ => n_lit_px = n_lit_px.checked_add(bw * bh).ok_or(Error::TooLarge)?,
            }
            bidx += 1;
        }
    }
    let exact_len = ops_len
        .checked_add(n_solid.checked_mul(3).ok_or(Error::TooLarge)?)
        .and_then(|n| n.checked_add(n_copy.checked_mul(4)?))
        .and_then(|n| n.checked_add(n_lit_px.checked_mul(3)?))
        .ok_or(Error::TooLarge)?;
    Ok(Block2dCounts {
        ops_len,
        n_solid,
        n_copy,
        n_lit_px,
        exact_len,
    })
}

/// Decode an already-expanded block2d body. All copy rectangles and stream
/// lengths are validated before the first output byte is written.
pub(crate) fn decode_block2d_data(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let c = block2d_counts(data, width, height)?;
    if data.len() != c.exact_len {
        return Err(BAD_BLOCK2D);
    }
    let ops_len = c.ops_len;
    let n_solid = c.n_solid;
    let n_copy = c.n_copy;
    let n_lit_px = c.n_lit_px;
    let bx_cnt = width.div_ceil(BW);
    let by_cnt = height.div_ceil(BH);
    let ops = &data[..ops_len];
    let mut pos = ops_len;
    let solid_g = &data[pos..pos + n_solid];
    pos += n_solid;
    let solid_dr = &data[pos..pos + n_solid];
    pos += n_solid;
    let solid_db = &data[pos..pos + n_solid];
    pos += n_solid;
    let dx_lo = &data[pos..pos + n_copy];
    pos += n_copy;
    let dx_hi = &data[pos..pos + n_copy];
    pos += n_copy;
    let dy_lo = &data[pos..pos + n_copy];
    pos += n_copy;
    let dy_hi = &data[pos..pos + n_copy];
    pos += n_copy;
    let lit_g = &data[pos..pos + n_lit_px];
    pos += n_lit_px;
    let lit_dr = &data[pos..pos + n_lit_px];
    pos += n_lit_px;
    let lit_db = &data[pos..pos + n_lit_px];

    // Validate all copy coordinates before touching output.
    let mut ci = 0usize;
    let mut bidx = 0usize;
    for by_i in 0..by_cnt {
        let by = by_i * BH;
        let bh = BH.min(height - by);
        for bx_i in 0..bx_cnt {
            let bx = bx_i * BW;
            let bw = BW.min(width - bx);
            let op = block_op(ops, bidx);
            if op == OP_COPY2D || op == OP_COPY2D_RES {
                let dx = i16::from_le_bytes([dx_lo[ci], dx_hi[ci]]) as i32;
                let dy = u16::from_le_bytes([dy_lo[ci], dy_hi[ci]]) as usize;
                if dy > by {
                    return Err(BAD_BLOCK2D);
                }
                let sy = by - dy;
                let sx_i = bx as i32 - dx;
                if sx_i < 0 {
                    return Err(BAD_BLOCK2D);
                }
                let sx = sx_i as usize;
                if sx + bw > width || sy + bh > height {
                    return Err(BAD_BLOCK2D);
                }
                let causal = (sy + bh <= by) || (sy == by && sx + bw <= bx);
                if !causal {
                    return Err(BAD_BLOCK2D);
                }
                ci += 1;
            }
            bidx += 1;
        }
    }

    // Pass 2: fast block-granular reconstruction directly into `output`.
    let mut si = 0usize;
    let mut ci = 0usize;
    let mut li = 0usize;
    let mut bidx = 0usize;
    let mut row_tmp = [0u8; BW * 3];
    for by_i in 0..by_cnt {
        let by = by_i * BH;
        let bh = BH.min(height - by);
        for _ in 0..bh {
            check_row()?;
        }
        for bx_i in 0..bx_cnt {
            let bx = bx_i * BW;
            let bw = BW.min(width - bx);
            let bw3 = bw * 3;
            match block_op(ops, bidx) {
                OP_SOLID => {
                    let g = solid_g[si];
                    let color = [
                        solid_dr[si].wrapping_add(g),
                        g,
                        solid_db[si].wrapping_add(g),
                    ];
                    si += 1;
                    for r in 0..bh {
                        let dst = &mut output[(by + r) * stride + bx * 3..][..bw3];
                        for px in dst.as_chunks_mut::<3>().0 {
                            *px = color;
                        }
                    }
                }
                OP_COPY2D => {
                    let dx = i16::from_le_bytes([dx_lo[ci], dx_hi[ci]]) as i32;
                    let dy = u16::from_le_bytes([dy_lo[ci], dy_hi[ci]]) as usize;
                    ci += 1;
                    let sx = (bx as i32 - dx) as usize;
                    let sy = by - dy;
                    for r in 0..bh {
                        let src_off = (sy + r) * stride + sx * 3;
                        let dst_off = (by + r) * stride + bx * 3;
                        row_tmp[..bw3].copy_from_slice(&output[src_off..src_off + bw3]);
                        output[dst_off..dst_off + bw3].copy_from_slice(&row_tmp[..bw3]);
                    }
                }
                OP_COPY2D_RES => {
                    let dx = i16::from_le_bytes([dx_lo[ci], dx_hi[ci]]) as i32;
                    let dy = u16::from_le_bytes([dy_lo[ci], dy_hi[ci]]) as usize;
                    ci += 1;
                    let sx = (bx as i32 - dx) as usize;
                    let sy = by - dy;
                    for r in 0..bh {
                        let src_off = (sy + r) * stride + sx * 3;
                        let dst_off = (by + r) * stride + bx * 3;
                        row_tmp[..bw3].copy_from_slice(&output[src_off..src_off + bw3]);
                        for (x, px) in row_tmp[..bw3].as_chunks_mut::<3>().0.iter_mut().enumerate()
                        {
                            let idx = li + x;
                            let eg = lit_g[idx];
                            let er = lit_dr[idx].wrapping_add(eg);
                            let eb = lit_db[idx].wrapping_add(eg);
                            px[0] = px[0].wrapping_add(er);
                            px[1] = px[1].wrapping_add(eg);
                            px[2] = px[2].wrapping_add(eb);
                        }
                        li += bw;
                        output[dst_off..dst_off + bw3].copy_from_slice(&row_tmp[..bw3]);
                    }
                }
                _ => {
                    for r in 0..bh {
                        let dst = &mut output[(by + r) * stride + bx * 3..][..bw3];
                        for (x, px) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            let idx = li + x;
                            let g = lit_g[idx];
                            *px = [lit_dr[idx].wrapping_add(g), g, lit_db[idx].wrapping_add(g)];
                        }
                        li += bw;
                    }
                }
            }
            bidx += 1;
        }
    }
    Ok(())
}
