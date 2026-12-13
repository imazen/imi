//! 2D pixel-aligned `8×8` block/glyph copy filter (`KIND_BLOCK2D = 8`)
//! over a single-segment Zstd group frame.
//!
//! Targets clean rendered text (`document`), repeated UI icons/chrome
//! (`screen-web`), and sparse plots where WebP's 2D LZ77 beats 1D scanline
//! filters, while keeping decode block-granular (1 op per 64 pixels) with
//! zero per-pixel LZ match replay and zero extra history buffer.

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

#[cfg(feature = "encode")]
use super::block2d_search::{Block2dSearcher, Block2dWindow, BlockMatch, BlockSearchArgs};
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
const FIXED_NEAR_VECS: [(i32, i32); 5] = [(8, 0), (0, 8), (16, 0), (0, 16), (8, 8)];

#[cfg(feature = "encode")]
#[inline]
fn block8_lit_sad(dst: &[[u32; 8]; 8]) -> u32 {
    let mut sad = 0u32;
    for row in dst {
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
#[inline]
fn push_recent_vec(recent: &mut [(i32, i32); 4], len: &mut usize, v: (i32, i32)) {
    if let Some(pos) = recent[..*len].iter().position(|&x| x == v) {
        recent[..=pos].rotate_right(1);
        return;
    }
    if *len < 4 {
        recent[..=*len].rotate_right(1);
        recent[0] = v;
        *len += 1;
    } else {
        recent.rotate_right(1);
        recent[0] = v;
    }
}

#[cfg(feature = "encode")]
fn try_vec_filled<T: Copy>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    v.resize(len, value);
    Ok(v)
}

/// Build the uncompressed body for `KIND_BLOCK2D` (RGB8 group) with zero hash
/// tables, using SIMD brute-force causal window search seeded by neighbor and
/// recent accepted vectors.
///
/// Returns `Ok(None)` if dimensions are smaller than `8×8` or if `require_hits`
/// is true and fewer than 10% of blocks are solid/copied.
#[cfg(feature = "encode")]
pub(crate) fn try_build_block2d_body(
    pixels: &[u32],
    width: usize,
    height: usize,
    require_hits: bool,
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    try_build_block2d_body_with_window(
        pixels,
        width,
        height,
        require_hits,
        Block2dWindow::DEFAULT,
        pulse,
    )
}

#[cfg(feature = "encode")]
pub(crate) fn try_build_block2d_body_fast(
    pixels: &[u32],
    width: usize,
    height: usize,
    require_hits: bool,
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    try_build_block2d_body_with_window(
        pixels,
        width,
        height,
        require_hits,
        Block2dWindow::FAST,
        pulse,
    )
}

#[cfg(feature = "encode")]
pub(crate) fn try_build_block2d_body_with_window(
    pixels: &[u32],
    width: usize,
    height: usize,
    require_hits: bool,
    window: Block2dWindow,
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    if width < BW || height < BH || width > 32767 || height > 32767 {
        return Ok(None);
    }
    let bx_cnt = width.div_ceil(BW);
    let by_cnt = height.div_ceil(BH);
    let nblocks = bx_cnt.checked_mul(by_cnt).ok_or(Error::TooLarge)?;
    let min_hits = nblocks.div_ceil(10);

    // Neighbor vector rows only (zero hash tables): 2 * bx_cnt * 4 bytes (<= 16 KiB).
    let mut prev_row_vecs = try_vec_filled(bx_cnt, (0i16, 0u16))?;
    let mut cur_row_vecs = try_vec_filled(bx_cnt, (0i16, 0u16))?;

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

    let mut recent_vecs = [(0i32, 0i32); 4];
    let mut recent_len = 0usize;
    let mut hits = 0usize;

    let searcher = Block2dSearcher::detect();
    let mut bidx = 0usize;
    for by_i in 0..by_cnt {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let by = by_i * BH;
        let bh = BH.min(height - by);
        cur_row_vecs.fill((0i16, 0u16));

        for bx_i in 0..bx_cnt {
            // Exact early-exit when remaining blocks cannot reach 10% hit gate.
            if require_hits && hits + (nblocks - bidx) < min_hits {
                return Ok(None);
            }
            let bx = bx_i * BW;
            let bw = BW.min(width - bx);
            let full_grid = bw == BW && bh == BH;

            // 1. Emit solid blocks before any search; record the first pixel
            //    differing from `(0, 0)` so exact-match SIMD rejects background
            //    regions immediately.
            let first = pixels[by * width + bx];
            let mut diff_rc = None;
            'sol: for r in 0..bh {
                let row = &pixels[(by + r) * width + bx..][..bw];
                for (c, &p) in row.iter().enumerate() {
                    if p != first {
                        diff_rc = Some((r, c));
                        break 'sol;
                    }
                }
            }
            let Some((diff_r, diff_c)) = diff_rc else {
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
            };

            // 2. For full 8x8 blocks, try neighbor vectors (left, above,
            //    above-left, above-right), last-4 accepted, short fixed offsets,
            //    then bounded causal SIMD window search (zero hash tables).
            let match_res = if full_grid {
                let dst: [[u32; 8]; 8] = core::array::from_fn(|r| {
                    <[u32; 8]>::try_from(&pixels[(by + r) * width + bx..][..8]).unwrap()
                });
                let lit_cost = block8_lit_sad(&dst);

                let mut preds = [(0i32, 0i32); 13];
                let mut plen = 0usize;
                if bx_i > 0 {
                    let (vx, vy) = cur_row_vecs[bx_i - 1];
                    if vx != 0 || vy != 0 {
                        preds[plen] = (i32::from(vx), i32::from(vy));
                        plen += 1;
                    }
                }
                if by_i > 0 {
                    for nx in [
                        Some(bx_i),
                        bx_i.checked_sub(1),
                        (bx_i + 1 < bx_cnt).then_some(bx_i + 1),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        let (vx, vy) = prev_row_vecs[nx];
                        if vx != 0 || vy != 0 {
                            preds[plen] = (i32::from(vx), i32::from(vy));
                            plen += 1;
                        }
                    }
                }
                for &v in &recent_vecs[..recent_len] {
                    preds[plen] = v;
                    plen += 1;
                }
                for &v in &FIXED_NEAR_VECS {
                    preds[plen] = v;
                    plen += 1;
                }
                searcher.search(
                    &BlockSearchArgs {
                        dst: &dst,
                        pixels,
                        width,
                        height,
                        bx,
                        by,
                        lit_cost,
                        diff_r,
                        diff_c,
                        window,
                    },
                    &preds[..plen],
                )
            } else {
                BlockMatch::None
            };

            if let BlockMatch::Exact(sx, sy) = match_res {
                set_block_op(&mut ops, bidx, OP_COPY2D);
                let dx_i = bx as i32 - sx as i32;
                let dy_u = by - sy;
                push_recent_vec(&mut recent_vecs, &mut recent_len, (dx_i, dy_u as i32));
                let dx = dx_i as i16;
                let dy = dy_u as u16;
                cur_row_vecs[bx_i] = (dx, dy);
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
            } else if let BlockMatch::Near(sx, sy) = match_res {
                set_block_op(&mut ops, bidx, OP_COPY2D_RES);
                let dx_i = bx as i32 - sx as i32;
                let dy_u = by - sy;
                push_recent_vec(&mut recent_vecs, &mut recent_len, (dx_i, dy_u as i32));
                let dx = dx_i as i16;
                let dy = dy_u as u16;
                cur_row_vecs[bx_i] = (dx, dy);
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
        core::mem::swap(&mut prev_row_vecs, &mut cur_row_vecs);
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
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    try_build_block2d_body(pixels, width, height, require_hits, pulse)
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

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;

    fn pack_u32(rgb: &[u8]) -> Vec<u32> {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .map(|&[r, g, b]| u32::from_le_bytes([r, g, b, 0]))
            .collect()
    }

    #[test]
    fn grid_exact_solid_and_recent_fixed_near_copies_roundtrip() {
        // 32x24 RGB8 = 4x3 grid of 8x8 blocks:
        // Row 0: [solid, textured A, solid, textured A (exact grid copy dx=16,dy=0)]
        // Row 1: [textured B, textured A + tiny delta (near copy via fixed (0,8)),
        //         textured B + tiny delta (near copy via recent (16,0)), textured A (exact)]
        // Row 2: [textured A (exact), textured B (exact), textured A + tiny delta (fixed (8,8)), solid]
        let (w, h) = (32usize, 24usize);
        let mut rgb = vec![0u8; w * h * 3];
        let mut fill_block = |bx: usize, by: usize, f: &dyn Fn(usize, usize) -> [u8; 3]| {
            for r in 0..8 {
                for c in 0..8 {
                    let off = ((by + r) * w + (bx + c)) * 3;
                    rgb[off..off + 3].copy_from_slice(&f(c, r));
                }
            }
        };
        let tex_a = |c: usize, r: usize| {
            [
                ((c * 29 + r * 43 + 17) & 0xff) as u8,
                ((c * 53 + r * 19 + 71) & 0xff) as u8,
                ((c * 13 + r * 61 + 123) & 0xff) as u8,
            ]
        };
        let tex_b = |c: usize, r: usize| {
            [
                ((c * 71 + r * 11 + 5) & 0xff) as u8,
                ((c * 17 + r * 83 + 29) & 0xff) as u8,
                ((c * 41 + r * 37 + 97) & 0xff) as u8,
            ]
        };
        let tex_a_near = |c: usize, r: usize| {
            let mut p = tex_a(c, r);
            if c == 3 && r == 4 {
                p[1] = p[1].wrapping_add(1);
            }
            p
        };
        let tex_b_near = |c: usize, r: usize| {
            let mut p = tex_b(c, r);
            if c == 5 && r == 2 {
                p[0] = p[0].wrapping_add(1);
            }
            p
        };
        fill_block(0, 0, &|_, _| [10, 20, 30]);
        fill_block(8, 0, &tex_a);
        fill_block(16, 0, &|_, _| [10, 20, 30]);
        fill_block(24, 0, &tex_a);

        fill_block(0, 8, &tex_b);
        fill_block(8, 8, &tex_a_near);
        fill_block(16, 8, &tex_b_near);
        fill_block(24, 8, &tex_a);

        fill_block(0, 16, &tex_a);
        fill_block(8, 16, &tex_b);
        fill_block(16, 16, &tex_a_near);
        fill_block(24, 16, &|_, _| [90, 80, 70]);

        let px = pack_u32(&rgb);
        let body = try_build_block2d_body(&px, w, h, true, &how_far::NoPulse)
            .unwrap()
            .unwrap();
        let ops_len = (4 * 3usize).div_ceil(4);
        let ops = &body[..ops_len];
        // Block 0 & 2: solid; block 3: exact copy (dx=16, dy=0); block 5: near copy (fixed (0,8));
        // block 6: near copy via recent accepted vector (16, 0).
        assert_eq!(block_op(ops, 0), OP_SOLID);
        assert_eq!(block_op(ops, 2), OP_SOLID);
        assert_eq!(block_op(ops, 3), OP_COPY2D);
        assert_eq!(block_op(ops, 5), OP_COPY2D_RES);
        assert_eq!(block_op(ops, 6), OP_COPY2D_RES);

        let mut out = vec![0u8; rgb.len()];
        decode_block2d_data(&body, w, h, &mut out, w * 3, &mut || Ok(())).unwrap();
        assert_eq!(out, rgb);
    }

    #[test]
    fn decoder_still_accepts_non_grid_aligned_old_encoder_vectors() {
        // 16x16 (2x2 blocks): blocks 0 and 1 are literals, block 2 copies from
        // non-grid offset (sx=3, sy=1 => dx=-3, dy=7? Wait: sy+8<=by requires sy=0,
        // so use 24x24 where block (8,16) copies from (sx=3, sy=5) => dx=5, dy=11,
        // and block (16,16) does OP_COPY2D_RES from (sx=19-?, say sx=11, sy=3) => dx=5, dy=13).
        let (w, h) = (24usize, 24usize);
        let mut expected = vec![0u8; w * h * 3];
        // Fill first 2 block-rows (y=0..16) with arbitrary distinct pixels.
        for y in 0..16 {
            for x in 0..w {
                let off = (y * w + x) * 3;
                expected[off] = (x * 11 + y * 7 + 3) as u8;
                expected[off + 1] = (x * 5 + y * 13 + 19) as u8;
                expected[off + 2] = (x * 17 + y * 3 + 41) as u8;
            }
        }
        // Block (0,16): solid [7, 11, 13]
        for r in 0..8 {
            for c in 0..8 {
                let off = ((16 + r) * w + c) * 3;
                expected[off..off + 3].copy_from_slice(&[7, 11, 13]);
            }
        }
        // Block (8,16): exact copy from non-grid (sx=3, sy=5) => dx = 8 - 3 = 5, dy = 16 - 5 = 11
        for r in 0..8 {
            for c in 0..8 {
                let s = ((5 + r) * w + (3 + c)) * 3;
                let d = ((16 + r) * w + (8 + c)) * 3;
                let px = [expected[s], expected[s + 1], expected[s + 2]];
                expected[d..d + 3].copy_from_slice(&px);
            }
        }
        // Block (16,16): residual copy from non-grid (sx=13, sy=3) => dx = 16 - 13 = 3, dy = 16 - 3 = 13,
        // with residual +1 on green everywhere.
        for r in 0..8 {
            for c in 0..8 {
                let s = ((3 + r) * w + (13 + c)) * 3;
                let d = ((16 + r) * w + (16 + c)) * 3;
                let px = [
                    expected[s].wrapping_add(1),
                    expected[s + 1].wrapping_add(1),
                    expected[s + 2].wrapping_add(1),
                ];
                expected[d..d + 3].copy_from_slice(&px);
            }
        }

        // Hand-assemble the kind-8 body (9 blocks => 3 ops bytes).
        let mut ops = [0u8; 3];
        for i in 0..6 {
            set_block_op(&mut ops, i, OP_LITERAL);
        }
        set_block_op(&mut ops, 6, OP_SOLID);
        set_block_op(&mut ops, 7, OP_COPY2D);
        set_block_op(&mut ops, 8, OP_COPY2D_RES);

        let mut body = Vec::new();
        body.extend_from_slice(&ops);
        // 1 solid: [7, 11, 13] -> g=11, dr=7-11=252, db=13-11=2
        body.extend_from_slice(&[11u8, 7u8.wrapping_sub(11), 13u8.wrapping_sub(11)]);
        // 2 copies: (dx=5, dy=11) and (dx=3, dy=13)
        let dxs = [5i16, 3i16];
        let dys = [11u16, 13u16];
        for d in dxs {
            body.push(d.to_le_bytes()[0]);
        }
        for d in dxs {
            body.push(d.to_le_bytes()[1]);
        }
        for d in dys {
            body.push(d.to_le_bytes()[0]);
        }
        for d in dys {
            body.push(d.to_le_bytes()[1]);
        }
        // Literals for blocks 0..6, then residuals for block 8 (eg=1, er=0, eb=0).
        let (mut lg, mut ldr, mut ldb) = (Vec::new(), Vec::new(), Vec::new());
        for by_i in 0..2 {
            for bx_i in 0..3 {
                for r in 0..8 {
                    for c in 0..8 {
                        let off = ((by_i * 8 + r) * w + (bx_i * 8 + c)) * 3;
                        let (rv, gv, bv) = (expected[off], expected[off + 1], expected[off + 2]);
                        lg.push(gv);
                        ldr.push(rv.wrapping_sub(gv));
                        ldb.push(bv.wrapping_sub(gv));
                    }
                }
            }
        }
        for _ in 0..64 {
            lg.push(1);
            ldr.push(0);
            ldb.push(0);
        }
        body.extend_from_slice(&lg);
        body.extend_from_slice(&ldr);
        body.extend_from_slice(&ldb);

        let mut out = vec![0u8; expected.len()];
        decode_block2d_data(&body, w, h, &mut out, w * 3, &mut || Ok(())).unwrap();
        assert_eq!(out, expected);

        // Brute-force window search also discovers the non-grid-aligned exact copy
        // (dx=5, dy=11) and near copy (dx=3, dy=13) directly without hash tables.
        let enc_px = pack_u32(&expected);
        let enc_body = try_build_block2d_body(&enc_px, w, h, true, &how_far::NoPulse)
            .unwrap()
            .unwrap();
        let enc_ops = &enc_body[..3];
        assert_eq!(block_op(enc_ops, 6), OP_SOLID);
        assert_eq!(block_op(enc_ops, 7), OP_COPY2D);
        assert_eq!(block_op(enc_ops, 8), OP_COPY2D_RES);
        let mut enc_out = vec![0u8; expected.len()];
        decode_block2d_data(&enc_body, w, h, &mut enc_out, w * 3, &mut || Ok(())).unwrap();
        assert_eq!(enc_out, expected);

        // Cancellation via how-far must abort promptly with Error::Cancelled.
        struct Stopped;
        impl how_far::Stop for Stopped {
            fn check(&self) -> Result<(), how_far::StopReason> {
                Err(how_far::StopReason::Cancelled)
            }
        }
        let stop = how_far::StopOnly::new(Stopped);
        let err = try_build_block2d_body(&enc_px, w, h, false, &stop).unwrap_err();
        assert!(
            matches!(err, Error::Cancelled),
            "expected Cancelled, got {err:?}"
        );
    }
}
