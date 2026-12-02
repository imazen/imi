//! Direct reversible lossless filters over single-segment Zstd group frames.
//!
//! Uses group mode byte `FILTER_MODE = 4` so existing `MODE = 3` (`lz.rs`) files
//! remain byte-for-byte unchanged while direct-Zstd filters avoid per-pixel LZ
//! match replay and history buffers. Supports RGB8, Gray8, RGBA8, and U16/F16
//! with fused 1-row L1 ring-buffer multi-ISA SIMD reconstruction.

#[cfg(feature = "lab-zstd")]
use alloc::vec;
#[cfg(feature = "lab-zstd")]
use alloc::vec::Vec;

use super::block2d;
use super::filter_simd::{
    self, PAL_NONE, PAL_SUB, PAL_UP, PAL_XOR_UP, ROW_AVG, ROW_GRAD, ROW_NONE, ROW_SUB, ROW_UP,
    unpack_cross_coeffs,
};
#[cfg(feature = "lab-zstd")]
use super::filter_simd::{ROW_MED, ROW_PAETH, avg_u8, med_u8, paeth_u8};
#[cfg(feature = "lab-zstd")]
use super::filter_simd::{pack_cross_coeffs, shift_add_g, shift_add_r};
use super::zstd_group::{self, SharedZstdContext};
#[cfg(feature = "lab-zstd")]
use crate::put_varint;
use crate::{ByteReader, Channels, Error, SampleType};

pub(crate) const FILTER_MODE: u8 = 4;

// Original RGB8 filter kinds (0..=7, wire-compatible).
const KIND_RAW_PLANES: u8 = 0;
const KIND_PALETTE_BYTE: u8 = 1;
const KIND_PALETTE_PACKED: u8 = 2;
const KIND_PALETTE_ROW_XOR: u8 = 3;
const KIND_UP_PLANES: u8 = 4;
const KIND_SG_PLANES: u8 = 5;
const KIND_SG_UP_PLANES: u8 = 6;
const KIND_SG_SUB_PLANES: u8 = 7;

// V2 cutting-edge RGB8 filter kinds (8..=13).
const KIND_SG_GRAD_PLANES: u8 = 8;
const KIND_SG_ROWMIX_PLANES: u8 = 9;
const KIND_CROSS_ROWMIX_PLANES: u8 = 10;
const KIND_PACKED_ROWMIX: u8 = 11;
const KIND_ROW_INTERLEAVED_ROWMIX: u8 = 12;
const KIND_PALETTE_ROW_MIX: u8 = 13;

// Extended pixel-format filter kinds (14..=17).
const KIND_GRAY8_ROWMIX: u8 = 14;
const KIND_GRAY8_RAW: u8 = 15;
const KIND_RGBA8_FILTER: u8 = 16;
const KIND_WIDE16_SPLIT: u8 = 17;

// V3 WebP/PNG parity filter kinds (18..=21).
const KIND_SG_ROWMIX6_PLANES: u8 = 18;
const KIND_PACKED_ROWMIX6: u8 = 19;
const KIND_BLOCK2D_ZSTD: u8 = 20;
const KIND_GLOBAL_PALETTE_ROW_MIX: u8 = 21;

const RGBA_SUB_OPAQUE_RGB: u8 = 0;
const RGBA_SUB_PALETTE: u8 = 1;
const RGBA_SUB_4PLANE_ROWMIX: u8 = 2;
const RGBA_SUB_PACKED_ROWMIX: u8 = 3;

const BAD_FILTER: Error = Error::Corrupt("experimental LZ Zstd filter group");

/// Reversible direct-Zstd preprocessing strategy for V4 lab groups.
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
    /// Luminance-sorted palette (<=256 colors) with 1-byte indices and per-row
    /// `{None, XOR-Up, Sub, Up}` -> Zstd; falls back to `RawPlanes` when >256 colors.
    PaletteSortedRowMix,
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
    /// Modular Subtract-Green + separable 2D `Grad` (`W + N - NW` mod 256) -> Zstd.
    SubtractGreenGradPlanes,
    /// Modular Subtract-Green + per-row `{None, Sub, Up, Grad}` -> Zstd.
    SubtractGreenRowMixPlanes,
    /// Group-fitted Q2 shift-add cross-color + per-row `{None, Sub, Up, Grad}` -> Zstd.
    CrossColorRowMixPlanes,
    /// Packed interleaved RGB + optional SG + per-row `{None, Sub3, Up, Grad3}` -> Zstd.
    PackedRowMix,
    /// Row-interleaved `[p0_row][p1_row][p2_row]` + optional SG + per-row `{None, Sub, Up, Grad}` -> Zstd.
    RowInterleavedRowMix,
    /// Edge-adaptive 7-predictor `{None, Sub, Up, Grad, Paeth, MED, Avg}` (planar SG & packed).
    PaethRowMix,
    /// Arbitrary `(x, y)` pixel-aligned `8×8` 2D glyph/block copy + solid fill + residual -> Zstd.
    Block2D,
    /// V1 per-group smallest among all zero-horizontal-dependency filters.
    AutoNoSub,
    /// V1 per-group smallest among all V1 filters including `SubtractGreenSubPlanes`.
    AutoAll,
    /// V2 brute-force per-group smallest across all V1 + V2 filters at target level.
    AutoV2All,
    /// V2 fast 2-stage selector: screens candidates at Zstd L1 with a reused CCtx,
    /// then compresses only the winning candidate at target level.
    AutoV2Fast,
    /// V3 brute-force selector adding Paeth/MED/Avg RowMix, 2D block copy,
    /// shared global palette, and shared per-file Zstd dictionary.
    AutoV3All,
    /// V3 fast 2-stage selector adding Paeth/MED/Avg RowMix, 2D block copy,
    /// shared global palette, and shared per-file Zstd dictionary.
    AutoV3Fast,
}

impl ZstdFilter {
    #[cfg(feature = "lab-zstd")]
    pub(super) fn uses_v3_shared(self) -> bool {
        matches!(self, Self::AutoV3All | Self::AutoV3Fast | Self::Block2D)
    }
}

#[inline]
fn row_modes4_bytes(height: usize) -> usize {
    height.div_ceil(2)
}

#[inline]
fn row_mode4(modes: &[u8], y: usize) -> u8 {
    (modes[y >> 1] >> ((y & 1) * 4)) & 0x0f
}

#[cfg(feature = "lab-zstd")]
#[inline]
fn set_row_mode4(modes: &mut [u8], y: usize, mode: u8) {
    modes[y >> 1] |= (mode & 0x0f) << ((y & 1) * 4);
}

#[inline]
fn validate_row_modes4(modes: &[u8], height: usize) -> Result<(), Error> {
    if modes.is_empty() {
        return Err(BAD_FILTER);
    }
    let m0 = row_mode4(modes, 0);
    if m0 != ROW_NONE && m0 != ROW_SUB {
        return Err(BAD_FILTER);
    }
    for y in 1..height {
        if row_mode4(modes, y) > ROW_AVG {
            return Err(BAD_FILTER);
        }
    }
    if (height & 1) != 0 && (modes[modes.len() - 1] & 0xf0) != 0 {
        return Err(BAD_FILTER);
    }
    Ok(())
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
fn row_modes2_bytes(height: usize) -> usize {
    height.div_ceil(4)
}

#[inline]
fn row_mode2(modes: &[u8], y: usize) -> u8 {
    (modes[y >> 2] >> ((y & 3) * 2)) & 3
}

#[cfg(feature = "lab-zstd")]
#[inline]
fn set_row_mode2(modes: &mut [u8], y: usize, mode: u8) {
    modes[y >> 2] |= (mode & 3) << ((y & 3) * 2);
}

#[inline]
fn validate_row_modes2(modes: &[u8], height: usize, palette_mode: bool) -> Result<(), Error> {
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
        // Row 0 cannot use vertical modes (ROW_UP = 2 or ROW_GRAD = 3).
        if m0 == ROW_UP || m0 == ROW_GRAD {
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

// =============================================================================
// Encoder
// =============================================================================

#[cfg(feature = "lab-zstd")]
#[derive(Clone)]
pub(super) struct Candidate {
    pub(super) header: Vec<u8>,
    pub(super) body: Vec<u8>,
}

#[cfg(feature = "lab-zstd")]
impl Candidate {
    pub(super) fn emit_with(
        &self,
        comp: &mut zstd_group::GroupCompressor,
    ) -> Result<Vec<u8>, Error> {
        if self.body.is_empty() {
            return Ok(self.header.clone());
        }
        let mut out = Vec::with_capacity(self.header.len() + self.body.len() / 2 + 64);
        out.extend_from_slice(&self.header);
        comp.compress(&mut out, &self.body)?;
        Ok(out)
    }

    pub(super) fn emit(&self, level: i32) -> Result<Vec<u8>, Error> {
        if self.body.is_empty() {
            return Ok(self.header.clone());
        }
        let mut comp = zstd_group::GroupCompressor::new(level)?;
        self.emit_with(&mut comp)
    }
}

/// Whole-image luminance-sorted RGB8 palette (`<= 256` colors) with O(1) lookup.
#[cfg(feature = "lab-zstd")]
pub(super) struct GlobalPalette {
    pub(super) colors: Vec<[u8; 3]>,
    keys: [u32; 512],
    vals: [u8; 512],
}

#[cfg(feature = "lab-zstd")]
impl GlobalPalette {
    pub(super) fn find(pixels: &[u8], stride: usize, width: usize, height: usize) -> Option<Self> {
        let mut keys = [u32::MAX; 512];
        let mut vals = [0u8; 512];
        let mut raw_pal: Vec<[u8; 3]> = Vec::new();
        for y in 0..height {
            let row = &pixels[y * stride..][..width * 3];
            for &[r, g, b] in row.as_chunks::<3>().0 {
                let p = u32::from_le_bytes([r, g, b, 0]);
                let mut slot = ((p.wrapping_mul(0x9e37_79b1)) >> 23) as usize & 511;
                loop {
                    let k = keys[slot];
                    if k == p {
                        break;
                    }
                    if k == u32::MAX {
                        if raw_pal.len() >= 256 {
                            return None;
                        }
                        keys[slot] = p;
                        vals[slot] = raw_pal.len() as u8;
                        raw_pal.push([r, g, b]);
                        break;
                    }
                    slot = (slot + 1) & 511;
                }
            }
        }
        if raw_pal.is_empty() {
            return None;
        }
        let n = raw_pal.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| {
            let [r, g, b] = raw_pal[i];
            let luma = 77u32 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b);
            (luma, g, r, b)
        });
        let mut colors = Vec::with_capacity(n);
        let mut new_keys = [u32::MAX; 512];
        let mut new_vals = [0u8; 512];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            let [r, g, b] = raw_pal[old_idx];
            colors.push([r, g, b]);
            let p = u32::from_le_bytes([r, g, b, 0]);
            let mut slot = ((p.wrapping_mul(0x9e37_79b1)) >> 23) as usize & 511;
            while new_keys[slot] != u32::MAX {
                slot = (slot + 1) & 511;
            }
            new_keys[slot] = p;
            new_vals[slot] = new_idx as u8;
        }
        Some(Self {
            colors,
            keys: new_keys,
            vals: new_vals,
        })
    }

    #[inline]
    fn lookup(&self, p: u32) -> u8 {
        let mut slot = ((p.wrapping_mul(0x9e37_79b1)) >> 23) as usize & 511;
        loop {
            if self.keys[slot] == p {
                return self.vals[slot];
            }
            slot = (slot + 1) & 511;
        }
    }
}

#[cfg(feature = "lab-zstd")]
fn select_best_candidate_with_raw(
    mut candidates: Vec<Candidate>,
    level: i32,
    two_stage: bool,
) -> Result<(Candidate, Vec<u8>), Error> {
    debug_assert!(!candidates.is_empty());
    // Instant shortcut: solid 0-byte payload (e.g. 1-color palette) always wins.
    if let Some(pos) = candidates.iter().position(|c| c.body.is_empty()) {
        let best = candidates.swap_remove(pos);
        let pkt = best.header.clone();
        return Ok((best, pkt));
    }
    if candidates.len() == 1 {
        let best = candidates.pop().unwrap();
        let pkt = best.emit(level)?;
        return Ok((best, pkt));
    }
    if two_stage {
        let screen_level = level.min(1);
        let mut fast = zstd_group::GroupCompressor::new(screen_level)?;
        let mut best_idx = 0usize;
        let mut best_len = usize::MAX;
        let mut best_packet: Option<Vec<u8>> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if level <= 1 {
                let pkt = cand.emit_with(&mut fast)?;
                if pkt.len() < best_len {
                    best_len = pkt.len();
                    best_idx = idx;
                    best_packet = Some(pkt);
                }
            } else {
                let total = cand.header.len() + fast.compressed_len(&cand.body)?;
                if total < best_len {
                    best_len = total;
                    best_idx = idx;
                }
            }
        }
        let best = candidates.swap_remove(best_idx);
        let pkt = match best_packet {
            Some(p) => p,
            None => best.emit(level)?,
        };
        Ok((best, pkt))
    } else {
        let mut comp = zstd_group::GroupCompressor::new(level)?;
        let mut best_idx = 0usize;
        let mut best_pkt = candidates[0].emit_with(&mut comp)?;
        for (idx, cand) in candidates.iter().enumerate().skip(1) {
            let pkt = cand.emit_with(&mut comp)?;
            if pkt.len() < best_pkt.len() {
                best_pkt = pkt;
                best_idx = idx;
            }
        }
        let best = candidates.swap_remove(best_idx);
        Ok((best, best_pkt))
    }
}

#[cfg(feature = "lab-zstd")]
pub(super) fn uses_global_palette(unit: &[u8]) -> bool {
    unit.len() >= 2 && unit[0] == FILTER_MODE && unit[1] == KIND_GLOBAL_PALETTE_ROW_MIX
}

#[cfg(feature = "lab-zstd")]
fn make_palette_first_seen(pixels: &[u32]) -> Option<(Vec<[u8; 3]>, Vec<u8>)> {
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
fn sort_palette_luminance(palette: &[[u8; 3]], indices: &[u8]) -> (Vec<[u8; 3]>, Vec<u8>) {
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

#[cfg(feature = "lab-zstd")]
fn make_rgba_palette(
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

/// Fast per-row residual energy proxy for `{None, Sub, Up, Grad}` row-mode selection.
///
/// Combines signed magnitude (`|x|`) with a transition bonus so flat runs
/// (which Zstd collapses into RLE / long matches) beat noisy small residuals.
#[cfg(feature = "lab-zstd")]
#[inline]
fn residual_cost(row: &[u8]) -> u64 {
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
fn split_cross_planes(pixels: &[u32], c_rg: u8, c_bg: u8, c_br: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = pixels.len();
    let mut g = Vec::with_capacity(n);
    let mut dr = Vec::with_capacity(n);
    let mut db = Vec::with_capacity(n);
    for &p in pixels {
        let [rv, gv, bv, _] = p.to_le_bytes();
        g.push(gv);
        dr.push(rv.wrapping_sub(shift_add_g(gv, c_rg)));
        db.push(
            bv.wrapping_sub(shift_add_g(gv, c_bg))
                .wrapping_sub(shift_add_r(rv, c_br)),
        );
    }
    (g, dr, db)
}

/// Fit reversible Q2 cross-color slopes `(c_rg, c_bg, c_br)` by minimizing
/// horizontal left-delta energy on a fast subsample of the group.
#[cfg(feature = "lab-zstd")]
fn fit_cross_coeffs(pixels: &[u32], width: usize) -> (u8, u8, u8) {
    let n = pixels.len();
    if n < 64 {
        return (4, 4, 0);
    }
    let step = (n / 2048).max(1);
    let mut best_rg = 4u8;
    let mut best_rg_cost = u64::MAX;
    for c_rg in 0u8..8 {
        let mut cost = 0u64;
        let mut i = 1;
        while i < n {
            if i % width != 0 {
                let [r, g, _, _] = pixels[i].to_le_bytes();
                let [pr, pg, _, _] = pixels[i - 1].to_le_bytes();
                let d0 = r.wrapping_sub(shift_add_g(g, c_rg));
                let d1 = pr.wrapping_sub(shift_add_g(pg, c_rg));
                cost += u64::from(d0.wrapping_sub(d1).cast_signed().unsigned_abs());
            }
            i += step;
        }
        if cost < best_rg_cost {
            best_rg_cost = cost;
            best_rg = c_rg;
        }
    }
    let mut best_bg = 4u8;
    let mut best_br = 0u8;
    let mut best_b_cost = u64::MAX;
    for c_bg in 0u8..8 {
        for c_br in 0u8..4 {
            let mut cost = 0u64;
            let mut i = 1;
            while i < n {
                if i % width != 0 {
                    let [r, g, b, _] = pixels[i].to_le_bytes();
                    let [pr, pg, pb, _] = pixels[i - 1].to_le_bytes();
                    let d0 = b
                        .wrapping_sub(shift_add_g(g, c_bg))
                        .wrapping_sub(shift_add_r(r, c_br));
                    let d1 = pb
                        .wrapping_sub(shift_add_g(pg, c_bg))
                        .wrapping_sub(shift_add_r(pr, c_br));
                    cost += u64::from(d0.wrapping_sub(d1).cast_signed().unsigned_abs());
                }
                i += step;
            }
            if cost < best_b_cost {
                best_b_cost = cost;
                best_bg = c_bg;
                best_br = c_br;
            }
        }
    }
    (best_rg, best_bg, best_br)
}

#[cfg(feature = "lab-zstd")]
fn build_three_planes_raw(kind: u8, p0: &[u8], p1: &[u8], p2: &[u8]) -> Candidate {
    let mut body = Vec::with_capacity(p0.len() * 3);
    body.extend_from_slice(p0);
    body.extend_from_slice(p1);
    body.extend_from_slice(p2);
    Candidate {
        header: vec![FILTER_MODE, kind],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_three_planes_up(
    kind: u8,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
    force_all_up: bool,
) -> Candidate {
    let mask_len = row_mask_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; mask_len + n * 3];
    let (mask, planes) = body.split_at_mut(mask_len);
    let (o0, rest) = planes.split_at_mut(n);
    let (o1, o2) = rest.split_at_mut(n);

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

    Candidate {
        header: vec![FILTER_MODE, kind],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_three_planes_sub(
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
    Candidate {
        header: vec![FILTER_MODE, kind],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_three_planes_grad(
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
        // Row 0: Sub
        let mut prev = 0u8;
        for x in 0..width {
            let s = src[x];
            dst[x] = s.wrapping_sub(prev);
            prev = s;
        }
        // Rows 1..H: Grad = Sub(Up(x)) = cur[x] - prev[x] - (cur[x-1] - prev[x-1])
        for y in 1..height {
            let cur = y * width;
            let up = cur - width;
            let mut prev_up = 0u8;
            for x in 0..width {
                let u = src[cur + x].wrapping_sub(src[up + x]);
                dst[cur + x] = u.wrapping_sub(prev_up);
                prev_up = u;
            }
        }
    }
    Candidate {
        header: vec![FILTER_MODE, kind],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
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
        ROW_PAETH => {
            let prev = prev.unwrap();
            let (mut w, mut nw) = (0u8, 0u8);
            for ((&s, &n), d) in cur.iter().zip(prev).zip(dst.iter_mut()) {
                *d = s.wrapping_sub(paeth_u8(w, n, nw));
                nw = n;
                w = s;
            }
        }
        ROW_MED => {
            let prev = prev.unwrap();
            let (mut w, mut nw) = (0u8, 0u8);
            for ((&s, &n), d) in cur.iter().zip(prev).zip(dst.iter_mut()) {
                *d = s.wrapping_sub(med_u8(w, n, nw));
                nw = n;
                w = s;
            }
        }
        _ => {
            let prev = prev.unwrap();
            let mut w = 0u8;
            for ((&s, &n), d) in cur.iter().zip(prev).zip(dst.iter_mut()) {
                *d = s.wrapping_sub(avg_u8(w, n));
                w = s;
            }
        }
    }
}

#[cfg(feature = "lab-zstd")]
fn build_three_planes_rowmix6(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let modes_len = row_modes4_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; modes_len + n * 3];
    let (modes, payload) = body.split_at_mut(modes_len);
    let mut bufs0 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut bufs1 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut bufs2 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];

    for y in 0..height {
        let cur = y * width;
        let r0 = &p0[cur..cur + width];
        let r1 = &p1[cur..cur + width];
        let r2 = &p2[cur..cur + width];
        bufs0[0].copy_from_slice(r0);
        bufs1[0].copy_from_slice(r1);
        bufs2[0].copy_from_slice(r2);
        filter_row_plane(ROW_SUB, r0, None, &mut bufs0[1]);
        filter_row_plane(ROW_SUB, r1, None, &mut bufs1[1]);
        filter_row_plane(ROW_SUB, r2, None, &mut bufs2[1]);
        let max_m = if y == 0 { 2 } else { 7 };
        if y > 0 {
            let prev = cur - width;
            let pr0 = &p0[prev..prev + width];
            let pr1 = &p1[prev..prev + width];
            let pr2 = &p2[prev..prev + width];
            for m in 2..7u8 {
                filter_row_plane(m, r0, Some(pr0), &mut bufs0[m as usize]);
                filter_row_plane(m, r1, Some(pr1), &mut bufs1[m as usize]);
                filter_row_plane(m, r2, Some(pr2), &mut bufs2[m as usize]);
            }
        }
        let mut best_m = 0usize;
        let mut best_cost = u64::MAX;
        for m in 0..max_m {
            let c = residual_cost(&bufs0[m]) + residual_cost(&bufs1[m]) + residual_cost(&bufs2[m]);
            if c < best_cost {
                best_cost = c;
                best_m = m;
            }
        }
        set_row_mode4(modes, y, best_m as u8);
        payload[cur..cur + width].copy_from_slice(&bufs0[best_m]);
        payload[n + cur..n + cur + width].copy_from_slice(&bufs1[best_m]);
        payload[2 * n + cur..2 * n + cur + width].copy_from_slice(&bufs2[best_m]);
    }
    Candidate {
        header: vec![FILTER_MODE, KIND_SG_ROWMIX6_PLANES],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_packed_rgb_rowmix6(pixels: &[u32], width: usize, height: usize, sg: bool) -> Candidate {
    let row_bytes = width * 3;
    let mut packed = vec![0u8; height * row_bytes];
    for (p, dst) in pixels.iter().zip(packed.as_chunks_mut::<3>().0) {
        let [r, g, b, _] = p.to_le_bytes();
        *dst = if sg {
            [r.wrapping_sub(g), g, b.wrapping_sub(g)]
        } else {
            [r, g, b]
        };
    }
    let modes_len = row_modes4_bytes(height);
    let mut body = vec![0u8; modes_len + height * row_bytes];
    let (modes, out) = body.split_at_mut(modes_len);
    let mut bufs = [
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
    ];
    for y in 0..height {
        let off = y * row_bytes;
        let cur = &packed[off..off + row_bytes];
        bufs[0].copy_from_slice(cur);
        for i in 0..row_bytes {
            let left = if i >= 3 { cur[i - 3] } else { 0 };
            bufs[1][i] = cur[i].wrapping_sub(left);
        }
        let max_m = if y == 0 { 2 } else { 7 };
        if y > 0 {
            let prev = &packed[off - row_bytes..off];
            for i in 0..row_bytes {
                let u = cur[i].wrapping_sub(prev[i]);
                bufs[2][i] = u;
                let left = if i >= 3 { cur[i - 3] } else { 0 };
                let up_left = if i >= 3 { prev[i - 3] } else { 0 };
                let left_u = if i >= 3 { bufs[2][i - 3] } else { 0 };
                bufs[3][i] = u.wrapping_sub(left_u);
                bufs[4][i] = cur[i].wrapping_sub(paeth_u8(left, prev[i], up_left));
                bufs[5][i] = cur[i].wrapping_sub(med_u8(left, prev[i], up_left));
                bufs[6][i] = cur[i].wrapping_sub(avg_u8(left, prev[i]));
            }
        }
        let mut best_m = 0usize;
        let mut best_cost = u64::MAX;
        for (m, buf) in bufs[..max_m].iter().enumerate() {
            let c = residual_cost(buf);
            if c < best_cost {
                best_cost = c;
                best_m = m;
            }
        }
        set_row_mode4(modes, y, best_m as u8);
        out[off..off + row_bytes].copy_from_slice(&bufs[best_m]);
    }
    Candidate {
        header: vec![FILTER_MODE, KIND_PACKED_ROWMIX6, u8::from(sg)],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_block2d_candidate(pixels: &[u32], width: usize, height: usize) -> Option<Candidate> {
    let body = block2d::build_block2d_body(pixels, width, height)?;
    let mut header = vec![FILTER_MODE, KIND_BLOCK2D_ZSTD];
    put_varint(&mut header, body.len() as u64);
    Some(Candidate { header, body })
}

#[cfg(feature = "lab-zstd")]
fn build_global_palette_row_mix(
    pixels: &[u32],
    width: usize,
    height: usize,
    global_pal: &GlobalPalette,
) -> Candidate {
    let first = pixels[0];
    let first_idx = global_pal.lookup(first);
    if pixels.iter().all(|&p| p == first) {
        return Candidate {
            header: vec![FILTER_MODE, KIND_GLOBAL_PALETTE_ROW_MIX, 0, first_idx],
            body: Vec::new(),
        };
    }
    let indices: Vec<u8> = pixels.iter().map(|&p| global_pal.lookup(p)).collect();
    let body = build_palette_row_mix_body(&indices, width, height);
    Candidate {
        header: vec![FILTER_MODE, KIND_GLOBAL_PALETTE_ROW_MIX, 1],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
#[allow(clippy::too_many_arguments)]
fn build_three_planes_rowmix(
    header: Vec<u8>,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
    row_interleaved: bool,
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
        if row_interleaved {
            let base = y * width * 3;
            payload[base..base + width].copy_from_slice(b0);
            payload[base + width..base + width * 2].copy_from_slice(b1);
            payload[base + width * 2..base + width * 3].copy_from_slice(b2);
        } else {
            payload[cur..cur + width].copy_from_slice(b0);
            payload[n + cur..n + cur + width].copy_from_slice(b1);
            payload[2 * n + cur..2 * n + cur + width].copy_from_slice(b2);
        }
    }

    Candidate { header, body }
}

#[cfg(feature = "lab-zstd")]
fn build_packed_rgb_none(pixels: &[u32], width: usize, height: usize, sg: bool) -> Candidate {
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
        header: vec![FILTER_MODE, KIND_PACKED_ROWMIX, u8::from(sg)],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_packed_rgb_up(pixels: &[u32], width: usize, height: usize, sg: bool) -> Candidate {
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
        header: vec![FILTER_MODE, KIND_PACKED_ROWMIX, u8::from(sg)],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_packed_rgb_rowmix(pixels: &[u32], width: usize, height: usize, sg: bool) -> Candidate {
    let row_bytes = width * 3;
    let mut raw_rows = vec![0u8; height * row_bytes];
    for (p, dst) in pixels.iter().zip(raw_rows.as_chunks_mut::<3>().0) {
        let [r, g, b, _] = p.to_le_bytes();
        *dst = if sg {
            [r.wrapping_sub(g), g, b.wrapping_sub(g)]
        } else {
            [r, g, b]
        };
    }
    build_packed_bytes_rowmix(
        vec![FILTER_MODE, KIND_PACKED_ROWMIX, u8::from(sg)],
        &raw_rows,
        width,
        height,
        3,
    )
}

#[cfg(feature = "lab-zstd")]
fn build_packed_bytes_rowmix(
    header: Vec<u8>,
    packed: &[u8],
    width: usize,
    height: usize,
    bpp: usize,
) -> Candidate {
    let row_bytes = width * bpp;
    let modes_len = row_modes2_bytes(height);
    let mut body = vec![0u8; modes_len + height * row_bytes];
    let (modes, out) = body.split_at_mut(modes_len);

    let mut sub_row = vec![0u8; row_bytes];
    let mut up_row = vec![0u8; row_bytes];
    let mut grd_row = vec![0u8; row_bytes];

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

    Candidate { header, body }
}

#[cfg(feature = "lab-zstd")]
fn make_palette_header(kind: u8, palette: &[[u8; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(3 + palette.len() * 3);
    out.push(FILTER_MODE);
    out.push(kind);
    out.push((palette.len() - 1) as u8);
    for &[r, g, b] in palette {
        out.extend_from_slice(&[r, g, b]);
    }
    out
}

#[cfg(feature = "lab-zstd")]
fn build_palette_byte(palette: &[[u8; 3]], indices: &[u8]) -> Candidate {
    Candidate {
        header: make_palette_header(KIND_PALETTE_BYTE, palette),
        body: indices.to_vec(),
    }
}

#[cfg(feature = "lab-zstd")]
fn build_palette_packed(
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
    Candidate {
        header,
        body: packed,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_palette_row_xor(
    palette: &[[u8; 3]],
    indices: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let mask_len = row_mask_bytes(height);
    let mut body = vec![0u8; mask_len + indices.len()];
    let (mask, out) = body.split_at_mut(mask_len);
    out[..width].copy_from_slice(&indices[..width]);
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
            out[cur..cur + width].copy_from_slice(&xrow);
        } else {
            out[cur..cur + width].copy_from_slice(sr);
        }
    }
    Candidate {
        header: make_palette_header(KIND_PALETTE_ROW_XOR, palette),
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_palette_row_mix_body(indices: &[u8], width: usize, height: usize) -> Vec<u8> {
    let modes_len = row_modes2_bytes(height);
    let mut body = vec![0u8; modes_len + indices.len()];
    let (modes, out) = body.split_at_mut(modes_len);
    let mut sub_row = vec![0u8; width];
    let mut xor_row = vec![0u8; width];
    let mut up_row = vec![0u8; width];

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
    body
}

#[cfg(feature = "lab-zstd")]
fn build_palette_row_mix(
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

#[cfg(feature = "lab-zstd")]
fn select_group_rgb8(
    pixels: &[u32],
    width: usize,
    filter: ZstdFilter,
    level: i32,
    global_pal: Option<&GlobalPalette>,
) -> Result<(Candidate, Vec<u8>), Error> {
    let height = pixels.len() / width;
    let one = |c: Candidate| -> Result<(Candidate, Vec<u8>), Error> {
        let pkt = c.emit(level)?;
        Ok((c, pkt))
    };
    match filter {
        ZstdFilter::RawPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            one(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b))
        }
        ZstdFilter::PaletteByte => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                one(build_palette_byte(&palette, &indices))
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                one(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b))
            }
        }
        ZstdFilter::PalettePacked => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                one(build_palette_packed(&palette, &indices, width, height))
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                one(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b))
            }
        }
        ZstdFilter::PaletteRowXor => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                one(build_palette_row_xor(&palette, &indices, width, height))
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                one(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b))
            }
        }
        ZstdFilter::PaletteSortedRowMix => {
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                one(build_palette_row_mix(&palette, &indices, width, height))
            } else {
                let (r, g, b) = split_rgb_planes(pixels);
                one(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b))
            }
        }
        ZstdFilter::UpPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            one(build_three_planes_up(
                KIND_UP_PLANES,
                &r,
                &g,
                &b,
                width,
                height,
                false,
            ))
        }
        ZstdFilter::UpAllPlanes => {
            let (r, g, b) = split_rgb_planes(pixels);
            one(build_three_planes_up(
                KIND_UP_PLANES,
                &r,
                &g,
                &b,
                width,
                height,
                true,
            ))
        }
        ZstdFilter::SubtractGreenPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            one(build_three_planes_raw(KIND_SG_PLANES, &g, &dr, &db))
        }
        ZstdFilter::SubtractGreenUpPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            one(build_three_planes_up(
                KIND_SG_UP_PLANES,
                &g,
                &dr,
                &db,
                width,
                height,
                false,
            ))
        }
        ZstdFilter::SubtractGreenSubPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            one(build_three_planes_sub(
                KIND_SG_SUB_PLANES,
                &g,
                &dr,
                &db,
                width,
                height,
            ))
        }
        ZstdFilter::SubtractGreenGradPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            one(build_three_planes_grad(
                KIND_SG_GRAD_PLANES,
                &g,
                &dr,
                &db,
                width,
                height,
            ))
        }
        ZstdFilter::SubtractGreenRowMixPlanes => {
            let (g, dr, db) = split_sg_planes(pixels);
            one(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_SG_ROWMIX_PLANES],
                &g,
                &dr,
                &db,
                width,
                height,
                false,
            ))
        }
        ZstdFilter::CrossColorRowMixPlanes => {
            let (c_rg, c_bg, c_br) = fit_cross_coeffs(pixels, width);
            let coeffs = pack_cross_coeffs(c_rg, c_bg, c_br);
            let (p0, p1, p2) = if coeffs == 0 {
                split_rgb_planes(pixels)
            } else {
                split_cross_planes(pixels, c_rg, c_bg, c_br)
            };
            one(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_CROSS_ROWMIX_PLANES, coeffs],
                &p0,
                &p1,
                &p2,
                width,
                height,
                false,
            ))
        }
        ZstdFilter::PackedRowMix => {
            let c0 = build_packed_rgb_rowmix(pixels, width, height, false);
            let c1 = build_packed_rgb_rowmix(pixels, width, height, true);
            select_best_candidate_with_raw(vec![c0, c1], level, false)
        }
        ZstdFilter::RowInterleavedRowMix => {
            let (r, g, b) = split_rgb_planes(pixels);
            let (sg, sdr, sdb) = split_sg_planes(pixels);
            let c0 = build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_ROW_INTERLEAVED_ROWMIX, 0],
                &r,
                &g,
                &b,
                width,
                height,
                true,
            );
            let c1 = build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_ROW_INTERLEAVED_ROWMIX, 1],
                &sg,
                &sdr,
                &sdb,
                width,
                height,
                true,
            );
            select_best_candidate_with_raw(vec![c0, c1], level, false)
        }
        ZstdFilter::PaethRowMix => {
            let (sg, sdr, sdb) = split_sg_planes(pixels);
            let c0 = build_three_planes_rowmix6(&sg, &sdr, &sdb, width, height);
            let c1 = build_packed_rgb_rowmix6(pixels, width, height, false);
            let c2 = build_packed_rgb_rowmix6(pixels, width, height, true);
            select_best_candidate_with_raw(vec![c0, c1, c2], level, false)
        }
        ZstdFilter::Block2D => {
            if let Some(c) = build_block2d_candidate(pixels, width, height) {
                one(c)
            } else {
                let (sg, sdr, sdb) = split_sg_planes(pixels);
                one(build_three_planes_rowmix6(&sg, &sdr, &sdb, width, height))
            }
        }
        ZstdFilter::AutoNoSub | ZstdFilter::AutoAll => {
            let include_sub = filter == ZstdFilter::AutoAll;
            let mut cands = Vec::with_capacity(9);
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                let packed = build_palette_packed(&palette, &indices, width, height);
                if packed.body.is_empty() {
                    let pkt = packed.header.clone();
                    return Ok((packed, pkt));
                }
                cands.push(packed);
                if packed_bpp(palette.len()) < 8 {
                    cands.push(build_palette_byte(&palette, &indices));
                }
                cands.push(build_palette_row_xor(&palette, &indices, width, height));
            }
            let (r, g, b) = split_rgb_planes(pixels);
            cands.push(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b));
            cands.push(build_three_planes_up(
                KIND_UP_PLANES,
                &r,
                &g,
                &b,
                width,
                height,
                false,
            ));
            let (sg, sdr, sdb) = split_sg_planes(pixels);
            cands.push(build_three_planes_raw(KIND_SG_PLANES, &sg, &sdr, &sdb));
            cands.push(build_three_planes_up(
                KIND_SG_UP_PLANES,
                &sg,
                &sdr,
                &sdb,
                width,
                height,
                false,
            ));
            if include_sub {
                cands.push(build_three_planes_sub(
                    KIND_SG_SUB_PLANES,
                    &sg,
                    &sdr,
                    &sdb,
                    width,
                    height,
                ));
            }
            select_best_candidate_with_raw(cands, level, false)
        }
        ZstdFilter::AutoV2All
        | ZstdFilter::AutoV2Fast
        | ZstdFilter::AutoV3All
        | ZstdFilter::AutoV3Fast => {
            let two_stage = matches!(filter, ZstdFilter::AutoV2Fast | ZstdFilter::AutoV3Fast);
            let is_v3 = matches!(filter, ZstdFilter::AutoV3All | ZstdFilter::AutoV3Fast);
            let mut cands = Vec::with_capacity(18);
            if is_v3 && let Some(gp) = global_pal {
                let gcand = build_global_palette_row_mix(pixels, width, height, gp);
                if gcand.body.is_empty() {
                    let pkt = gcand.header.clone();
                    return Ok((gcand, pkt));
                }
                cands.push(gcand);
            }
            if let Some((palette, indices)) = make_palette_first_seen(pixels) {
                let packed = build_palette_packed(&palette, &indices, width, height);
                if packed.body.is_empty() {
                    let pkt = packed.header.clone();
                    return Ok((packed, pkt));
                }
                cands.push(packed);
                if packed_bpp(palette.len()) < 8 {
                    cands.push(build_palette_byte(&palette, &indices));
                }
                cands.push(build_palette_row_xor(&palette, &indices, width, height));
                cands.push(build_palette_row_mix(&palette, &indices, width, height));
            }
            let (r, g, b) = split_rgb_planes(pixels);
            let (sg, sdr, sdb) = split_sg_planes(pixels);

            // Planar controls + V1 winners + V2 2D Grad & RowMix
            cands.push(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b));
            cands.push(build_three_planes_sub(
                KIND_SG_SUB_PLANES,
                &sg,
                &sdr,
                &sdb,
                width,
                height,
            ));
            cands.push(build_three_planes_grad(
                KIND_SG_GRAD_PLANES,
                &sg,
                &sdr,
                &sdb,
                width,
                height,
            ));
            cands.push(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_SG_ROWMIX_PLANES],
                &sg,
                &sdr,
                &sdb,
                width,
                height,
                false,
            ));
            // Plain RGB RowMix (coeffs = 0)
            cands.push(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_CROSS_ROWMIX_PLANES, 0],
                &r,
                &g,
                &b,
                width,
                height,
                false,
            ));
            // Fitted cross-color RowMix when distinct from RGB and SG
            let (c_rg, c_bg, c_br) = fit_cross_coeffs(pixels, width);
            let coeffs = pack_cross_coeffs(c_rg, c_bg, c_br);
            if coeffs != 0 && coeffs != pack_cross_coeffs(4, 4, 0) {
                let (cg, cdr, cdb) = split_cross_planes(pixels, c_rg, c_bg, c_br);
                cands.push(build_three_planes_rowmix(
                    vec![FILTER_MODE, KIND_CROSS_ROWMIX_PLANES, coeffs],
                    &cg,
                    &cdr,
                    &cdb,
                    width,
                    height,
                    false,
                ));
            }
            // UI/plot layouts: packed interleaved RGB & row-interleaved RGB
            cands.push(build_packed_rgb_rowmix(pixels, width, height, false));
            cands.push(build_packed_rgb_rowmix(pixels, width, height, true));
            cands.push(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_ROW_INTERLEAVED_ROWMIX, 0],
                &r,
                &g,
                &b,
                width,
                height,
                true,
            ));
            cands.push(build_three_planes_rowmix(
                vec![FILTER_MODE, KIND_ROW_INTERLEAVED_ROWMIX, 1],
                &sg,
                &sdr,
                &sdb,
                width,
                height,
                true,
            ));
            if is_v3 {
                // Unfiltered / pure-Up packed RGB & SG: preserves multi-pixel
                // glyph and UI marker runs verbatim for Zstd's LZ77 matcher
                // while decoding at pure memcpy / SIMD add speed.
                cands.push(build_packed_rgb_none(pixels, width, height, false));
                cands.push(build_packed_rgb_none(pixels, width, height, true));
                cands.push(build_packed_rgb_up(pixels, width, height, true));
                // Edge-adaptive Paeth/MED/Avg rowmix (planar SG + packed RGB)
                cands.push(build_three_planes_rowmix6(&sg, &sdr, &sdb, width, height));
                cands.push(build_packed_rgb_rowmix6(pixels, width, height, false));
                cands.push(build_packed_rgb_rowmix6(pixels, width, height, true));
                // Arbitrary (x, y) pixel-aligned 8x8 2D glyph/block copy
                if let Some(b2d) = build_block2d_candidate(pixels, width, height) {
                    cands.push(b2d);
                }
            }
            select_best_candidate_with_raw(cands, level, two_stage)
        }
    }
}

#[cfg(all(test, feature = "lab-zstd"))]
pub(super) fn encode_group(
    pixels: &[u32],
    width: usize,
    filter: ZstdFilter,
    level: i32,
) -> Result<Vec<u8>, Error> {
    Ok(select_group_rgb8(pixels, width, filter, level, None)?.1)
}

#[cfg(feature = "lab-zstd")]
fn build_gray8_rowmix(pixels: &[u8], width: usize, height: usize, stride: usize) -> Candidate {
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
        header: vec![FILTER_MODE, KIND_GRAY8_ROWMIX],
        body,
    }
}

#[cfg(feature = "lab-zstd")]
fn build_wide16_split(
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
                let r = u16::from_le_bytes([row[p], row[p + 1]]);
                let g = u16::from_le_bytes([row[p + 2], row[p + 3]]);
                let b = u16::from_le_bytes([row[p + 4], row[p + 5]]);
                let dr = r.wrapping_sub(g);
                let db = b.wrapping_sub(g);
                // Store [G, dR, dB, (A)] as [MSB, LSB] per channel
                let [gl, gh] = g.to_le_bytes();
                let [rl, rh] = dr.to_le_bytes();
                let [bl, bh] = db.to_le_bytes();
                planes[0][base + x] = gh;
                planes[1][base + x] = gl;
                planes[2][base + x] = rh;
                planes[3][base + x] = rl;
                planes[4][base + x] = bh;
                planes[5][base + x] = bl;
                if channels == 4 {
                    planes[6][base + x] = row[p + 7];
                    planes[7][base + x] = row[p + 6];
                }
            } else {
                for c in 0..channels {
                    planes[c * 2][base + x] = row[p + c * 2 + 1]; // MSB
                    planes[c * 2 + 1][base + x] = row[p + c * 2]; // LSB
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
        header: vec![FILTER_MODE, KIND_WIDE16_SPLIT, u8::from(sg16)],
        body,
    }
}

/// Select and encode a single group rectangle, returning both the winning
/// uncompressed `Candidate` (for optional file-level Zstd dictionary training)
/// and its plain-Zstd compressed packet.
#[cfg(feature = "lab-zstd")]
#[allow(clippy::too_many_arguments)]
pub(super) fn select_group_candidate_rect(
    pixels: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    filter: ZstdFilter,
    level: i32,
    global_pal: Option<&GlobalPalette>,
) -> Result<(Candidate, Vec<u8>), Error> {
    let two_stage = matches!(filter, ZstdFilter::AutoV2Fast | ZstdFilter::AutoV3Fast);
    match (channels, sample) {
        (Channels::Rgb, SampleType::U8) => {
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(width * height)
                .map_err(|_| Error::TooLarge)?;
            for y in 0..height {
                let row = &pixels[y * stride..][..width * 3];
                for &[r, g, b] in row.as_chunks::<3>().0 {
                    packed.push(u32::from_le_bytes([r, g, b, 0]));
                }
            }
            select_group_rgb8(&packed, width, filter, level, global_pal)
        }
        (Channels::Gray, SampleType::U8) => {
            let mut raw = Vec::with_capacity(width * height);
            for y in 0..height {
                raw.extend_from_slice(&pixels[y * stride..][..width]);
            }
            let c_raw = Candidate {
                header: vec![FILTER_MODE, KIND_GRAY8_RAW],
                body: raw,
            };
            if filter == ZstdFilter::RawPlanes {
                let pkt = c_raw.emit(level)?;
                return Ok((c_raw, pkt));
            }
            let c_mix = build_gray8_rowmix(pixels, width, height, stride);
            select_best_candidate_with_raw(vec![c_raw, c_mix], level, two_stage)
        }
        (Channels::Rgba, SampleType::U8) => {
            let mut all_opaque = true;
            'check: for y in 0..height {
                let row = &pixels[y * stride..][..width * 4];
                for &px in row.as_chunks::<4>().0 {
                    if px[3] != 255 {
                        all_opaque = false;
                        break 'check;
                    }
                }
            }
            if all_opaque {
                let mut packed = Vec::new();
                packed
                    .try_reserve_exact(width * height)
                    .map_err(|_| Error::TooLarge)?;
                for y in 0..height {
                    let row = &pixels[y * stride..][..width * 4];
                    for &[r, g, b, _] in row.as_chunks::<4>().0 {
                        packed.push(u32::from_le_bytes([r, g, b, 0]));
                    }
                }
                let (mut rgb_cand, rgb_unit) =
                    select_group_rgb8(&packed, width, filter, level, None)?;
                let mut header = Vec::with_capacity(2 + rgb_cand.header.len());
                header.push(FILTER_MODE);
                header.push(KIND_RGBA8_FILTER);
                header.push(RGBA_SUB_OPAQUE_RGB);
                header.extend_from_slice(&rgb_cand.header[1..]);
                rgb_cand.header = header;
                let mut out = Vec::with_capacity(2 + rgb_unit.len());
                out.push(FILTER_MODE);
                out.push(KIND_RGBA8_FILTER);
                out.push(RGBA_SUB_OPAQUE_RGB);
                out.extend_from_slice(&rgb_unit[1..]);
                return Ok((rgb_cand, out));
            }
            let mut cands = Vec::with_capacity(5);
            if let Some((palette, indices)) = make_rgba_palette(pixels, width, height, stride) {
                let mut header = Vec::with_capacity(4 + palette.len() * 4);
                header.push(FILTER_MODE);
                header.push(KIND_RGBA8_FILTER);
                header.push(RGBA_SUB_PALETTE);
                header.push((palette.len() - 1) as u8);
                for &c in &palette {
                    header.extend_from_slice(&c);
                }
                if palette.len() == 1 {
                    let pkt = header.clone();
                    return Ok((
                        Candidate {
                            header,
                            body: Vec::new(),
                        },
                        pkt,
                    ));
                }
                let body = build_palette_row_mix_body(&indices, width, height);
                cands.push(Candidate { header, body });
            }
            let n = width * height;
            let mut pg = Vec::with_capacity(n);
            let mut pdr = Vec::with_capacity(n);
            let mut pdb = Vec::with_capacity(n);
            let mut pa = Vec::with_capacity(n);
            let mut packed_raw = Vec::with_capacity(n * 4);
            let mut packed_sg = Vec::with_capacity(n * 4);
            for y in 0..height {
                let row = &pixels[y * stride..][..width * 4];
                for &[r, g, b, a] in row.as_chunks::<4>().0 {
                    let dr = r.wrapping_sub(g);
                    let db = b.wrapping_sub(g);
                    pg.push(g);
                    pdr.push(dr);
                    pdb.push(db);
                    pa.push(a);
                    packed_raw.extend_from_slice(&[r, g, b, a]);
                    packed_sg.extend_from_slice(&[dr, g, db, a]);
                }
            }
            cands.push(build_four_planes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8_FILTER, RGBA_SUB_4PLANE_ROWMIX, 1],
                &pg,
                &pdr,
                &pdb,
                &pa,
                width,
                height,
            ));
            cands.push(build_packed_bytes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8_FILTER, RGBA_SUB_PACKED_ROWMIX, 0],
                &packed_raw,
                width,
                height,
                4,
            ));
            cands.push(build_packed_bytes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8_FILTER, RGBA_SUB_PACKED_ROWMIX, 1],
                &packed_sg,
                width,
                height,
                4,
            ));
            select_best_candidate_with_raw(cands, level, two_stage)
        }
        (
            ch @ (Channels::Gray | Channels::Rgb | Channels::Rgba),
            SampleType::U16 | SampleType::F16,
        ) => {
            let nch = ch.count();
            let c_raw = build_wide16_split(pixels, width, height, stride, nch, false);
            if sample == SampleType::U16 && nch >= 3 {
                let c_sg = build_wide16_split(pixels, width, height, stride, nch, true);
                select_best_candidate_with_raw(vec![c_raw, c_sg], level, two_stage)
            } else {
                let pkt = c_raw.emit(level)?;
                Ok((c_raw, pkt))
            }
        }
        _ => Err(Error::InvalidInput("unsupported direct-Zstd pixel format")),
    }
}

#[cfg(feature = "lab-zstd")]
#[allow(clippy::too_many_arguments)]
fn build_four_planes_rowmix(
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

// =============================================================================
// Decoder
// =============================================================================

fn parse_palette3(r: &mut ByteReader<'_>) -> Result<([[u8; 3]; 256], usize), Error> {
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

fn write_palette3_byte_rows(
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

fn write_palette4_byte_rows(
    indices: &[u8],
    palette: &[[u8; 4]; 256],
    width: usize,
    height: usize,
    output: &mut [u8],
    stride: usize,
    mut check_row: impl FnMut() -> Result<(), Error>,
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

fn write_palette3_packed_rows(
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
            PAL_SUB => filter_simd::sub_row_inplace(&mut indices[start..start + width]),
            PAL_XOR_UP => {
                let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                filter_simd::xor_row(cur, prev);
            }
            _ => {
                let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                filter_simd::add_row(cur, prev);
            }
        }
    }
}

/// Decode an RGB8 `FILTER_MODE` body starting right after the leading `FILTER_MODE` byte.
#[allow(clippy::too_many_arguments)]
fn decode_rgb8_body(
    kind: u8,
    r: &mut ByteReader<'_>,
    (width, height): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut zstd_group::Scratch,
    shared: Option<&SharedZstdContext>,
    mut check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let pixels = width * height;
    let out_row_bytes = width * 3;
    match kind {
        KIND_RAW_PLANES | KIND_SG_PLANES | KIND_SG_SUB_PLANES => {
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, pixels * 3, shared)?;
            let (p0, rest) = data.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let mode = if kind == KIND_SG_SUB_PLANES {
                ROW_SUB
            } else {
                ROW_NONE
            };
            let (c_rg, c_bg) = if kind == KIND_RAW_PLANES {
                (0, 0)
            } else {
                (4, 4)
            };
            let mut empty0 = [];
            let mut empty1 = [];
            let mut empty2 = [];
            for y in 0..height {
                check_row()?;
                let start = y * width;
                filter_simd::rowmix_3plane(
                    mode,
                    c_rg,
                    c_bg,
                    0,
                    false,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    &mut empty0,
                    &mut empty1,
                    &mut empty2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_UP_PLANES | KIND_SG_UP_PLANES => {
            let mask_len = row_mask_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                mask_len + pixels * 3,
                width * 3,
                shared,
            )?;
            let (mask, planes) = data.split_at(mask_len);
            validate_row_mask(mask, height)?;
            let (p0, rest) = planes.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            let (c_rg, c_bg) = if kind == KIND_SG_UP_PLANES {
                (4, 4)
            } else {
                (0, 0)
            };
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = if y > 0 && row_bit(mask, y) {
                    ROW_UP
                } else {
                    ROW_NONE
                };
                filter_simd::rowmix_3plane(
                    mode,
                    c_rg,
                    c_bg,
                    0,
                    true,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    prev0,
                    prev1,
                    prev2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_SG_GRAD_PLANES => {
            let frame = r.bytes(r.remaining())?;
            let (data, ring) =
                scratch.decompress_exact_with_ring(frame, pixels * 3, width * 3, shared)?;
            let (p0, rest) = data.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = if y == 0 { ROW_SUB } else { ROW_GRAD };
                filter_simd::rowmix_3plane(
                    mode,
                    4,
                    4,
                    0,
                    true,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    prev0,
                    prev1,
                    prev2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_SG_ROWMIX_PLANES | KIND_CROSS_ROWMIX_PLANES => {
            let (c_rg, c_bg, c_br) = if kind == KIND_SG_ROWMIX_PLANES {
                (4, 4, 0)
            } else {
                unpack_cross_coeffs(r.u8()?)
            };
            let modes_len = row_modes2_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                modes_len + pixels * 3,
                width * 3,
                shared,
            )?;
            let (modes, planes) = data.split_at(modes_len);
            validate_row_modes2(modes, height, false)?;
            let (p0, rest) = planes.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = row_mode2(modes, y);
                filter_simd::rowmix_3plane(
                    mode,
                    c_rg,
                    c_bg,
                    c_br,
                    true,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    prev0,
                    prev1,
                    prev2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_SG_ROWMIX6_PLANES => {
            let modes_len = row_modes4_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                modes_len + pixels * 3,
                width * 3,
                shared,
            )?;
            let (modes, planes) = data.split_at(modes_len);
            validate_row_modes4(modes, height)?;
            let (p0, rest) = planes.split_at(pixels);
            let (p1, p2) = rest.split_at(pixels);
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let start = y * width;
                let mode = row_mode4(modes, y);
                filter_simd::rowmix6_3plane(
                    mode,
                    true,
                    &p0[start..start + width],
                    &p1[start..start + width],
                    &p2[start..start + width],
                    prev0,
                    prev1,
                    prev2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_ROW_INTERLEAVED_ROWMIX => {
            let flags = r.u8()?;
            if flags & !1 != 0 {
                return Err(BAD_FILTER);
            }
            let (c_rg, c_bg) = if flags & 1 != 0 { (4, 4) } else { (0, 0) };
            let modes_len = row_modes2_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                modes_len + pixels * 3,
                width * 3,
                shared,
            )?;
            let (modes, payload) = data.split_at(modes_len);
            validate_row_modes2(modes, height, false)?;
            let (prev0, rrest) = ring.split_at_mut(width);
            let (prev1, prev2) = rrest.split_at_mut(width);
            for y in 0..height {
                check_row()?;
                let base = y * width * 3;
                let mode = row_mode2(modes, y);
                filter_simd::rowmix_3plane(
                    mode,
                    c_rg,
                    c_bg,
                    0,
                    true,
                    &payload[base..base + width],
                    &payload[base + width..base + width * 2],
                    &payload[base + width * 2..base + width * 3],
                    prev0,
                    prev1,
                    prev2,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_PACKED_ROWMIX => {
            let flags = r.u8()?;
            if flags & !1 != 0 {
                return Err(BAD_FILTER);
            }
            let sg = flags & 1 != 0;
            let modes_len = row_modes2_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                modes_len + pixels * 3,
                out_row_bytes,
                shared,
            )?;
            let (modes, payload) = data.split_at(modes_len);
            validate_row_modes2(modes, height, false)?;
            for y in 0..height {
                check_row()?;
                let base = y * out_row_bytes;
                let mode = row_mode2(modes, y);
                filter_simd::packed_rowmix_row(
                    mode,
                    3,
                    sg,
                    &payload[base..base + out_row_bytes],
                    ring,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_PACKED_ROWMIX6 => {
            let flags = r.u8()?;
            if flags & !1 != 0 {
                return Err(BAD_FILTER);
            }
            let sg = flags & 1 != 0;
            let modes_len = row_modes4_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let (data, ring) = scratch.decompress_exact_with_ring(
                frame,
                modes_len + pixels * 3,
                out_row_bytes,
                shared,
            )?;
            let (modes, payload) = data.split_at(modes_len);
            validate_row_modes4(modes, height)?;
            for y in 0..height {
                check_row()?;
                let base = y * out_row_bytes;
                let mode = row_mode4(modes, y);
                filter_simd::packed_rowmix6_rgb(
                    mode,
                    sg,
                    &payload[base..base + out_row_bytes],
                    ring,
                    &mut output[y * stride..][..out_row_bytes],
                );
            }
            Ok(())
        }
        KIND_BLOCK2D_ZSTD => block2d::decode_block2d(
            r,
            (width, height),
            output,
            stride,
            scratch,
            shared,
            check_row,
        ),
        KIND_PALETTE_BYTE => {
            let (palette, palette_len) = parse_palette3(r)?;
            let frame = r.bytes(r.remaining())?;
            let indices = scratch.decompress_exact(frame, pixels, shared)?;
            check_indices(indices, palette_len)?;
            write_palette3_byte_rows(indices, &palette, width, height, output, stride, check_row)
        }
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
        KIND_PALETTE_ROW_XOR => {
            let (palette, palette_len) = parse_palette3(r)?;
            let mask_len = row_mask_bytes(height);
            let frame = r.bytes(r.remaining())?;
            let data = scratch.decompress_exact(frame, mask_len + pixels, shared)?;
            let (mask, indices) = data.split_at_mut(mask_len);
            validate_row_mask(mask, height)?;
            for y in 1..height {
                if row_bit(mask, y) {
                    let start = y * width;
                    let (prev, cur) = indices[start - width..start + width].split_at_mut(width);
                    filter_simd::xor_row(cur, prev);
                }
            }
            check_indices(indices, palette_len)?;
            write_palette3_byte_rows(indices, &palette, width, height, output, stride, check_row)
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
        KIND_GLOBAL_PALETTE_ROW_MIX => {
            let (palette, palette_len) = shared.and_then(|s| s.palette).ok_or(BAD_FILTER)?;
            let sub = r.u8()?;
            match sub {
                0 => {
                    let idx = r.u8()? as usize;
                    if idx >= palette_len || r.remaining() != 0 {
                        return Err(BAD_FILTER);
                    }
                    let c = palette[idx];
                    for y in 0..height {
                        check_row()?;
                        output[y * stride..][..out_row_bytes]
                            .as_chunks_mut::<3>()
                            .0
                            .fill(c);
                    }
                    Ok(())
                }
                1 => {
                    let modes_len = row_modes2_bytes(height);
                    let frame = r.bytes(r.remaining())?;
                    let data = scratch.decompress_exact(frame, modes_len + pixels, shared)?;
                    let (modes, indices) = data.split_at_mut(modes_len);
                    validate_row_modes2(modes, height, true)?;
                    reconstruct_palette_row_mix(modes, indices, width, height);
                    check_indices(indices, palette_len)?;
                    write_palette3_byte_rows(
                        indices, &palette, width, height, output, stride, check_row,
                    )
                }
                _ => Err(BAD_FILTER),
            }
        }
        _ => Err(BAD_FILTER),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    (width, height): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut zstd_group::Scratch,
    shared: Option<&SharedZstdContext>,
    mut check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let mut r = ByteReader::new(bytes);
    if r.u8()? != FILTER_MODE {
        return Err(BAD_FILTER);
    }
    let kind = r.u8()?;
    let pixels = width * height;
    match (channels, sample) {
        (Channels::Rgb, SampleType::U8) => decode_rgb8_body(
            kind,
            &mut r,
            (width, height),
            output,
            stride,
            scratch,
            shared,
            check_row,
        ),
        (Channels::Gray, SampleType::U8) => match kind {
            KIND_GRAY8_RAW => {
                let frame = r.bytes(r.remaining())?;
                let data = scratch.decompress_exact(frame, pixels, shared)?;
                for y in 0..height {
                    check_row()?;
                    output[y * stride..][..width].copy_from_slice(&data[y * width..][..width]);
                }
                Ok(())
            }
            KIND_GRAY8_ROWMIX => {
                let modes_len = row_modes2_bytes(height);
                let frame = r.bytes(r.remaining())?;
                let (data, ring) =
                    scratch.decompress_exact_with_ring(frame, modes_len + pixels, width, shared)?;
                let (modes, payload) = data.split_at(modes_len);
                validate_row_modes2(modes, height, false)?;
                for y in 0..height {
                    check_row()?;
                    let mode = row_mode2(modes, y);
                    filter_simd::rowmix_1plane(
                        mode,
                        &payload[y * width..][..width],
                        ring,
                        &mut output[y * stride..][..width],
                    );
                }
                Ok(())
            }
            _ => Err(BAD_FILTER),
        },
        (Channels::Rgba, SampleType::U8) => {
            if kind != KIND_RGBA8_FILTER {
                return Err(BAD_FILTER);
            }
            let subkind = r.u8()?;
            match subkind {
                RGBA_SUB_OPAQUE_RGB => {
                    let rgb_kind = r.u8()?;
                    decode_rgb8_body(
                        rgb_kind,
                        &mut r,
                        (width, height),
                        output,
                        stride,
                        scratch,
                        shared,
                        check_row,
                    )?;
                    for y in 0..height {
                        filter_simd::expand_rgb_to_rgba255_inplace(
                            &mut output[y * stride..][..width * 4],
                            width,
                        );
                    }
                    Ok(())
                }
                RGBA_SUB_PALETTE => {
                    let (palette, palette_len) = parse_palette4(&mut r)?;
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
                    write_palette4_byte_rows(
                        indices, &palette, width, height, output, stride, check_row,
                    )
                }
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
                        filter_simd::rowmix_4plane_sg(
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
                        filter_simd::packed_rowmix_row(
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
        }
        (
            ch @ (Channels::Gray | Channels::Rgb | Channels::Rgba),
            SampleType::U16 | SampleType::F16,
        ) => {
            if kind != KIND_WIDE16_SPLIT {
                return Err(BAD_FILTER);
            }
            let flags = r.u8()?;
            let nch = ch.count();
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
                    filter_simd::rowmix_1plane(mode, src, prev, &mut empty);
                }
                let dst = &mut output[y * stride..][..row_bytes];
                if sg16 {
                    for x in 0..width {
                        let g = u16::from_le_bytes([ring[width + x], ring[x]]);
                        let dr = u16::from_le_bytes([ring[3 * width + x], ring[2 * width + x]]);
                        let db = u16::from_le_bytes([ring[5 * width + x], ring[4 * width + x]]);
                        let r = dr.wrapping_add(g).to_le_bytes();
                        let gb = g.to_le_bytes();
                        let b = db.wrapping_add(g).to_le_bytes();
                        let p = x * nplanes;
                        dst[p] = r[0];
                        dst[p + 1] = r[1];
                        dst[p + 2] = gb[0];
                        dst[p + 3] = gb[1];
                        dst[p + 4] = b[0];
                        dst[p + 5] = b[1];
                        if nch == 4 {
                            dst[p + 6] = ring[7 * width + x];
                            dst[p + 7] = ring[6 * width + x];
                        }
                    }
                } else {
                    for x in 0..width {
                        let p = x * nplanes;
                        for c in 0..nch {
                            dst[p + c * 2] = ring[(c * 2 + 1) * width + x]; // LSB
                            dst[p + c * 2 + 1] = ring[(c * 2) * width + x]; // MSB
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Err(BAD_FILTER),
    }
}
