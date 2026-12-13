//! Shared constants, cursor, admission bounds, and row-predictor helpers
//! for the independent V4 Section 12 spec-only oracle.

use crate::manifest::NegError;

pub(crate) const SIGNATURE: [u8; 8] = [b'I', b'M', b'I', b'J', 0x0D, 0x0A, 0x87, 0x0A];
pub(crate) const MAX_PIXELS: usize = 524_288;
pub(crate) const MAX_GROUP_RAW: usize = (2 << 20) - 4096; // 2,093,056
pub(crate) const MAX_ZSTD_BLOCK: usize = 131_072;
pub(crate) const MAX_SHARED_BLOB: usize = 65_552;
pub(crate) const MAX_SHARED_DICT: usize = 65_536;

// Outer feature bits (SPEC.md §0.1 & SPEC_V4.md §12.1)
pub(crate) const FEAT_SIGNED_SAMPLES: u64 = 1 << 2;
pub(crate) const FEAT_WIDE_SAMPLES: u64 = 1 << 3;
pub(crate) const FEAT_PIXEL_MODELS: u64 = 1 << 21;
pub(crate) const FEAT_QUICK_PIXELS: u64 = 1 << 22;
pub(crate) const FEAT_QUICK_BIT_SMARTS: u64 = 1 << 23;
pub(crate) const FEAT_ZSTD_GROUPS: u64 = 1 << 34;
pub(crate) const FEAT_ZSTD_DICT: u64 = 1 << 35;
pub(crate) const FEAT_FAST_LZ: u64 = 1 << 36;

// V4 standalone lossless head presence bits (SPEC_V4.md §12.1)
pub(crate) const H_PALETTE: u64 = 1 << 0;
pub(crate) const H_RECORDS: u64 = 1 << 1;
pub(crate) const H_QUICK: u64 = 1 << 3;
pub(crate) const H_QUICK_BITS: u64 = 1 << 4;
pub(crate) const H_ZSTD_GROUPS: u64 = 1 << 5;
pub(crate) const H_ZSTD_DICT: u64 = 1 << 6;
pub(crate) const H_ADAPTIVE_MODELS: u64 = 1 << 7;
pub(crate) const H_FAST_LZ: u64 = 1 << 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub channels_code: u8,
    pub sample_code: u8,
    pub pixels: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OracleErr(pub NegError, pub &'static str);

pub(crate) fn corrupt(msg: &'static str) -> OracleErr {
    OracleErr(NegError::Corrupt, msg)
}
pub(crate) fn unsupported(msg: &'static str) -> OracleErr {
    OracleErr(NegError::Unsupported, msg)
}
pub(crate) fn too_large(msg: &'static str) -> OracleErr {
    OracleErr(NegError::TooLarge, msg)
}

pub(crate) struct Cursor<'a> {
    b: &'a [u8],
    pub(crate) p: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    pub(crate) fn remaining(&self) -> usize {
        self.b.len() - self.p
    }
    pub(crate) fn u8(&mut self) -> Result<u8, OracleErr> {
        let v = *self.b.get(self.p).ok_or(corrupt("truncated u8"))?;
        self.p += 1;
        Ok(v)
    }
    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8], OracleErr> {
        let end = self.p.checked_add(n).ok_or(too_large("cursor overflow"))?;
        let s = self.b.get(self.p..end).ok_or(corrupt("truncated bytes"))?;
        self.p = end;
        Ok(s)
    }
    pub(crate) fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.p..];
        self.p = self.b.len();
        s
    }
    pub(crate) fn uvarint(&mut self) -> Result<u64, OracleErr> {
        let mut val = 0u64;
        let mut shift = 0u32;
        for i in 0..10 {
            let byte = self.u8()?;
            if i == 9 && byte > 1 {
                return Err(corrupt("uvarint overflow"));
            }
            // Canonical LEB128 rejects trailing zero continuation byte.
            if i > 0 && byte == 0 {
                return Err(corrupt("noncanonical uvarint"));
            }
            val |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err(corrupt("uvarint too long"))
    }
    pub(crate) fn uvar_usize(&mut self) -> Result<usize, OracleErr> {
        usize::try_from(self.uvarint()?).map_err(|_| too_large("usize overflow"))
    }
}

pub(crate) fn channel_count(ch: u8) -> Result<usize, OracleErr> {
    match ch {
        1 | 8 => Ok(1),
        2 => Ok(2),
        3 | 6 => Ok(3),
        4 | 5 | 7 => Ok(4),
        _ => Err(corrupt("unknown channel code")),
    }
}

pub(crate) fn sample_bytes(st: u8) -> Result<usize, OracleErr> {
    match st {
        0 | 6 => Ok(1),
        1 | 2 | 7 => Ok(2),
        3..=5 => Ok(4),
        8..=10 => Ok(8),
        _ => Err(corrupt("unknown sample code")),
    }
}

pub(crate) fn is_extended_sample(st: u8) -> bool {
    !matches!(st, 0..=2)
}

pub(crate) fn t1_supports_format(ch: u8, st: u8) -> bool {
    matches!(ch, 1 | 3 | 4) && matches!(st, 0..=2)
}

pub(crate) fn t2_supports_format(ch: u8, st: u8) -> bool {
    let ch_ok = matches!(ch, 1..=8);
    let st_ok = if cfg!(feature = "extended") {
        matches!(st, 0..=10)
    } else {
        matches!(st, 0..=2)
    };
    ch_ok && st_ok
}

pub(crate) fn t1_group_fits(w: usize, h: usize, bpp: usize) -> bool {
    w != 0
        && h != 0
        && w.checked_mul(h).is_some_and(|n| n <= MAX_PIXELS)
        && w.checked_mul(bpp)
            .and_then(|n| n.checked_add(16))
            .and_then(|n| n.checked_mul(h))
            .is_some_and(|n| n <= MAX_GROUP_RAW)
}

pub(crate) fn t2_group_fits(w: usize, h: usize, bpp: usize) -> bool {
    w != 0
        && h != 0
        && w.checked_mul(h).is_some_and(|n| n <= MAX_PIXELS)
        && w.checked_mul(bpp)
            .and_then(|n| n.checked_mul(h))
            .and_then(|n| n.checked_add(h))
            .is_some_and(|n| n <= MAX_GROUP_RAW)
}

// =========================================================================
// SPEC_V4.md §12.2.4: Row operators (M2, M4, predictors, palette row-mix)
// =========================================================================

pub(crate) fn paeth_u8(w: u8, n: u8, nw: u8) -> u8 {
    let (w, n, nw) = (i32::from(w), i32::from(n), i32::from(nw));
    let p = w + n - nw;
    let (pa, pb, pc) = ((p - w).abs(), (p - n).abs(), (p - nw).abs());
    if pa <= pb && pa <= pc {
        w as u8
    } else if pb <= pc {
        n as u8
    } else {
        nw as u8
    }
}

pub(crate) fn med_u8(w: u8, n: u8, nw: u8) -> u8 {
    let (lo, hi) = (w.min(n), w.max(n));
    if nw >= hi {
        lo
    } else if nw <= lo {
        hi
    } else {
        w.wrapping_add(n).wrapping_sub(nw)
    }
}

pub(crate) fn avg_u8(w: u8, n: u8) -> u8 {
    ((u16::from(w) + u16::from(n)) >> 1) as u8
}

pub(crate) fn parse_m2(
    bytes: &[u8],
    count: usize,
    palette_mode: bool,
) -> Result<Vec<u8>, OracleErr> {
    let need = count.div_ceil(4);
    if bytes.len() != need || count == 0 {
        return Err(corrupt("M2 length mismatch"));
    }
    let rem = count & 3;
    if rem != 0 && (bytes[need - 1] >> (rem * 2)) != 0 {
        return Err(corrupt("M2 nonzero tail bits"));
    }
    let modes: Vec<u8> = (0..count)
        .map(|i| (bytes[i >> 2] >> ((i & 3) * 2)) & 3)
        .collect();
    if palette_mode {
        if modes[0] == 1 || modes[0] == 3 {
            return Err(corrupt("palette M2 row 0 vertical mode"));
        }
    } else if modes[0] == 2 || modes[0] == 3 {
        return Err(corrupt("M2 row 0 vertical mode"));
    }
    Ok(modes)
}

pub(crate) fn parse_m4(bytes: &[u8], h: usize) -> Result<Vec<u8>, OracleErr> {
    let need = h.div_ceil(2);
    if bytes.len() != need || h == 0 {
        return Err(corrupt("M4 length mismatch"));
    }
    if (h & 1) != 0 && (bytes[need - 1] & 0xf0) != 0 {
        return Err(corrupt("M4 nonzero high nibble"));
    }
    let mut modes = Vec::with_capacity(h);
    for y in 0..h {
        let m = (bytes[y >> 1] >> ((y & 1) * 4)) & 0x0f;
        if m > 6 {
            return Err(corrupt("M4 invalid mode > 6"));
        }
        if y == 0 && m > 1 {
            return Err(corrupt("M4 row 0 vertical mode"));
        }
        modes.push(m);
    }
    Ok(modes)
}

pub(crate) fn invert_plane_row_u8(mode: u8, res: &[u8], prev: &[u8]) -> Vec<u8> {
    let w = res.len();
    let mut out = vec![0u8; w];
    let mut wv = 0u8;
    let mut nw = 0u8;
    for x in 0..w {
        let nv = prev[x];
        let pred = match mode {
            0 => 0,
            1 => wv,
            2 => nv,
            3 => wv.wrapping_add(nv).wrapping_sub(nw),
            4 => paeth_u8(wv, nv, nw),
            5 => med_u8(wv, nv, nw),
            6 => avg_u8(wv, nv),
            _ => unreachable!(),
        };
        let v = res[x].wrapping_add(pred);
        out[x] = v;
        wv = v;
        nw = nv;
    }
    out
}

pub(crate) fn invert_packed_row_u8(mode: u8, ch: usize, res: &[u8], prev: &[u8]) -> Vec<u8> {
    let n = res.len();
    let mut out = vec![0u8; n];
    for i in 0..n {
        let wv = if i >= ch { out[i - ch] } else { 0 };
        let nv = prev[i];
        let nw = if i >= ch { prev[i - ch] } else { 0 };
        let pred = match mode {
            0 => 0,
            1 => wv,
            2 => nv,
            3 => wv.wrapping_add(nv).wrapping_sub(nw),
            4 => paeth_u8(wv, nv, nw),
            5 => med_u8(wv, nv, nw),
            6 => avg_u8(wv, nv),
            _ => unreachable!(),
        };
        out[i] = res[i].wrapping_add(pred);
    }
    out
}

pub(crate) fn packed_bpp(c: usize) -> usize {
    match c {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

pub(crate) fn packed_row_bytes(w: usize, bpp: usize) -> usize {
    match bpp {
        0 => 0,
        1 => w.div_ceil(8),
        2 => w.div_ceil(4),
        4 => w.div_ceil(2),
        _ => w,
    }
}

pub(crate) fn unpack_palette_indices(
    packed: &[u8],
    w: usize,
    h: usize,
    c: usize,
) -> Result<Vec<u8>, OracleErr> {
    let bpp = packed_bpp(c);
    let rb = packed_row_bytes(w, bpp);
    if packed.len() != rb * h {
        return Err(corrupt("packed palette len mismatch"));
    }
    let mut out = Vec::with_capacity(w * h);
    if bpp == 8 {
        for &idx in packed {
            if usize::from(idx) >= c {
                return Err(corrupt("palette index >= C"));
            }
            out.push(idx);
        }
        return Ok(out);
    }
    let mask = (1u8 << bpp) - 1;
    let used_bits_last = (w * bpp) & 7;
    for y in 0..h {
        let row = &packed[y * rb..(y + 1) * rb];
        if used_bits_last != 0 && (row[rb - 1] >> used_bits_last) != 0 {
            return Err(corrupt("packed palette nonzero row tail bits"));
        }
        for x in 0..w {
            let bit = x * bpp;
            let idx = (row[bit >> 3] >> (bit & 7)) & mask;
            if usize::from(idx) >= c {
                return Err(corrupt("packed palette index >= C"));
            }
            out.push(idx);
        }
    }
    Ok(out)
}

pub(crate) fn invert_palette_rowmix(
    data: &[u8],
    w: usize,
    h: usize,
    c: usize,
) -> Result<Vec<u8>, OracleErr> {
    let mlen = h.div_ceil(4);
    if data.len() != mlen + w * h {
        return Err(corrupt("palette rowmix len mismatch"));
    }
    let modes = parse_m2(&data[..mlen], h, true)?;
    let payload = &data[mlen..];
    let mut indices = vec![0u8; w * h];
    for y in 0..h {
        let src = &payload[y * w..(y + 1) * w];
        let mut row = vec![0u8; w];
        match modes[y] {
            0 => row.copy_from_slice(src),
            1 => {
                let prev = &indices[(y - 1) * w..y * w];
                for x in 0..w {
                    row[x] = src[x] ^ prev[x];
                }
            }
            2 => {
                let mut acc = 0u8;
                for x in 0..w {
                    acc = acc.wrapping_add(src[x]);
                    row[x] = acc;
                }
            }
            3 => {
                let prev = &indices[(y - 1) * w..y * w];
                for x in 0..w {
                    row[x] = src[x].wrapping_add(prev[x]);
                }
            }
            _ => unreachable!(),
        }
        if row.iter().any(|&idx| usize::from(idx) >= c) {
            return Err(corrupt("palette rowmix index >= C"));
        }
        indices[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    Ok(indices)
}
