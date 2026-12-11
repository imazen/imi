//! Planar per-row predictor filters for V4 fast-LZ groups (filter ids 7–12).
//!
//! Each plane row picks one of four predictors, all decodable with SIMD
//! prefix sums (no west-pixel serial dependency beyond a running sum):
//!
//! | id | name | prediction            | inverse                 |
//! |----|------|-----------------------|-------------------------|
//! | 0  | None | 0                     | `v = r`                 |
//! | 1  | W    | `v[x-1]`              | `v = prefix(r)`         |
//! | 2  | N    | `n[x]`                | `v = r + n`             |
//! | 3  | Grad | `v[x-1] + n[x] - n[x-1]` | `v = prefix(r) + n`  |
//!
//! with `v[-1] = n[-1] = 0`. N and Grad are invalid on a group's first row.
//! 8-bit residuals are stored as bytes (wrapping); 16-bit residuals are
//! zigzag-mapped and split into a high-byte plane block and a low-byte plane
//! block, like the 16-bit Planar Green-Delta filters.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

pub(crate) const PRED_NONE: u8 = 0;
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) const PRED_W: u8 = 1;
pub(crate) const PRED_N: u8 = 2;
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) const PRED_GRAD: u8 = 3;

#[inline]
const fn has_prefix(mode: u8) -> bool {
    mode & 1 != 0
}

#[inline]
const fn has_north(mode: u8) -> bool {
    mode & 2 != 0
}

/// Bytes of packed 2-bit predictor ids for `planes * rows` plane rows.
pub(crate) const fn pred_bytes(planes: usize, rows: usize) -> usize {
    (planes * rows).div_ceil(4)
}

/// Reads predictor id `i` from the packed prefix (LSB-first, 4 per byte).
#[inline]
pub(crate) fn pred_at(packed: &[u8], i: usize) -> u8 {
    (packed[i >> 2] >> ((i & 3) * 2)) & 3
}

/// Validates the packed predictor prefix: no N/Grad on any plane's first row
/// and zero padding bits.
pub(crate) fn validate_preds(packed: &[u8], planes: usize, rows: usize) -> bool {
    let n = planes * rows;
    if packed.len() != pred_bytes(planes, rows) || rows == 0 {
        return false;
    }
    for p in 0..planes {
        if has_north(pred_at(packed, p * rows)) {
            return false;
        }
    }
    let used_bits = (n & 3) * 2;
    used_bits == 0 || packed[n >> 2] >> used_bits == 0
}

#[cfg_attr(not(feature = "encode"), allow(dead_code))]
#[inline]
const fn zigzag16(d: u16) -> u16 {
    let s = d as i16;
    ((s << 1) ^ (s >> 15)) as u16
}

#[inline]
const fn unzigzag16(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}

// =============================================================================
// Inverse (decode): one plane row, in place over the previous row's values
// =============================================================================

/// Reconstructs one 8-bit plane row: `prev` holds the row above (zeros on the
/// first row) and is overwritten with the reconstructed row.
pub(crate) fn inverse_row_u8(res: &[u8], prev: &mut [u8], mode: u8) {
    debug_assert_eq!(res.len(), prev.len());
    match mode {
        PRED_NONE => prev.copy_from_slice(res),
        PRED_N => {
            for (p, &r) in prev.iter_mut().zip(res) {
                *p = p.wrapping_add(r);
            }
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if let Some(t) = X64V3Token::summon() {
                return prefix_row_u8_v3(t, res, prev, has_north(mode));
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(t) = NeonToken::summon() {
                return prefix_row_u8_neon(t, res, prev, has_north(mode));
            }
            #[cfg(target_arch = "wasm32")]
            if let Some(t) = Wasm128Token::summon() {
                return prefix_row_u8_wasm(t, res, prev, has_north(mode));
            }
            prefix_row_u8_scalar(res, prev, has_north(mode));
        }
    }
}

fn prefix_row_u8_scalar(res: &[u8], prev: &mut [u8], north: bool) {
    let mut acc = 0u8;
    if north {
        for (p, &r) in prev.iter_mut().zip(res) {
            acc = acc.wrapping_add(r);
            *p = p.wrapping_add(acc);
        }
    } else {
        for (p, &r) in prev.iter_mut().zip(res) {
            acc = acc.wrapping_add(r);
            *p = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u8_v3(_t: X64V3Token, res: &[u8], prev: &mut [u8], north: bool) {
    let last = _mm_set1_epi8(15);
    let mut carry = _mm_setzero_si128();
    let n = res.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let r: &[u8; 16] = res[x..x + 16].try_into().unwrap();
        let mut v = _mm_loadu_si128(r);
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi8(v, carry);
        carry = _mm_shuffle_epi8(v, last);
        let p: &mut [u8; 16] = (&mut prev[x..x + 16]).try_into().unwrap();
        let out = if north {
            _mm_add_epi8(v, _mm_loadu_si128(p))
        } else {
            v
        };
        _mm_storeu_si128(p, out);
        x += 16;
    }
    let mut acc = if x > 0 {
        _mm_extract_epi8::<15>(carry) as u8
    } else {
        0
    };
    for i in x..n {
        acc = acc.wrapping_add(res[i]);
        prev[i] = if north {
            prev[i].wrapping_add(acc)
        } else {
            acc
        };
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u8_neon(_t: NeonToken, res: &[u8], prev: &mut [u8], north: bool) {
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    let n = res.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let r: &[u8; 16] = res[x..x + 16].try_into().unwrap();
        let mut v = vld1q_u8(r);
        v = vaddq_u8(v, vextq_u8::<15>(zero, v));
        v = vaddq_u8(v, vextq_u8::<14>(zero, v));
        v = vaddq_u8(v, vextq_u8::<12>(zero, v));
        v = vaddq_u8(v, vextq_u8::<8>(zero, v));
        v = vaddq_u8(v, carry);
        carry = vdupq_laneq_u8::<15>(v);
        let p: &mut [u8; 16] = (&mut prev[x..x + 16]).try_into().unwrap();
        let out = if north { vaddq_u8(v, vld1q_u8(p)) } else { v };
        vst1q_u8(p, out);
        x += 16;
    }
    let mut acc = vgetq_lane_u8::<15>(carry);
    for i in x..n {
        acc = acc.wrapping_add(res[i]);
        prev[i] = if north {
            prev[i].wrapping_add(acc)
        } else {
            acc
        };
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u8_wasm(_t: Wasm128Token, res: &[u8], prev: &mut [u8], north: bool) {
    let zero = u8x16_splat(0);
    let mut carry = zero;
    let n = res.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let r: &[u8; 16] = res[x..x + 16].try_into().unwrap();
        let mut v = v128_load(r);
        // Shift up by k bytes (zero fill): lanes i < k take from `zero`.
        v = u8x16_add(
            v,
            i8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(v, zero),
        );
        v = u8x16_add(
            v,
            i8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(v, zero),
        );
        v = u8x16_add(
            v,
            i8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(v, zero),
        );
        v = u8x16_add(
            v,
            i8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(v, zero),
        );
        v = u8x16_add(v, carry);
        carry =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(v, v);
        let p: &mut [u8; 16] = (&mut prev[x..x + 16]).try_into().unwrap();
        let out = if north { u8x16_add(v, v128_load(p)) } else { v };
        v128_store(p, out);
        x += 16;
    }
    let mut acc = u8x16_extract_lane::<15>(carry);
    for i in x..n {
        acc = acc.wrapping_add(res[i]);
        prev[i] = if north {
            prev[i].wrapping_add(acc)
        } else {
            acc
        };
    }
}

/// Reconstructs one 16-bit plane row from its zigzag high/low residual bytes.
pub(crate) fn inverse_row_u16(hi: &[u8], lo: &[u8], prev: &mut [u16], mode: u8) {
    debug_assert!(hi.len() == prev.len() && lo.len() == prev.len());
    let north = has_north(mode);
    if has_prefix(mode) {
        let mut acc = 0u16;
        for ((p, &h), &l) in prev.iter_mut().zip(hi).zip(lo) {
            acc = acc.wrapping_add(unzigzag16(u16::from_be_bytes([h, l])));
            *p = if north { p.wrapping_add(acc) } else { acc };
        }
    } else {
        for ((p, &h), &l) in prev.iter_mut().zip(hi).zip(lo) {
            let r = unzigzag16(u16::from_be_bytes([h, l]));
            *p = if north { p.wrapping_add(r) } else { r };
        }
    }
}

// =============================================================================
// Forward (encode): choose the cheapest predictor per plane row
// =============================================================================

/// Writes the residual row for the cheapest predictor and returns its id.
/// `prev` is `None` on the first row (only None and W are allowed there).
#[cfg(feature = "encode")]
pub(crate) fn forward_row_u8(cur: &[u8], prev: Option<&[u8]>, out: &mut [u8]) -> u8 {
    let w = cur.len();
    // Costs: sum of |residual as i8| per candidate.
    let mut cost = [0u32; 4];
    cost[0] = cur.iter().map(|&v| (v as i8).unsigned_abs() as u32).sum();
    let mut west = 0u8;
    let mut cw = 0u32;
    for &v in cur {
        cw += (v.wrapping_sub(west) as i8).unsigned_abs() as u32;
        west = v;
    }
    cost[1] = cw;
    let mut best = if cost[1] < cost[0] { PRED_W } else { PRED_NONE };
    if let Some(n) = prev {
        let mut cn = 0u32;
        let mut cg = 0u32;
        let (mut wv, mut nw) = (0u8, 0u8);
        for x in 0..w {
            let v = cur[x];
            let nv = n[x];
            cn += (v.wrapping_sub(nv) as i8).unsigned_abs() as u32;
            let g = wv.wrapping_add(nv).wrapping_sub(nw);
            cg += (v.wrapping_sub(g) as i8).unsigned_abs() as u32;
            wv = v;
            nw = nv;
        }
        cost[2] = cn;
        cost[3] = cg;
        for m in [PRED_N, PRED_GRAD] {
            if cost[m as usize] < cost[best as usize] {
                best = m;
            }
        }
    }
    let (mut wv, mut nw) = (0u8, 0u8);
    for x in 0..w {
        let v = cur[x];
        let nv = prev.map_or(0, |n| n[x]);
        let pred = match best {
            PRED_NONE => 0,
            PRED_W => wv,
            PRED_N => nv,
            _ => wv.wrapping_add(nv).wrapping_sub(nw),
        };
        out[x] = v.wrapping_sub(pred);
        wv = v;
        nw = nv;
    }
    best
}

/// 16-bit counterpart of [`forward_row_u8`]: zigzag residuals split into
/// `hi` and `lo` byte rows.
#[cfg(feature = "encode")]
pub(crate) fn forward_row_u16(
    cur: &[u16],
    prev: Option<&[u16]>,
    hi: &mut [u8],
    lo: &mut [u8],
) -> u8 {
    let w = cur.len();
    let a = |d: u16| (d as i16).unsigned_abs() as u64;
    let mut cost = [0u64; 4];
    cost[0] = cur.iter().map(|&v| a(v)).sum();
    let mut west = 0u16;
    for &v in cur {
        cost[1] += a(v.wrapping_sub(west));
        west = v;
    }
    let mut best = if cost[1] < cost[0] { PRED_W } else { PRED_NONE };
    if let Some(n) = prev {
        let (mut wv, mut nw) = (0u16, 0u16);
        for x in 0..w {
            let v = cur[x];
            let nv = n[x];
            cost[2] += a(v.wrapping_sub(nv));
            cost[3] += a(v.wrapping_sub(wv.wrapping_add(nv).wrapping_sub(nw)));
            wv = v;
            nw = nv;
        }
        for m in [PRED_N, PRED_GRAD] {
            if cost[m as usize] < cost[best as usize] {
                best = m;
            }
        }
    }
    let (mut wv, mut nw) = (0u16, 0u16);
    for x in 0..w {
        let v = cur[x];
        let nv = prev.map_or(0, |n| n[x]);
        let pred = match best {
            PRED_NONE => 0,
            PRED_W => wv,
            PRED_N => nv,
            _ => wv.wrapping_add(nv).wrapping_sub(nw),
        };
        let z = zigzag16(v.wrapping_sub(pred));
        hi[x] = (z >> 8) as u8;
        lo[x] = z as u8;
        wv = v;
        nw = nv;
    }
    best
}

// =============================================================================
// Plane -> packed pixel interleave (decode)
// =============================================================================

/// `out[3x..3x+3] = [dr + g, g, db + g]` for one row.
pub(crate) fn interleave_rgb8(g: &[u8], dr: &[u8], db: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return interleave_rgb8_v3(t, g, dr, db, out);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return interleave_rgb8_neon(t, g, dr, db, out);
    }
    interleave_rgb8_scalar(g, dr, db, out, 0);
}

fn interleave_rgb8_scalar(g: &[u8], dr: &[u8], db: &[u8], out: &mut [u8], from: usize) {
    for x in from..g.len() {
        let gv = g[x];
        out[3 * x] = dr[x].wrapping_add(gv);
        out[3 * x + 1] = gv;
        out[3 * x + 2] = db[x].wrapping_add(gv);
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn interleave_rgb8_v3(_t: X64V3Token, g: &[u8], dr: &[u8], db: &[u8], out: &mut [u8]) {
    use super::fast_lz::{
        SHUF_B0, SHUF_B1, SHUF_B2, SHUF_G0, SHUF_G1, SHUF_G2, SHUF_R0, SHUF_R1, SHUF_R2,
    };
    let dup = |m: &[u8; 16]| -> __m256i {
        let a = _mm_loadu_si128(m);
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), a)
    };
    let (mr0, mg0, mb0) = (dup(&SHUF_R0), dup(&SHUF_G0), dup(&SHUF_B0));
    let (mr1, mg1, mb1) = (dup(&SHUF_R1), dup(&SHUF_G1), dup(&SHUF_B1));
    let (mr2, mg2, mb2) = (dup(&SHUF_R2), dup(&SHUF_G2), dup(&SHUF_B2));
    let w = g.len();
    let mut x = 0usize;
    while x + 32 <= w {
        let gv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&g[x..x + 32]).unwrap());
        let rv = _mm256_add_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&dr[x..x + 32]).unwrap()),
            gv,
        );
        let bv = _mm256_add_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&db[x..x + 32]).unwrap()),
            gv,
        );
        let o0 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr0), _mm256_shuffle_epi8(gv, mg0)),
            _mm256_shuffle_epi8(bv, mb0),
        );
        let o1 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr1), _mm256_shuffle_epi8(gv, mg1)),
            _mm256_shuffle_epi8(bv, mb1),
        );
        let o2 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr2), _mm256_shuffle_epi8(gv, mg2)),
            _mm256_shuffle_epi8(bv, mb2),
        );
        let d: &mut [u8; 96] = (&mut out[x * 3..x * 3 + 96]).try_into().unwrap();
        let (d0, rest) = d.split_at_mut(16);
        let (d1, rest) = rest.split_at_mut(16);
        let (d2, rest) = rest.split_at_mut(16);
        let (d3, rest) = rest.split_at_mut(16);
        let (d4, d5) = rest.split_at_mut(16);
        _mm_storeu_si128::<[u8; 16]>(d0.try_into().unwrap(), _mm256_castsi256_si128(o0));
        _mm_storeu_si128::<[u8; 16]>(d1.try_into().unwrap(), _mm256_castsi256_si128(o1));
        _mm_storeu_si128::<[u8; 16]>(d2.try_into().unwrap(), _mm256_castsi256_si128(o2));
        _mm_storeu_si128::<[u8; 16]>(d3.try_into().unwrap(), _mm256_extracti128_si256::<1>(o0));
        _mm_storeu_si128::<[u8; 16]>(d4.try_into().unwrap(), _mm256_extracti128_si256::<1>(o1));
        _mm_storeu_si128::<[u8; 16]>(d5.try_into().unwrap(), _mm256_extracti128_si256::<1>(o2));
        x += 32;
    }
    interleave_rgb8_scalar(g, dr, db, out, x);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn interleave_rgb8_neon(_t: NeonToken, g: &[u8], dr: &[u8], db: &[u8], out: &mut [u8]) {
    let w = g.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let gv = vld1q_u8(<&[u8; 16]>::try_from(&g[x..x + 16]).unwrap());
        let rv = vaddq_u8(vld1q_u8(<&[u8; 16]>::try_from(&dr[x..x + 16]).unwrap()), gv);
        let bv = vaddq_u8(vld1q_u8(<&[u8; 16]>::try_from(&db[x..x + 16]).unwrap()), gv);
        vst3q_u8(
            <&mut [u8; 48]>::try_from(&mut out[x * 3..x * 3 + 48]).unwrap(),
            uint8x16x3_t(rv, gv, bv),
        );
        x += 16;
    }
    interleave_rgb8_scalar(g, dr, db, out, x);
}

/// `out[4x..4x+4] = [dr + g, g, db + g, a]` for one row.
pub(crate) fn interleave_rgba8(g: &[u8], dr: &[u8], db: &[u8], a: &[u8], out: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return interleave_rgba8_neon(t, g, dr, db, a, out);
    }
    for x in 0..g.len() {
        let gv = g[x];
        out[4 * x] = dr[x].wrapping_add(gv);
        out[4 * x + 1] = gv;
        out[4 * x + 2] = db[x].wrapping_add(gv);
        out[4 * x + 3] = a[x];
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn interleave_rgba8_neon(_t: NeonToken, g: &[u8], dr: &[u8], db: &[u8], a: &[u8], out: &mut [u8]) {
    let w = g.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let gv = vld1q_u8(<&[u8; 16]>::try_from(&g[x..x + 16]).unwrap());
        let rv = vaddq_u8(vld1q_u8(<&[u8; 16]>::try_from(&dr[x..x + 16]).unwrap()), gv);
        let bv = vaddq_u8(vld1q_u8(<&[u8; 16]>::try_from(&db[x..x + 16]).unwrap()), gv);
        let av = vld1q_u8(<&[u8; 16]>::try_from(&a[x..x + 16]).unwrap());
        vst4q_u8(
            <&mut [u8; 64]>::try_from(&mut out[x * 4..x * 4 + 64]).unwrap(),
            uint8x16x4_t(rv, gv, bv, av),
        );
        x += 16;
    }
    for x in x..w {
        let gv = g[x];
        out[4 * x] = dr[x].wrapping_add(gv);
        out[4 * x + 1] = gv;
        out[4 * x + 2] = db[x].wrapping_add(gv);
        out[4 * x + 3] = a[x];
    }
}

// =============================================================================
// Group drivers
// =============================================================================

/// Plane count for a planar-predictor format (`channels` in 1, 3, 4).
pub(crate) const fn planes_for(channels: usize) -> usize {
    channels
}

/// Decodes a planar-predictor group. `raw` is `preds ‖ planes` where planes
/// are `[G, R-G, B-G, (A)]` (or `[Y]`) for 8-bit and the same order split into
/// a high-byte block then a low-byte block for 16-bit. `prev8`/`prev16` are
/// scratch rows (resized here).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: usize,
    sample_bytes: usize,
    output: &mut [u8],
    stride: usize,
    prev8: &mut alloc::vec::Vec<u8>,
    prev16: &mut alloc::vec::Vec<u16>,
    check_row: &mut dyn FnMut() -> Result<(), crate::Error>,
    bad: crate::Error,
) -> Result<(), crate::Error> {
    let planes = planes_for(channels);
    let np = pred_bytes(planes, rows);
    let n = width * rows;
    if raw.len() != np + n * planes * sample_bytes || !matches!(channels, 1 | 3 | 4) {
        return Err(bad);
    }
    let (packed, body) = raw.split_at(np);
    if !validate_preds(packed, planes, rows) {
        return Err(bad);
    }
    if sample_bytes == 1 {
        prev8.clear();
        prev8.resize(width * planes, 0);
        for y in 0..rows {
            check_row()?;
            for p in 0..planes {
                let res = &body[p * n + y * width..][..width];
                let mode = pred_at(packed, p * rows + y);
                inverse_row_u8(res, &mut prev8[p * width..(p + 1) * width], mode);
            }
            let dst = &mut output[y * stride..][..width * channels];
            match channels {
                1 => dst.copy_from_slice(&prev8[..width]),
                3 => {
                    let (g, rest) = prev8.split_at(width);
                    let (dr, db) = rest.split_at(width);
                    interleave_rgb8(g, dr, db, dst);
                }
                _ => {
                    let (g, rest) = prev8.split_at(width);
                    let (dr, rest) = rest.split_at(width);
                    let (db, a) = rest.split_at(width);
                    interleave_rgba8(g, dr, db, a, dst);
                }
            }
        }
    } else {
        prev16.clear();
        prev16.resize(width * planes, 0);
        let (hi_block, lo_block) = body.split_at(n * planes);
        for y in 0..rows {
            check_row()?;
            for p in 0..planes {
                let hi = &hi_block[p * n + y * width..][..width];
                let lo = &lo_block[p * n + y * width..][..width];
                let mode = pred_at(packed, p * rows + y);
                inverse_row_u16(hi, lo, &mut prev16[p * width..(p + 1) * width], mode);
            }
            let dst = &mut output[y * stride..][..width * channels * 2];
            for x in 0..width {
                let gv = prev16[x];
                let px = &mut dst[x * channels * 2..(x + 1) * channels * 2];
                if channels == 1 {
                    px.copy_from_slice(&gv.to_le_bytes());
                } else {
                    let r = prev16[width + x].wrapping_add(gv);
                    let b = prev16[2 * width + x].wrapping_add(gv);
                    px[0..2].copy_from_slice(&r.to_le_bytes());
                    px[2..4].copy_from_slice(&gv.to_le_bytes());
                    px[4..6].copy_from_slice(&b.to_le_bytes());
                    if channels == 4 {
                        px[6..8].copy_from_slice(&prev16[3 * width + x].to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

/// Forward planar-predictor filter for one group into `out` (`preds ‖ planes`).
#[cfg(feature = "encode")]
pub(crate) fn encode_group(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: usize,
    sample_bytes: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    let planes = planes_for(channels);
    let np = pred_bytes(planes, rows);
    let n = width * rows;
    out.clear();
    out.resize(np + n * planes * sample_bytes, 0);
    let (packed, body) = out.split_at_mut(np);
    let mut ids = alloc::vec![0u8; planes * rows];
    if sample_bytes == 1 {
        let mut cur = alloc::vec![0u8; width * planes];
        let mut prev = alloc::vec![0u8; width * planes];
        for y in 0..rows {
            let row = &pixels[y * stride..][..width * channels];
            for x in 0..width {
                if channels == 1 {
                    cur[x] = row[x];
                } else {
                    let px = &row[x * channels..];
                    let g = px[1];
                    cur[x] = g;
                    cur[width + x] = px[0].wrapping_sub(g);
                    cur[2 * width + x] = px[2].wrapping_sub(g);
                    if channels == 4 {
                        cur[3 * width + x] = px[3];
                    }
                }
            }
            for p in 0..planes {
                let c = &cur[p * width..(p + 1) * width];
                let pr = (y > 0).then(|| &prev[p * width..(p + 1) * width]);
                let dst = &mut body[p * n + y * width..][..width];
                ids[p * rows + y] = forward_row_u8(c, pr, dst);
            }
            core::mem::swap(&mut cur, &mut prev);
        }
    } else {
        let mut cur = alloc::vec![0u16; width * planes];
        let mut prev = alloc::vec![0u16; width * planes];
        let (hi_block, lo_block) = body.split_at_mut(n * planes);
        for y in 0..rows {
            let row = &pixels[y * stride..][..width * channels * 2];
            let s = |i: usize| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
            for x in 0..width {
                if channels == 1 {
                    cur[x] = s(x);
                } else {
                    let base = x * channels;
                    let g = s(base + 1);
                    cur[x] = g;
                    cur[width + x] = s(base).wrapping_sub(g);
                    cur[2 * width + x] = s(base + 2).wrapping_sub(g);
                    if channels == 4 {
                        cur[3 * width + x] = s(base + 3);
                    }
                }
            }
            for p in 0..planes {
                let c = &cur[p * width..(p + 1) * width];
                let pr = (y > 0).then(|| &prev[p * width..(p + 1) * width]);
                let hi = &mut hi_block[p * n + y * width..][..width];
                let lo = &mut lo_block[p * n + y * width..][..width];
                ids[p * rows + y] = forward_row_u16(c, pr, hi, lo);
            }
            core::mem::swap(&mut cur, &mut prev);
        }
    }
    for (i, &id) in ids.iter().enumerate() {
        packed[i >> 2] |= id << ((i & 3) * 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn u8_rows_roundtrip_every_mode_and_width() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for w in (1..=67).chain([128, 255, 1000]) {
            for _ in 0..6 {
                let prev: Vec<u8> = (0..w).map(|_| rng(&mut s) as u8).collect();
                let cur: Vec<u8> = (0..w)
                    .map(|i| prev[i].wrapping_add((rng(&mut s) % 7) as u8))
                    .collect();
                for first in [true, false] {
                    let mut res = vec![0u8; w];
                    #[cfg(feature = "encode")]
                    let mode = forward_row_u8(&cur, (!first).then_some(&prev[..]), &mut res);
                    #[cfg(not(feature = "encode"))]
                    let mode = PRED_NONE;
                    #[cfg(not(feature = "encode"))]
                    res.copy_from_slice(&cur);
                    if first {
                        assert!(!has_north(mode));
                    }
                    let mut p = if first { vec![0u8; w] } else { prev.clone() };
                    inverse_row_u8(&res, &mut p, mode);
                    assert_eq!(p, cur, "w={w} mode={mode} first={first}");
                }
                // Every mode inverts its own forward residual (independent of the chooser).
                for mode in 0..4u8 {
                    let n = if has_north(mode) {
                        prev.clone()
                    } else {
                        vec![0u8; w]
                    };
                    let mut res = vec![0u8; w];
                    let (mut wv, mut nw) = (0u8, 0u8);
                    for x in 0..w {
                        let pred = match mode {
                            0 => 0,
                            1 => wv,
                            2 => n[x],
                            _ => wv.wrapping_add(n[x]).wrapping_sub(nw),
                        };
                        res[x] = cur[x].wrapping_sub(pred);
                        wv = cur[x];
                        nw = n[x];
                    }
                    let mut p = n.clone();
                    inverse_row_u8(&res, &mut p, mode);
                    assert_eq!(p, cur, "w={w} mode={mode}");
                }
            }
        }
    }

    #[test]
    fn u16_rows_roundtrip_every_mode() {
        let mut s = 0x1234_5678_9abc_def1u64;
        for w in (1..=40).chain([257]) {
            let prev: Vec<u16> = (0..w).map(|_| rng(&mut s) as u16).collect();
            let cur: Vec<u16> = (0..w)
                .map(|i| {
                    prev[i]
                        .wrapping_add((rng(&mut s) % 300) as u16)
                        .wrapping_sub(150)
                })
                .collect();
            for first in [true, false] {
                let (mut hi, mut lo) = (vec![0u8; w], vec![0u8; w]);
                #[cfg(feature = "encode")]
                {
                    let mode =
                        forward_row_u16(&cur, (!first).then_some(&prev[..]), &mut hi, &mut lo);
                    let mut p = if first { vec![0u16; w] } else { prev.clone() };
                    inverse_row_u16(&hi, &lo, &mut p, mode);
                    assert_eq!(p, cur);
                }
                let _ = (&mut hi, &mut lo);
            }
        }
    }

    #[test]
    fn pred_prefix_validation() {
        // 3 planes x 2 rows = 6 ids = 2 bytes; row 0 of each plane must not be N/Grad.
        let ok = [0b0100_0100_u8, 0b0000_1101];
        assert!(validate_preds(&ok, 3, 2));
        // plane 0 row 0 = N
        assert!(!validate_preds(&[0b0000_0010, 0], 3, 2));
        // padding bits set
        assert!(!validate_preds(&[0, 0b0001_0000], 3, 2));
        // wrong length
        assert!(!validate_preds(&[0], 3, 2));
    }
}
