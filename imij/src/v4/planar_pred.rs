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

#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) const PRED_NONE: u8 = 0;
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) const PRED_W: u8 = 1;
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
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
// Fused 8-bit row decode: per-plane inverse + color/interleave in one pass
// =============================================================================

/// Reconstructs one 8-bit row of `P` plane rows in place over `prev`
/// (`P * width` bytes, plane-major) and writes its packed pixels to `dst`.
///
/// When `SUBGREEN` is true (`P ∈ {3, 4}`), planes are `[G, R-G, B-G (, A)]`.
/// When `SUBGREEN` is false (`P ∈ {1, 2, 3, 4}`), planes are native channels
/// `[c0, .., c_{P-1}]` and each output byte is XOR'd with `xor_mask` (`0x80`
/// for signed `I8`, `0` for `U8`).
#[cfg(any(not(target_arch = "wasm32"), test))]
fn planar_row_u8<const P: usize, const SUBGREEN: bool>(
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    xor_mask: u8,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return planar_row_u8_v3::<P, SUBGREEN>(t, res, modes, prev, dst, xor_mask);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return planar_row_u8_neon::<P, SUBGREEN>(t, res, modes, prev, dst, xor_mask);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return planar_row_u8_wasm::<P, SUBGREEN>(t, res, modes, prev, dst, xor_mask);
    }
    planar_row_u8_tail::<P, SUBGREEN>(res, modes, prev, dst, 0, [0; P], xor_mask);
}

/// Scalar row decode from column `from`, continuing running sums `acc`.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn planar_row_u8_tail<const P: usize, const SUBGREEN: bool>(
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    from: usize,
    acc: [u8; P],
    xor_mask: u8,
) {
    let width = prev.len() / P;
    let mut acc = acc;
    for x in from..width {
        let mut v = [0u8; P];
        for p in 0..P {
            let r = res[p][x];
            let mut s = if has_prefix(modes[p]) {
                acc[p] = acc[p].wrapping_add(r);
                acc[p]
            } else {
                r
            };
            if has_north(modes[p]) {
                s = s.wrapping_add(prev[p * width + x]);
            }
            prev[p * width + x] = s;
            v[p] = s;
        }
        let px = &mut dst[x * P..x * P + P];
        if SUBGREEN {
            px[0] = v[1 % P].wrapping_add(v[0]);
            px[1] = v[0];
            px[2] = v[2 % P].wrapping_add(v[0]);
            if P == 4 {
                px[3] = v[3 % P];
            }
        } else {
            for p in 0..P {
                px[p] = v[p] ^ xor_mask;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_v3<const P: usize, const SUBGREEN: bool>(
    _t: X64V3Token,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    xor_mask: u8,
) {
    use super::fast_lz::{
        SHUF_B0, SHUF_B1, SHUF_B2, SHUF_G0, SHUF_G1, SHUF_G2, SHUF_R0, SHUF_R1, SHUF_R2,
    };
    let width = prev.len() / P;
    let last = _mm_set1_epi8(15);
    let xm = _mm_set1_epi8(xor_mask as i8);
    let mut carry = [_mm_setzero_si128(); P];
    let mut x = 0usize;
    while x + 16 <= width {
        let mut v = [_mm_setzero_si128(); P];
        for p in 0..P {
            let mut s = _mm_loadu_si128(<&[u8; 16]>::try_from(&res[p][x..x + 16]).unwrap());
            if has_prefix(modes[p]) {
                s = _mm_add_epi8(s, _mm_slli_si128::<1>(s));
                s = _mm_add_epi8(s, _mm_slli_si128::<2>(s));
                s = _mm_add_epi8(s, _mm_slli_si128::<4>(s));
                s = _mm_add_epi8(s, _mm_slli_si128::<8>(s));
                s = _mm_add_epi8(s, carry[p]);
                carry[p] = _mm_shuffle_epi8(s, last);
            }
            let at = p * width + x;
            let pv: &mut [u8; 16] = (&mut prev[at..at + 16]).try_into().unwrap();
            if has_north(modes[p]) {
                s = _mm_add_epi8(s, _mm_loadu_si128(&*pv));
            }
            _mm_storeu_si128(pv, s);
            v[p] = s;
        }
        if P == 1 {
            _mm_storeu_si128(
                <&mut [u8; 16]>::try_from(&mut dst[x..x + 16]).unwrap(),
                _mm_xor_si128(v[0], xm),
            );
        } else if P == 2 {
            let c0 = _mm_xor_si128(v[0], xm);
            let c1 = _mm_xor_si128(v[1 % P], xm);
            let o = [_mm_unpacklo_epi8(c0, c1), _mm_unpackhi_epi8(c0, c1)];
            let d: &mut [u8; 32] = (&mut dst[x * 2..x * 2 + 32]).try_into().unwrap();
            for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(o) {
                _mm_storeu_si128(chunk, o);
            }
        } else {
            let (c0, c1, c2) = if SUBGREEN {
                (
                    _mm_add_epi8(v[1 % P], v[0]),
                    v[0],
                    _mm_add_epi8(v[2 % P], v[0]),
                )
            } else {
                (
                    _mm_xor_si128(v[0], xm),
                    _mm_xor_si128(v[1 % P], xm),
                    _mm_xor_si128(v[2 % P], xm),
                )
            };
            if P == 3 {
                let m = |r: &[u8; 16], gm: &[u8; 16], b: &[u8; 16]| {
                    _mm_or_si128(
                        _mm_or_si128(
                            _mm_shuffle_epi8(c0, _mm_loadu_si128(r)),
                            _mm_shuffle_epi8(c1, _mm_loadu_si128(gm)),
                        ),
                        _mm_shuffle_epi8(c2, _mm_loadu_si128(b)),
                    )
                };
                let o = [
                    m(&SHUF_R0, &SHUF_G0, &SHUF_B0),
                    m(&SHUF_R1, &SHUF_G1, &SHUF_B1),
                    m(&SHUF_R2, &SHUF_G2, &SHUF_B2),
                ];
                let d: &mut [u8; 48] = (&mut dst[x * 3..x * 3 + 48]).try_into().unwrap();
                for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(o) {
                    _mm_storeu_si128(chunk, o);
                }
            } else {
                let c3 = if SUBGREEN {
                    v[3 % P]
                } else {
                    _mm_xor_si128(v[3 % P], xm)
                };
                let (rg_lo, rg_hi) = (_mm_unpacklo_epi8(c0, c1), _mm_unpackhi_epi8(c0, c1));
                let (ba_lo, ba_hi) = (_mm_unpacklo_epi8(c2, c3), _mm_unpackhi_epi8(c2, c3));
                let o = [
                    _mm_unpacklo_epi16(rg_lo, ba_lo),
                    _mm_unpackhi_epi16(rg_lo, ba_lo),
                    _mm_unpacklo_epi16(rg_hi, ba_hi),
                    _mm_unpackhi_epi16(rg_hi, ba_hi),
                ];
                let d: &mut [u8; 64] = (&mut dst[x * 4..x * 4 + 64]).try_into().unwrap();
                for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(o) {
                    _mm_storeu_si128(chunk, o);
                }
            }
        }
        x += 16;
    }
    let mut acc = [0u8; P];
    if x > 0 {
        for p in 0..P {
            acc[p] = _mm_extract_epi8::<15>(carry[p]) as u8;
        }
    }
    planar_row_u8_tail::<P, SUBGREEN>(res, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_neon<const P: usize, const SUBGREEN: bool>(
    _t: NeonToken,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    xor_mask: u8,
) {
    let width = prev.len() / P;
    let zero = vdupq_n_u8(0);
    let xm = vdupq_n_u8(xor_mask);
    let mut carry = [zero; P];
    let mut x = 0usize;
    while x + 16 <= width {
        let mut v = [zero; P];
        for p in 0..P {
            let mut s = vld1q_u8(<&[u8; 16]>::try_from(&res[p][x..x + 16]).unwrap());
            if has_prefix(modes[p]) {
                s = vaddq_u8(s, vextq_u8::<15>(zero, s));
                s = vaddq_u8(s, vextq_u8::<14>(zero, s));
                s = vaddq_u8(s, vextq_u8::<12>(zero, s));
                s = vaddq_u8(s, vextq_u8::<8>(zero, s));
                s = vaddq_u8(s, carry[p]);
                carry[p] = vdupq_laneq_u8::<15>(s);
            }
            let at = p * width + x;
            let pv: &mut [u8; 16] = (&mut prev[at..at + 16]).try_into().unwrap();
            if has_north(modes[p]) {
                s = vaddq_u8(s, vld1q_u8(&*pv));
            }
            vst1q_u8(pv, s);
            v[p] = s;
        }
        if P == 1 {
            vst1q_u8(
                <&mut [u8; 16]>::try_from(&mut dst[x..x + 16]).unwrap(),
                veorq_u8(v[0], xm),
            );
        } else if P == 2 {
            vst2q_u8(
                <&mut [u8; 32]>::try_from(&mut dst[x * 2..x * 2 + 32]).unwrap(),
                uint8x16x2_t(veorq_u8(v[0], xm), veorq_u8(v[1 % P], xm)),
            );
        } else {
            let (c0, c1, c2) = if SUBGREEN {
                (vaddq_u8(v[1 % P], v[0]), v[0], vaddq_u8(v[2 % P], v[0]))
            } else {
                (
                    veorq_u8(v[0], xm),
                    veorq_u8(v[1 % P], xm),
                    veorq_u8(v[2 % P], xm),
                )
            };
            if P == 3 {
                vst3q_u8(
                    <&mut [u8; 48]>::try_from(&mut dst[x * 3..x * 3 + 48]).unwrap(),
                    uint8x16x3_t(c0, c1, c2),
                );
            } else {
                let c3 = if SUBGREEN {
                    v[3 % P]
                } else {
                    veorq_u8(v[3 % P], xm)
                };
                vst4q_u8(
                    <&mut [u8; 64]>::try_from(&mut dst[x * 4..x * 4 + 64]).unwrap(),
                    uint8x16x4_t(c0, c1, c2, c3),
                );
            }
        }
        x += 16;
    }
    let mut acc = [0u8; P];
    for p in 0..P {
        acc[p] = vgetq_lane_u8::<15>(carry[p]);
    }
    planar_row_u8_tail::<P, SUBGREEN>(res, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_wasm_dyn(
    _t: Wasm128Token,
    planes: usize,
    subgreen: bool,
    res: &[&[u8]; 4],
    modes: [u8; 4],
    prev: &mut [u8],
    dst: &mut [u8],
    xor_mask: u8,
) {
    let width = prev.len() / planes;
    let zero = u8x16_splat(0);
    let xm = u8x16_splat(xor_mask);
    let mut carry = [zero; 4];
    let mut x = 0usize;
    while x + 16 <= width {
        let mut v = [[0u8; 16]; 4];
        for p in 0..planes {
            let mut s = v128_load(<&[u8; 16]>::try_from(&res[p][x..x + 16]).unwrap());
            if has_prefix(modes[p]) {
                s = u8x16_add(
                    s,
                    i8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(s, zero),
                );
                s = u8x16_add(
                    s,
                    i8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(s, zero),
                );
                s = u8x16_add(
                    s,
                    i8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(s, zero),
                );
                s = u8x16_add(
                    s,
                    i8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(
                        s, zero,
                    ),
                );
                s = u8x16_add(s, carry[p]);
                carry[p] = i8x16_shuffle::<
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                    15,
                >(s, s);
            }
            let at = p * width + x;
            let pv: &mut [u8; 16] = (&mut prev[at..at + 16]).try_into().unwrap();
            if has_north(modes[p]) {
                s = u8x16_add(s, v128_load(&*pv));
            }
            v128_store(pv, s);
            let out_v = if subgreen { s } else { v128_xor(s, xm) };
            v128_store(&mut v[p], out_v);
        }
        let px = &mut dst[x * planes..(x + 16) * planes];
        match (planes, subgreen) {
            (1, _) => px.copy_from_slice(&v[0]),
            (2, _) => {
                for (i, d) in px.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    d[0] = v[0][i];
                    d[1] = v[1][i];
                }
            }
            (3, true) => {
                for (i, d) in px.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let g = v[0][i];
                    d[0] = v[1][i].wrapping_add(g);
                    d[1] = g;
                    d[2] = v[2][i].wrapping_add(g);
                }
            }
            (3, false) => {
                for (i, d) in px.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    d[0] = v[0][i];
                    d[1] = v[1][i];
                    d[2] = v[2][i];
                }
            }
            (4, true) => {
                for (i, d) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let g = v[0][i];
                    d[0] = v[1][i].wrapping_add(g);
                    d[1] = g;
                    d[2] = v[2][i].wrapping_add(g);
                    d[3] = v[3][i];
                }
            }
            _ => {
                for (i, d) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    d[0] = v[0][i];
                    d[1] = v[1][i];
                    d[2] = v[2][i];
                    d[3] = v[3][i];
                }
            }
        }
        x += 16;
    }
    let mut acc = [0u8; 4];
    for p in 0..planes {
        acc[p] = u8x16_extract_lane::<15>(carry[p]);
    }
    planar_row_u8_tail_dyn(planes, subgreen, res, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
fn planar_row_u8_tail_dyn(
    planes: usize,
    subgreen: bool,
    res: &[&[u8]; 4],
    modes: [u8; 4],
    prev: &mut [u8],
    dst: &mut [u8],
    from: usize,
    mut acc: [u8; 4],
    xor_mask: u8,
) {
    let width = prev.len() / planes;
    for x in from..width {
        let mut v = [0u8; 4];
        for p in 0..planes {
            let r = res[p][x];
            let mut s = if has_prefix(modes[p]) {
                acc[p] = acc[p].wrapping_add(r);
                acc[p]
            } else {
                r
            };
            if has_north(modes[p]) {
                s = s.wrapping_add(prev[p * width + x]);
            }
            prev[p * width + x] = s;
            v[p] = s;
        }
        let d = &mut dst[x * planes..(x + 1) * planes];
        if subgreen {
            let g = v[0];
            d[0] = v[1].wrapping_add(g);
            d[1] = g;
            d[2] = v[2].wrapping_add(g);
            if planes == 4 {
                d[3] = v[3];
            }
        } else {
            for p in 0..planes {
                d[p] = v[p] ^ xor_mask;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", test))]
fn planar_row_u8_wasm<const P: usize, const SUBGREEN: bool>(
    t: Wasm128Token,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    xor_mask: u8,
) {
    let mut r = [&[][..]; 4];
    let mut m = [0u8; 4];
    for p in 0..P {
        r[p] = res[p];
        m[p] = modes[p];
    }
    planar_row_u8_wasm_dyn(t, P, SUBGREEN, &r, m, prev, dst, xor_mask);
}

// =============================================================================
// Fused 16-bit row decode: per-plane inverse + color/interleave in one pass
// =============================================================================

/// Reconstructs one 16-bit row of `P` plane rows in place over `prev`
/// (`P * width` samples, plane-major) from zigzag high/low residual rows and
/// writes its little-endian pixels to `dst`.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn planar_row_u16<const P: usize, const SUBGREEN: bool>(
    hi: [&[u8]; P],
    lo: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u16],
    dst: &mut [u8],
    xor_mask: u16,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return planar_row_u16_v3::<P, SUBGREEN>(t, hi, lo, modes, prev, dst, xor_mask);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return planar_row_u16_neon::<P, SUBGREEN>(t, hi, lo, modes, prev, dst, xor_mask);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return planar_row_u16_wasm::<P, SUBGREEN>(t, hi, lo, modes, prev, dst, xor_mask);
    }
    planar_row_u16_tail::<P, SUBGREEN>(hi, lo, modes, prev, dst, 0, [0; P], xor_mask);
}

/// Writes pixel `x` (native-endian) from the reconstructed plane samples `v`.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline(always)]
fn put_px16<const P: usize, const SUBGREEN: bool>(
    dst: &mut [u8],
    x: usize,
    v: [u16; P],
    xor_mask: u16,
) {
    let px = &mut dst[x * 2 * P..(x + 1) * 2 * P];
    if SUBGREEN {
        let g = v[0];
        px[0..2].copy_from_slice(&v[1 % P].wrapping_add(g).to_ne_bytes());
        px[2..4].copy_from_slice(&g.to_ne_bytes());
        px[4..6].copy_from_slice(&v[2 % P].wrapping_add(g).to_ne_bytes());
        if P == 4 {
            px[6..8].copy_from_slice(&v[3 % P].to_ne_bytes());
        }
    } else {
        for p in 0..P {
            px[2 * p..2 * p + 2].copy_from_slice(&(v[p] ^ xor_mask).to_ne_bytes());
        }
    }
}

/// Scalar row decode from column `from`, continuing running sums `acc`.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn planar_row_u16_tail<const P: usize, const SUBGREEN: bool>(
    hi: [&[u8]; P],
    lo: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u16],
    dst: &mut [u8],
    from: usize,
    acc: [u16; P],
    xor_mask: u16,
) {
    let width = prev.len() / P;
    let mut acc = acc;
    for x in from..width {
        let mut v = [0u16; P];
        for p in 0..P {
            let r = unzigzag16(u16::from_be_bytes([hi[p][x], lo[p][x]]));
            let mut s = if has_prefix(modes[p]) {
                acc[p] = acc[p].wrapping_add(r);
                acc[p]
            } else {
                r
            };
            if has_north(modes[p]) {
                s = s.wrapping_add(prev[p * width + x]);
            }
            prev[p * width + x] = s;
            v[p] = s;
        }
        put_px16::<P, SUBGREEN>(dst, x, v, xor_mask);
    }
}

/// `pshufb` masks building 48 bytes of packed RGB16 from 8-lane R, G, B
/// vectors: `[k][c]` selects channel `c`'s bytes for output block `k`.
#[cfg(target_arch = "x86_64")]
const fn rgb16_masks() -> [[[u8; 16]; 3]; 3] {
    let mut m = [[[0x80u8; 16]; 3]; 3];
    let mut k = 0;
    while k < 3 {
        let mut j = 0;
        while j < 16 {
            let e = 8 * k + j / 2;
            m[k][e % 3][j] = ((e / 3) * 2 + j % 2) as u8;
            j += 1;
        }
        k += 1;
    }
    m
}
#[cfg(target_arch = "x86_64")]
const RGB16_MASKS: [[[u8; 16]; 3]; 3] = rgb16_masks();

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u16_v3<const P: usize, const SUBGREEN: bool>(
    _t: X64V3Token,
    hi: [&[u8]; P],
    lo: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u16],
    dst: &mut [u8],
    xor_mask: u16,
) {
    let width = prev.len() / P;
    let one = _mm_set1_epi16(1);
    let zero = _mm_setzero_si128();
    let xm = _mm_set1_epi16(xor_mask as i16);
    let last = _mm_set_epi8(
        15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14,
    );
    let mut carry = [zero; P];
    let mut x = 0usize;
    while x + 8 <= width {
        let mut v = [zero; P];
        for p in 0..P {
            let h = _mm_cvtsi64_si128(i64::from_le_bytes(hi[p][x..x + 8].try_into().unwrap()));
            let l = _mm_cvtsi64_si128(i64::from_le_bytes(lo[p][x..x + 8].try_into().unwrap()));
            let z = _mm_unpacklo_epi8(l, h);
            let mut s = _mm_xor_si128(
                _mm_srli_epi16::<1>(z),
                _mm_sub_epi16(zero, _mm_and_si128(z, one)),
            );
            if has_prefix(modes[p]) {
                s = _mm_add_epi16(s, _mm_slli_si128::<2>(s));
                s = _mm_add_epi16(s, _mm_slli_si128::<4>(s));
                s = _mm_add_epi16(s, _mm_slli_si128::<8>(s));
                s = _mm_add_epi16(s, carry[p]);
                carry[p] = _mm_shuffle_epi8(s, last);
            }
            let at = p * width + x;
            let pv: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            if has_north(modes[p]) {
                s = _mm_add_epi16(s, _mm_loadu_si128(&*pv));
            }
            _mm_storeu_si128(pv, s);
            v[p] = s;
        }
        if P == 1 {
            _mm_storeu_si128(
                <&mut [u8; 16]>::try_from(&mut dst[x * 2..x * 2 + 16]).unwrap(),
                _mm_xor_si128(v[0], xm),
            );
        } else if P == 2 {
            let c0 = _mm_xor_si128(v[0], xm);
            let c1 = _mm_xor_si128(v[1 % P], xm);
            let o = [_mm_unpacklo_epi16(c0, c1), _mm_unpackhi_epi16(c0, c1)];
            let d: &mut [u8; 32] = (&mut dst[x * 4..x * 4 + 32]).try_into().unwrap();
            for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(o) {
                _mm_storeu_si128(chunk, o);
            }
        } else {
            let (c0, c1, c2) = if SUBGREEN {
                (
                    _mm_add_epi16(v[1 % P], v[0]),
                    v[0],
                    _mm_add_epi16(v[2 % P], v[0]),
                )
            } else {
                (
                    _mm_xor_si128(v[0], xm),
                    _mm_xor_si128(v[1 % P], xm),
                    _mm_xor_si128(v[2 % P], xm),
                )
            };
            if P == 3 {
                let d: &mut [u8; 48] = (&mut dst[x * 6..x * 6 + 48]).try_into().unwrap();
                for (k, chunk) in d.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let m = &RGB16_MASKS[k];
                    let o = _mm_or_si128(
                        _mm_or_si128(
                            _mm_shuffle_epi8(c0, _mm_loadu_si128(&m[0])),
                            _mm_shuffle_epi8(c1, _mm_loadu_si128(&m[1])),
                        ),
                        _mm_shuffle_epi8(c2, _mm_loadu_si128(&m[2])),
                    );
                    _mm_storeu_si128(chunk, o);
                }
            } else {
                let c3 = if SUBGREEN {
                    v[3 % P]
                } else {
                    _mm_xor_si128(v[3 % P], xm)
                };
                let (rg_lo, rg_hi) = (_mm_unpacklo_epi16(c0, c1), _mm_unpackhi_epi16(c0, c1));
                let (ba_lo, ba_hi) = (_mm_unpacklo_epi16(c2, c3), _mm_unpackhi_epi16(c2, c3));
                let o = [
                    _mm_unpacklo_epi32(rg_lo, ba_lo),
                    _mm_unpackhi_epi32(rg_lo, ba_lo),
                    _mm_unpacklo_epi32(rg_hi, ba_hi),
                    _mm_unpackhi_epi32(rg_hi, ba_hi),
                ];
                let d: &mut [u8; 64] = (&mut dst[x * 8..x * 8 + 64]).try_into().unwrap();
                for (chunk, o) in d.as_chunks_mut::<16>().0.iter_mut().zip(o) {
                    _mm_storeu_si128(chunk, o);
                }
            }
        }
        x += 8;
    }
    let mut acc = [0u16; P];
    for p in 0..P {
        acc[p] = _mm_extract_epi16::<7>(carry[p]) as u16;
    }
    planar_row_u16_tail::<P, SUBGREEN>(hi, lo, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn planar_row_u16_neon<const P: usize, const SUBGREEN: bool>(
    _t: NeonToken,
    hi: [&[u8]; P],
    lo: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u16],
    dst: &mut [u8],
    xor_mask: u16,
) {
    let width = prev.len() / P;
    let one = vdupq_n_u16(1);
    let zero = vdupq_n_u16(0);
    let xm = vdupq_n_u16(xor_mask);
    let mut carry = [zero; P];
    let mut x = 0usize;
    while x + 8 <= width {
        let mut v = [zero; P];
        for p in 0..P {
            let h = vld1_u8(<&[u8; 8]>::try_from(&hi[p][x..x + 8]).unwrap());
            let l = vld1_u8(<&[u8; 8]>::try_from(&lo[p][x..x + 8]).unwrap());
            // Little-endian lanes: low byte from `lo`, high byte from `hi`.
            let z = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(l, h), vzip2_u8(l, h)));
            let mut s = veorq_u16(vshrq_n_u16::<1>(z), vsubq_u16(zero, vandq_u16(z, one)));
            if has_prefix(modes[p]) {
                s = vaddq_u16(s, vextq_u16::<7>(zero, s));
                s = vaddq_u16(s, vextq_u16::<6>(zero, s));
                s = vaddq_u16(s, vextq_u16::<4>(zero, s));
                s = vaddq_u16(s, carry[p]);
                carry[p] = vdupq_laneq_u16::<7>(s);
            }
            let at = p * width + x;
            let pv: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            if has_north(modes[p]) {
                s = vaddq_u16(s, vld1q_u16(&*pv));
            }
            vst1q_u16(pv, s);
            v[p] = s;
        }
        if P == 1 {
            vst1q_u8(
                <&mut [u8; 16]>::try_from(&mut dst[x * 2..x * 2 + 16]).unwrap(),
                vreinterpretq_u8_u16(veorq_u16(v[0], xm)),
            );
        } else if P == 2 {
            let mut t = [0u16; 16];
            vst2q_u16(
                &mut t,
                uint16x8x2_t(veorq_u16(v[0], xm), veorq_u16(v[1 % P], xm)),
            );
            let d: &mut [u8; 32] = (&mut dst[x * 4..x * 4 + 32]).try_into().unwrap();
            d.copy_from_slice(bytemuck::cast_slice(&t));
        } else {
            let (c0, c1, c2) = if SUBGREEN {
                (vaddq_u16(v[1 % P], v[0]), v[0], vaddq_u16(v[2 % P], v[0]))
            } else {
                (
                    veorq_u16(v[0], xm),
                    veorq_u16(v[1 % P], xm),
                    veorq_u16(v[2 % P], xm),
                )
            };
            if P == 3 {
                let mut t = [0u16; 24];
                vst3q_u16(&mut t, uint16x8x3_t(c0, c1, c2));
                let d: &mut [u8; 48] = (&mut dst[x * 6..x * 6 + 48]).try_into().unwrap();
                d.copy_from_slice(bytemuck::cast_slice(&t));
            } else {
                let c3 = if SUBGREEN {
                    v[3 % P]
                } else {
                    veorq_u16(v[3 % P], xm)
                };
                let mut t = [0u16; 32];
                vst4q_u16(&mut t, uint16x8x4_t(c0, c1, c2, c3));
                let d: &mut [u8; 64] = (&mut dst[x * 8..x * 8 + 64]).try_into().unwrap();
                d.copy_from_slice(bytemuck::cast_slice(&t));
            }
        }
        x += 8;
    }
    let mut acc = [0u16; P];
    for p in 0..P {
        acc[p] = vgetq_lane_u16::<7>(carry[p]);
    }
    planar_row_u16_tail::<P, SUBGREEN>(hi, lo, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn put_px16_dyn(
    planes: usize,
    subgreen: bool,
    dst: &mut [u8],
    x: usize,
    v: [u16; 4],
    xor_mask: u16,
) {
    let px = &mut dst[x * 2 * planes..(x + 1) * 2 * planes];
    if subgreen {
        let g = v[0];
        px[0..2].copy_from_slice(&v[1].wrapping_add(g).to_ne_bytes());
        px[2..4].copy_from_slice(&g.to_ne_bytes());
        px[4..6].copy_from_slice(&v[2].wrapping_add(g).to_ne_bytes());
        if planes == 4 {
            px[6..8].copy_from_slice(&v[3].to_ne_bytes());
        }
    } else {
        for p in 0..planes {
            px[2 * p..2 * p + 2].copy_from_slice(&(v[p] ^ xor_mask).to_ne_bytes());
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
fn planar_row_u16_tail_dyn(
    planes: usize,
    subgreen: bool,
    hi: &[&[u8]; 4],
    lo: &[&[u8]; 4],
    modes: [u8; 4],
    prev: &mut [u16],
    dst: &mut [u8],
    from: usize,
    mut acc: [u16; 4],
    xor_mask: u16,
) {
    let width = prev.len() / planes;
    for x in from..width {
        let mut v = [0u16; 4];
        for p in 0..planes {
            let r = unzigzag16(u16::from_be_bytes([hi[p][x], lo[p][x]]));
            let mut s = if has_prefix(modes[p]) {
                acc[p] = acc[p].wrapping_add(r);
                acc[p]
            } else {
                r
            };
            if has_north(modes[p]) {
                s = s.wrapping_add(prev[p * width + x]);
            }
            prev[p * width + x] = s;
            v[p] = s;
        }
        put_px16_dyn(planes, subgreen, dst, x, v, xor_mask);
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u16_wasm_dyn(
    _t: Wasm128Token,
    planes: usize,
    subgreen: bool,
    hi: &[&[u8]; 4],
    lo: &[&[u8]; 4],
    modes: [u8; 4],
    prev: &mut [u16],
    dst: &mut [u8],
    xor_mask: u16,
) {
    let width = prev.len() / planes;
    let one = u16x8_splat(1);
    let zero = u16x8_splat(0);
    let mut carry = [zero; 4];
    let mut x = 0usize;
    while x + 8 <= width {
        let mut v = [[0u16; 8]; 4];
        for p in 0..planes {
            let mut hb = [0u8; 16];
            let mut lb = [0u8; 16];
            hb[..8].copy_from_slice(&hi[p][x..x + 8]);
            lb[..8].copy_from_slice(&lo[p][x..x + 8]);
            let z = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                v128_load(&lb),
                v128_load(&hb),
            );
            let mut s = v128_xor(u16x8_shr(z, 1), i16x8_sub(zero, v128_and(z, one)));
            if has_prefix(modes[p]) {
                s = i16x8_add(s, i16x8_shuffle::<8, 0, 1, 2, 3, 4, 5, 6>(s, zero));
                s = i16x8_add(s, i16x8_shuffle::<8, 8, 0, 1, 2, 3, 4, 5>(s, zero));
                s = i16x8_add(s, i16x8_shuffle::<8, 8, 8, 8, 0, 1, 2, 3>(s, zero));
                s = i16x8_add(s, carry[p]);
                carry[p] = i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(s, s);
            }
            let at = p * width + x;
            let pv: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            if has_north(modes[p]) {
                s = i16x8_add(s, v128_load(&*pv));
            }
            v128_store(pv, s);
            v128_store(&mut v[p], s);
        }
        let px = &mut dst[x * 2 * planes..(x + 8) * 2 * planes];
        match (planes, subgreen) {
            (1, _) => {
                for (i, d) in px.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *d = (v[0][i] ^ xor_mask).to_ne_bytes();
                }
            }
            (2, _) => {
                for (i, d) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    d[0..2].copy_from_slice(&(v[0][i] ^ xor_mask).to_ne_bytes());
                    d[2..4].copy_from_slice(&(v[1][i] ^ xor_mask).to_ne_bytes());
                }
            }
            (3, true) => {
                for (i, d) in px.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    let g = v[0][i];
                    d[0..2].copy_from_slice(&v[1][i].wrapping_add(g).to_ne_bytes());
                    d[2..4].copy_from_slice(&g.to_ne_bytes());
                    d[4..6].copy_from_slice(&v[2][i].wrapping_add(g).to_ne_bytes());
                }
            }
            (3, false) => {
                for (i, d) in px.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    d[0..2].copy_from_slice(&(v[0][i] ^ xor_mask).to_ne_bytes());
                    d[2..4].copy_from_slice(&(v[1][i] ^ xor_mask).to_ne_bytes());
                    d[4..6].copy_from_slice(&(v[2][i] ^ xor_mask).to_ne_bytes());
                }
            }
            (4, true) => {
                for (i, d) in px.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let g = v[0][i];
                    d[0..2].copy_from_slice(&v[1][i].wrapping_add(g).to_ne_bytes());
                    d[2..4].copy_from_slice(&g.to_ne_bytes());
                    d[4..6].copy_from_slice(&v[2][i].wrapping_add(g).to_ne_bytes());
                    d[6..8].copy_from_slice(&v[3][i].to_ne_bytes());
                }
            }
            _ => {
                for (i, d) in px.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    d[0..2].copy_from_slice(&(v[0][i] ^ xor_mask).to_ne_bytes());
                    d[2..4].copy_from_slice(&(v[1][i] ^ xor_mask).to_ne_bytes());
                    d[4..6].copy_from_slice(&(v[2][i] ^ xor_mask).to_ne_bytes());
                    d[6..8].copy_from_slice(&(v[3][i] ^ xor_mask).to_ne_bytes());
                }
            }
        }
        x += 8;
    }
    let mut acc = [0u16; 4];
    for p in 0..planes {
        acc[p] = u16x8_extract_lane::<7>(carry[p]);
    }
    planar_row_u16_tail_dyn(planes, subgreen, hi, lo, modes, prev, dst, x, acc, xor_mask);
}

#[cfg(all(target_arch = "wasm32", test))]
fn planar_row_u16_wasm<const P: usize, const SUBGREEN: bool>(
    t: Wasm128Token,
    hi: [&[u8]; P],
    lo: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u16],
    dst: &mut [u8],
    xor_mask: u16,
) {
    let mut h = [&[][..]; 4];
    let mut l = [&[][..]; 4];
    let mut m = [0u8; 4];
    for p in 0..P {
        h[p] = hi[p];
        l[p] = lo[p];
        m[p] = modes[p];
    }
    planar_row_u16_wasm_dyn(t, P, SUBGREEN, &h, &l, m, prev, dst, xor_mask);
}

// =============================================================================
// Group drivers
// =============================================================================

/// Plane count for a planar-predictor format (`channels` in 1, 3, 4).
pub(crate) const fn planes_for(channels: usize) -> usize {
    channels
}

/// Decodes a frozen Gray/RGB/RGBA planar-predictor group (`7..=12`, RGB/RGBA
/// green-subtracted).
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
    decode_group_mode(
        raw,
        width,
        rows,
        channels,
        sample_bytes,
        channels >= 3,
        false,
        output,
        stride,
        prev8,
        prev16,
        check_row,
        bad,
    )
}

/// Decodes a planar-predictor group with configurable green-subtraction and
/// signed-integer sign-flip (`I8`/`I16`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group_mode(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: usize,
    sample_bytes: usize,
    subgreen: bool,
    sign_flip: bool,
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
    if raw.len() != np + n * planes * sample_bytes
        || !matches!(channels, 1..=4)
        || (subgreen && !matches!(channels, 3 | 4))
    {
        return Err(bad);
    }
    let (packed, body) = raw.split_at(np);
    if !validate_preds(packed, planes, rows) {
        return Err(bad);
    }
    if sample_bytes == 1 {
        let xm = if sign_flip { 0x80u8 } else { 0u8 };
        let need = width * planes;
        if prev8.capacity() < need {
            *prev8 = alloc::vec::Vec::new();
            prev8
                .try_reserve_exact(need)
                .map_err(|_| crate::Error::TooLarge)?;
        }
        prev8.clear();
        prev8.resize(need, 0);
        for y in 0..rows {
            check_row()?;
            let row = |p: usize| &body[p * n + y * width..][..width];
            let mode = |p: usize| pred_at(packed, p * rows + y);
            let dst = &mut output[y * stride..][..width * channels];
            #[cfg(target_arch = "wasm32")]
            {
                let mut r = [&[][..]; 4];
                let mut m = [0u8; 4];
                for p in 0..planes {
                    r[p] = row(p);
                    m[p] = mode(p);
                }
                let xm_eff = if subgreen { 0 } else { xm };
                if let Some(t) = Wasm128Token::summon() {
                    planar_row_u8_wasm_dyn(t, planes, subgreen, &r, m, prev8, dst, xm_eff);
                } else {
                    planar_row_u8_tail_dyn(planes, subgreen, &r, m, prev8, dst, 0, [0; 4], xm_eff);
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            match (channels, subgreen) {
                (1, _) => planar_row_u8::<1, false>([row(0)], [mode(0)], prev8, dst, xm),
                (2, _) => {
                    planar_row_u8::<2, false>([row(0), row(1)], [mode(0), mode(1)], prev8, dst, xm)
                }
                (3, true) => planar_row_u8::<3, true>(
                    [row(0), row(1), row(2)],
                    [mode(0), mode(1), mode(2)],
                    prev8,
                    dst,
                    0,
                ),
                (3, false) => planar_row_u8::<3, false>(
                    [row(0), row(1), row(2)],
                    [mode(0), mode(1), mode(2)],
                    prev8,
                    dst,
                    xm,
                ),
                (4, true) => planar_row_u8::<4, true>(
                    [row(0), row(1), row(2), row(3)],
                    [mode(0), mode(1), mode(2), mode(3)],
                    prev8,
                    dst,
                    0,
                ),
                _ => planar_row_u8::<4, false>(
                    [row(0), row(1), row(2), row(3)],
                    [mode(0), mode(1), mode(2), mode(3)],
                    prev8,
                    dst,
                    xm,
                ),
            }
        }
    } else {
        let xm = if sign_flip { 0x8000u16 } else { 0u16 };
        let need = width * planes;
        if prev16.capacity() < need {
            *prev16 = alloc::vec::Vec::new();
            prev16
                .try_reserve_exact(need)
                .map_err(|_| crate::Error::TooLarge)?;
        }
        prev16.clear();
        prev16.resize(need, 0);
        let (hi_block, lo_block) = body.split_at(n * planes);
        for y in 0..rows {
            check_row()?;
            let hi = |p: usize| &hi_block[p * n + y * width..][..width];
            let lo = |p: usize| &lo_block[p * n + y * width..][..width];
            let mode = |p: usize| pred_at(packed, p * rows + y);
            let dst = &mut output[y * stride..][..width * channels * 2];
            #[cfg(target_arch = "wasm32")]
            {
                let mut h = [&[][..]; 4];
                let mut l = [&[][..]; 4];
                let mut m = [0u8; 4];
                for p in 0..planes {
                    h[p] = hi(p);
                    l[p] = lo(p);
                    m[p] = mode(p);
                }
                let xm_eff = if subgreen { 0 } else { xm };
                if let Some(t) = Wasm128Token::summon() {
                    planar_row_u16_wasm_dyn(t, planes, subgreen, &h, &l, m, prev16, dst, xm_eff);
                } else {
                    planar_row_u16_tail_dyn(
                        planes, subgreen, &h, &l, m, prev16, dst, 0, [0; 4], xm_eff,
                    );
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            match (channels, subgreen) {
                (1, _) => planar_row_u16::<1, false>([hi(0)], [lo(0)], [mode(0)], prev16, dst, xm),
                (2, _) => planar_row_u16::<2, false>(
                    [hi(0), hi(1)],
                    [lo(0), lo(1)],
                    [mode(0), mode(1)],
                    prev16,
                    dst,
                    xm,
                ),
                (3, true) => planar_row_u16::<3, true>(
                    [hi(0), hi(1), hi(2)],
                    [lo(0), lo(1), lo(2)],
                    [mode(0), mode(1), mode(2)],
                    prev16,
                    dst,
                    0,
                ),
                (3, false) => planar_row_u16::<3, false>(
                    [hi(0), hi(1), hi(2)],
                    [lo(0), lo(1), lo(2)],
                    [mode(0), mode(1), mode(2)],
                    prev16,
                    dst,
                    xm,
                ),
                (4, true) => planar_row_u16::<4, true>(
                    [hi(0), hi(1), hi(2), hi(3)],
                    [lo(0), lo(1), lo(2), lo(3)],
                    [mode(0), mode(1), mode(2), mode(3)],
                    prev16,
                    dst,
                    0,
                ),
                _ => planar_row_u16::<4, false>(
                    [hi(0), hi(1), hi(2), hi(3)],
                    [lo(0), lo(1), lo(2), lo(3)],
                    [mode(0), mode(1), mode(2), mode(3)],
                    prev16,
                    dst,
                    xm,
                ),
            }
        }
    }
    Ok(())
}

/// Forward frozen Gray/RGB/RGBA planar-predictor filter (`7..=12`).
#[cfg(feature = "encode")]
pub(crate) fn encode_group(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: usize,
    sample_bytes: usize,
    out: &mut alloc::vec::Vec<u8>,
) -> Result<(), crate::Error> {
    encode_group_mode(
        pixels,
        stride,
        width,
        rows,
        channels,
        sample_bytes,
        channels >= 3,
        false,
        out,
    )
}

/// Forward planar-predictor filter for one group into `out` (`preds ‖ planes`).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_group_mode(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: usize,
    sample_bytes: usize,
    subgreen: bool,
    sign_flip: bool,
    out: &mut alloc::vec::Vec<u8>,
) -> Result<(), crate::Error> {
    let planes = planes_for(channels);
    let np = pred_bytes(planes, rows);
    let n = width.checked_mul(rows).ok_or(crate::Error::TooLarge)?;
    let total = n
        .checked_mul(planes)
        .and_then(|v| v.checked_mul(sample_bytes))
        .and_then(|v| np.checked_add(v))
        .ok_or(crate::Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = alloc::vec::Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| crate::Error::TooLarge)?;
    }
    out.resize(total, 0);
    let (packed, body) = out.split_at_mut(np);
    let ids_len = planes.checked_mul(rows).ok_or(crate::Error::TooLarge)?;
    let mut ids = alloc::vec::Vec::new();
    ids.try_reserve_exact(ids_len)
        .map_err(|_| crate::Error::TooLarge)?;
    ids.resize(ids_len, 0u8);
    let row_len = width.checked_mul(planes).ok_or(crate::Error::TooLarge)?;
    if sample_bytes == 1 {
        let xm = if sign_flip { 0x80u8 } else { 0u8 };
        let mut cur = alloc::vec::Vec::new();
        cur.try_reserve_exact(row_len)
            .map_err(|_| crate::Error::TooLarge)?;
        cur.resize(row_len, 0u8);
        let mut prev = alloc::vec::Vec::new();
        prev.try_reserve_exact(row_len)
            .map_err(|_| crate::Error::TooLarge)?;
        prev.resize(row_len, 0u8);
        for y in 0..rows {
            let row = &pixels[y * stride..][..width * channels];
            for x in 0..width {
                if subgreen {
                    let px = &row[x * channels..];
                    let g = px[1];
                    cur[x] = g;
                    cur[width + x] = px[0].wrapping_sub(g);
                    cur[2 * width + x] = px[2].wrapping_sub(g);
                    if channels == 4 {
                        cur[3 * width + x] = px[3];
                    }
                } else {
                    let px = &row[x * channels..];
                    for p in 0..channels {
                        cur[p * width + x] = px[p] ^ xm;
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
        let xm = if sign_flip { 0x8000u16 } else { 0u16 };
        let mut cur = alloc::vec::Vec::new();
        cur.try_reserve_exact(row_len)
            .map_err(|_| crate::Error::TooLarge)?;
        cur.resize(row_len, 0u16);
        let mut prev = alloc::vec::Vec::new();
        prev.try_reserve_exact(row_len)
            .map_err(|_| crate::Error::TooLarge)?;
        prev.resize(row_len, 0u16);
        let (hi_block, lo_block) = body.split_at_mut(n * planes);
        for y in 0..rows {
            let row = &pixels[y * stride..][..width * channels * 2];
            let s = |i: usize| u16::from_ne_bytes([row[2 * i], row[2 * i + 1]]);
            for x in 0..width {
                if subgreen {
                    let base = x * channels;
                    let g = s(base + 1);
                    cur[x] = g;
                    cur[width + x] = s(base).wrapping_sub(g);
                    cur[2 * width + x] = s(base + 2).wrapping_sub(g);
                    if channels == 4 {
                        cur[3 * width + x] = s(base + 3);
                    }
                } else {
                    let base = x * channels;
                    for p in 0..channels {
                        cur[p * width + x] = s(base + p) ^ xm;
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    /// One-plane 16-bit row inverse through the fused kernel.
    fn inverse_row_u16(hi: &[u8], lo: &[u8], prev: &mut [u16], mode: u8) {
        let mut dst = vec![0u8; prev.len() * 2];
        planar_row_u16::<1, false>([hi], [lo], [mode], prev, &mut dst, 0);
        let ne: Vec<u8> = prev.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(dst, ne);
    }

    /// One-plane row inverse through the fused kernel.
    fn inverse_row_u8(res: &[u8], prev: &mut [u8], mode: u8) {
        let mut dst = vec![0u8; prev.len()];
        planar_row_u8::<1, false>([res], [mode], prev, &mut dst, 0);
        assert_eq!(dst, prev);
    }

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

    fn zigzag_rows(s: &mut u64, w: usize, pattern: u32) -> (Vec<u8>, Vec<u8>) {
        (0..w)
            .map(|_| {
                let z = match pattern {
                    0 => rng(s) as u16,
                    1 => (rng(s) % 8) as u16,
                    _ => [0u16, 1, 0xFFFF, 0xFFFE, 0x8000, 0x7FFF][rng(s) as usize % 6],
                };
                (z.to_be_bytes()[0], z.to_be_bytes()[1])
            })
            .unzip()
    }

    fn fused16_case<const P: usize, const SUBGREEN: bool>(
        s: &mut u64,
        w: usize,
        modes: [u8; P],
        pattern: u32,
        xor_mask: u16,
    ) {
        let prev: Vec<u16> = (0..P * w).map(|_| rng(s) as u16).collect();
        let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..P).map(|_| zigzag_rows(s, w, pattern)).collect();
        let hi: [&[u8]; P] = core::array::from_fn(|p| &rows[p].0[..]);
        let lo: [&[u8]; P] = core::array::from_fn(|p| &rows[p].1[..]);
        let (mut want_prev, mut got_prev) = (prev.clone(), prev);
        let (mut want, mut got) = (vec![0u8; 2 * w * P], vec![0u8; 2 * w * P]);
        planar_row_u16_tail::<P, SUBGREEN>(
            hi,
            lo,
            modes,
            &mut want_prev,
            &mut want,
            0,
            [0; P],
            xor_mask,
        );
        planar_row_u16::<P, SUBGREEN>(hi, lo, modes, &mut got_prev, &mut got, xor_mask);
        assert_eq!(
            got_prev, want_prev,
            "prev P={P} sg={SUBGREEN} xm={xor_mask:#x} w={w} modes={modes:?}"
        );
        assert_eq!(
            got, want,
            "pixels P={P} sg={SUBGREEN} xm={xor_mask:#x} w={w} modes={modes:?}"
        );
    }

    /// The dispatched fused 16-bit row kernel equals the scalar definition for
    /// every predictor combination, residual pattern and width, including
    /// partial 8-lane tails, per-plane layouts (`P=1..=4`) and sign-flip.
    #[test]
    fn u16_fused_row_matches_scalar_every_mode_and_width() {
        let mut s = 0x0bad_cafe_f00d_d00du64;
        for w in (1..=40).chain([63, 64, 65, 255, 1000]) {
            for pattern in 0..3 {
                for m in 0..4u8 {
                    fused16_case::<1, false>(&mut s, w, [m], pattern, 0);
                    fused16_case::<1, false>(&mut s, w, [m], pattern, 0x8000);
                }
                for m in 0..16u8 {
                    fused16_case::<2, false>(&mut s, w, [m & 3, m >> 2], pattern, 0);
                    fused16_case::<2, false>(&mut s, w, [m & 3, m >> 2], pattern, 0x8000);
                }
                for m in 0..64u8 {
                    let modes = [m & 3, (m >> 2) & 3, m >> 4];
                    fused16_case::<3, true>(&mut s, w, modes, pattern, 0);
                    if m % 5 == 0 {
                        fused16_case::<3, false>(&mut s, w, modes, pattern, 0);
                        fused16_case::<3, false>(&mut s, w, modes, pattern, 0x8000);
                    }
                }
                for m in (0..=255u8).step_by(if pattern == 0 { 1 } else { 7 }) {
                    let modes = [m & 3, (m >> 2) & 3, (m >> 4) & 3, m >> 6];
                    fused16_case::<4, true>(&mut s, w, modes, pattern, 0);
                    if m % 17 == 0 {
                        fused16_case::<4, false>(&mut s, w, modes, pattern, 0);
                        fused16_case::<4, false>(&mut s, w, modes, pattern, 0x8000);
                    }
                }
            }
        }
    }

    /// The scalar fused 16-bit definition equals an independent per-pixel
    /// reconstruction from the predictor table and zigzag residuals.
    #[test]
    fn u16_fused_scalar_matches_predictor_definition() {
        let mut s = 0x1111_2222_3333_4444u64;
        for w in [1usize, 7, 8, 9, 50] {
            for m in 0..=255u8 {
                let modes = [m & 3, (m >> 2) & 3, (m >> 4) & 3, m >> 6];
                let north: Vec<u16> = (0..4 * w).map(|_| rng(&mut s) as u16).collect();
                let rows: Vec<(Vec<u8>, Vec<u8>)> =
                    (0..4).map(|_| zigzag_rows(&mut s, w, 0)).collect();
                let mut prev = north.clone();
                let mut out = vec![0u8; 8 * w];
                planar_row_u16_tail::<4, true>(
                    core::array::from_fn(|p| &rows[p].0[..]),
                    core::array::from_fn(|p| &rows[p].1[..]),
                    modes,
                    &mut prev,
                    &mut out,
                    0,
                    [0; 4],
                    0,
                );
                let mut want = vec![0u16; 4 * w];
                for p in 0..4 {
                    let n = &north[p * w..(p + 1) * w];
                    for x in 0..w {
                        let z = u16::from_be_bytes([rows[p].0[x], rows[p].1[x]]);
                        // Inverse zigzag: even -> non-negative, odd -> negative.
                        let r = if z & 1 == 0 { z >> 1 } else { !(z >> 1) };
                        let west = if x == 0 { 0 } else { want[p * w + x - 1] };
                        let (nx, nw) = (n[x], if x == 0 { 0 } else { n[x - 1] });
                        let pred = match modes[p] {
                            0 => 0,
                            1 => west,
                            2 => nx,
                            _ => west.wrapping_add(nx).wrapping_sub(nw),
                        };
                        want[p * w + x] = r.wrapping_add(pred);
                    }
                }
                assert_eq!(prev, want, "planes w={w} modes={modes:?}");
                for x in 0..w {
                    let g = want[x];
                    let px: Vec<u8> = [
                        want[w + x].wrapping_add(g),
                        g,
                        want[2 * w + x].wrapping_add(g),
                        want[3 * w + x],
                    ]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                    assert_eq!(
                        out[8 * x..8 * x + 8],
                        px[..],
                        "pixel {x} w={w} modes={modes:?}"
                    );
                }
            }
        }
    }

    fn fused_case<const P: usize, const SUBGREEN: bool>(
        s: &mut u64,
        w: usize,
        modes: [u8; P],
        xor_mask: u8,
    ) {
        let prev: Vec<u8> = (0..P * w).map(|_| rng(s) as u8).collect();
        let res: Vec<Vec<u8>> = (0..P)
            .map(|_| (0..w).map(|_| rng(s) as u8).collect())
            .collect();
        let rows: [&[u8]; P] = core::array::from_fn(|p| &res[p][..]);
        let (mut want_prev, mut got_prev) = (prev.clone(), prev);
        let (mut want, mut got) = (vec![0u8; w * P], vec![0u8; w * P]);
        planar_row_u8_tail::<P, SUBGREEN>(
            rows,
            modes,
            &mut want_prev,
            &mut want,
            0,
            [0; P],
            xor_mask,
        );
        planar_row_u8::<P, SUBGREEN>(rows, modes, &mut got_prev, &mut got, xor_mask);
        assert_eq!(
            got_prev, want_prev,
            "prev P={P} sg={SUBGREEN} xm={xor_mask:#x} w={w} modes={modes:?}"
        );
        assert_eq!(
            got, want,
            "pixels P={P} sg={SUBGREEN} xm={xor_mask:#x} w={w} modes={modes:?}"
        );
    }

    /// The dispatched fused 8-bit row kernel equals the scalar definition for
    /// every predictor combination and width, including partial 16-lane tails,
    /// per-plane layouts (`P=1..=4`) and sign-flip.
    #[test]
    fn u8_fused_row_matches_scalar_every_mode_and_width() {
        let mut s = 0x5eed_1234_abcd_0001u64;
        for w in (1..=67).chain([127, 128, 129, 255, 1000]) {
            for m in 0..4u8 {
                fused_case::<1, false>(&mut s, w, [m], 0);
                fused_case::<1, false>(&mut s, w, [m], 0x80);
            }
            for m in 0..16u8 {
                fused_case::<2, false>(&mut s, w, [m & 3, m >> 2], 0);
                fused_case::<2, false>(&mut s, w, [m & 3, m >> 2], 0x80);
            }
            for m in 0..64u8 {
                let modes = [m & 3, (m >> 2) & 3, m >> 4];
                fused_case::<3, true>(&mut s, w, modes, 0);
                if m % 5 == 0 {
                    fused_case::<3, false>(&mut s, w, modes, 0);
                    fused_case::<3, false>(&mut s, w, modes, 0x80);
                }
            }
            for m in 0..=255u8 {
                let modes = [m & 3, (m >> 2) & 3, (m >> 4) & 3, m >> 6];
                fused_case::<4, true>(&mut s, w, modes, 0);
                if m % 17 == 0 {
                    fused_case::<4, false>(&mut s, w, modes, 0);
                    fused_case::<4, false>(&mut s, w, modes, 0x80);
                }
            }
        }
    }

    /// Every archmage SIMD tier matches scalar across `P=1..=4`, `SUBGREEN`,
    /// and signed `I8`/`I16` sign-flip on both 8-bit and 16-bit kernels.
    #[test]
    fn fused_u8_u16_match_scalar_across_all_tiers_and_sign_flip() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |_perm| {
            let mut s = 0x7777_8888_9999_aaaau64;
            for w in [1usize, 7, 8, 9, 15, 16, 17, 33, 65] {
                for xm8 in [0u8, 0x80] {
                    fused_case::<1, false>(&mut s, w, [3], xm8);
                    fused_case::<2, false>(&mut s, w, [1, 3], xm8);
                    fused_case::<3, false>(&mut s, w, [0, 2, 3], xm8);
                    fused_case::<4, false>(&mut s, w, [1, 2, 3, 0], xm8);
                }
                for xm16 in [0u16, 0x8000] {
                    fused16_case::<1, false>(&mut s, w, [3], 2, xm16);
                    fused16_case::<2, false>(&mut s, w, [1, 3], 2, xm16);
                    fused16_case::<3, false>(&mut s, w, [0, 2, 3], 2, xm16);
                    fused16_case::<4, false>(&mut s, w, [1, 2, 3, 0], 2, xm16);
                }
            }
        });
        assert!(report.permutations_run >= 1);
    }

    /// The scalar fused definition equals an independent per-pixel
    /// reconstruction from the predictor table.
    #[test]
    fn u8_fused_scalar_matches_predictor_definition() {
        let mut s = 0x0dd5_eed5_0000_0042u64;
        for w in [1usize, 5, 16, 33, 100] {
            for m in 0..=255u8 {
                let modes = [m & 3, (m >> 2) & 3, (m >> 4) & 3, m >> 6];
                let north: Vec<u8> = (0..4 * w).map(|_| rng(&mut s) as u8).collect();
                let res: Vec<Vec<u8>> = (0..4)
                    .map(|_| (0..w).map(|_| rng(&mut s) as u8).collect())
                    .collect();
                let mut prev = north.clone();
                let mut out = vec![0u8; 4 * w];
                planar_row_u8_tail::<4, true>(
                    [&res[0], &res[1], &res[2], &res[3]],
                    modes,
                    &mut prev,
                    &mut out,
                    0,
                    [0; 4],
                    0,
                );
                let mut want = vec![0u8; 4 * w];
                for p in 0..4 {
                    let n = &north[p * w..(p + 1) * w];
                    for x in 0..w {
                        let west = if x == 0 { 0 } else { want[p * w + x - 1] };
                        let (nx, nw) = (n[x], if x == 0 { 0 } else { n[x - 1] });
                        let pred = match modes[p] {
                            0 => 0,
                            1 => west,
                            2 => nx,
                            _ => west.wrapping_add(nx).wrapping_sub(nw),
                        };
                        want[p * w + x] = res[p][x].wrapping_add(pred);
                    }
                }
                assert_eq!(prev, want, "planes w={w} modes={modes:?}");
                for x in 0..w {
                    let g = want[x];
                    let px = [
                        want[w + x].wrapping_add(g),
                        g,
                        want[2 * w + x].wrapping_add(g),
                        want[3 * w + x],
                    ];
                    assert_eq!(out[4 * x..4 * x + 4], px, "pixel {x} w={w} modes={modes:?}");
                }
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
