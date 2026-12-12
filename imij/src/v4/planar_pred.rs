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

/// Reconstructs one 16-bit plane row from its zigzag high/low residual bytes.
pub(crate) fn inverse_row_u16(hi: &[u8], lo: &[u8], prev: &mut [u16], mode: u8) {
    debug_assert!(hi.len() == prev.len() && lo.len() == prev.len());
    let (hi, lo) = (&hi[..prev.len()], &lo[..prev.len()]);
    let north = has_north(mode);
    if has_prefix(mode) {
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            return prefix_row_u16_v3(t, hi, lo, prev, north);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = NeonToken::summon() {
            return prefix_row_u16_neon(t, hi, lo, prev, north);
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = Wasm128Token::summon() {
            return prefix_row_u16_wasm(t, hi, lo, prev, north);
        }
        prefix_row_u16_tail(hi, lo, prev, north, 0, 0);
    } else if north {
        for ((p, &h), &l) in prev.iter_mut().zip(hi).zip(lo) {
            *p = p.wrapping_add(unzigzag16(u16::from_be_bytes([h, l])));
        }
    } else {
        for ((p, &h), &l) in prev.iter_mut().zip(hi).zip(lo) {
            *p = unzigzag16(u16::from_be_bytes([h, l]));
        }
    }
}

/// Scalar running-sum inverse from column `from`, continuing sum `acc`.
fn prefix_row_u16_tail(hi: &[u8], lo: &[u8], prev: &mut [u16], north: bool, from: usize, acc: u16) {
    let mut acc = acc;
    for x in from..prev.len() {
        acc = acc.wrapping_add(unzigzag16(u16::from_be_bytes([hi[x], lo[x]])));
        prev[x] = if north {
            prev[x].wrapping_add(acc)
        } else {
            acc
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u16_v3(_t: X64V3Token, hi: &[u8], lo: &[u8], prev: &mut [u16], north: bool) {
    let one = _mm_set1_epi16(1);
    let zero = _mm_setzero_si128();
    let last = _mm_set_epi8(
        15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14,
    );
    let mut carry = zero;
    let n = prev.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let h = _mm_loadu_si128(<&[u8; 16]>::try_from(&hi[x..x + 16]).unwrap());
        let l = _mm_loadu_si128(<&[u8; 16]>::try_from(&lo[x..x + 16]).unwrap());
        for (half, z) in [_mm_unpacklo_epi8(l, h), _mm_unpackhi_epi8(l, h)]
            .into_iter()
            .enumerate()
        {
            let r = _mm_xor_si128(
                _mm_srli_epi16::<1>(z),
                _mm_sub_epi16(zero, _mm_and_si128(z, one)),
            );
            let mut v = _mm_add_epi16(r, _mm_slli_si128::<2>(r));
            v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
            v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
            v = _mm_add_epi16(v, carry);
            carry = _mm_shuffle_epi8(v, last);
            let at = x + half * 8;
            let p: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            let out = if north {
                _mm_add_epi16(v, _mm_loadu_si128(&*p))
            } else {
                v
            };
            _mm_storeu_si128(p, out);
        }
        x += 16;
    }
    let acc = _mm_extract_epi16::<7>(carry) as u16;
    prefix_row_u16_tail(hi, lo, prev, north, x, acc);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u16_neon(_t: NeonToken, hi: &[u8], lo: &[u8], prev: &mut [u16], north: bool) {
    let one = vdupq_n_u16(1);
    let zero = vdupq_n_u16(0);
    let mut carry = zero;
    let n = prev.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let h = vld1q_u8(<&[u8; 16]>::try_from(&hi[x..x + 16]).unwrap());
        let l = vld1q_u8(<&[u8; 16]>::try_from(&lo[x..x + 16]).unwrap());
        for (half, z) in [
            vreinterpretq_u16_u8(vzip1q_u8(l, h)),
            vreinterpretq_u16_u8(vzip2q_u8(l, h)),
        ]
        .into_iter()
        .enumerate()
        {
            let r = veorq_u16(vshrq_n_u16::<1>(z), vsubq_u16(zero, vandq_u16(z, one)));
            let mut v = vaddq_u16(r, vextq_u16::<7>(zero, r));
            v = vaddq_u16(v, vextq_u16::<6>(zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(zero, v));
            v = vaddq_u16(v, carry);
            carry = vdupq_laneq_u16::<7>(v);
            let at = x + half * 8;
            let p: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            let out = if north {
                vaddq_u16(v, vld1q_u16(&*p))
            } else {
                v
            };
            vst1q_u16(p, out);
        }
        x += 16;
    }
    let acc = vgetq_lane_u16::<7>(carry);
    prefix_row_u16_tail(hi, lo, prev, north, x, acc);
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn prefix_row_u16_wasm(_t: Wasm128Token, hi: &[u8], lo: &[u8], prev: &mut [u16], north: bool) {
    let one = u16x8_splat(1);
    let zero = u16x8_splat(0);
    let mut carry = zero;
    let n = prev.len();
    let mut x = 0usize;
    while x + 16 <= n {
        let h = v128_load(<&[u8; 16]>::try_from(&hi[x..x + 16]).unwrap());
        let l = v128_load(<&[u8; 16]>::try_from(&lo[x..x + 16]).unwrap());
        let z_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(l, h);
        let z_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(l, h);
        for (half, z) in [z_lo, z_hi].into_iter().enumerate() {
            let r = v128_xor(u16x8_shr(z, 1), i16x8_sub(zero, v128_and(z, one)));
            // Shift up by k lanes (zero fill): lanes i < k take from `zero`.
            let mut v = i16x8_add(r, i16x8_shuffle::<8, 0, 1, 2, 3, 4, 5, 6>(r, zero));
            v = i16x8_add(v, i16x8_shuffle::<8, 8, 0, 1, 2, 3, 4, 5>(v, zero));
            v = i16x8_add(v, i16x8_shuffle::<8, 8, 8, 8, 0, 1, 2, 3>(v, zero));
            v = i16x8_add(v, carry);
            carry = i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(v, v);
            let at = x + half * 8;
            let p: &mut [u16; 8] = (&mut prev[at..at + 8]).try_into().unwrap();
            let out = if north {
                i16x8_add(v, v128_load(&*p))
            } else {
                v
            };
            v128_store(p, out);
        }
        x += 16;
    }
    let acc = u16x8_extract_lane::<7>(carry);
    prefix_row_u16_tail(hi, lo, prev, north, x, acc);
}

/// Writes one reconstructed 16-bit row as little-endian samples: `[Y]`,
/// `[dr + g, g, db + g]` or `[dr + g, g, db + g, a]` from plane rows
/// `rows = [g | dr | db | a]` of `width` samples each.
fn interleave_u16(rows: &[u16], width: usize, channels: usize, dst: &mut [u8]) {
    let g = &rows[..width];
    match channels {
        1 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(g) {
                *d = v.to_le_bytes();
            }
        }
        3 => {
            let (dr, db) = (&rows[width..2 * width], &rows[2 * width..3 * width]);
            for (((d, &gv), &r), &b) in dst.as_chunks_mut::<6>().0.iter_mut().zip(g).zip(dr).zip(db)
            {
                let [r0, r1] = r.wrapping_add(gv).to_le_bytes();
                let [g0, g1] = gv.to_le_bytes();
                let [b0, b1] = b.wrapping_add(gv).to_le_bytes();
                *d = [r0, r1, g0, g1, b0, b1];
            }
        }
        _ => {
            let (dr, db) = (&rows[width..2 * width], &rows[2 * width..3 * width]);
            let a = &rows[3 * width..4 * width];
            for ((((d, &gv), &r), &b), &av) in dst
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(g)
                .zip(dr)
                .zip(db)
                .zip(a)
            {
                let [r0, r1] = r.wrapping_add(gv).to_le_bytes();
                let [g0, g1] = gv.to_le_bytes();
                let [b0, b1] = b.wrapping_add(gv).to_le_bytes();
                let [a0, a1] = av.to_le_bytes();
                *d = [r0, r1, g0, g1, b0, b1, a0, a1];
            }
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
// Fused 8-bit row decode: per-plane inverse + color/interleave in one pass
// =============================================================================

/// Reconstructs one 8-bit row of `P` plane rows in place over `prev`
/// (`P * width` bytes, plane-major) and writes its packed pixels to `dst`:
/// `[Y]`, `[dr + g, g, db + g]` or `[dr + g, g, db + g, a]`.
fn planar_row_u8<const P: usize>(res: [&[u8]; P], modes: [u8; P], prev: &mut [u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return planar_row_u8_v3::<P>(t, res, modes, prev, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return planar_row_u8_neon::<P>(t, res, modes, prev, dst);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return planar_row_u8_wasm::<P>(t, res, modes, prev, dst);
    }
    planar_row_u8_tail::<P>(res, modes, prev, dst, 0, [0; P]);
}

/// Scalar row decode from column `from`, continuing running sums `acc`.
fn planar_row_u8_tail<const P: usize>(
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
    from: usize,
    acc: [u8; P],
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
        if P == 1 {
            px[0] = v[0];
        } else {
            px[0] = v[1 % P].wrapping_add(v[0]);
            px[1] = v[0];
            px[2] = v[2 % P].wrapping_add(v[0]);
            if P == 4 {
                px[3] = v[3];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_v3<const P: usize>(
    _t: X64V3Token,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    use super::fast_lz::{
        SHUF_B0, SHUF_B1, SHUF_B2, SHUF_G0, SHUF_G1, SHUF_G2, SHUF_R0, SHUF_R1, SHUF_R2,
    };
    let width = prev.len() / P;
    let last = _mm_set1_epi8(15);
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
                v[0],
            );
        } else {
            let (g, rv, bv) = (
                v[0],
                _mm_add_epi8(v[1 % P], v[0]),
                _mm_add_epi8(v[2 % P], v[0]),
            );
            if P == 3 {
                let m = |r: &[u8; 16], gm: &[u8; 16], b: &[u8; 16]| {
                    _mm_or_si128(
                        _mm_or_si128(
                            _mm_shuffle_epi8(rv, _mm_loadu_si128(r)),
                            _mm_shuffle_epi8(g, _mm_loadu_si128(gm)),
                        ),
                        _mm_shuffle_epi8(bv, _mm_loadu_si128(b)),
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
                let a = v[P - 1];
                let (rg_lo, rg_hi) = (_mm_unpacklo_epi8(rv, g), _mm_unpackhi_epi8(rv, g));
                let (ba_lo, ba_hi) = (_mm_unpacklo_epi8(bv, a), _mm_unpackhi_epi8(bv, a));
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
    planar_row_u8_tail::<P>(res, modes, prev, dst, x, acc);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_neon<const P: usize>(
    _t: NeonToken,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let width = prev.len() / P;
    let zero = vdupq_n_u8(0);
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
                v[0],
            );
        } else {
            let (g, rv, bv) = (v[0], vaddq_u8(v[1 % P], v[0]), vaddq_u8(v[2 % P], v[0]));
            if P == 3 {
                vst3q_u8(
                    <&mut [u8; 48]>::try_from(&mut dst[x * 3..x * 3 + 48]).unwrap(),
                    uint8x16x3_t(rv, g, bv),
                );
            } else {
                vst4q_u8(
                    <&mut [u8; 64]>::try_from(&mut dst[x * 4..x * 4 + 64]).unwrap(),
                    uint8x16x4_t(rv, g, bv, v[P - 1]),
                );
            }
        }
        x += 16;
    }
    let mut acc = [0u8; P];
    for p in 0..P {
        acc[p] = vgetq_lane_u8::<15>(carry[p]);
    }
    planar_row_u8_tail::<P>(res, modes, prev, dst, x, acc);
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap, import_intrinsics)]
fn planar_row_u8_wasm<const P: usize>(
    _t: Wasm128Token,
    res: [&[u8]; P],
    modes: [u8; P],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let width = prev.len() / P;
    let zero = u8x16_splat(0);
    let mut carry = [zero; P];
    let mut x = 0usize;
    while x + 16 <= width {
        let mut v = [[0u8; 16]; P];
        for p in 0..P {
            let mut s = v128_load(<&[u8; 16]>::try_from(&res[p][x..x + 16]).unwrap());
            if has_prefix(modes[p]) {
                // Shift up by k bytes (zero fill): lanes i < k take from `zero`.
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
            v128_store(&mut v[p], s);
        }
        let px = &mut dst[x * P..(x + 16) * P];
        if P == 1 {
            px.copy_from_slice(&v[0]);
        } else {
            for (i, d) in px.chunks_exact_mut(P).enumerate() {
                let g = v[0][i];
                d[0] = v[1 % P][i].wrapping_add(g);
                d[1] = g;
                d[2] = v[2 % P][i].wrapping_add(g);
                if P == 4 {
                    d[3] = v[P - 1][i];
                }
            }
        }
        x += 16;
    }
    let mut acc = [0u8; P];
    for p in 0..P {
        acc[p] = u8x16_extract_lane::<15>(carry[p]);
    }
    planar_row_u8_tail::<P>(res, modes, prev, dst, x, acc);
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
            let row = |p: usize| &body[p * n + y * width..][..width];
            let mode = |p: usize| pred_at(packed, p * rows + y);
            let dst = &mut output[y * stride..][..width * channels];
            match channels {
                1 => planar_row_u8::<1>([row(0)], [mode(0)], prev8, dst),
                3 => planar_row_u8::<3>(
                    [row(0), row(1), row(2)],
                    [mode(0), mode(1), mode(2)],
                    prev8,
                    dst,
                ),
                _ => planar_row_u8::<4>(
                    [row(0), row(1), row(2), row(3)],
                    [mode(0), mode(1), mode(2), mode(3)],
                    prev8,
                    dst,
                ),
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
            interleave_u16(prev16, width, channels, dst);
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

    /// One-plane row inverse through the fused kernel.
    fn inverse_row_u8(res: &[u8], prev: &mut [u8], mode: u8) {
        let mut dst = vec![0u8; prev.len()];
        planar_row_u8::<1>([res], [mode], prev, &mut dst);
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

    /// Dispatched (SIMD) 16-bit inverse equals the scalar definition for every
    /// mode, residual pattern and width, including partial 16-lane tails.
    #[test]
    fn u16_inverse_matches_scalar_every_mode_and_width() {
        let mut s = 0x0bad_cafe_f00d_d00du64;
        for w in (1..=67).chain([127, 128, 129, 255, 1000]) {
            for pattern in 0..3 {
                let n: Vec<u16> = (0..w).map(|_| rng(&mut s) as u16).collect();
                let (hi, lo): (Vec<u8>, Vec<u8>) = (0..w)
                    .map(|_| {
                        let z = match pattern {
                            0 => rng(&mut s) as u16,
                            1 => (rng(&mut s) % 8) as u16,
                            _ => {
                                [0u16, 1, 0xFFFF, 0xFFFE, 0x8000, 0x7FFF][rng(&mut s) as usize % 6]
                            }
                        };
                        (z.to_be_bytes()[0], z.to_be_bytes()[1])
                    })
                    .unzip();
                for mode in 0..4u8 {
                    let mut want = n.clone();
                    if has_prefix(mode) {
                        prefix_row_u16_tail(&hi, &lo, &mut want, has_north(mode), 0, 0);
                    } else {
                        for x in 0..w {
                            let r = unzigzag16(u16::from_be_bytes([hi[x], lo[x]]));
                            want[x] = if has_north(mode) {
                                n[x].wrapping_add(r)
                            } else {
                                r
                            };
                        }
                    }
                    let mut got = n.clone();
                    inverse_row_u16(&hi, &lo, &mut got, mode);
                    assert_eq!(got, want, "w={w} mode={mode} pattern={pattern}");
                }
            }
        }
    }

    fn fused_case<const P: usize>(s: &mut u64, w: usize, modes: [u8; P]) {
        let prev: Vec<u8> = (0..P * w).map(|_| rng(s) as u8).collect();
        let res: Vec<Vec<u8>> = (0..P)
            .map(|_| (0..w).map(|_| rng(s) as u8).collect())
            .collect();
        let rows: [&[u8]; P] = core::array::from_fn(|p| &res[p][..]);
        let (mut want_prev, mut got_prev) = (prev.clone(), prev);
        let (mut want, mut got) = (vec![0u8; w * P], vec![0u8; w * P]);
        planar_row_u8_tail::<P>(rows, modes, &mut want_prev, &mut want, 0, [0; P]);
        planar_row_u8::<P>(rows, modes, &mut got_prev, &mut got);
        assert_eq!(got_prev, want_prev, "prev P={P} w={w} modes={modes:?}");
        assert_eq!(got, want, "pixels P={P} w={w} modes={modes:?}");
    }

    /// The dispatched fused 8-bit row kernel equals the scalar definition for
    /// every predictor combination and width, including partial 16-lane tails.
    #[test]
    fn u8_fused_row_matches_scalar_every_mode_and_width() {
        let mut s = 0x5eed_1234_abcd_0001u64;
        for w in (1..=67).chain([127, 128, 129, 255, 1000]) {
            for m in 0..4u8 {
                fused_case::<1>(&mut s, w, [m]);
            }
            for m in 0..64u8 {
                fused_case::<3>(&mut s, w, [m & 3, (m >> 2) & 3, m >> 4]);
            }
            for m in 0..=255u8 {
                fused_case::<4>(&mut s, w, [m & 3, (m >> 2) & 3, (m >> 4) & 3, m >> 6]);
            }
        }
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
                planar_row_u8_tail::<4>(
                    [&res[0], &res[1], &res[2], &res[3]],
                    modes,
                    &mut prev,
                    &mut out,
                    0,
                    [0; 4],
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
