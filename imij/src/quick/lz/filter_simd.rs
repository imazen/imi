//! Multi-ISA safe SIMD row reconstruction kernels for direct-Zstd lossless filters.
//!
//! Covers AVX-512 (`X64V4Token`), AVX2 (`X64V3Token`), ARM64 NEON (`NeonToken`),
//! WASM128 (`Wasm128Token`), and a portable scalar fallback, all under
//! `#![forbid(unsafe_code)]` and `#![no_std]`.

use archmage::prelude::*;

use crate::recon::RGB8_SHUF;

/// Per-row filter modes for 2-bit and 4-bit row selectors.
pub(super) const ROW_NONE: u8 = 0;
pub(super) const ROW_SUB: u8 = 1;
pub(super) const ROW_UP: u8 = 2;
pub(super) const ROW_GRAD: u8 = 3;
pub(super) const ROW_PAETH: u8 = 4;
pub(super) const ROW_MED: u8 = 5;
pub(super) const ROW_AVG: u8 = 6;

#[inline(always)]
pub(super) fn paeth_u8(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline(always)]
pub(super) fn med_u8(a: u8, b: u8, c: u8) -> u8 {
    let lo = a.min(b);
    let hi = a.max(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a.wrapping_add(b).wrapping_sub(c)
    }
}

#[inline(always)]
pub(super) fn avg_u8(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b)) >> 1) as u8
}

/// Per-row filter modes for sorted palette index streams.
pub(super) const PAL_NONE: u8 = 0;
pub(super) const PAL_XOR_UP: u8 = 1;
pub(super) const PAL_SUB: u8 = 2;
pub(super) const PAL_UP: u8 = 3;

/// Reversible unsigned Q2 shift-add cross-color slope applied to `g` (3-bit code `0..=7`).
///
/// Code 0 = `0` (plain RGB), Code 4 = `+1.0` (standard Subtract-Green).
#[inline(always)]
pub(super) fn shift_add_g(g: u8, slope: u8) -> u8 {
    match slope {
        0 => 0,
        1 => g >> 2,
        2 => g >> 1,
        3 => g.wrapping_sub(g >> 2),
        4 => g,
        5 => g.wrapping_add(g >> 2),
        6 => g.wrapping_add(g >> 1),
        _ => 0u8.wrapping_sub(g >> 1),
    }
}

/// Reversible unsigned Q2 shift-add cross-color slope applied to `r` for `b` (2-bit code `0..=3`).
#[inline(always)]
pub(super) fn shift_add_r(r: u8, slope: u8) -> u8 {
    match slope {
        0 => 0,
        1 => r >> 2,
        2 => r >> 1,
        _ => 0u8.wrapping_sub(r >> 2),
    }
}

#[cfg(feature = "lab-zstd")]
#[inline(always)]
pub(super) fn pack_cross_coeffs(c_rg: u8, c_bg: u8, c_br: u8) -> u8 {
    (c_rg & 7) | ((c_bg & 7) << 3) | ((c_br & 3) << 6)
}

#[inline(always)]
pub(super) fn unpack_cross_coeffs(byte: u8) -> (u8, u8, u8) {
    (byte & 7, (byte >> 3) & 7, (byte >> 6) & 3)
}

// =============================================================================
// x86-64 AVX2 (`X64V3Token`)
// =============================================================================

#[rite(import_intrinsics)]
fn store_rgb16_v3(_t: X64V3Token, r: __m128i, g: __m128i, b: __m128i, dst: &mut [u8; 48]) {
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

#[rite(import_intrinsics)]
fn store_rgba16_v3(
    _t: X64V3Token,
    r: __m128i,
    g: __m128i,
    b: __m128i,
    a: __m128i,
    dst: &mut [u8; 64],
) {
    let rg_lo = _mm_unpacklo_epi8(r, g);
    let rg_hi = _mm_unpackhi_epi8(r, g);
    let ba_lo = _mm_unpacklo_epi8(b, a);
    let ba_hi = _mm_unpackhi_epi8(b, a);
    let p0 = _mm_unpacklo_epi16(rg_lo, ba_lo);
    let p1 = _mm_unpackhi_epi16(rg_lo, ba_lo);
    let p2 = _mm_unpacklo_epi16(rg_hi, ba_hi);
    let p3 = _mm_unpackhi_epi16(rg_hi, ba_hi);
    let (c0, r1) = dst.split_at_mut(16);
    let (c1, r2) = r1.split_at_mut(16);
    let (c2, c3) = r2.split_at_mut(16);
    let c0: &mut [u8; 16] = c0.try_into().unwrap();
    let c1: &mut [u8; 16] = c1.try_into().unwrap();
    let c2: &mut [u8; 16] = c2.try_into().unwrap();
    let c3: &mut [u8; 16] = c3.try_into().unwrap();
    _mm_storeu_si128(c0, p0);
    _mm_storeu_si128(c1, p1);
    _mm_storeu_si128(c2, p2);
    _mm_storeu_si128(c3, p3);
}

#[rite(import_intrinsics)]
fn prefix_sum16_v3(_t: X64V3Token, v: __m128i, carry: &mut __m128i, bcast15: __m128i) -> __m128i {
    let v = _mm_add_epi8(v, _mm_bslli_si128::<1>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<2>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<4>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<8>(v));
    let out = _mm_add_epi8(v, *carry);
    *carry = _mm_shuffle_epi8(out, bcast15);
    out
}

#[rite(import_intrinsics)]
fn shift_add_g_v3(_t: X64V3Token, g: __m128i, slope: u8) -> __m128i {
    match slope {
        0 => _mm_setzero_si128(),
        1 => _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        2 => _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        3 => _mm_sub_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        ),
        4 => g,
        5 => _mm_add_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        ),
        6 => _mm_add_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        ),
        _ => _mm_sub_epi8(
            _mm_setzero_si128(),
            _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        ),
    }
}

#[rite(import_intrinsics)]
fn shift_add_r_v3(_t: X64V3Token, r: __m128i, slope: u8) -> __m128i {
    match slope {
        0 => _mm_setzero_si128(),
        1 => _mm_and_si128(_mm_srli_epi16::<2>(r), _mm_set1_epi8(0x3f)),
        2 => _mm_and_si128(_mm_srli_epi16::<1>(r), _mm_set1_epi8(0x7f)),
        _ => _mm_sub_epi8(
            _mm_setzero_si128(),
            _mm_and_si128(_mm_srli_epi16::<2>(r), _mm_set1_epi8(0x3f)),
        ),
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
fn add_row_into_v3(_t: X64V3Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let (s32, st) = src.as_chunks::<32>();
    let (p32, pt) = prev.as_chunks_mut::<32>();
    let (d32, dt) = dst.as_chunks_mut::<32>();
    for ((s, p), d) in s32.iter().zip(p32).zip(d32) {
        let v = _mm256_add_epi8(_mm256_loadu_si256(s), _mm256_loadu_si256(p));
        _mm256_storeu_si256(p, v);
        _mm256_storeu_si256(d, v);
    }
    for ((&s, p), d) in st.iter().zip(pt).zip(dt) {
        let v = s.wrapping_add(*p);
        *p = v;
        *d = v;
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
fn sub_row_inplace_v3(t: X64V3Token, cur: &mut [u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let mut carry = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);
    for c in c16.iter_mut() {
        let v = prefix_sum16_v3(t, _mm_loadu_si128(c), &mut carry, bcast15);
        _mm_storeu_si128(c, v);
    }
    let mut acc = _mm_cvtsi128_si32(carry) as u8;
    for c in ct {
        acc = acc.wrapping_add(*c);
        *c = acc;
    }
}

#[arcane(import_intrinsics)]
fn rowmix_1plane_v3(t: X64V3Token, mode: u8, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let write_dst = !dst.is_empty();
    let (s16, st) = src.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks_mut::<16>();
    let (d16, dt) = if write_dst {
        dst.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let mut carry = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);
    match mode {
        ROW_NONE => {
            prev.copy_from_slice(src);
            if write_dst {
                dst.copy_from_slice(src);
            }
            return;
        }
        ROW_UP => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = _mm_add_epi8(_mm_loadu_si128(s), _mm_loadu_si128(p));
                _mm_storeu_si128(p, v);
                if write_dst {
                    _mm_storeu_si128(&mut d16[i], v);
                }
            }
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                let v = s.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
            return;
        }
        ROW_SUB => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = prefix_sum16_v3(t, _mm_loadu_si128(s), &mut carry, bcast15);
                _mm_storeu_si128(p, v);
                if write_dst {
                    _mm_storeu_si128(&mut d16[i], v);
                }
            }
            let mut acc = _mm_cvtsi128_si32(carry) as u8;
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                *p = acc;
                if write_dst {
                    dt[i] = acc;
                }
            }
            return;
        }
        _ => {
            // ROW_GRAD: cur = prefix_sum(res) + prev
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let up = prefix_sum16_v3(t, _mm_loadu_si128(s), &mut carry, bcast15);
                let v = _mm_add_epi8(up, _mm_loadu_si128(p));
                _mm_storeu_si128(p, v);
                if write_dst {
                    _mm_storeu_si128(&mut d16[i], v);
                }
            }
            let mut acc = _mm_cvtsi128_si32(carry) as u8;
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                let v = acc.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
        }
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_3plane_v3(
    t: X64V3Token,
    mode: u8,
    c_rg: u8,
    c_bg: u8,
    c_br: u8,
    update_prev: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    let use_prev = update_prev || mode == ROW_UP || mode == ROW_GRAD;
    let (p0_16, p0_t) = if use_prev {
        prev0.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p1_16, p1_t) = if use_prev {
        prev1.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p2_16, p2_t) = if use_prev {
        prev2.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let plain_rgb = c_rg == 0 && c_bg == 0 && c_br == 0;
    let plain_sg = c_rg == 4 && c_bg == 4 && c_br == 0;

    let mut c0 = _mm_setzero_si128();
    let mut c1 = _mm_setzero_si128();
    let mut c2 = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);

    for (i, (((a0, a1), a2), dc)) in s0_16.iter().zip(s1_16).zip(s2_16).zip(d48).enumerate() {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (
                _mm_loadu_si128(a0),
                _mm_loadu_si128(a1),
                _mm_loadu_si128(a2),
            ),
            ROW_SUB => (
                prefix_sum16_v3(t, _mm_loadu_si128(a0), &mut c0, bcast15),
                prefix_sum16_v3(t, _mm_loadu_si128(a1), &mut c1, bcast15),
                prefix_sum16_v3(t, _mm_loadu_si128(a2), &mut c2, bcast15),
            ),
            ROW_UP => (
                _mm_add_epi8(_mm_loadu_si128(a0), _mm_loadu_si128(&p0_16[i])),
                _mm_add_epi8(_mm_loadu_si128(a1), _mm_loadu_si128(&p1_16[i])),
                _mm_add_epi8(_mm_loadu_si128(a2), _mm_loadu_si128(&p2_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_v3(t, _mm_loadu_si128(a0), &mut c0, bcast15);
                let u1 = prefix_sum16_v3(t, _mm_loadu_si128(a1), &mut c1, bcast15);
                let u2 = prefix_sum16_v3(t, _mm_loadu_si128(a2), &mut c2, bcast15);
                (
                    _mm_add_epi8(u0, _mm_loadu_si128(&p0_16[i])),
                    _mm_add_epi8(u1, _mm_loadu_si128(&p1_16[i])),
                    _mm_add_epi8(u2, _mm_loadu_si128(&p2_16[i])),
                )
            }
        };
        if update_prev {
            _mm_storeu_si128(&mut p0_16[i], v0);
            _mm_storeu_si128(&mut p1_16[i], v1);
            _mm_storeu_si128(&mut p2_16[i], v2);
        }
        if plain_rgb {
            // Note: plain RGB planes are stored in order [R, G, B].
            store_rgb16_v3(t, v0, v1, v2, dc);
        } else if plain_sg {
            // SG planes are stored in order [G, dR, dB].
            let r = _mm_add_epi8(v1, v0);
            let b = _mm_add_epi8(v2, v0);
            store_rgb16_v3(t, r, v0, b, dc);
        } else {
            // Cross-color planes are stored in order [G, dR, dB].
            let g = v0;
            let r = _mm_add_epi8(v1, shift_add_g_v3(t, g, c_rg));
            let b = _mm_add_epi8(
                _mm_add_epi8(v2, shift_add_g_v3(t, g, c_bg)),
                shift_add_r_v3(t, r, c_br),
            );
            store_rgb16_v3(t, r, g, b, dc);
        }
    }

    let mut a0 = _mm_cvtsi128_si32(c0) as u8;
    let mut a1 = _mm_cvtsi128_si32(c1) as u8;
    let mut a2 = _mm_cvtsi128_si32(c2) as u8;
    for (i, (((&x0, &x1), &x2), d)) in s0_t
        .iter()
        .zip(s1_t)
        .zip(s2_t)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
        .enumerate()
    {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (x0, x1, x2),
            ROW_SUB => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (a0, a1, a2)
            }
            ROW_UP => (
                x0.wrapping_add(p0_t[i]),
                x1.wrapping_add(p1_t[i]),
                x2.wrapping_add(p2_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                )
            }
        };
        if update_prev {
            p0_t[i] = v0;
            p1_t[i] = v1;
            p2_t[i] = v2;
        }
        *d = if plain_rgb {
            [v0, v1, v2]
        } else if plain_sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            let g = v0;
            let r = v1.wrapping_add(shift_add_g(g, c_rg));
            let b = v2
                .wrapping_add(shift_add_g(g, c_bg))
                .wrapping_add(shift_add_r(r, c_br));
            [r, g, b]
        };
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_4plane_sg_v3(
    t: X64V3Token,
    mode: u8,
    sg: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    prev3: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (s3_16, s3_t) = s3.as_chunks::<16>();
    let (p0_16, p0_t) = prev0.as_chunks_mut::<16>();
    let (p1_16, p1_t) = prev1.as_chunks_mut::<16>();
    let (p2_16, p2_t) = prev2.as_chunks_mut::<16>();
    let (p3_16, p3_t) = prev3.as_chunks_mut::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    let mut c0 = _mm_setzero_si128();
    let mut c1 = _mm_setzero_si128();
    let mut c2 = _mm_setzero_si128();
    let mut c3 = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);

    for (i, dc) in d64.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (
                _mm_loadu_si128(&s0_16[i]),
                _mm_loadu_si128(&s1_16[i]),
                _mm_loadu_si128(&s2_16[i]),
                _mm_loadu_si128(&s3_16[i]),
            ),
            ROW_SUB => (
                prefix_sum16_v3(t, _mm_loadu_si128(&s0_16[i]), &mut c0, bcast15),
                prefix_sum16_v3(t, _mm_loadu_si128(&s1_16[i]), &mut c1, bcast15),
                prefix_sum16_v3(t, _mm_loadu_si128(&s2_16[i]), &mut c2, bcast15),
                prefix_sum16_v3(t, _mm_loadu_si128(&s3_16[i]), &mut c3, bcast15),
            ),
            ROW_UP => (
                _mm_add_epi8(_mm_loadu_si128(&s0_16[i]), _mm_loadu_si128(&p0_16[i])),
                _mm_add_epi8(_mm_loadu_si128(&s1_16[i]), _mm_loadu_si128(&p1_16[i])),
                _mm_add_epi8(_mm_loadu_si128(&s2_16[i]), _mm_loadu_si128(&p2_16[i])),
                _mm_add_epi8(_mm_loadu_si128(&s3_16[i]), _mm_loadu_si128(&p3_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_v3(t, _mm_loadu_si128(&s0_16[i]), &mut c0, bcast15);
                let u1 = prefix_sum16_v3(t, _mm_loadu_si128(&s1_16[i]), &mut c1, bcast15);
                let u2 = prefix_sum16_v3(t, _mm_loadu_si128(&s2_16[i]), &mut c2, bcast15);
                let u3 = prefix_sum16_v3(t, _mm_loadu_si128(&s3_16[i]), &mut c3, bcast15);
                (
                    _mm_add_epi8(u0, _mm_loadu_si128(&p0_16[i])),
                    _mm_add_epi8(u1, _mm_loadu_si128(&p1_16[i])),
                    _mm_add_epi8(u2, _mm_loadu_si128(&p2_16[i])),
                    _mm_add_epi8(u3, _mm_loadu_si128(&p3_16[i])),
                )
            }
        };
        _mm_storeu_si128(&mut p0_16[i], v0);
        _mm_storeu_si128(&mut p1_16[i], v1);
        _mm_storeu_si128(&mut p2_16[i], v2);
        _mm_storeu_si128(&mut p3_16[i], v3);
        if sg {
            let r = _mm_add_epi8(v1, v0);
            let b = _mm_add_epi8(v2, v0);
            store_rgba16_v3(t, r, v0, b, v3, dc);
        } else {
            store_rgba16_v3(t, v0, v1, v2, v3, dc);
        }
    }

    let mut a0 = _mm_cvtsi128_si32(c0) as u8;
    let mut a1 = _mm_cvtsi128_si32(c1) as u8;
    let mut a2 = _mm_cvtsi128_si32(c2) as u8;
    let mut a3 = _mm_cvtsi128_si32(c3) as u8;
    for (i, d) in dt.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (s0_t[i], s1_t[i], s2_t[i], s3_t[i]),
            ROW_SUB => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (a0, a1, a2, a3)
            }
            ROW_UP => (
                s0_t[i].wrapping_add(p0_t[i]),
                s1_t[i].wrapping_add(p1_t[i]),
                s2_t[i].wrapping_add(p2_t[i]),
                s3_t[i].wrapping_add(p3_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                    a3.wrapping_add(p3_t[i]),
                )
            }
        };
        p0_t[i] = v0;
        p1_t[i] = v1;
        p2_t[i] = v2;
        p3_t[i] = v3;
        *d = if sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0), v3]
        } else {
            [v0, v1, v2, v3]
        };
    }
}

// =============================================================================
// x86-64 AVX-512 (`X64V4Token`, feature-gated)
// =============================================================================

#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
fn add_row_v4(_t: X64V4Token, cur: &mut [u8], prev: &[u8]) {
    let (c64, ct) = cur.as_chunks_mut::<64>();
    let (p64, pt) = prev.as_chunks::<64>();
    for (c, p) in c64.iter_mut().zip(p64) {
        let v = _mm512_add_epi8(_mm512_loadu_si512(c), _mm512_loadu_si512(p));
        _mm512_storeu_si512(c, v);
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c = c.wrapping_add(p);
    }
}

#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
fn add_row_into_v4(_t: X64V4Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let (s64, st) = src.as_chunks::<64>();
    let (p64, pt) = prev.as_chunks_mut::<64>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((s, p), d) in s64.iter().zip(p64).zip(d64) {
        let v = _mm512_add_epi8(_mm512_loadu_si512(s), _mm512_loadu_si512(p));
        _mm512_storeu_si512(p, v);
        _mm512_storeu_si512(d, v);
    }
    for ((&s, p), d) in st.iter().zip(pt).zip(dt) {
        let v = s.wrapping_add(*p);
        *p = v;
        *d = v;
    }
}

#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
fn xor_row_v4(_t: X64V4Token, cur: &mut [u8], prev: &[u8]) {
    let (c64, ct) = cur.as_chunks_mut::<64>();
    let (p64, pt) = prev.as_chunks::<64>();
    for (c, p) in c64.iter_mut().zip(p64) {
        let v = _mm512_xor_si512(_mm512_loadu_si512(c), _mm512_loadu_si512(p));
        _mm512_storeu_si512(c, v);
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c ^= p;
    }
}

#[cfg(feature = "avx512")]
#[rite(import_intrinsics)]
fn store_rgb16_v4(_t: X64V4Token, r: __m128i, g: __m128i, b: __m128i, dst: &mut [u8; 48]) {
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &RGB8_SHUF[part];
        let v = _mm_ternarylogic_epi32::<0xfe>(
            _mm_shuffle_epi8(r, _mm_loadu_si128(&tb[0])),
            _mm_shuffle_epi8(g, _mm_loadu_si128(&tb[1])),
            _mm_shuffle_epi8(b, _mm_loadu_si128(&tb[2])),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        _mm_storeu_si128(d, v);
    }
}

#[cfg(feature = "avx512")]
#[rite(import_intrinsics)]
fn prefix_sum16_v4(_t: X64V4Token, v: __m128i, carry: &mut __m128i, bcast15: __m128i) -> __m128i {
    let v = _mm_add_epi8(v, _mm_bslli_si128::<1>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<2>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<4>(v));
    let v = _mm_add_epi8(v, _mm_bslli_si128::<8>(v));
    let out = _mm_add_epi8(v, *carry);
    *carry = _mm_shuffle_epi8(out, bcast15);
    out
}

#[cfg(feature = "avx512")]
#[rite(import_intrinsics)]
fn shift_add_g_v4(_t: X64V4Token, g: __m128i, slope: u8) -> __m128i {
    match slope {
        0 => _mm_setzero_si128(),
        1 => _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        2 => _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        3 => _mm_sub_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        ),
        4 => g,
        5 => _mm_add_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<2>(g), _mm_set1_epi8(0x3f)),
        ),
        6 => _mm_add_epi8(
            g,
            _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        ),
        _ => _mm_sub_epi8(
            _mm_setzero_si128(),
            _mm_and_si128(_mm_srli_epi16::<1>(g), _mm_set1_epi8(0x7f)),
        ),
    }
}

#[cfg(feature = "avx512")]
#[rite(import_intrinsics)]
fn shift_add_r_v4(_t: X64V4Token, r: __m128i, slope: u8) -> __m128i {
    match slope {
        0 => _mm_setzero_si128(),
        1 => _mm_and_si128(_mm_srli_epi16::<2>(r), _mm_set1_epi8(0x3f)),
        2 => _mm_and_si128(_mm_srli_epi16::<1>(r), _mm_set1_epi8(0x7f)),
        _ => _mm_sub_epi8(
            _mm_setzero_si128(),
            _mm_and_si128(_mm_srli_epi16::<2>(r), _mm_set1_epi8(0x3f)),
        ),
    }
}

#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_3plane_v4(
    t: X64V4Token,
    mode: u8,
    c_rg: u8,
    c_bg: u8,
    c_br: u8,
    update_prev: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    // Uses AVX-512VL `vpternlogd` (3-way OR in 1 op) and 32 EVEX XMM registers
    // for zero register spill on 3-plane prefix-sum + cross-color + interleave.
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    let use_prev = update_prev || mode == ROW_UP || mode == ROW_GRAD;
    let (p0_16, p0_t) = if use_prev {
        prev0.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p1_16, p1_t) = if use_prev {
        prev1.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p2_16, p2_t) = if use_prev {
        prev2.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let plain_rgb = c_rg == 0 && c_bg == 0 && c_br == 0;
    let plain_sg = c_rg == 4 && c_bg == 4 && c_br == 0;

    let mut c0 = _mm_setzero_si128();
    let mut c1 = _mm_setzero_si128();
    let mut c2 = _mm_setzero_si128();
    let bcast15 = _mm_set1_epi8(15);

    for (i, (((a0, a1), a2), dc)) in s0_16.iter().zip(s1_16).zip(s2_16).zip(d48).enumerate() {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (
                _mm_loadu_si128(a0),
                _mm_loadu_si128(a1),
                _mm_loadu_si128(a2),
            ),
            ROW_SUB => (
                prefix_sum16_v4(t, _mm_loadu_si128(a0), &mut c0, bcast15),
                prefix_sum16_v4(t, _mm_loadu_si128(a1), &mut c1, bcast15),
                prefix_sum16_v4(t, _mm_loadu_si128(a2), &mut c2, bcast15),
            ),
            ROW_UP => (
                _mm_add_epi8(_mm_loadu_si128(a0), _mm_loadu_si128(&p0_16[i])),
                _mm_add_epi8(_mm_loadu_si128(a1), _mm_loadu_si128(&p1_16[i])),
                _mm_add_epi8(_mm_loadu_si128(a2), _mm_loadu_si128(&p2_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_v4(t, _mm_loadu_si128(a0), &mut c0, bcast15);
                let u1 = prefix_sum16_v4(t, _mm_loadu_si128(a1), &mut c1, bcast15);
                let u2 = prefix_sum16_v4(t, _mm_loadu_si128(a2), &mut c2, bcast15);
                (
                    _mm_add_epi8(u0, _mm_loadu_si128(&p0_16[i])),
                    _mm_add_epi8(u1, _mm_loadu_si128(&p1_16[i])),
                    _mm_add_epi8(u2, _mm_loadu_si128(&p2_16[i])),
                )
            }
        };
        if update_prev {
            _mm_storeu_si128(&mut p0_16[i], v0);
            _mm_storeu_si128(&mut p1_16[i], v1);
            _mm_storeu_si128(&mut p2_16[i], v2);
        }
        if plain_rgb {
            store_rgb16_v4(t, v0, v1, v2, dc);
        } else if plain_sg {
            let r = _mm_add_epi8(v1, v0);
            let b = _mm_add_epi8(v2, v0);
            store_rgb16_v4(t, r, v0, b, dc);
        } else {
            let g = v0;
            let r = _mm_add_epi8(v1, shift_add_g_v4(t, g, c_rg));
            let b = _mm_add_epi8(
                _mm_add_epi8(v2, shift_add_g_v4(t, g, c_bg)),
                shift_add_r_v4(t, r, c_br),
            );
            store_rgb16_v4(t, r, g, b, dc);
        }
    }

    let mut a0 = _mm_cvtsi128_si32(c0) as u8;
    let mut a1 = _mm_cvtsi128_si32(c1) as u8;
    let mut a2 = _mm_cvtsi128_si32(c2) as u8;
    for (i, (((&x0, &x1), &x2), d)) in s0_t
        .iter()
        .zip(s1_t)
        .zip(s2_t)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
        .enumerate()
    {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (x0, x1, x2),
            ROW_SUB => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (a0, a1, a2)
            }
            ROW_UP => (
                x0.wrapping_add(p0_t[i]),
                x1.wrapping_add(p1_t[i]),
                x2.wrapping_add(p2_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                )
            }
        };
        if update_prev {
            p0_t[i] = v0;
            p1_t[i] = v1;
            p2_t[i] = v2;
        }
        *d = if plain_rgb {
            [v0, v1, v2]
        } else if plain_sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            let g = v0;
            let r = v1.wrapping_add(shift_add_g(g, c_rg));
            let b = v2
                .wrapping_add(shift_add_g(g, c_bg))
                .wrapping_add(shift_add_r(r, c_br));
            [r, g, b]
        };
    }
}

// =============================================================================
// ARM64 NEON (`NeonToken`)
// =============================================================================

#[rite(import_intrinsics)]
fn shuf_tbl_neon(_t: NeonToken, raw: [i8; 16]) -> uint8x16_t {
    let bytes: [u8; 16] = raw.map(i8::cast_unsigned);
    vld1q_u8(&bytes)
}

#[rite(import_intrinsics)]
fn store_rgb16_neon(t: NeonToken, r: uint8x16_t, g: uint8x16_t, b: uint8x16_t, dst: &mut [u8; 48]) {
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &RGB8_SHUF[part];
        let v = vorrq_u8(
            vorrq_u8(
                vqtbl1q_u8(r, shuf_tbl_neon(t, tb[0])),
                vqtbl1q_u8(g, shuf_tbl_neon(t, tb[1])),
            ),
            vqtbl1q_u8(b, shuf_tbl_neon(t, tb[2])),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        vst1q_u8(d, v);
    }
}

#[rite(import_intrinsics)]
fn store_rgba16_neon(
    _t: NeonToken,
    r: uint8x16_t,
    g: uint8x16_t,
    b: uint8x16_t,
    a: uint8x16_t,
    dst: &mut [u8; 64],
) {
    let rg_lo = vreinterpretq_u16_u8(vzip1q_u8(r, g));
    let rg_hi = vreinterpretq_u16_u8(vzip2q_u8(r, g));
    let ba_lo = vreinterpretq_u16_u8(vzip1q_u8(b, a));
    let ba_hi = vreinterpretq_u16_u8(vzip2q_u8(b, a));
    let p0 = vreinterpretq_u8_u16(vzip1q_u16(rg_lo, ba_lo));
    let p1 = vreinterpretq_u8_u16(vzip2q_u16(rg_lo, ba_lo));
    let p2 = vreinterpretq_u8_u16(vzip1q_u16(rg_hi, ba_hi));
    let p3 = vreinterpretq_u8_u16(vzip2q_u16(rg_hi, ba_hi));
    let (c0, r1) = dst.split_at_mut(16);
    let (c1, r2) = r1.split_at_mut(16);
    let (c2, c3) = r2.split_at_mut(16);
    let c0: &mut [u8; 16] = c0.try_into().unwrap();
    let c1: &mut [u8; 16] = c1.try_into().unwrap();
    let c2: &mut [u8; 16] = c2.try_into().unwrap();
    let c3: &mut [u8; 16] = c3.try_into().unwrap();
    vst1q_u8(c0, p0);
    vst1q_u8(c1, p1);
    vst1q_u8(c2, p2);
    vst1q_u8(c3, p3);
}

#[rite(import_intrinsics)]
fn prefix_sum16_neon(
    _t: NeonToken,
    v: uint8x16_t,
    carry: &mut uint8x16_t,
    zero: uint8x16_t,
) -> uint8x16_t {
    let v = vaddq_u8(v, vextq_u8::<15>(zero, v));
    let v = vaddq_u8(v, vextq_u8::<14>(zero, v));
    let v = vaddq_u8(v, vextq_u8::<12>(zero, v));
    let v = vaddq_u8(v, vextq_u8::<8>(zero, v));
    let out = vaddq_u8(v, *carry);
    *carry = vdupq_laneq_u8::<15>(out);
    out
}

#[rite(import_intrinsics)]
fn shift_add_g_neon(_t: NeonToken, g: uint8x16_t, slope: u8) -> uint8x16_t {
    match slope {
        0 => vdupq_n_u8(0),
        1 => vshrq_n_u8::<2>(g),
        2 => vshrq_n_u8::<1>(g),
        3 => vsubq_u8(g, vshrq_n_u8::<2>(g)),
        4 => g,
        5 => vaddq_u8(g, vshrq_n_u8::<2>(g)),
        6 => vaddq_u8(g, vshrq_n_u8::<1>(g)),
        _ => vsubq_u8(vdupq_n_u8(0), vshrq_n_u8::<1>(g)),
    }
}

#[rite(import_intrinsics)]
fn shift_add_r_neon(_t: NeonToken, r: uint8x16_t, slope: u8) -> uint8x16_t {
    match slope {
        0 => vdupq_n_u8(0),
        1 => vshrq_n_u8::<2>(r),
        2 => vshrq_n_u8::<1>(r),
        _ => vsubq_u8(vdupq_n_u8(0), vshrq_n_u8::<2>(r)),
    }
}

#[arcane(import_intrinsics)]
fn add_row_neon(_t: NeonToken, cur: &mut [u8], prev: &[u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    for (c, p) in c16.iter_mut().zip(p16) {
        vst1q_u8(c, vaddq_u8(vld1q_u8(c), vld1q_u8(p)));
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c = c.wrapping_add(p);
    }
}

#[arcane(import_intrinsics)]
fn add_row_into_neon(_t: NeonToken, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let (s16, st) = src.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks_mut::<16>();
    let (d16, dt) = dst.as_chunks_mut::<16>();
    for ((s, p), d) in s16.iter().zip(p16).zip(d16) {
        let v = vaddq_u8(vld1q_u8(s), vld1q_u8(p));
        vst1q_u8(p, v);
        vst1q_u8(d, v);
    }
    for ((&s, p), d) in st.iter().zip(pt).zip(dt) {
        let v = s.wrapping_add(*p);
        *p = v;
        *d = v;
    }
}

#[arcane(import_intrinsics)]
fn xor_row_neon(_t: NeonToken, cur: &mut [u8], prev: &[u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    for (c, p) in c16.iter_mut().zip(p16) {
        vst1q_u8(c, veorq_u8(vld1q_u8(c), vld1q_u8(p)));
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c ^= p;
    }
}

#[arcane(import_intrinsics)]
fn sub_row_inplace_neon(t: NeonToken, cur: &mut [u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    for c in c16.iter_mut() {
        let v = prefix_sum16_neon(t, vld1q_u8(c), &mut carry, zero);
        vst1q_u8(c, v);
    }
    let mut acc = vgetq_lane_u8::<15>(carry);
    for c in ct {
        acc = acc.wrapping_add(*c);
        *c = acc;
    }
}

#[arcane(import_intrinsics)]
fn rowmix_1plane_neon(t: NeonToken, mode: u8, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let write_dst = !dst.is_empty();
    let (s16, st) = src.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks_mut::<16>();
    let (d16, dt) = if write_dst {
        dst.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    match mode {
        ROW_NONE => {
            prev.copy_from_slice(src);
            if write_dst {
                dst.copy_from_slice(src);
            }
        }
        ROW_UP => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = vaddq_u8(vld1q_u8(s), vld1q_u8(p));
                vst1q_u8(p, v);
                if write_dst {
                    vst1q_u8(&mut d16[i], v);
                }
            }
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                let v = s.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
        }
        ROW_SUB => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = prefix_sum16_neon(t, vld1q_u8(s), &mut carry, zero);
                vst1q_u8(p, v);
                if write_dst {
                    vst1q_u8(&mut d16[i], v);
                }
            }
            let mut acc = vgetq_lane_u8::<15>(carry);
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                *p = acc;
                if write_dst {
                    dt[i] = acc;
                }
            }
        }
        _ => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let up = prefix_sum16_neon(t, vld1q_u8(s), &mut carry, zero);
                let v = vaddq_u8(up, vld1q_u8(p));
                vst1q_u8(p, v);
                if write_dst {
                    vst1q_u8(&mut d16[i], v);
                }
            }
            let mut acc = vgetq_lane_u8::<15>(carry);
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                let v = acc.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
        }
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_3plane_neon(
    t: NeonToken,
    mode: u8,
    c_rg: u8,
    c_bg: u8,
    c_br: u8,
    update_prev: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    let use_prev = update_prev || mode == ROW_UP || mode == ROW_GRAD;
    let (p0_16, p0_t) = if use_prev {
        prev0.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p1_16, p1_t) = if use_prev {
        prev1.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p2_16, p2_t) = if use_prev {
        prev2.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let plain_rgb = c_rg == 0 && c_bg == 0 && c_br == 0;
    let plain_sg = c_rg == 4 && c_bg == 4 && c_br == 0;
    let zero = vdupq_n_u8(0);
    let mut c0 = zero;
    let mut c1 = zero;
    let mut c2 = zero;

    for (i, (((a0, a1), a2), dc)) in s0_16.iter().zip(s1_16).zip(s2_16).zip(d48).enumerate() {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (vld1q_u8(a0), vld1q_u8(a1), vld1q_u8(a2)),
            ROW_SUB => (
                prefix_sum16_neon(t, vld1q_u8(a0), &mut c0, zero),
                prefix_sum16_neon(t, vld1q_u8(a1), &mut c1, zero),
                prefix_sum16_neon(t, vld1q_u8(a2), &mut c2, zero),
            ),
            ROW_UP => (
                vaddq_u8(vld1q_u8(a0), vld1q_u8(&p0_16[i])),
                vaddq_u8(vld1q_u8(a1), vld1q_u8(&p1_16[i])),
                vaddq_u8(vld1q_u8(a2), vld1q_u8(&p2_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_neon(t, vld1q_u8(a0), &mut c0, zero);
                let u1 = prefix_sum16_neon(t, vld1q_u8(a1), &mut c1, zero);
                let u2 = prefix_sum16_neon(t, vld1q_u8(a2), &mut c2, zero);
                (
                    vaddq_u8(u0, vld1q_u8(&p0_16[i])),
                    vaddq_u8(u1, vld1q_u8(&p1_16[i])),
                    vaddq_u8(u2, vld1q_u8(&p2_16[i])),
                )
            }
        };
        if update_prev {
            vst1q_u8(&mut p0_16[i], v0);
            vst1q_u8(&mut p1_16[i], v1);
            vst1q_u8(&mut p2_16[i], v2);
        }
        if plain_rgb {
            store_rgb16_neon(t, v0, v1, v2, dc);
        } else if plain_sg {
            let r = vaddq_u8(v1, v0);
            let b = vaddq_u8(v2, v0);
            store_rgb16_neon(t, r, v0, b, dc);
        } else {
            let g = v0;
            let r = vaddq_u8(v1, shift_add_g_neon(t, g, c_rg));
            let b = vaddq_u8(
                vaddq_u8(v2, shift_add_g_neon(t, g, c_bg)),
                shift_add_r_neon(t, r, c_br),
            );
            store_rgb16_neon(t, r, g, b, dc);
        }
    }

    let mut a0 = vgetq_lane_u8::<15>(c0);
    let mut a1 = vgetq_lane_u8::<15>(c1);
    let mut a2 = vgetq_lane_u8::<15>(c2);
    for (i, (((&x0, &x1), &x2), d)) in s0_t
        .iter()
        .zip(s1_t)
        .zip(s2_t)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
        .enumerate()
    {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (x0, x1, x2),
            ROW_SUB => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (a0, a1, a2)
            }
            ROW_UP => (
                x0.wrapping_add(p0_t[i]),
                x1.wrapping_add(p1_t[i]),
                x2.wrapping_add(p2_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                )
            }
        };
        if update_prev {
            p0_t[i] = v0;
            p1_t[i] = v1;
            p2_t[i] = v2;
        }
        *d = if plain_rgb {
            [v0, v1, v2]
        } else if plain_sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            let g = v0;
            let r = v1.wrapping_add(shift_add_g(g, c_rg));
            let b = v2
                .wrapping_add(shift_add_g(g, c_bg))
                .wrapping_add(shift_add_r(r, c_br));
            [r, g, b]
        };
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_4plane_sg_neon(
    t: NeonToken,
    mode: u8,
    sg: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    prev3: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (s3_16, s3_t) = s3.as_chunks::<16>();
    let (p0_16, p0_t) = prev0.as_chunks_mut::<16>();
    let (p1_16, p1_t) = prev1.as_chunks_mut::<16>();
    let (p2_16, p2_t) = prev2.as_chunks_mut::<16>();
    let (p3_16, p3_t) = prev3.as_chunks_mut::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    let zero = vdupq_n_u8(0);
    let mut c0 = zero;
    let mut c1 = zero;
    let mut c2 = zero;
    let mut c3 = zero;

    for (i, dc) in d64.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (
                vld1q_u8(&s0_16[i]),
                vld1q_u8(&s1_16[i]),
                vld1q_u8(&s2_16[i]),
                vld1q_u8(&s3_16[i]),
            ),
            ROW_SUB => (
                prefix_sum16_neon(t, vld1q_u8(&s0_16[i]), &mut c0, zero),
                prefix_sum16_neon(t, vld1q_u8(&s1_16[i]), &mut c1, zero),
                prefix_sum16_neon(t, vld1q_u8(&s2_16[i]), &mut c2, zero),
                prefix_sum16_neon(t, vld1q_u8(&s3_16[i]), &mut c3, zero),
            ),
            ROW_UP => (
                vaddq_u8(vld1q_u8(&s0_16[i]), vld1q_u8(&p0_16[i])),
                vaddq_u8(vld1q_u8(&s1_16[i]), vld1q_u8(&p1_16[i])),
                vaddq_u8(vld1q_u8(&s2_16[i]), vld1q_u8(&p2_16[i])),
                vaddq_u8(vld1q_u8(&s3_16[i]), vld1q_u8(&p3_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_neon(t, vld1q_u8(&s0_16[i]), &mut c0, zero);
                let u1 = prefix_sum16_neon(t, vld1q_u8(&s1_16[i]), &mut c1, zero);
                let u2 = prefix_sum16_neon(t, vld1q_u8(&s2_16[i]), &mut c2, zero);
                let u3 = prefix_sum16_neon(t, vld1q_u8(&s3_16[i]), &mut c3, zero);
                (
                    vaddq_u8(u0, vld1q_u8(&p0_16[i])),
                    vaddq_u8(u1, vld1q_u8(&p1_16[i])),
                    vaddq_u8(u2, vld1q_u8(&p2_16[i])),
                    vaddq_u8(u3, vld1q_u8(&p3_16[i])),
                )
            }
        };
        vst1q_u8(&mut p0_16[i], v0);
        vst1q_u8(&mut p1_16[i], v1);
        vst1q_u8(&mut p2_16[i], v2);
        vst1q_u8(&mut p3_16[i], v3);
        if sg {
            let r = vaddq_u8(v1, v0);
            let b = vaddq_u8(v2, v0);
            store_rgba16_neon(t, r, v0, b, v3, dc);
        } else {
            store_rgba16_neon(t, v0, v1, v2, v3, dc);
        }
    }

    let mut a0 = vgetq_lane_u8::<15>(c0);
    let mut a1 = vgetq_lane_u8::<15>(c1);
    let mut a2 = vgetq_lane_u8::<15>(c2);
    let mut a3 = vgetq_lane_u8::<15>(c3);
    for (i, d) in dt.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (s0_t[i], s1_t[i], s2_t[i], s3_t[i]),
            ROW_SUB => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (a0, a1, a2, a3)
            }
            ROW_UP => (
                s0_t[i].wrapping_add(p0_t[i]),
                s1_t[i].wrapping_add(p1_t[i]),
                s2_t[i].wrapping_add(p2_t[i]),
                s3_t[i].wrapping_add(p3_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                    a3.wrapping_add(p3_t[i]),
                )
            }
        };
        p0_t[i] = v0;
        p1_t[i] = v1;
        p2_t[i] = v2;
        p3_t[i] = v3;
        *d = if sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0), v3]
        } else {
            [v0, v1, v2, v3]
        };
    }
}

// =============================================================================
// WASM SIMD128 (`Wasm128Token`)
// =============================================================================

#[rite(import_intrinsics)]
fn shuf_tbl_wasm(_t: Wasm128Token, raw: [i8; 16]) -> v128 {
    let bytes: [u8; 16] = raw.map(i8::cast_unsigned);
    v128_load(&bytes)
}

#[rite(import_intrinsics)]
fn store_rgb16_wasm(t: Wasm128Token, r: v128, g: v128, b: v128, dst: &mut [u8; 48]) {
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &RGB8_SHUF[part];
        let v = v128_or(
            v128_or(
                i8x16_swizzle(r, shuf_tbl_wasm(t, tb[0])),
                i8x16_swizzle(g, shuf_tbl_wasm(t, tb[1])),
            ),
            i8x16_swizzle(b, shuf_tbl_wasm(t, tb[2])),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        v128_store(d, v);
    }
}

#[rite(import_intrinsics)]
fn store_rgba16_wasm(_t: Wasm128Token, r: v128, g: v128, b: v128, a: v128, dst: &mut [u8; 64]) {
    let rg_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r, g);
    let rg_hi = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(r, g);
    let ba_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b, a);
    let ba_hi = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(b, a);
    let p0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg_lo, ba_lo);
    let p1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg_lo, ba_lo);
    let p2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg_hi, ba_hi);
    let p3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg_hi, ba_hi);
    let (c0, r1) = dst.split_at_mut(16);
    let (c1, r2) = r1.split_at_mut(16);
    let (c2, c3) = r2.split_at_mut(16);
    let c0: &mut [u8; 16] = c0.try_into().unwrap();
    let c1: &mut [u8; 16] = c1.try_into().unwrap();
    let c2: &mut [u8; 16] = c2.try_into().unwrap();
    let c3: &mut [u8; 16] = c3.try_into().unwrap();
    v128_store(c0, p0);
    v128_store(c1, p1);
    v128_store(c2, p2);
    v128_store(c3, p3);
}

#[rite(import_intrinsics)]
fn prefix_sum16_wasm(_t: Wasm128Token, v: v128, carry: &mut v128) -> v128 {
    let sh1 = v128_load(&[255u8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    let sh2 = v128_load(&[255u8, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    let sh4 = v128_load(&[255u8, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    let sh8 = v128_load(&[
        255u8, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7,
    ]);
    let v = i8x16_add(v, i8x16_swizzle(v, sh1));
    let v = i8x16_add(v, i8x16_swizzle(v, sh2));
    let v = i8x16_add(v, i8x16_swizzle(v, sh4));
    let v = i8x16_add(v, i8x16_swizzle(v, sh8));
    let out = i8x16_add(v, *carry);
    *carry =
        i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(out, out);
    out
}

#[rite(import_intrinsics)]
fn shift_add_g_wasm(_t: Wasm128Token, g: v128, slope: u8) -> v128 {
    match slope {
        0 => u8x16_splat(0),
        1 => u8x16_shr(g, 2),
        2 => u8x16_shr(g, 1),
        3 => i8x16_sub(g, u8x16_shr(g, 2)),
        4 => g,
        5 => i8x16_add(g, u8x16_shr(g, 2)),
        6 => i8x16_add(g, u8x16_shr(g, 1)),
        _ => i8x16_sub(u8x16_splat(0), u8x16_shr(g, 1)),
    }
}

#[rite(import_intrinsics)]
fn shift_add_r_wasm(_t: Wasm128Token, r: v128, slope: u8) -> v128 {
    match slope {
        0 => u8x16_splat(0),
        1 => u8x16_shr(r, 2),
        2 => u8x16_shr(r, 1),
        _ => i8x16_sub(u8x16_splat(0), u8x16_shr(r, 2)),
    }
}

#[arcane(import_intrinsics)]
fn add_row_wasm(_t: Wasm128Token, cur: &mut [u8], prev: &[u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    for (c, p) in c16.iter_mut().zip(p16) {
        v128_store(c, i8x16_add(v128_load(c), v128_load(p)));
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c = c.wrapping_add(p);
    }
}

#[arcane(import_intrinsics)]
fn add_row_into_wasm(_t: Wasm128Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let (s16, st) = src.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks_mut::<16>();
    let (d16, dt) = dst.as_chunks_mut::<16>();
    for ((s, p), d) in s16.iter().zip(p16).zip(d16) {
        let v = i8x16_add(v128_load(s), v128_load(p));
        v128_store(p, v);
        v128_store(d, v);
    }
    for ((&s, p), d) in st.iter().zip(pt).zip(dt) {
        let v = s.wrapping_add(*p);
        *p = v;
        *d = v;
    }
}

#[arcane(import_intrinsics)]
fn xor_row_wasm(_t: Wasm128Token, cur: &mut [u8], prev: &[u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    for (c, p) in c16.iter_mut().zip(p16) {
        v128_store(c, v128_xor(v128_load(c), v128_load(p)));
    }
    for (c, &p) in ct.iter_mut().zip(pt) {
        *c ^= p;
    }
}

#[arcane(import_intrinsics)]
fn sub_row_inplace_wasm(t: Wasm128Token, cur: &mut [u8]) {
    let (c16, ct) = cur.as_chunks_mut::<16>();
    let mut carry = u8x16_splat(0);
    for c in c16.iter_mut() {
        let v = prefix_sum16_wasm(t, v128_load(c), &mut carry);
        v128_store(c, v);
    }
    let mut acc = u8x16_extract_lane::<15>(carry);
    for c in ct {
        acc = acc.wrapping_add(*c);
        *c = acc;
    }
}

#[arcane(import_intrinsics)]
fn rowmix_1plane_wasm(t: Wasm128Token, mode: u8, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let write_dst = !dst.is_empty();
    let (s16, st) = src.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks_mut::<16>();
    let (d16, dt) = if write_dst {
        dst.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let mut carry = u8x16_splat(0);
    match mode {
        ROW_NONE => {
            prev.copy_from_slice(src);
            if write_dst {
                dst.copy_from_slice(src);
            }
        }
        ROW_UP => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = i8x16_add(v128_load(s), v128_load(p));
                v128_store(p, v);
                if write_dst {
                    v128_store(&mut d16[i], v);
                }
            }
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                let v = s.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
        }
        ROW_SUB => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let v = prefix_sum16_wasm(t, v128_load(s), &mut carry);
                v128_store(p, v);
                if write_dst {
                    v128_store(&mut d16[i], v);
                }
            }
            let mut acc = u8x16_extract_lane::<15>(carry);
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                *p = acc;
                if write_dst {
                    dt[i] = acc;
                }
            }
        }
        _ => {
            for (i, (s, p)) in s16.iter().zip(p16.iter_mut()).enumerate() {
                let up = prefix_sum16_wasm(t, v128_load(s), &mut carry);
                let v = i8x16_add(up, v128_load(p));
                v128_store(p, v);
                if write_dst {
                    v128_store(&mut d16[i], v);
                }
            }
            let mut acc = u8x16_extract_lane::<15>(carry);
            for (i, (&s, p)) in st.iter().zip(pt.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                let v = acc.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dt[i] = v;
                }
            }
        }
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_3plane_wasm(
    t: Wasm128Token,
    mode: u8,
    c_rg: u8,
    c_bg: u8,
    c_br: u8,
    update_prev: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    let use_prev = update_prev || mode == ROW_UP || mode == ROW_GRAD;
    let (p0_16, p0_t) = if use_prev {
        prev0.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p1_16, p1_t) = if use_prev {
        prev1.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let (p2_16, p2_t) = if use_prev {
        prev2.as_chunks_mut::<16>()
    } else {
        (&mut [][..], &mut [][..])
    };
    let plain_rgb = c_rg == 0 && c_bg == 0 && c_br == 0;
    let plain_sg = c_rg == 4 && c_bg == 4 && c_br == 0;
    let mut c0 = u8x16_splat(0);
    let mut c1 = u8x16_splat(0);
    let mut c2 = u8x16_splat(0);

    for (i, (((a0, a1), a2), dc)) in s0_16.iter().zip(s1_16).zip(s2_16).zip(d48).enumerate() {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (v128_load(a0), v128_load(a1), v128_load(a2)),
            ROW_SUB => (
                prefix_sum16_wasm(t, v128_load(a0), &mut c0),
                prefix_sum16_wasm(t, v128_load(a1), &mut c1),
                prefix_sum16_wasm(t, v128_load(a2), &mut c2),
            ),
            ROW_UP => (
                i8x16_add(v128_load(a0), v128_load(&p0_16[i])),
                i8x16_add(v128_load(a1), v128_load(&p1_16[i])),
                i8x16_add(v128_load(a2), v128_load(&p2_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_wasm(t, v128_load(a0), &mut c0);
                let u1 = prefix_sum16_wasm(t, v128_load(a1), &mut c1);
                let u2 = prefix_sum16_wasm(t, v128_load(a2), &mut c2);
                (
                    i8x16_add(u0, v128_load(&p0_16[i])),
                    i8x16_add(u1, v128_load(&p1_16[i])),
                    i8x16_add(u2, v128_load(&p2_16[i])),
                )
            }
        };
        if update_prev {
            v128_store(&mut p0_16[i], v0);
            v128_store(&mut p1_16[i], v1);
            v128_store(&mut p2_16[i], v2);
        }
        if plain_rgb {
            store_rgb16_wasm(t, v0, v1, v2, dc);
        } else if plain_sg {
            let r = i8x16_add(v1, v0);
            let b = i8x16_add(v2, v0);
            store_rgb16_wasm(t, r, v0, b, dc);
        } else {
            let g = v0;
            let r = i8x16_add(v1, shift_add_g_wasm(t, g, c_rg));
            let b = i8x16_add(
                i8x16_add(v2, shift_add_g_wasm(t, g, c_bg)),
                shift_add_r_wasm(t, r, c_br),
            );
            store_rgb16_wasm(t, r, g, b, dc);
        }
    }

    let mut a0 = u8x16_extract_lane::<15>(c0);
    let mut a1 = u8x16_extract_lane::<15>(c1);
    let mut a2 = u8x16_extract_lane::<15>(c2);
    for (i, (((&x0, &x1), &x2), d)) in s0_t
        .iter()
        .zip(s1_t)
        .zip(s2_t)
        .zip(dt.as_chunks_mut::<3>().0.iter_mut())
        .enumerate()
    {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (x0, x1, x2),
            ROW_SUB => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (a0, a1, a2)
            }
            ROW_UP => (
                x0.wrapping_add(p0_t[i]),
                x1.wrapping_add(p1_t[i]),
                x2.wrapping_add(p2_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                )
            }
        };
        if update_prev {
            p0_t[i] = v0;
            p1_t[i] = v1;
            p2_t[i] = v2;
        }
        *d = if plain_rgb {
            [v0, v1, v2]
        } else if plain_sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            let g = v0;
            let r = v1.wrapping_add(shift_add_g(g, c_rg));
            let b = v2
                .wrapping_add(shift_add_g(g, c_bg))
                .wrapping_add(shift_add_r(r, c_br));
            [r, g, b]
        };
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn rowmix_4plane_sg_wasm(
    t: Wasm128Token,
    mode: u8,
    sg: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    prev3: &mut [u8],
    dst: &mut [u8],
) {
    let (s0_16, s0_t) = s0.as_chunks::<16>();
    let (s1_16, s1_t) = s1.as_chunks::<16>();
    let (s2_16, s2_t) = s2.as_chunks::<16>();
    let (s3_16, s3_t) = s3.as_chunks::<16>();
    let (p0_16, p0_t) = prev0.as_chunks_mut::<16>();
    let (p1_16, p1_t) = prev1.as_chunks_mut::<16>();
    let (p2_16, p2_t) = prev2.as_chunks_mut::<16>();
    let (p3_16, p3_t) = prev3.as_chunks_mut::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    let mut c0 = u8x16_splat(0);
    let mut c1 = u8x16_splat(0);
    let mut c2 = u8x16_splat(0);
    let mut c3 = u8x16_splat(0);

    for (i, dc) in d64.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (
                v128_load(&s0_16[i]),
                v128_load(&s1_16[i]),
                v128_load(&s2_16[i]),
                v128_load(&s3_16[i]),
            ),
            ROW_SUB => (
                prefix_sum16_wasm(t, v128_load(&s0_16[i]), &mut c0),
                prefix_sum16_wasm(t, v128_load(&s1_16[i]), &mut c1),
                prefix_sum16_wasm(t, v128_load(&s2_16[i]), &mut c2),
                prefix_sum16_wasm(t, v128_load(&s3_16[i]), &mut c3),
            ),
            ROW_UP => (
                i8x16_add(v128_load(&s0_16[i]), v128_load(&p0_16[i])),
                i8x16_add(v128_load(&s1_16[i]), v128_load(&p1_16[i])),
                i8x16_add(v128_load(&s2_16[i]), v128_load(&p2_16[i])),
                i8x16_add(v128_load(&s3_16[i]), v128_load(&p3_16[i])),
            ),
            _ => {
                let u0 = prefix_sum16_wasm(t, v128_load(&s0_16[i]), &mut c0);
                let u1 = prefix_sum16_wasm(t, v128_load(&s1_16[i]), &mut c1);
                let u2 = prefix_sum16_wasm(t, v128_load(&s2_16[i]), &mut c2);
                let u3 = prefix_sum16_wasm(t, v128_load(&s3_16[i]), &mut c3);
                (
                    i8x16_add(u0, v128_load(&p0_16[i])),
                    i8x16_add(u1, v128_load(&p1_16[i])),
                    i8x16_add(u2, v128_load(&p2_16[i])),
                    i8x16_add(u3, v128_load(&p3_16[i])),
                )
            }
        };
        v128_store(&mut p0_16[i], v0);
        v128_store(&mut p1_16[i], v1);
        v128_store(&mut p2_16[i], v2);
        v128_store(&mut p3_16[i], v3);
        if sg {
            let r = i8x16_add(v1, v0);
            let b = i8x16_add(v2, v0);
            store_rgba16_wasm(t, r, v0, b, v3, dc);
        } else {
            store_rgba16_wasm(t, v0, v1, v2, v3, dc);
        }
    }

    let mut a0 = u8x16_extract_lane::<15>(c0);
    let mut a1 = u8x16_extract_lane::<15>(c1);
    let mut a2 = u8x16_extract_lane::<15>(c2);
    let mut a3 = u8x16_extract_lane::<15>(c3);
    for (i, d) in dt.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (s0_t[i], s1_t[i], s2_t[i], s3_t[i]),
            ROW_SUB => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (a0, a1, a2, a3)
            }
            ROW_UP => (
                s0_t[i].wrapping_add(p0_t[i]),
                s1_t[i].wrapping_add(p1_t[i]),
                s2_t[i].wrapping_add(p2_t[i]),
                s3_t[i].wrapping_add(p3_t[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(s0_t[i]);
                a1 = a1.wrapping_add(s1_t[i]);
                a2 = a2.wrapping_add(s2_t[i]);
                a3 = a3.wrapping_add(s3_t[i]);
                (
                    a0.wrapping_add(p0_t[i]),
                    a1.wrapping_add(p1_t[i]),
                    a2.wrapping_add(p2_t[i]),
                    a3.wrapping_add(p3_t[i]),
                )
            }
        };
        p0_t[i] = v0;
        p1_t[i] = v1;
        p2_t[i] = v2;
        p3_t[i] = v3;
        *d = if sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0), v3]
        } else {
            [v0, v1, v2, v3]
        };
    }
}

// =============================================================================
// Multi-ISA runtime dispatch + portable scalar fallbacks
// =============================================================================

#[inline]
pub(super) fn add_row(cur: &mut [u8], prev: &[u8]) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        add_row_v4(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        add_row_v3(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        add_row_neon(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        add_row_wasm(t, cur, prev);
        return;
    }
    for (c, &p) in cur.iter_mut().zip(prev) {
        *c = c.wrapping_add(p);
    }
}

#[inline]
pub(super) fn add_row_into(src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        add_row_into_v4(t, src, prev, dst);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        add_row_into_v3(t, src, prev, dst);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        add_row_into_neon(t, src, prev, dst);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        add_row_into_wasm(t, src, prev, dst);
        return;
    }
    for ((&s, p), d) in src.iter().zip(prev).zip(dst) {
        let v = s.wrapping_add(*p);
        *p = v;
        *d = v;
    }
}

#[inline]
pub(super) fn xor_row(cur: &mut [u8], prev: &[u8]) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        xor_row_v4(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        xor_row_v3(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        xor_row_neon(t, cur, prev);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        xor_row_wasm(t, cur, prev);
        return;
    }
    for (c, &p) in cur.iter_mut().zip(prev) {
        *c ^= p;
    }
}

#[inline]
pub(super) fn sub_row_inplace(cur: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        sub_row_inplace_v3(t, cur);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        sub_row_inplace_neon(t, cur);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        sub_row_inplace_wasm(t, cur);
        return;
    }
    let mut acc = 0u8;
    for c in cur {
        acc = acc.wrapping_add(*c);
        *c = acc;
    }
}

#[inline]
pub(super) fn rowmix_1plane(mode: u8, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        rowmix_1plane_v3(t, mode, src, prev, dst);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        rowmix_1plane_neon(t, mode, src, prev, dst);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        rowmix_1plane_wasm(t, mode, src, prev, dst);
        return;
    }
    let write_dst = !dst.is_empty();
    match mode {
        ROW_NONE => {
            prev.copy_from_slice(src);
            if write_dst {
                dst.copy_from_slice(src);
            }
        }
        ROW_UP => {
            for (i, (&s, p)) in src.iter().zip(prev.iter_mut()).enumerate() {
                let v = s.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dst[i] = v;
                }
            }
        }
        ROW_SUB => {
            let mut acc = 0u8;
            for (i, (&s, p)) in src.iter().zip(prev.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                *p = acc;
                if write_dst {
                    dst[i] = acc;
                }
            }
        }
        _ => {
            let mut acc = 0u8;
            for (i, (&s, p)) in src.iter().zip(prev.iter_mut()).enumerate() {
                acc = acc.wrapping_add(s);
                let v = acc.wrapping_add(*p);
                *p = v;
                if write_dst {
                    dst[i] = v;
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix_3plane(
    mode: u8,
    c_rg: u8,
    c_bg: u8,
    c_br: u8,
    update_prev: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        rowmix_3plane_v4(
            t,
            mode,
            c_rg,
            c_bg,
            c_br,
            update_prev,
            s0,
            s1,
            s2,
            prev0,
            prev1,
            prev2,
            dst,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        rowmix_3plane_v3(
            t,
            mode,
            c_rg,
            c_bg,
            c_br,
            update_prev,
            s0,
            s1,
            s2,
            prev0,
            prev1,
            prev2,
            dst,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        rowmix_3plane_neon(
            t,
            mode,
            c_rg,
            c_bg,
            c_br,
            update_prev,
            s0,
            s1,
            s2,
            prev0,
            prev1,
            prev2,
            dst,
        );
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        rowmix_3plane_wasm(
            t,
            mode,
            c_rg,
            c_bg,
            c_br,
            update_prev,
            s0,
            s1,
            s2,
            prev0,
            prev1,
            prev2,
            dst,
        );
        return;
    }
    let plain_rgb = c_rg == 0 && c_bg == 0 && c_br == 0;
    let plain_sg = c_rg == 4 && c_bg == 4 && c_br == 0;
    let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
    for (i, (((&x0, &x1), &x2), d)) in s0
        .iter()
        .zip(s1)
        .zip(s2)
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        .enumerate()
    {
        let (v0, v1, v2) = match mode {
            ROW_NONE => (x0, x1, x2),
            ROW_SUB => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (a0, a1, a2)
            }
            ROW_UP => (
                x0.wrapping_add(prev0[i]),
                x1.wrapping_add(prev1[i]),
                x2.wrapping_add(prev2[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(x0);
                a1 = a1.wrapping_add(x1);
                a2 = a2.wrapping_add(x2);
                (
                    a0.wrapping_add(prev0[i]),
                    a1.wrapping_add(prev1[i]),
                    a2.wrapping_add(prev2[i]),
                )
            }
        };
        if update_prev {
            prev0[i] = v0;
            prev1[i] = v1;
            prev2[i] = v2;
        }
        *d = if plain_rgb {
            [v0, v1, v2]
        } else if plain_sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            let g = v0;
            let r = v1.wrapping_add(shift_add_g(g, c_rg));
            let b = v2
                .wrapping_add(shift_add_g(g, c_bg))
                .wrapping_add(shift_add_r(r, c_br));
            [r, g, b]
        };
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix_4plane_sg(
    mode: u8,
    sg: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    prev3: &mut [u8],
    dst: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        rowmix_4plane_sg_v3(t, mode, sg, s0, s1, s2, s3, prev0, prev1, prev2, prev3, dst);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        rowmix_4plane_sg_neon(t, mode, sg, s0, s1, s2, s3, prev0, prev1, prev2, prev3, dst);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        rowmix_4plane_sg_wasm(t, mode, sg, s0, s1, s2, s3, prev0, prev1, prev2, prev3, dst);
        return;
    }
    let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
    for (i, d) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (v0, v1, v2, v3) = match mode {
            ROW_NONE => (s0[i], s1[i], s2[i], s3[i]),
            ROW_SUB => {
                a0 = a0.wrapping_add(s0[i]);
                a1 = a1.wrapping_add(s1[i]);
                a2 = a2.wrapping_add(s2[i]);
                a3 = a3.wrapping_add(s3[i]);
                (a0, a1, a2, a3)
            }
            ROW_UP => (
                s0[i].wrapping_add(prev0[i]),
                s1[i].wrapping_add(prev1[i]),
                s2[i].wrapping_add(prev2[i]),
                s3[i].wrapping_add(prev3[i]),
            ),
            _ => {
                a0 = a0.wrapping_add(s0[i]);
                a1 = a1.wrapping_add(s1[i]);
                a2 = a2.wrapping_add(s2[i]);
                a3 = a3.wrapping_add(s3[i]);
                (
                    a0.wrapping_add(prev0[i]),
                    a1.wrapping_add(prev1[i]),
                    a2.wrapping_add(prev2[i]),
                    a3.wrapping_add(prev3[i]),
                )
            }
        };
        prev0[i] = v0;
        prev1[i] = v1;
        prev2[i] = v2;
        prev3[i] = v3;
        *d = if sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0), v3]
        } else {
            [v0, v1, v2, v3]
        };
    }
}

#[arcane(import_intrinsics)]
fn packed_rgb3_rowmix_v3(
    _t: X64V3Token,
    mode: u8,
    sg: bool,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let row_bytes = src.len();
    let bcast3 = _mm_loadu_si128(&[9i8, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9]);
    let g_spread = _mm_loadu_si128(&[1i8, -1, 1, 4, -1, 4, 7, -1, 7, 10, -1, 10, -1, -1, -1, -1]);
    let mut carry = _mm_setzero_si128();
    let mut i = 0usize;
    let mut tmp = [0u8; 16];
    while i + 16 <= row_bytes {
        let s_arr: &[u8; 16] = src[i..i + 16].try_into().unwrap();
        let mut v = _mm_loadu_si128(s_arr);
        if mode == ROW_SUB || mode == ROW_GRAD {
            v = _mm_add_epi8(v, _mm_bslli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_bslli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, bcast3);
        }
        if mode == ROW_UP || mode == ROW_GRAD {
            let p_arr: &[u8; 16] = prev[i..i + 16].try_into().unwrap();
            v = _mm_add_epi8(v, _mm_loadu_si128(p_arr));
        }
        _mm_storeu_si128(&mut tmp, v);
        prev[i..i + 12].copy_from_slice(&tmp[..12]);
        if sg {
            let out = _mm_add_epi8(v, _mm_shuffle_epi8(v, g_spread));
            _mm_storeu_si128(&mut tmp, out);
        }
        dst[i..i + 12].copy_from_slice(&tmp[..12]);
        i += 12;
    }
    _mm_storeu_si128(&mut tmp, carry);
    let mut acc = [tmp[0], tmp[1], tmp[2]];
    for ((s, p), d) in src[i..]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev[i..].as_chunks_mut::<3>().0.iter_mut())
        .zip(dst[i..].as_chunks_mut::<3>().0.iter_mut())
    {
        let v = match mode {
            ROW_NONE => *s,
            ROW_SUB => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                acc
            }
            ROW_UP => [
                s[0].wrapping_add(p[0]),
                s[1].wrapping_add(p[1]),
                s[2].wrapping_add(p[2]),
            ],
            _ => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                [
                    acc[0].wrapping_add(p[0]),
                    acc[1].wrapping_add(p[1]),
                    acc[2].wrapping_add(p[2]),
                ]
            }
        };
        *p = v;
        *d = if sg {
            [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1])]
        } else {
            v
        };
    }
}

#[arcane(import_intrinsics)]
fn packed_rgb3_rowmix_neon(
    _t: NeonToken,
    mode: u8,
    sg: bool,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let row_bytes = src.len();
    let zero = vdupq_n_u8(0);
    let bcast3 = vld1q_u8(&[9u8, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9]);
    let g_spread = vld1q_u8(&[
        1u8, 255, 1, 4, 255, 4, 7, 255, 7, 10, 255, 10, 255, 255, 255, 255,
    ]);
    let mut carry = zero;
    let mut i = 0usize;
    let mut tmp = [0u8; 16];
    while i + 16 <= row_bytes {
        let s_arr: &[u8; 16] = src[i..i + 16].try_into().unwrap();
        let mut v = vld1q_u8(s_arr);
        if mode == ROW_SUB || mode == ROW_GRAD {
            v = vaddq_u8(v, vextq_u8::<13>(zero, v));
            v = vaddq_u8(v, vextq_u8::<10>(zero, v));
            v = vaddq_u8(v, carry);
            carry = vqtbl1q_u8(v, bcast3);
        }
        if mode == ROW_UP || mode == ROW_GRAD {
            let p_arr: &[u8; 16] = prev[i..i + 16].try_into().unwrap();
            v = vaddq_u8(v, vld1q_u8(p_arr));
        }
        vst1q_u8(&mut tmp, v);
        prev[i..i + 12].copy_from_slice(&tmp[..12]);
        if sg {
            let out = vaddq_u8(v, vqtbl1q_u8(v, g_spread));
            vst1q_u8(&mut tmp, out);
        }
        dst[i..i + 12].copy_from_slice(&tmp[..12]);
        i += 12;
    }
    vst1q_u8(&mut tmp, carry);
    let mut acc = [tmp[0], tmp[1], tmp[2]];
    for ((s, p), d) in src[i..]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev[i..].as_chunks_mut::<3>().0.iter_mut())
        .zip(dst[i..].as_chunks_mut::<3>().0.iter_mut())
    {
        let v = match mode {
            ROW_NONE => *s,
            ROW_SUB => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                acc
            }
            ROW_UP => [
                s[0].wrapping_add(p[0]),
                s[1].wrapping_add(p[1]),
                s[2].wrapping_add(p[2]),
            ],
            _ => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                [
                    acc[0].wrapping_add(p[0]),
                    acc[1].wrapping_add(p[1]),
                    acc[2].wrapping_add(p[2]),
                ]
            }
        };
        *p = v;
        *d = if sg {
            [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1])]
        } else {
            v
        };
    }
}

#[arcane(import_intrinsics)]
fn packed_rgb3_rowmix_wasm(
    _t: Wasm128Token,
    mode: u8,
    sg: bool,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let row_bytes = src.len();
    let sh3 = v128_load(&[255u8, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let sh6 = v128_load(&[255u8, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let bcast3 = v128_load(&[9u8, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9]);
    let g_spread = v128_load(&[
        1u8, 255, 1, 4, 255, 4, 7, 255, 7, 10, 255, 10, 255, 255, 255, 255,
    ]);
    let mut carry = u8x16_splat(0);
    let mut i = 0usize;
    let mut tmp = [0u8; 16];
    while i + 16 <= row_bytes {
        let s_arr: &[u8; 16] = src[i..i + 16].try_into().unwrap();
        let mut v = v128_load(s_arr);
        if mode == ROW_SUB || mode == ROW_GRAD {
            v = i8x16_add(v, i8x16_swizzle(v, sh3));
            v = i8x16_add(v, i8x16_swizzle(v, sh6));
            v = i8x16_add(v, carry);
            carry = i8x16_swizzle(v, bcast3);
        }
        if mode == ROW_UP || mode == ROW_GRAD {
            let p_arr: &[u8; 16] = prev[i..i + 16].try_into().unwrap();
            v = i8x16_add(v, v128_load(p_arr));
        }
        v128_store(&mut tmp, v);
        prev[i..i + 12].copy_from_slice(&tmp[..12]);
        if sg {
            let out = i8x16_add(v, i8x16_swizzle(v, g_spread));
            v128_store(&mut tmp, out);
        }
        dst[i..i + 12].copy_from_slice(&tmp[..12]);
        i += 12;
    }
    v128_store(&mut tmp, carry);
    let mut acc = [tmp[0], tmp[1], tmp[2]];
    for ((s, p), d) in src[i..]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev[i..].as_chunks_mut::<3>().0.iter_mut())
        .zip(dst[i..].as_chunks_mut::<3>().0.iter_mut())
    {
        let v = match mode {
            ROW_NONE => *s,
            ROW_SUB => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                acc
            }
            ROW_UP => [
                s[0].wrapping_add(p[0]),
                s[1].wrapping_add(p[1]),
                s[2].wrapping_add(p[2]),
            ],
            _ => {
                acc[0] = acc[0].wrapping_add(s[0]);
                acc[1] = acc[1].wrapping_add(s[1]);
                acc[2] = acc[2].wrapping_add(s[2]);
                [
                    acc[0].wrapping_add(p[0]),
                    acc[1].wrapping_add(p[1]),
                    acc[2].wrapping_add(p[2]),
                ]
            }
        };
        *p = v;
        *d = if sg {
            [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1])]
        } else {
            v
        };
    }
}

/// Reconstruct one packed interleaved RGB (`bpp = 3`) or RGBA (`bpp = 4`) row.
#[inline]
pub(super) fn packed_rowmix_row(
    mode: u8,
    bpp: usize,
    sg: bool,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    if !sg {
        match mode {
            ROW_NONE => {
                prev.copy_from_slice(src);
                dst.copy_from_slice(src);
                return;
            }
            ROW_UP => {
                add_row_into(src, prev, dst);
                return;
            }
            _ => {}
        }
    }
    if bpp == 3 {
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            packed_rgb3_rowmix_v3(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = NeonToken::summon() {
            packed_rgb3_rowmix_neon(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = Wasm128Token::summon() {
            packed_rgb3_rowmix_wasm(t, mode, sg, src, prev, dst);
            return;
        }
        let mut acc = [0u8; 3];
        for ((s, p), d) in src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(prev.as_chunks_mut::<3>().0.iter_mut())
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            let v = match mode {
                ROW_NONE => *s,
                ROW_SUB => {
                    acc[0] = acc[0].wrapping_add(s[0]);
                    acc[1] = acc[1].wrapping_add(s[1]);
                    acc[2] = acc[2].wrapping_add(s[2]);
                    acc
                }
                ROW_UP => [
                    s[0].wrapping_add(p[0]),
                    s[1].wrapping_add(p[1]),
                    s[2].wrapping_add(p[2]),
                ],
                _ => {
                    acc[0] = acc[0].wrapping_add(s[0]);
                    acc[1] = acc[1].wrapping_add(s[1]);
                    acc[2] = acc[2].wrapping_add(s[2]);
                    [
                        acc[0].wrapping_add(p[0]),
                        acc[1].wrapping_add(p[1]),
                        acc[2].wrapping_add(p[2]),
                    ]
                }
            };
            *p = v;
            *d = if sg {
                // Packed SG stores [dR, G, dB]
                [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1])]
            } else {
                v
            };
        }
    } else {
        let mut acc = [0u8; 4];
        for ((s, p), d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(prev.as_chunks_mut::<4>().0.iter_mut())
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = match mode {
                ROW_NONE => *s,
                ROW_SUB => {
                    acc[0] = acc[0].wrapping_add(s[0]);
                    acc[1] = acc[1].wrapping_add(s[1]);
                    acc[2] = acc[2].wrapping_add(s[2]);
                    acc[3] = acc[3].wrapping_add(s[3]);
                    acc
                }
                ROW_UP => [
                    s[0].wrapping_add(p[0]),
                    s[1].wrapping_add(p[1]),
                    s[2].wrapping_add(p[2]),
                    s[3].wrapping_add(p[3]),
                ],
                _ => {
                    acc[0] = acc[0].wrapping_add(s[0]);
                    acc[1] = acc[1].wrapping_add(s[1]);
                    acc[2] = acc[2].wrapping_add(s[2]);
                    acc[3] = acc[3].wrapping_add(s[3]);
                    [
                        acc[0].wrapping_add(p[0]),
                        acc[1].wrapping_add(p[1]),
                        acc[2].wrapping_add(p[2]),
                        acc[3].wrapping_add(p[3]),
                    ]
                }
            };
            *p = v;
            *d = if sg {
                [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1]), v[3]]
            } else {
                v
            };
        }
    }
}

/// Reconstruct one 3-plane row supporting all 7 predictors (`None/Sub/Up/Grad/Paeth/MED/Avg`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix6_3plane(
    mode: u8,
    sg: bool,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    if mode <= ROW_GRAD {
        let (c_rg, c_bg) = if sg { (4, 4) } else { (0, 0) };
        rowmix_3plane(
            mode, c_rg, c_bg, 0, true, s0, s1, s2, prev0, prev1, prev2, dst,
        );
        return;
    }
    let (mut w0, mut w1, mut w2) = (0u8, 0u8, 0u8);
    let (mut nw0, mut nw1, mut nw2) = (0u8, 0u8, 0u8);
    for (i, d) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (n0, n1, n2) = (prev0[i], prev1[i], prev2[i]);
        let (p0, p1, p2) = match mode {
            ROW_PAETH => (
                paeth_u8(w0, n0, nw0),
                paeth_u8(w1, n1, nw1),
                paeth_u8(w2, n2, nw2),
            ),
            ROW_MED => (
                med_u8(w0, n0, nw0),
                med_u8(w1, n1, nw1),
                med_u8(w2, n2, nw2),
            ),
            _ => (avg_u8(w0, n0), avg_u8(w1, n1), avg_u8(w2, n2)),
        };
        let v0 = s0[i].wrapping_add(p0);
        let v1 = s1[i].wrapping_add(p1);
        let v2 = s2[i].wrapping_add(p2);
        nw0 = n0;
        nw1 = n1;
        nw2 = n2;
        w0 = v0;
        w1 = v1;
        w2 = v2;
        prev0[i] = v0;
        prev1[i] = v1;
        prev2[i] = v2;
        *d = if sg {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        } else {
            [v0, v1, v2]
        };
    }
}

/// Reconstruct one packed RGB (`bpp = 3`) row supporting all 7 predictors (`None..Avg`).
#[inline]
pub(super) fn packed_rowmix6_rgb(mode: u8, sg: bool, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    if mode <= ROW_GRAD {
        packed_rowmix_row(mode, 3, sg, src, prev, dst);
        return;
    }
    let mut w = [0u8; 3];
    let mut nw = [0u8; 3];
    for ((s, p), d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev.as_chunks_mut::<3>().0.iter_mut())
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let n = *p;
        let pred = match mode {
            ROW_PAETH => [
                paeth_u8(w[0], n[0], nw[0]),
                paeth_u8(w[1], n[1], nw[1]),
                paeth_u8(w[2], n[2], nw[2]),
            ],
            ROW_MED => [
                med_u8(w[0], n[0], nw[0]),
                med_u8(w[1], n[1], nw[1]),
                med_u8(w[2], n[2], nw[2]),
            ],
            _ => [avg_u8(w[0], n[0]), avg_u8(w[1], n[1]), avg_u8(w[2], n[2])],
        };
        let v = [
            s[0].wrapping_add(pred[0]),
            s[1].wrapping_add(pred[1]),
            s[2].wrapping_add(pred[2]),
        ];
        nw = n;
        w = v;
        *p = v;
        *d = if sg {
            [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1])]
        } else {
            v
        };
    }
}

/// Expand `row[..width * 3]` RGB8 pixels into `row[..width * 4]` RGBA8 with opaque alpha `255`.
#[inline]
pub(super) fn expand_rgb_to_rgba255_inplace(row: &mut [u8], width: usize) {
    for x in (0..width).rev() {
        let s = x * 3;
        let d = x * 4;
        let r = row[s];
        let g = row[s + 1];
        let b = row[s + 2];
        row[d] = r;
        row[d + 1] = g;
        row[d + 2] = b;
        row[d + 3] = 255;
    }
}
