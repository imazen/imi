use super::*;
use crate::recon::RGB8_SHUF;

#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
pub(super) fn add_row_v4(_t: X64V4Token, cur: &mut [u8], prev: &[u8]) {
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
pub(super) fn add_row_into_v4(_t: X64V4Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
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
pub(super) fn xor_row_v4(_t: X64V4Token, cur: &mut [u8], prev: &[u8]) {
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
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix_3plane_v4(
    t: X64V4Token,
    mode: u8,
    sg: bool,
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
    // for zero register spill on 3-plane prefix sum, Subtract-Green and interleave.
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
        if !sg {
            store_rgb16_v4(t, v0, v1, v2, dc);
        } else {
            let r = _mm_add_epi8(v1, v0);
            let b = _mm_add_epi8(v2, v0);
            store_rgb16_v4(t, r, v0, b, dc);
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
        *d = if !sg {
            [v0, v1, v2]
        } else {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        };
    }
}

// =============================================================================
// ARM64 NEON (`NeonToken`)
