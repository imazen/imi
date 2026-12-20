use super::*;
use crate::recon::RGB8_SHUF;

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

#[arcane(import_intrinsics)]
pub(super) fn add_row_v3(_t: X64V3Token, cur: &mut [u8], prev: &[u8]) {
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
pub(super) fn add_row_into_v3(_t: X64V3Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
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
pub(super) fn xor_row_v3(_t: X64V3Token, cur: &mut [u8], prev: &[u8]) {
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
pub(super) fn sub_row_inplace_v3(t: X64V3Token, cur: &mut [u8]) {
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
pub(super) fn rowmix_1plane_v3(
    t: X64V3Token,
    mode: u8,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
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
pub(super) fn rowmix_3plane_v3(
    t: X64V3Token,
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
        if !sg {
            // Note: plain RGB planes are stored in order [R, G, B].
            store_rgb16_v3(t, v0, v1, v2, dc);
        } else {
            // SG planes are stored in order [G, dR, dB].
            let r = _mm_add_epi8(v1, v0);
            let b = _mm_add_epi8(v2, v0);
            store_rgb16_v3(t, r, v0, b, dc);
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

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix_4plane_sg_v3(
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

// This 128-bit lane layout is shared by the AVX2 and AVX-512 dispatches.
macro_rules! packed_rgb3_kernel {
    ($name:ident, $token:ident) => {
        #[arcane(import_intrinsics)]
        pub(super) fn $name(
            _t: $token,
            mode: u8,
            sg: bool,
            src: &[u8],
            prev: &mut [u8],
            dst: &mut [u8],
        ) {
            let row_bytes = src.len();
            let bcast3 =
                _mm_loadu_si128(&[9i8, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9]);
            let g_spread =
                _mm_loadu_si128(&[1i8, -1, 1, 4, -1, 4, 7, -1, 7, 10, -1, 10, -1, -1, -1, -1]);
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
    };
}

packed_rgb3_kernel!(packed_rgb3_rowmix_v3, X64V3Token);
#[cfg(feature = "avx512")]
packed_rgb3_kernel!(packed_rgb3_rowmix_v4, X64V4Token);

macro_rules! packed_rgba4_kernel {
    ($name:ident, $token:ident) => {
        #[arcane(import_intrinsics)]
        pub(super) fn $name(
            _t: $token,
            mode: u8,
            sg: bool,
            src: &[u8],
            prev: &mut [u8],
            dst: &mut [u8],
        ) {
            let g_spread =
                _mm_loadu_si128(&[1i8, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1]);
            let mut carry = _mm_setzero_si128();
            let (s_chunks, s_rem) = src.as_chunks::<16>();
            let (p_chunks, p_rem) = prev.as_chunks_mut::<16>();
            let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
            for ((sc, pc), dc) in s_chunks.iter().zip(p_chunks).zip(d_chunks) {
                let mut v = _mm_loadu_si128(sc);
                if mode == ROW_SUB || mode == ROW_GRAD {
                    v = _mm_add_epi8(v, _mm_bslli_si128::<4>(v));
                    v = _mm_add_epi8(v, _mm_bslli_si128::<8>(v));
                    v = _mm_add_epi8(v, carry);
                    carry = _mm_shuffle_epi32::<0xFF>(v);
                }
                if mode == ROW_UP || mode == ROW_GRAD {
                    v = _mm_add_epi8(v, _mm_loadu_si128(pc));
                }
                _mm_storeu_si128(pc, v);
                let out = if sg {
                    _mm_add_epi8(v, _mm_shuffle_epi8(v, g_spread))
                } else {
                    v
                };
                _mm_storeu_si128(dc, out);
            }
            let mut tmp = [0u8; 16];
            _mm_storeu_si128(&mut tmp, carry);
            let mut acc = [tmp[0], tmp[1], tmp[2], tmp[3]];
            for ((s, p), d) in s_rem
                .as_chunks::<4>()
                .0
                .iter()
                .zip(p_rem.as_chunks_mut::<4>().0.iter_mut())
                .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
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
    };
}

packed_rgba4_kernel!(packed_rgba4_rowmix_v3, X64V3Token);
#[cfg(feature = "avx512")]
packed_rgba4_kernel!(packed_rgba4_rowmix_v4, X64V4Token);

#[arcane(import_intrinsics)]
pub(super) fn expand_rgb_to_rgba255_v3(_t: X64V3Token, row: &mut [u8], width: usize) {
    let shuf = _mm_loadu_si128(&[0i8, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1]);
    let alpha = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let mut x = width;
    while x >= 4 {
        x -= 4;
        let s = x * 3;
        let d = x * 4;
        let src: &[u8; 16] = row[s..s + 16].try_into().unwrap();
        let out = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(src), shuf), alpha);
        let dst: &mut [u8; 16] = (&mut row[d..d + 16]).try_into().unwrap();
        _mm_storeu_si128(dst, out);
    }
    for i in (0..x).rev() {
        let s = i * 3;
        let d = i * 4;
        let [r, g, b] = [row[s], row[s + 1], row[s + 2]];
        row[d] = r;
        row[d + 1] = g;
        row[d + 2] = b;
        row[d + 3] = 255;
    }
}

#[attune(v3, import_intrinsics)]
fn store_words(_t: X64V3Token, r: __m128i, g: __m128i, b: __m128i, dst: &mut [u8; 48]) {
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &crate::recon::RGB16_SHUF[part];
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

#[attune(wrap, import_intrinsics)]
pub(super) fn rgb_words(t: X64V3Token, p: [&[u8]; 6], sg: bool, dst: &mut [u8]) {
    let [a, b, c, d, e, f] = p.map(|r| r.as_chunks::<16>().0);
    for (i, o) in dst.as_chunks_mut::<96>().0.iter_mut().enumerate() {
        let h0 = _mm_loadu_si128(&a[i]);
        let h1 = _mm_loadu_si128(&b[i]);
        let h2 = _mm_loadu_si128(&c[i]);
        let l0 = _mm_loadu_si128(&d[i]);
        let l1 = _mm_loadu_si128(&e[i]);
        let l2 = _mm_loadu_si128(&f[i]);
        let v0 = [_mm_unpacklo_epi8(l0, h0), _mm_unpackhi_epi8(l0, h0)];
        let v1 = [_mm_unpacklo_epi8(l1, h1), _mm_unpackhi_epi8(l1, h1)];
        let v2 = [_mm_unpacklo_epi8(l2, h2), _mm_unpackhi_epi8(l2, h2)];
        for (j, out) in o.as_chunks_mut::<48>().0.iter_mut().enumerate() {
            let (r, g, b) = if sg {
                (
                    _mm_add_epi16(v0[j], v1[j]),
                    v0[j],
                    _mm_add_epi16(v0[j], v2[j]),
                )
            } else {
                (v0[j], v1[j], v2[j])
            };
            store_words(t, r, g, b, out);
        }
    }
}

#[attune(v3, import_intrinsics)]
fn med_predict(_t: X64V3Token, l: __m128i, u: __m128i, ul: __m128i, s: __m128i) -> __m128i {
    // MED = left + up - clamp(upper_left, min(left, up), max(left, up)).
    // The three channels advance together, with wrapping byte arithmetic.
    let low = _mm_min_epu8(l, u);
    let high = _mm_max_epu8(l, u);
    let clip = _mm_min_epu8(high, _mm_max_epu8(low, ul));
    _mm_add_epi8(_mm_add_epi8(l, u), _mm_sub_epi8(s, clip))
}
#[attune(wrap, import_intrinsics)]
pub(super) fn med_rgb_v3(t: X64V3Token, sg: bool, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    let mut l = _mm_setzero_si128();
    let mut ul = l;
    for ((s, p), d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev.as_chunks_mut::<3>().0)
        .zip(dst.as_chunks_mut::<3>().0)
    {
        let u = _mm_cvtsi32_si128(i32::from_le_bytes([p[0], p[1], p[2], 0]));
        let diff = _mm_cvtsi32_si128(i32::from_le_bytes([s[0], s[1], s[2], 0]));
        l = med_predict(t, l, u, ul, diff);
        ul = u;
        let [a, b, c, _] = _mm_cvtsi128_si32(l).to_le_bytes();
        *p = [a, b, c];
        *d = if sg {
            [a.wrapping_add(b), b, c.wrapping_add(b)]
        } else {
            *p
        };
    }
}
#[attune(wrap, import_intrinsics)]
pub(super) fn med_planes_v3(
    t: X64V3Token,
    [a, b, c]: [&[u8]; 3],
    [p, q, r]: [&mut [u8]; 3],
    dst: &mut [u8],
) {
    let mut l = _mm_setzero_si128();
    let mut ul = l;
    let out = dst.as_chunks_mut::<3>().0;
    let n = out.len();
    assert!(
        a.len() >= n
            && b.len() >= n
            && c.len() >= n
            && p.len() >= n
            && q.len() >= n
            && r.len() >= n
    );
    for (i, d) in out.iter_mut().enumerate() {
        let u = _mm_cvtsi32_si128(i32::from_le_bytes([p[i], q[i], r[i], 0]));
        let diff = _mm_cvtsi32_si128(i32::from_le_bytes([a[i], b[i], c[i], 0]));
        l = med_predict(t, l, u, ul, diff);
        ul = u;
        let [v0, v1, v2, _] = _mm_cvtsi128_si32(l).to_le_bytes();
        p[i] = v0;
        q[i] = v1;
        r[i] = v2;
        *d = [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)];
    }
}
