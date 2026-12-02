use super::*;
use crate::recon::RGB8_SHUF;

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

#[arcane(import_intrinsics)]
pub(super) fn add_row_wasm(_t: Wasm128Token, cur: &mut [u8], prev: &[u8]) {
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
pub(super) fn add_row_into_wasm(_t: Wasm128Token, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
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
pub(super) fn xor_row_wasm(_t: Wasm128Token, cur: &mut [u8], prev: &[u8]) {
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
pub(super) fn sub_row_inplace_wasm(t: Wasm128Token, cur: &mut [u8]) {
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
pub(super) fn rowmix_1plane_wasm(
    t: Wasm128Token,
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
pub(super) fn rowmix_3plane_wasm(
    t: Wasm128Token,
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
        if !sg {
            store_rgb16_wasm(t, v0, v1, v2, dc);
        } else {
            let r = i8x16_add(v1, v0);
            let b = i8x16_add(v2, v0);
            store_rgb16_wasm(t, r, v0, b, dc);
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
        *d = if !sg {
            [v0, v1, v2]
        } else {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        };
    }
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rowmix_4plane_sg_wasm(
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
#[arcane(import_intrinsics)]
pub(super) fn packed_rgb3_rowmix_wasm(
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

#[arcane(import_intrinsics)]
pub(super) fn packed_rgba4_rowmix_wasm(
    _t: Wasm128Token,
    mode: u8,
    sg: bool,
    src: &[u8],
    prev: &mut [u8],
    dst: &mut [u8],
) {
    let sh4 = v128_load(&[255u8, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    let sh8 = v128_load(&[
        255u8, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7,
    ]);
    let g_spread = v128_load(&[
        1u8, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ]);
    let mut carry = u8x16_splat(0);
    let (s_chunks, s_rem) = src.as_chunks::<16>();
    let (p_chunks, p_rem) = prev.as_chunks_mut::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
    for ((sc, pc), dc) in s_chunks.iter().zip(p_chunks).zip(d_chunks) {
        let mut v = v128_load(sc);
        if mode == ROW_SUB || mode == ROW_GRAD {
            v = i8x16_add(v, i8x16_swizzle(v, sh4));
            v = i8x16_add(v, i8x16_swizzle(v, sh8));
            v = i8x16_add(v, carry);
            carry = u32x4_shuffle::<3, 3, 3, 3>(v, v);
        }
        if mode == ROW_UP || mode == ROW_GRAD {
            v = i8x16_add(v, v128_load(pc));
        }
        v128_store(pc, v);
        let out = if sg {
            i8x16_add(v, i8x16_swizzle(v, g_spread))
        } else {
            v
        };
        v128_store(dc, out);
    }
    let mut tmp = [0u8; 16];
    v128_store(&mut tmp, carry);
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

#[arcane(import_intrinsics)]
pub(super) fn expand_rgb_to_rgba255_wasm(_t: Wasm128Token, row: &mut [u8], width: usize) {
    let shuf = v128_load(&[0u8, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255]);
    let alpha = u32x4_splat(0xFF00_0000);
    let mut x = width;
    while x >= 4 {
        x -= 4;
        let s = x * 3;
        let d = x * 4;
        let src: &[u8; 16] = row[s..s + 16].try_into().unwrap();
        let out = v128_or(i8x16_swizzle(v128_load(src), shuf), alpha);
        let dst: &mut [u8; 16] = (&mut row[d..d + 16]).try_into().unwrap();
        v128_store(dst, out);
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
