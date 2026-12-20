//! Multi-ISA safe SIMD row reconstruction kernels for direct-Zstd lossless filters.
//!
//! Covers AVX-512 (`X64V4Token`), AVX2 (`X64V3Token`), ARM64 NEON (`NeonToken`),
//! WASM128 (`Wasm128Token`), and a portable scalar fallback, all under
//! `#![forbid(unsafe_code)]` and `#![no_std]`.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

/// Only code 3 depends on the filter. It selects Gradient or MED.
pub(crate) const ROW_NONE: u8 = 0;
pub(super) const ROW_SUB: u8 = 1;
pub(super) const ROW_UP: u8 = 2;
pub(super) const ROW_GRAD: u8 = 3;
pub(super) const ROW_MED: u8 = 3;

#[inline(always)]
pub(super) fn med_u8(a: u8, b: u8, c: u8) -> u8 {
    let lo = a.min(b);
    let hi = a.max(b);
    // Clipping the upper-left neighbor before subtracting keeps MED branchless.
    a.wrapping_add(b).wrapping_sub(c.max(lo).min(hi))
}

/// Per-row filter modes for sorted palette index streams.
pub(crate) const PAL_NONE: u8 = 0;
pub(crate) const PAL_XOR_UP: u8 = 1;
pub(crate) const PAL_SUB: u8 = 2;
pub(crate) const PAL_UP: u8 = 3;

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use avx512::*;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon::*;
#[cfg(target_arch = "wasm32")]
use wasm::*;
#[cfg(target_arch = "x86_64")]
use x86::*;

#[inline]
pub(crate) fn add_row(cur: &mut [u8], prev: &[u8]) {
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
pub(crate) fn xor_row(cur: &mut [u8], prev: &[u8]) {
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
pub(crate) fn sub_row_inplace(cur: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        sub_row_inplace_v3(t, cur);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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

pub(super) fn rowmix_1plane(mode: u8, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        rowmix_1plane_v3(t, mode, src, prev, dst);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn rowmix_3plane(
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
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        rowmix_3plane_v4(
            t,
            mode,
            sg,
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
            sg,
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        rowmix_3plane_neon(
            t,
            mode,
            sg,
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
            sg,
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
        *d = if !sg {
            [v0, v1, v2]
        } else {
            [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)]
        };
    }
}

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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
/// Reconstruct one packed interleaved RGB (`bpp = 3`) or RGBA (`bpp = 4`) row.
pub(crate) fn packed_rowmix_row(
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
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            packed_rgb3_rowmix_v4(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            packed_rgb3_rowmix_v3(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            packed_rgba4_rowmix_v4(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            packed_rgba4_rowmix_v3(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = NeonToken::summon() {
            packed_rgba4_rowmix_neon(t, mode, sg, src, prev, dst);
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = Wasm128Token::summon() {
            packed_rgba4_rowmix_wasm(t, mode, sg, src, prev, dst);
            return;
        }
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

/// Reconstruct one 3-plane row with MED for code 3.
#[allow(clippy::too_many_arguments)]
pub(super) fn med_3plane(
    mode: u8,
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    prev0: &mut [u8],
    prev1: &mut [u8],
    prev2: &mut [u8],
    dst: &mut [u8],
) {
    if mode != ROW_MED {
        rowmix_3plane(mode, true, true, s0, s1, s2, prev0, prev1, prev2, dst);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return med_planes_v3(t, [s0, s1, s2], [prev0, prev1, prev2], dst);
    }
    let (mut w0, mut w1, mut w2) = (0u8, 0u8, 0u8);
    let (mut nw0, mut nw1, mut nw2) = (0u8, 0u8, 0u8);
    for (i, d) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (n0, n1, n2) = (prev0[i], prev1[i], prev2[i]);
        let (p0, p1, p2) = (
            med_u8(w0, n0, nw0),
            med_u8(w1, n1, nw1),
            med_u8(w2, n2, nw2),
        );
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
        *d = [v1.wrapping_add(v0), v0, v2.wrapping_add(v0)];
    }
}

/// Reconstruct one packed RGB (`bpp = 3`) row with MED for code 3.
pub(super) fn packed_med_rgb(sg: bool, src: &[u8], prev: &mut [u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return med_rgb_v3(t, sg, src, prev, dst);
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
        let pred = [
            med_u8(w[0], n[0], nw[0]),
            med_u8(w[1], n[1], nw[1]),
            med_u8(w[2], n[2], nw[2]),
        ];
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
pub(crate) fn expand_rgb_to_rgba255_inplace(row: &mut [u8], width: usize) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        expand_rgb_to_rgba255_v3(t, row, width);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        expand_rgb_to_rgba255_neon(t, row, width);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        expand_rgb_to_rgba255_wasm(t, row, width);
        return;
    }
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

/// Join most-significant-byte-first planes into a native-endian row.
/// Plane pitch is either a row or the full group. Leave other layouts
/// untouched for the caller's general loop.
#[inline(never)]
pub(super) fn merge_words(
    data: &[u8],
    width: usize,
    pitch: usize,
    nch: usize,
    sb: usize,
    sg: bool,
    dst: &mut [u8],
) -> bool {
    let plane = |n: usize| &data[n * pitch..][..width];
    if nch == 1 && sb == 4 {
        let mut p = [plane(0), plane(1), plane(2), plane(3)];
        if cfg!(target_endian = "little") {
            p.reverse();
        }
        crate::v4::fast_lz::packed::interleave4_u8_row(p[0], p[1], p[2], p[3], dst);
        return true;
    }
    if nch != 3 || sb != 2 {
        return false;
    }
    let p = [plane(0), plane(1), plane(2), plane(3), plane(4), plane(5)];
    #[cfg(target_arch = "x86_64")]
    let start = if let Some(t) = X64V3Token::summon() {
        rgb_words(t, p, sg, dst);
        width / 16 * 16
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    for x in start..width {
        let get = |i: usize| u16::from_be_bytes([p[i][x], p[i + 3][x]]);
        let (a, b, c) = (get(0), get(1), get(2));
        let [r, g, b] = if sg {
            [b.wrapping_add(a), a, c.wrapping_add(a)]
        } else {
            [a, b, c]
        };
        let row = &mut dst[6 * x..][..6];
        row[..2].copy_from_slice(&r.to_ne_bytes());
        row[2..4].copy_from_slice(&g.to_ne_bytes());
        row[4..].copy_from_slice(&b.to_ne_bytes());
    }
    true
}
