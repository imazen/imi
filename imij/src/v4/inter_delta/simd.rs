//! Safe multi-ISA SIMD kernels for V4 inter-frame temporal-delta transforms.
//!
//! Uses `#![forbid(unsafe_code)]`, `#![no_std]`-compatible intrinsics via
//! `#[attune(import_intrinsics)]` + `attuned!`.

use archmage::prelude::*;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use crate::recon::RGB8_SHUF;

// =============================================================================
// Safe Multi-ISA SIMD Kernels (#![forbid(unsafe_code)], #[attune] + attuned!)
// =============================================================================

#[cfg(feature = "avx512")]
#[attune(import_intrinsics)]
fn add_inplace_v4_t(_t: X64V4Token, dst: &mut [u8], delta: &[u8]) {
    let (d64, dt) = dst.as_chunks_mut::<64>();
    let (s64, st) = delta.as_chunks::<64>();
    for (d, s) in d64.iter_mut().zip(s64) {
        let v = _mm512_add_epi8(_mm512_loadu_si512(d), _mm512_loadu_si512(s));
        _mm512_storeu_si512(d, v);
    }
    let (d32, dt) = dt.as_chunks_mut::<32>();
    let (s32, st) = st.as_chunks::<32>();
    for (d, s) in d32.iter_mut().zip(s32) {
        let v = _mm256_add_epi8(_mm256_loadu_si256(d), _mm256_loadu_si256(s));
        _mm256_storeu_si256(d, v);
    }
    let (d16, dt) = dt.as_chunks_mut::<16>();
    let (s16, st) = st.as_chunks::<16>();
    for (d, s) in d16.iter_mut().zip(s16) {
        let v = _mm_add_epi8(_mm_loadu_si128(d), _mm_loadu_si128(s));
        _mm_storeu_si128(d, v);
    }
    for (d, &s) in dt.iter_mut().zip(st) {
        *d = d.wrapping_add(s);
    }
}

#[attune(import_intrinsics)]
fn add_inplace_v3_t(_t: X64V3Token, dst: &mut [u8], delta: &[u8]) {
    let (d32, dt) = dst.as_chunks_mut::<32>();
    let (s32, st) = delta.as_chunks::<32>();
    for (d, s) in d32.iter_mut().zip(s32) {
        let v = _mm256_add_epi8(_mm256_loadu_si256(d), _mm256_loadu_si256(s));
        _mm256_storeu_si256(d, v);
    }
    let (d16, dt) = dt.as_chunks_mut::<16>();
    let (s16, st) = st.as_chunks::<16>();
    for (d, s) in d16.iter_mut().zip(s16) {
        let v = _mm_add_epi8(_mm_loadu_si128(d), _mm_loadu_si128(s));
        _mm_storeu_si128(d, v);
    }
    for (d, &s) in dt.iter_mut().zip(st) {
        *d = d.wrapping_add(s);
    }
}

#[attune(import_intrinsics)]
fn add_inplace_neon_t(_t: NeonToken, dst: &mut [u8], delta: &[u8]) {
    let (d16, dt) = dst.as_chunks_mut::<16>();
    let (s16, st) = delta.as_chunks::<16>();
    for (d, s) in d16.iter_mut().zip(s16) {
        vst1q_u8(d, vaddq_u8(vld1q_u8(d), vld1q_u8(s)));
    }
    let (d8, dt) = dt.as_chunks_mut::<8>();
    let (s8, st) = st.as_chunks::<8>();
    for (d, s) in d8.iter_mut().zip(s8) {
        vst1_u8(d, vadd_u8(vld1_u8(d), vld1_u8(s)));
    }
    for (d, &s) in dt.iter_mut().zip(st) {
        *d = d.wrapping_add(s);
    }
}

#[attune(import_intrinsics)]
fn add_inplace_wasm128_t(_t: Wasm128Token, dst: &mut [u8], delta: &[u8]) {
    let (d16, dt) = dst.as_chunks_mut::<16>();
    let (s16, st) = delta.as_chunks::<16>();
    for (d, s) in d16.iter_mut().zip(s16) {
        v128_store(d, i8x16_add(v128_load(d), v128_load(s)));
    }
    for (d, &s) in dt.iter_mut().zip(st) {
        *d = d.wrapping_add(s);
    }
}

fn add_inplace_scalar_t(_t: ScalarToken, dst: &mut [u8], delta: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(delta) {
        *d = d.wrapping_add(s);
    }
}

#[inline]
pub(crate) fn add_inplace(dst: &mut [u8], delta: &[u8]) {
    attuned!(
        add_inplace(dst, delta),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[cfg(all(feature = "encode", feature = "avx512"))]
#[attune(import_intrinsics)]
fn sub_into_v4_t(_t: X64V4Token, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let (c64, ct) = cur.as_chunks::<64>();
    let (p64, pt) = prev.as_chunks::<64>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((c, p), d) in c64.iter().zip(p64).zip(d64) {
        let v = _mm512_sub_epi8(_mm512_loadu_si512(c), _mm512_loadu_si512(p));
        _mm512_storeu_si512(d, v);
    }
    let (c32, ct) = ct.as_chunks::<32>();
    let (p32, pt) = pt.as_chunks::<32>();
    let (d32, dt) = dt.as_chunks_mut::<32>();
    for ((c, p), d) in c32.iter().zip(p32).zip(d32) {
        let v = _mm256_sub_epi8(_mm256_loadu_si256(c), _mm256_loadu_si256(p));
        _mm256_storeu_si256(d, v);
    }
    let (c16, ct) = ct.as_chunks::<16>();
    let (p16, pt) = pt.as_chunks::<16>();
    let (d16, dt) = dt.as_chunks_mut::<16>();
    for ((c, p), d) in c16.iter().zip(p16).zip(d16) {
        let v = _mm_sub_epi8(_mm_loadu_si128(c), _mm_loadu_si128(p));
        _mm_storeu_si128(d, v);
    }
    for ((&c, &p), d) in ct.iter().zip(pt).zip(dt) {
        *d = c.wrapping_sub(p);
    }
}

#[cfg(feature = "encode")]
#[attune(import_intrinsics)]
fn sub_into_v3_t(_t: X64V3Token, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let (c32, ct) = cur.as_chunks::<32>();
    let (p32, pt) = prev.as_chunks::<32>();
    let (d32, dt) = dst.as_chunks_mut::<32>();
    for ((c, p), d) in c32.iter().zip(p32).zip(d32) {
        let v = _mm256_sub_epi8(_mm256_loadu_si256(c), _mm256_loadu_si256(p));
        _mm256_storeu_si256(d, v);
    }
    let (c16, ct) = ct.as_chunks::<16>();
    let (p16, pt) = pt.as_chunks::<16>();
    let (d16, dt) = dt.as_chunks_mut::<16>();
    for ((c, p), d) in c16.iter().zip(p16).zip(d16) {
        let v = _mm_sub_epi8(_mm_loadu_si128(c), _mm_loadu_si128(p));
        _mm_storeu_si128(d, v);
    }
    for ((&c, &p), d) in ct.iter().zip(pt).zip(dt) {
        *d = c.wrapping_sub(p);
    }
}

#[cfg(feature = "encode")]
#[attune(import_intrinsics)]
fn sub_into_neon_t(_t: NeonToken, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let (c16, ct) = cur.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    let (d16, dt) = dst.as_chunks_mut::<16>();
    for ((c, p), d) in c16.iter().zip(p16).zip(d16) {
        vst1q_u8(d, vsubq_u8(vld1q_u8(c), vld1q_u8(p)));
    }
    let (c8, ct) = ct.as_chunks::<8>();
    let (p8, pt) = pt.as_chunks::<8>();
    let (d8, dt) = dt.as_chunks_mut::<8>();
    for ((c, p), d) in c8.iter().zip(p8).zip(d8) {
        vst1_u8(d, vsub_u8(vld1_u8(c), vld1_u8(p)));
    }
    for ((&c, &p), d) in ct.iter().zip(pt).zip(dt) {
        *d = c.wrapping_sub(p);
    }
}

#[cfg(feature = "encode")]
#[attune(import_intrinsics)]
fn sub_into_wasm128_t(_t: Wasm128Token, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let (c16, ct) = cur.as_chunks::<16>();
    let (p16, pt) = prev.as_chunks::<16>();
    let (d16, dt) = dst.as_chunks_mut::<16>();
    for ((c, p), d) in c16.iter().zip(p16).zip(d16) {
        v128_store(d, i8x16_sub(v128_load(c), v128_load(p)));
    }
    for ((&c, &p), d) in ct.iter().zip(pt).zip(dt) {
        *d = c.wrapping_sub(p);
    }
}

#[cfg(feature = "encode")]
fn sub_into_scalar_t(_t: ScalarToken, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    for ((&c, &p), d) in cur.iter().zip(prev).zip(dst) {
        *d = c.wrapping_sub(p);
    }
}

#[cfg(feature = "encode")]
#[inline]
pub(super) fn sub_into(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    attuned!(
        sub_into(cur, prev, dst),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

// --- RGB8 planar SubGreen temporal add ---

#[cfg(feature = "avx512")]
#[attune(import_intrinsics)]
fn sg_planar_add_rgb8_v4_t(_t: X64V4Token, dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8]) {
    let t00 = _mm_loadu_si128(&RGB8_SHUF[0][0]);
    let t01 = _mm_loadu_si128(&RGB8_SHUF[0][1]);
    let t02 = _mm_loadu_si128(&RGB8_SHUF[0][2]);
    let t10 = _mm_loadu_si128(&RGB8_SHUF[1][0]);
    let t11 = _mm_loadu_si128(&RGB8_SHUF[1][1]);
    let t12 = _mm_loadu_si128(&RGB8_SHUF[1][2]);
    let t20 = _mm_loadu_si128(&RGB8_SHUF[2][0]);
    let t21 = _mm_loadu_si128(&RGB8_SHUF[2][1]);
    let t22 = _mm_loadu_si128(&RGB8_SHUF[2][2]);

    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((g, dr), db), out) in g16.iter().zip(dr16).zip(db16).zip(d48) {
        let gv = _mm_loadu_si128(g);
        let rv = _mm_add_epi8(_mm_loadu_si128(dr), gv);
        let bv = _mm_add_epi8(_mm_loadu_si128(db), gv);
        let (o0, rest) = out.split_at_mut(16);
        let (o1, o2) = rest.split_at_mut(16);
        let o0: &mut [u8; 16] = o0.try_into().unwrap();
        let o1: &mut [u8; 16] = o1.try_into().unwrap();
        let o2: &mut [u8; 16] = o2.try_into().unwrap();
        let v0 = _mm_ternarylogic_epi32::<0xfe>(
            _mm_shuffle_epi8(rv, t00),
            _mm_shuffle_epi8(gv, t01),
            _mm_shuffle_epi8(bv, t02),
        );
        let v1 = _mm_ternarylogic_epi32::<0xfe>(
            _mm_shuffle_epi8(rv, t10),
            _mm_shuffle_epi8(gv, t11),
            _mm_shuffle_epi8(bv, t12),
        );
        let v2 = _mm_ternarylogic_epi32::<0xfe>(
            _mm_shuffle_epi8(rv, t20),
            _mm_shuffle_epi8(gv, t21),
            _mm_shuffle_epi8(bv, t22),
        );
        _mm_storeu_si128(o0, _mm_add_epi8(_mm_loadu_si128(o0), v0));
        _mm_storeu_si128(o1, _mm_add_epi8(_mm_loadu_si128(o1), v1));
        _mm_storeu_si128(o2, _mm_add_epi8(_mm_loadu_si128(o2), v2));
    }
    for (((&g, &dr), &db), px) in gt.iter().zip(drt).zip(dbt).zip(dt.as_chunks_mut::<3>().0) {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgb8_v3_t(_t: X64V3Token, dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8]) {
    let t00 = _mm_loadu_si128(&RGB8_SHUF[0][0]);
    let t01 = _mm_loadu_si128(&RGB8_SHUF[0][1]);
    let t02 = _mm_loadu_si128(&RGB8_SHUF[0][2]);
    let t10 = _mm_loadu_si128(&RGB8_SHUF[1][0]);
    let t11 = _mm_loadu_si128(&RGB8_SHUF[1][1]);
    let t12 = _mm_loadu_si128(&RGB8_SHUF[1][2]);
    let t20 = _mm_loadu_si128(&RGB8_SHUF[2][0]);
    let t21 = _mm_loadu_si128(&RGB8_SHUF[2][1]);
    let t22 = _mm_loadu_si128(&RGB8_SHUF[2][2]);

    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((g, dr), db), out) in g16.iter().zip(dr16).zip(db16).zip(d48) {
        let gv = _mm_loadu_si128(g);
        let rv = _mm_add_epi8(_mm_loadu_si128(dr), gv);
        let bv = _mm_add_epi8(_mm_loadu_si128(db), gv);
        let (o0, rest) = out.split_at_mut(16);
        let (o1, o2) = rest.split_at_mut(16);
        let o0: &mut [u8; 16] = o0.try_into().unwrap();
        let o1: &mut [u8; 16] = o1.try_into().unwrap();
        let o2: &mut [u8; 16] = o2.try_into().unwrap();
        let v0 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(rv, t00), _mm_shuffle_epi8(gv, t01)),
            _mm_shuffle_epi8(bv, t02),
        );
        let v1 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(rv, t10), _mm_shuffle_epi8(gv, t11)),
            _mm_shuffle_epi8(bv, t12),
        );
        let v2 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(rv, t20), _mm_shuffle_epi8(gv, t21)),
            _mm_shuffle_epi8(bv, t22),
        );
        _mm_storeu_si128(o0, _mm_add_epi8(_mm_loadu_si128(o0), v0));
        _mm_storeu_si128(o1, _mm_add_epi8(_mm_loadu_si128(o1), v1));
        _mm_storeu_si128(o2, _mm_add_epi8(_mm_loadu_si128(o2), v2));
    }
    for (((&g, &dr), &db), px) in gt.iter().zip(drt).zip(dbt).zip(dt.as_chunks_mut::<3>().0) {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgb8_neon_t(_t: NeonToken, dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8]) {
    let t00 = vld1q_u8(&RGB8_SHUF[0][0].map(i8::cast_unsigned));
    let t01 = vld1q_u8(&RGB8_SHUF[0][1].map(i8::cast_unsigned));
    let t02 = vld1q_u8(&RGB8_SHUF[0][2].map(i8::cast_unsigned));
    let t10 = vld1q_u8(&RGB8_SHUF[1][0].map(i8::cast_unsigned));
    let t11 = vld1q_u8(&RGB8_SHUF[1][1].map(i8::cast_unsigned));
    let t12 = vld1q_u8(&RGB8_SHUF[1][2].map(i8::cast_unsigned));
    let t20 = vld1q_u8(&RGB8_SHUF[2][0].map(i8::cast_unsigned));
    let t21 = vld1q_u8(&RGB8_SHUF[2][1].map(i8::cast_unsigned));
    let t22 = vld1q_u8(&RGB8_SHUF[2][2].map(i8::cast_unsigned));

    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((g, dr), db), out) in g16.iter().zip(dr16).zip(db16).zip(d48) {
        let gv = vld1q_u8(g);
        let rv = vaddq_u8(vld1q_u8(dr), gv);
        let bv = vaddq_u8(vld1q_u8(db), gv);
        let (o0, rest) = out.split_at_mut(16);
        let (o1, o2) = rest.split_at_mut(16);
        let o0: &mut [u8; 16] = o0.try_into().unwrap();
        let o1: &mut [u8; 16] = o1.try_into().unwrap();
        let o2: &mut [u8; 16] = o2.try_into().unwrap();
        let v0 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, t00), vqtbl1q_u8(gv, t01)),
            vqtbl1q_u8(bv, t02),
        );
        let v1 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, t10), vqtbl1q_u8(gv, t11)),
            vqtbl1q_u8(bv, t12),
        );
        let v2 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, t20), vqtbl1q_u8(gv, t21)),
            vqtbl1q_u8(bv, t22),
        );
        vst1q_u8(o0, vaddq_u8(vld1q_u8(o0), v0));
        vst1q_u8(o1, vaddq_u8(vld1q_u8(o1), v1));
        vst1q_u8(o2, vaddq_u8(vld1q_u8(o2), v2));
    }
    for (((&g, &dr), &db), px) in gt.iter().zip(drt).zip(dbt).zip(dt.as_chunks_mut::<3>().0) {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgb8_wasm128_t(
    _t: Wasm128Token,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
) {
    let t00 = v128_load(&RGB8_SHUF[0][0].map(i8::cast_unsigned));
    let t01 = v128_load(&RGB8_SHUF[0][1].map(i8::cast_unsigned));
    let t02 = v128_load(&RGB8_SHUF[0][2].map(i8::cast_unsigned));
    let t10 = v128_load(&RGB8_SHUF[1][0].map(i8::cast_unsigned));
    let t11 = v128_load(&RGB8_SHUF[1][1].map(i8::cast_unsigned));
    let t12 = v128_load(&RGB8_SHUF[1][2].map(i8::cast_unsigned));
    let t20 = v128_load(&RGB8_SHUF[2][0].map(i8::cast_unsigned));
    let t21 = v128_load(&RGB8_SHUF[2][1].map(i8::cast_unsigned));
    let t22 = v128_load(&RGB8_SHUF[2][2].map(i8::cast_unsigned));

    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (d48, dt) = dst.as_chunks_mut::<48>();
    for (((g, dr), db), out) in g16.iter().zip(dr16).zip(db16).zip(d48) {
        let gv = v128_load(g);
        let rv = i8x16_add(v128_load(dr), gv);
        let bv = i8x16_add(v128_load(db), gv);
        let (o0, rest) = out.split_at_mut(16);
        let (o1, o2) = rest.split_at_mut(16);
        let o0: &mut [u8; 16] = o0.try_into().unwrap();
        let o1: &mut [u8; 16] = o1.try_into().unwrap();
        let o2: &mut [u8; 16] = o2.try_into().unwrap();
        let v0 = v128_or(
            v128_or(i8x16_swizzle(rv, t00), i8x16_swizzle(gv, t01)),
            i8x16_swizzle(bv, t02),
        );
        let v1 = v128_or(
            v128_or(i8x16_swizzle(rv, t10), i8x16_swizzle(gv, t11)),
            i8x16_swizzle(bv, t12),
        );
        let v2 = v128_or(
            v128_or(i8x16_swizzle(rv, t20), i8x16_swizzle(gv, t21)),
            i8x16_swizzle(bv, t22),
        );
        v128_store(o0, i8x16_add(v128_load(o0), v0));
        v128_store(o1, i8x16_add(v128_load(o1), v1));
        v128_store(o2, i8x16_add(v128_load(o2), v2));
    }
    for (((&g, &dr), &db), px) in gt.iter().zip(drt).zip(dbt).zip(dt.as_chunks_mut::<3>().0) {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
    }
}

fn sg_planar_add_rgb8_scalar_t(_t: ScalarToken, dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8]) {
    for (((&g, &dr), &db), px) in pg.iter().zip(pdr).zip(pdb).zip(dst.as_chunks_mut::<3>().0) {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
    }
}

#[inline]
pub(super) fn sg_planar_add_rgb8(dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8]) {
    attuned!(
        sg_planar_add_rgb8(dst, pg, pdr, pdb),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

// --- RGBA8 planar SubGreen temporal add ---

#[cfg(feature = "avx512")]
#[attune(import_intrinsics)]
fn sg_planar_add_rgba8_v4_t(
    _t: X64V4Token,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
    pa: &[u8],
) {
    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (a16, at) = pa.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((((g, dr), db), a), out) in g16.iter().zip(dr16).zip(db16).zip(a16).zip(d64) {
        let gv = _mm_loadu_si128(g);
        let rv = _mm_add_epi8(_mm_loadu_si128(dr), gv);
        let bv = _mm_add_epi8(_mm_loadu_si128(db), gv);
        let av = _mm_loadu_si128(a);
        let rg_lo = _mm_unpacklo_epi8(rv, gv);
        let rg_hi = _mm_unpackhi_epi8(rv, gv);
        let ba_lo = _mm_unpacklo_epi8(bv, av);
        let ba_hi = _mm_unpackhi_epi8(bv, av);
        let p0 = _mm_unpacklo_epi16(rg_lo, ba_lo);
        let p1 = _mm_unpackhi_epi16(rg_lo, ba_lo);
        let p2 = _mm_unpacklo_epi16(rg_hi, ba_hi);
        let p3 = _mm_unpackhi_epi16(rg_hi, ba_hi);
        let (c0, r1) = out.split_at_mut(16);
        let (c1, r2) = r1.split_at_mut(16);
        let (c2, c3) = r2.split_at_mut(16);
        let c0: &mut [u8; 16] = c0.try_into().unwrap();
        let c1: &mut [u8; 16] = c1.try_into().unwrap();
        let c2: &mut [u8; 16] = c2.try_into().unwrap();
        let c3: &mut [u8; 16] = c3.try_into().unwrap();
        _mm_storeu_si128(c0, _mm_add_epi8(_mm_loadu_si128(c0), p0));
        _mm_storeu_si128(c1, _mm_add_epi8(_mm_loadu_si128(c1), p1));
        _mm_storeu_si128(c2, _mm_add_epi8(_mm_loadu_si128(c2), p2));
        _mm_storeu_si128(c3, _mm_add_epi8(_mm_loadu_si128(c3), p3));
    }
    for ((((&g, &dr), &db), &a), px) in gt
        .iter()
        .zip(drt)
        .zip(dbt)
        .zip(at)
        .zip(dt.as_chunks_mut::<4>().0)
    {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
        px[3] = px[3].wrapping_add(a);
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgba8_v3_t(
    _t: X64V3Token,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
    pa: &[u8],
) {
    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (a16, at) = pa.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((((g, dr), db), a), out) in g16.iter().zip(dr16).zip(db16).zip(a16).zip(d64) {
        let gv = _mm_loadu_si128(g);
        let rv = _mm_add_epi8(_mm_loadu_si128(dr), gv);
        let bv = _mm_add_epi8(_mm_loadu_si128(db), gv);
        let av = _mm_loadu_si128(a);
        let rg_lo = _mm_unpacklo_epi8(rv, gv);
        let rg_hi = _mm_unpackhi_epi8(rv, gv);
        let ba_lo = _mm_unpacklo_epi8(bv, av);
        let ba_hi = _mm_unpackhi_epi8(bv, av);
        let p0 = _mm_unpacklo_epi16(rg_lo, ba_lo);
        let p1 = _mm_unpackhi_epi16(rg_lo, ba_lo);
        let p2 = _mm_unpacklo_epi16(rg_hi, ba_hi);
        let p3 = _mm_unpackhi_epi16(rg_hi, ba_hi);
        let (c0, r1) = out.split_at_mut(16);
        let (c1, r2) = r1.split_at_mut(16);
        let (c2, c3) = r2.split_at_mut(16);
        let c0: &mut [u8; 16] = c0.try_into().unwrap();
        let c1: &mut [u8; 16] = c1.try_into().unwrap();
        let c2: &mut [u8; 16] = c2.try_into().unwrap();
        let c3: &mut [u8; 16] = c3.try_into().unwrap();
        _mm_storeu_si128(c0, _mm_add_epi8(_mm_loadu_si128(c0), p0));
        _mm_storeu_si128(c1, _mm_add_epi8(_mm_loadu_si128(c1), p1));
        _mm_storeu_si128(c2, _mm_add_epi8(_mm_loadu_si128(c2), p2));
        _mm_storeu_si128(c3, _mm_add_epi8(_mm_loadu_si128(c3), p3));
    }
    for ((((&g, &dr), &db), &a), px) in gt
        .iter()
        .zip(drt)
        .zip(dbt)
        .zip(at)
        .zip(dt.as_chunks_mut::<4>().0)
    {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
        px[3] = px[3].wrapping_add(a);
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgba8_neon_t(
    _t: NeonToken,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
    pa: &[u8],
) {
    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (a16, at) = pa.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((((g, dr), db), a), out) in g16.iter().zip(dr16).zip(db16).zip(a16).zip(d64) {
        let gv = vld1q_u8(g);
        let rv = vaddq_u8(vld1q_u8(dr), gv);
        let bv = vaddq_u8(vld1q_u8(db), gv);
        let av = vld1q_u8(a);
        let rg_lo = vreinterpretq_u16_u8(vzip1q_u8(rv, gv));
        let rg_hi = vreinterpretq_u16_u8(vzip2q_u8(rv, gv));
        let ba_lo = vreinterpretq_u16_u8(vzip1q_u8(bv, av));
        let ba_hi = vreinterpretq_u16_u8(vzip2q_u8(bv, av));
        let p0 = vreinterpretq_u8_u16(vzip1q_u16(rg_lo, ba_lo));
        let p1 = vreinterpretq_u8_u16(vzip2q_u16(rg_lo, ba_lo));
        let p2 = vreinterpretq_u8_u16(vzip1q_u16(rg_hi, ba_hi));
        let p3 = vreinterpretq_u8_u16(vzip2q_u16(rg_hi, ba_hi));
        let (c0, r1) = out.split_at_mut(16);
        let (c1, r2) = r1.split_at_mut(16);
        let (c2, c3) = r2.split_at_mut(16);
        let c0: &mut [u8; 16] = c0.try_into().unwrap();
        let c1: &mut [u8; 16] = c1.try_into().unwrap();
        let c2: &mut [u8; 16] = c2.try_into().unwrap();
        let c3: &mut [u8; 16] = c3.try_into().unwrap();
        vst1q_u8(c0, vaddq_u8(vld1q_u8(c0), p0));
        vst1q_u8(c1, vaddq_u8(vld1q_u8(c1), p1));
        vst1q_u8(c2, vaddq_u8(vld1q_u8(c2), p2));
        vst1q_u8(c3, vaddq_u8(vld1q_u8(c3), p3));
    }
    for ((((&g, &dr), &db), &a), px) in gt
        .iter()
        .zip(drt)
        .zip(dbt)
        .zip(at)
        .zip(dt.as_chunks_mut::<4>().0)
    {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
        px[3] = px[3].wrapping_add(a);
    }
}

#[attune(import_intrinsics)]
fn sg_planar_add_rgba8_wasm128_t(
    _t: Wasm128Token,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
    pa: &[u8],
) {
    let (g16, gt) = pg.as_chunks::<16>();
    let (dr16, drt) = pdr.as_chunks::<16>();
    let (db16, dbt) = pdb.as_chunks::<16>();
    let (a16, at) = pa.as_chunks::<16>();
    let (d64, dt) = dst.as_chunks_mut::<64>();
    for ((((g, dr), db), a), out) in g16.iter().zip(dr16).zip(db16).zip(a16).zip(d64) {
        let gv = v128_load(g);
        let rv = i8x16_add(v128_load(dr), gv);
        let bv = i8x16_add(v128_load(db), gv);
        let av = v128_load(a);
        let rg_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(rv, gv);
        let rg_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(rv, gv);
        let ba_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(bv, av);
        let ba_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(bv, av);
        let p0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg_lo, ba_lo);
        let p1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg_lo, ba_lo);
        let p2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg_hi, ba_hi);
        let p3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg_hi, ba_hi);
        let (c0, r1) = out.split_at_mut(16);
        let (c1, r2) = r1.split_at_mut(16);
        let (c2, c3) = r2.split_at_mut(16);
        let c0: &mut [u8; 16] = c0.try_into().unwrap();
        let c1: &mut [u8; 16] = c1.try_into().unwrap();
        let c2: &mut [u8; 16] = c2.try_into().unwrap();
        let c3: &mut [u8; 16] = c3.try_into().unwrap();
        v128_store(c0, i8x16_add(v128_load(c0), p0));
        v128_store(c1, i8x16_add(v128_load(c1), p1));
        v128_store(c2, i8x16_add(v128_load(c2), p2));
        v128_store(c3, i8x16_add(v128_load(c3), p3));
    }
    for ((((&g, &dr), &db), &a), px) in gt
        .iter()
        .zip(drt)
        .zip(dbt)
        .zip(at)
        .zip(dt.as_chunks_mut::<4>().0)
    {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
        px[3] = px[3].wrapping_add(a);
    }
}

fn sg_planar_add_rgba8_scalar_t(
    _t: ScalarToken,
    dst: &mut [u8],
    pg: &[u8],
    pdr: &[u8],
    pdb: &[u8],
    pa: &[u8],
) {
    for ((((&g, &dr), &db), &a), px) in pg
        .iter()
        .zip(pdr)
        .zip(pdb)
        .zip(pa)
        .zip(dst.as_chunks_mut::<4>().0)
    {
        px[0] = px[0].wrapping_add(dr.wrapping_add(g));
        px[1] = px[1].wrapping_add(g);
        px[2] = px[2].wrapping_add(db.wrapping_add(g));
        px[3] = px[3].wrapping_add(a);
    }
}

#[inline]
pub(super) fn sg_planar_add_rgba8(dst: &mut [u8], pg: &[u8], pdr: &[u8], pdb: &[u8], pa: &[u8]) {
    attuned!(
        sg_planar_add_rgba8(dst, pg, pdr, pdb, pa),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}
