// Pure-safe (`#![forbid(unsafe_code)]`) WASM128 PivCo decode kernels via `archmage`.
//
// Mirror of `simd_neon.rs` adapted for `wasm32` `+simd128` (`Wasm128Token`).

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, load64};

static MERGE_TAB: [[[u8; 16]; 256]; 2] = merge_tabs();
static NAT_GATHER: [[[u8; 16]; 2]; 8] = nat_gather_tabs();
static NAT_MUL: [[u16; 8]; 8] = nat_mul_tabs();
const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
const CC_SEL: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];

const fn merge_tabs() -> [[[u8; 16]; 256]; 2] {
    let mut t = [[[0u8; 16]; 256]; 2];
    let mut i = 0;
    while i < 256 {
        let mut pop = 0u8;
        let mut j = 0;
        while j < 8 {
            if (i >> j) & 1 != 0 {
                t[0][i][j] = pop;
                t[1][i][j + 8] = pop.wrapping_neg();
                pop += 1;
            } else {
                let v = pop.wrapping_sub(16).wrapping_sub(j as u8);
                t[0][i][j] = v;
                t[1][i][j + 8] = 8u8.wrapping_sub(v);
            }
            j += 1;
        }
        while j < 16 {
            t[0][i][j] = pop;
            j += 1;
        }
        i += 1;
    }
    t
}

const fn nat_gather_tabs() -> [[[u8; 16]; 2]; 8] {
    let mut t = [[[0u8; 16]; 2]; 8];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 16 {
            let b = k * d / 8;
            t[d][k / 8][(k % 8) * 2] = b as u8;
            t[d][k / 8][(k % 8) * 2 + 1] = (b + 1) as u8;
            k += 1;
        }
        d += 1;
    }
    t
}

/// Per-lane multiplier `1 << (8 - (k * d % 8))` so `(u16_lane * mul) >> 8`
/// shifts right by `s = k * d % 8` in one `i16x8_mul` + odd-byte extract.
const fn nat_mul_tabs() -> [[u16; 8]; 8] {
    let mut t = [[0u16; 8]; 8];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 8 {
            let s = (k * d) % 8;
            t[d][k] = 1u16 << (8 - s);
            k += 1;
        }
        d += 1;
    }
    t
}

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_wasm(t: Wasm128Token, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(wasm128, import_intrinsics)]
fn exec_op(t: Wasm128Token, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
    let (k, d, bm_off, out_off) = (
        op.k as usize,
        usize::from(op.d),
        op.bm as usize,
        op.out as usize,
    );
    match op.kind {
        OP_VV | OP_CV => {
            let vv = op.kind == OP_VV;
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some((src_buf, out_buf)) = select_src_out(bufs, op.src_bank, op.out_bank) else {
                return false;
            };
            let alen = src_buf.len().saturating_sub(ARENA_SLACK);
            let (lo, ro) = (op.l as usize, op.r as usize);
            if (vv && lo + WIN16_LEN > src_buf.len())
                || ro + WIN16_LEN > src_buf.len()
                || (vv && lo + k > alen)
                || ro + k > alen
                || out_off + k > out_buf.len()
            {
                return false;
            }
            let out = &mut out_buf[out_off..out_off + k];
            let r: &[u8; WIN16_LEN] = src_buf[ro..ro + WIN16_LEN].try_into().unwrap();
            if vv {
                let l: &[u8; WIN16_LEN] = src_buf[lo..lo + WIN16_LEN].try_into().unwrap();
                merge_wasm::<true>(t, out, bm, l, r, 0, op.kr)
            } else {
                merge_wasm::<false>(t, out, bm, r, r, op.p, op.kr)
            }
        }
        OP_CC => {
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            merge_cc_wasm(t, out, bm, op.p, op.q);
            true
        }
        OP_V512 | OP_V128 => {
            let ln = if op.kind == OP_V512 { 64 } else { 16 };
            if !(2..=7).contains(&d) || !k.is_multiple_of(8 * ln) {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k * d / 8) else {
                return false;
            };
            let p = usize::from(op.p);
            let need_lut = if d == 7 { 128 } else { 64 };
            let Some(lut) = bufs.r2s.get(p..p + need_lut) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            vert_unpack_wasm(t, out, region, ln, op.d, lut);
            true
        }
        OP_NAT => {
            if !(2..=8).contains(&d) {
                return false;
            }
            let need = (k * d).div_ceil(8);
            if bm_off + need > bufs.input.len() {
                return false;
            }
            let region = &bufs.input[bm_off..];
            let p = usize::from(op.p);
            let need_lut = (1usize << d).max(64);
            let Some(lut) = bufs.r2s.get(p..p + need_lut) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            nat_unpack_wasm(t, out, region, op.d, lut);
            true
        }
        OP_COPY => {
            if d != 8 {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            out.copy_from_slice(region);
            true
        }
        _ => false,
    }
}

const WIN16_LEN: usize = 65536 + 16;

#[attune(wasm128, import_intrinsics)]
fn ld16_win(_t: Wasm128Token, s: &[u8; WIN16_LEN], off: usize) -> v128 {
    let i = off & 0xFFFF;
    let a: &[u8; 16] = s[i..i + 16].try_into().unwrap();
    v128_load(a)
}

#[attune(wasm128, import_intrinsics)]
fn ld16(_t: Wasm128Token, s: &[u8], off: usize) -> v128 {
    v128_load::<[u8; 16]>(s[off..off + 16].try_into().unwrap())
}

#[attune(wasm128, import_intrinsics)]
fn st16(_t: Wasm128Token, s: &mut [u8], off: usize, v: v128) {
    v128_store::<[u8; 16]>((&mut s[off..off + 16]).try_into().unwrap(), v);
}

#[attune(wasm128, import_intrinsics)]
fn merge_idx(_t: Wasm128Token, m: u64) -> v128 {
    let t0 = &MERGE_TAB[0][(m & 0xFF) as usize];
    let t1 = &MERGE_TAB[1][((m >> 8) & 0xFF) as usize];
    i8x16_sub(v128_load(t0), v128_load(t1))
}

#[inline(always)]
fn tail_bits(bm: &[u8], off: usize, n: usize) -> u64 {
    let b0 = bm[off];
    let b1 = bm[off + usize::from(n > 8)];
    (u64::from(b0) | (u64::from(b1) << 8)) & ((1u64 << n) - 1)
}

#[attune(wasm128, import_intrinsics)]
fn merge_wasm<const VV: bool>(
    t: Wasm128Token,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN16_LEN],
    r: &[u8; WIN16_LEN],
    p: u8,
    kr: u32,
) -> bool {
    let pv = u8x16_splat(p);
    let v240 = u8x16_splat(240);
    let s16 = u8x16_splat(16);
    let mut j = 0usize;
    let mut nr = 0usize;

    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main64, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main64.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m = u64::from_le_bytes(*b);
        let pc =
            u64x2_extract_lane::<0>(u8x16_popcnt(u64x2(m, 0))).wrapping_mul(0x0101_0101_0101_0101);
        for g in 0..4 {
            let c = usize::from(((pc << 8) >> (16 * g)) as u8);
            let idx = merge_idx(t, m >> (16 * g));
            let nl = j - nr + 16 * g - c;
            let nr_g = nr + c;
            let rv = u8x16_swizzle(ld16_win(t, r, nr_g), idx);
            let v = if VV {
                let lv = u8x16_swizzle(ld16_win(t, l, nl), i8x16_sub(v240, idx));
                v128_or(lv, rv)
            } else {
                v128_bitselect(rv, pv, u8x16_lt(idx, s16))
            };
            let dst16: &mut [u8; 16] = (&mut o[16 * g..16 * g + 16]).try_into().unwrap();
            v128_store(dst16, v);
        }
        j += 64;
        nr += (pc >> 56) as usize;
    }

    let (out16, out_tail) = out_rest.as_chunks_mut::<16>();
    let (bm_main16, bm_tail) = bm_rest.split_at(out16.len() * 2);
    let (bm2, _) = bm_main16.as_chunks::<2>();
    for (o, b) in out16.iter_mut().zip(bm2) {
        let m = u64::from(u16::from_le_bytes(*b));
        let idx = merge_idx(t, m);
        let nl = j - nr;
        let rv = u8x16_swizzle(ld16_win(t, r, nr), idx);
        let v = if VV {
            let lv = u8x16_swizzle(ld16_win(t, l, nl), i8x16_sub(v240, idx));
            v128_or(lv, rv)
        } else {
            v128_bitselect(rv, pv, u8x16_lt(idx, s16))
        };
        v128_store(o, v);
        j += 16;
        nr += m.count_ones() as usize;
    }

    let rem = out_tail.len();
    let mut tail_v = u8x16_splat(0);
    if rem != 0 {
        let m = tail_bits(bm_tail, 0, rem);
        let idx = merge_idx(t, m);
        let nl = j - nr;
        let rv = u8x16_swizzle(ld16_win(t, r, nr), idx);
        tail_v = if VV {
            let lv = u8x16_swizzle(ld16_win(t, l, nl), i8x16_sub(v240, idx));
            v128_or(lv, rv)
        } else {
            v128_bitselect(rv, pv, u8x16_lt(idx, s16))
        };
        nr += m.count_ones() as usize;
    }
    if nr != kr as usize {
        return false;
    }
    if rem != 0 {
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, tail_v);
        out_tail.copy_from_slice(&tmp[..rem]);
    }
    true
}

#[attune(wasm128, import_intrinsics)]
fn merge_cc_wasm(_t: Wasm128Token, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = u8x16_splat(p);
    let qv = u8x16_splat(q);
    let w = v128_load(&BIT_WEIGHTS);
    let sel = v128_load(&CC_SEL);
    let z = u8x16_splat(0);
    let (out16, out_tail) = out.as_chunks_mut::<16>();
    let (bm_main16, bm_tail) = bm.split_at(out16.len() * 2);
    let (bm2, _) = bm_main16.as_chunks::<2>();
    for (o, b) in out16.iter_mut().zip(bm2) {
        let m = u16::from_le_bytes(*b);
        let x = u8x16_swizzle(u16x8_splat(m), sel);
        let mask = u8x16_ne(v128_and(x, w), z);
        v128_store(o, v128_bitselect(qv, pv, mask));
    }
    let rem = out_tail.len();
    if rem != 0 {
        let m = tail_bits(bm_tail, 0, rem) as u16;
        let x = u8x16_swizzle(u16x8_splat(m), sel);
        let mask = u8x16_ne(v128_and(x, w), z);
        let v = v128_bitselect(qv, pv, mask);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, v);
        out_tail.copy_from_slice(&tmp[..rem]);
    }
}

#[attune(wasm128, import_intrinsics)]
fn load_luts<const D: usize>(t: Wasm128Token, lut: &[u8]) -> ([v128; 4], [v128; 4]) {
    let lo = [
        ld16(t, lut, 0),
        ld16(t, lut, 16),
        ld16(t, lut, 32),
        ld16(t, lut, 48),
    ];
    let hi = if D == 7 {
        [
            ld16(t, lut, 64),
            ld16(t, lut, 80),
            ld16(t, lut, 96),
            ld16(t, lut, 112),
        ]
    } else {
        lo
    };
    (lo, hi)
}

#[attune(wasm128, import_intrinsics)]
fn swizzle64(_t: Wasm128Token, tbl: [v128; 4], x: v128) -> v128 {
    let k0 = u8x16_swizzle(tbl[0], x);
    let k1 = u8x16_swizzle(tbl[1], i8x16_sub(x, u8x16_splat(16)));
    let k2 = u8x16_swizzle(tbl[2], i8x16_sub(x, u8x16_splat(32)));
    let k3 = u8x16_swizzle(tbl[3], i8x16_sub(x, u8x16_splat(48)));
    v128_or(v128_or(k0, k1), v128_or(k2, k3))
}

#[attune(wasm128, import_intrinsics)]
fn lut_map<const D: usize>(t: Wasm128Token, x: v128, lo: [v128; 4], hi: [v128; 4]) -> v128 {
    match D {
        0..=4 => u8x16_swizzle(lo[0], x),
        5 => v128_or(
            u8x16_swizzle(lo[0], x),
            u8x16_swizzle(lo[1], i8x16_sub(x, u8x16_splat(16))),
        ),
        6 => swizzle64(t, lo, x),
        _ => v128_or(
            swizzle64(t, lo, x),
            swizzle64(t, hi, i8x16_sub(x, u8x16_splat(64))),
        ),
    }
}

macro_rules! low {
    ($a:expr, $m:expr) => {
        v128_and($a, $m)
    };
}
macro_rules! mid {
    ($r:literal, $a:expr, $m:expr) => {
        v128_and(u8x16_shr($a, $r), $m)
    };
}
macro_rules! top {
    ($r:literal, $a:expr) => {
        u8x16_shr($a, $r)
    };
}
macro_rules! cross {
    ($r:literal, $a:expr, $b:expr, $m:expr) => {
        v128_and(v128_or(u8x16_shr($a, $r), i8x16_shl($b, 8 - $r)), $m)
    };
}

#[attune(wasm128, import_intrinsics)]
fn vu_loop<const D: usize>(
    t: Wasm128Token,
    out: &mut [u8],
    src: &[u8],
    ln: usize,
    lut: &[u8],
    f: impl Fn([v128; D]) -> [v128; 8],
) {
    let (lo, hi) = load_luts::<D>(t, lut);
    for (ob, sb) in out.chunks_exact_mut(8 * ln).zip(src.chunks_exact(D * ln)) {
        let mut g = 0usize;
        while g < ln {
            let c: [v128; D] = core::array::from_fn(|j| ld16(t, sb, g + j * ln));
            let rows = f(c);
            for (s, x) in rows.into_iter().enumerate() {
                st16(t, ob, g + s * ln, lut_map::<D>(t, x, lo, hi));
            }
            g += 16;
        }
    }
}

#[attune(wasm128, import_intrinsics)]
fn vert_unpack_wasm(t: Wasm128Token, out: &mut [u8], src: &[u8], ln: usize, d: u8, lut: &[u8]) {
    let m = u8x16_splat((1u8 << d) - 1);
    match d {
        2 => vu_loop::<2>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                mid!(2, c[0], m),
                mid!(4, c[0], m),
                top!(6, c[0]),
                low!(c[1], m),
                mid!(2, c[1], m),
                mid!(4, c[1], m),
                top!(6, c[1]),
            ]
        }),
        3 => vu_loop::<3>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                mid!(3, c[0], m),
                cross!(6, c[0], c[1], m),
                mid!(1, c[1], m),
                mid!(4, c[1], m),
                cross!(7, c[1], c[2], m),
                mid!(2, c[2], m),
                top!(5, c[2]),
            ]
        }),
        4 => vu_loop::<4>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                top!(4, c[0]),
                low!(c[1], m),
                top!(4, c[1]),
                low!(c[2], m),
                top!(4, c[2]),
                low!(c[3], m),
                top!(4, c[3]),
            ]
        }),
        5 => vu_loop::<5>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                cross!(5, c[0], c[1], m),
                mid!(2, c[1], m),
                cross!(7, c[1], c[2], m),
                cross!(4, c[2], c[3], m),
                mid!(1, c[3], m),
                cross!(6, c[3], c[4], m),
                top!(3, c[4]),
            ]
        }),
        6 => vu_loop::<6>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                cross!(6, c[0], c[1], m),
                cross!(4, c[1], c[2], m),
                top!(2, c[2]),
                low!(c[3], m),
                cross!(6, c[3], c[4], m),
                cross!(4, c[4], c[5], m),
                top!(2, c[5]),
            ]
        }),
        _ => vu_loop::<7>(t, out, src, ln, lut, |c| {
            [
                low!(c[0], m),
                cross!(7, c[0], c[1], m),
                cross!(6, c[1], c[2], m),
                cross!(5, c[2], c[3], m),
                cross!(4, c[3], c[4], m),
                cross!(3, c[4], c[5], m),
                cross!(2, c[5], c[6], m),
                top!(1, c[6]),
            ]
        }),
    }
}

#[attune(wasm128, import_intrinsics)]
fn nat_unpack_wasm(t: Wasm128Token, out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
    match d {
        2 => nat_loop::<2>(t, out, src, lut),
        3 => nat_loop::<3>(t, out, src, lut),
        4 => nat_loop::<4>(t, out, src, lut),
        5 => nat_loop::<5>(t, out, src, lut),
        6 => nat_loop::<6>(t, out, src, lut),
        7 => nat_loop::<7>(t, out, src, lut),
        _ => {
            for (o, &c) in out.iter_mut().zip(src) {
                *o = lut[usize::from(c)];
            }
        }
    }
}

#[attune(wasm128, import_intrinsics)]
fn nat_loop<const D: usize>(t: Wasm128Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let g0 = v128_load(&NAT_GATHER[D][0]);
    let g1 = v128_load(&NAT_GATHER[D][1]);
    let mul = v128_load(bytemuck::cast_ref::<[u16; 8], [u8; 16]>(&NAT_MUL[D]));
    let mask = u8x16_splat((1u8 << D) - 1);
    let (lo, hi) = load_luts::<D>(t, lut);

    let mut o = 0usize;
    let mut s = 0usize;
    let k_total = out.len();
    let w = if D <= 4 { 8 } else { 16 };

    while k_total - o >= 16 && src.len() - s >= w {
        let v = if D <= 4 {
            u64x2(load64(src, s), 0)
        } else {
            ld16(t, src, s)
        };
        let a = i16x8_mul(u8x16_swizzle(v, g0), mul);
        let b = i16x8_mul(u8x16_swizzle(v, g1), mul);
        let x = u8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
        st16(t, out, o, lut_map::<D>(t, v128_and(x, mask), lo, hi));
        o += 16;
        s += 2 * D;
    }

    while o < k_total {
        let rem = k_total - o;
        let need = (rem.min(16) * D).div_ceil(8);
        let v = if src.len() - s >= 16 {
            ld16(t, src, s)
        } else {
            let mut tmp = [0u8; 16];
            tmp[..need].copy_from_slice(&src[s..s + need]);
            v128_load(&tmp)
        };
        let a = i16x8_mul(u8x16_swizzle(v, g0), mul);
        let b = i16x8_mul(u8x16_swizzle(v, g1), mul);
        let x = u8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
        let y = lut_map::<D>(t, v128_and(x, mask), lo, hi);
        if rem < 16 {
            let mut tmp = [0u8; 16];
            v128_store(&mut tmp, y);
            out[o..k_total].copy_from_slice(&tmp[..rem]);
            return;
        }
        st16(t, out, o, y);
        o += 16;
        s += 2 * D;
    }
}
