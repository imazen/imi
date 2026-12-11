// Pure-safe (`#![forbid(unsafe_code)]`) AArch64 NEON PivCo decode kernels via `archmage`.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::neon` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman NEON primitives, adapted to strictly disjoint ping-pong slices
// with zero raw pointers.

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, load64};

static MERGE_TAB: [[[u8; 16]; 256]; 2] = merge_tabs();
static NAT_UNPACK_TAB: [[[u8; 16]; 4]; 8] = nat_unpack_tabs();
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

const fn nat_unpack_tabs() -> [[[u8; 16]; 4]; 8] {
    let mut t = [[[0u8; 16]; 4]; 8];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 16 {
            let (b, s) = (k * d / 8, k * d % 8);
            (t[d][k / 8][k % 8 * 2], t[d][k / 8][k % 8 * 2 + 1]) = (b as u8, b as u8 + 1);
            t[d][2][k % 8 * 2] = (s as u8).wrapping_neg();
            t[d][3][k] = (1 << d) - 1;
            k += 1;
        }
        d += 1;
    }
    t
}

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_neon(t: NeonToken, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(neon, import_intrinsics)]
fn exec_op(t: NeonToken, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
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
                merge_neon::<true>(t, out, bm, l, r, 0, op.kr)
            } else {
                merge_neon::<false>(t, out, bm, r, r, op.p, op.kr)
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
            merge_cc_neon(t, out, bm, op.p, op.q);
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
            vert_unpack_neon(t, out, region, ln, op.d, lut);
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
            nat_unpack_neon(t, out, region, op.d, lut);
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

#[attune(neon, import_intrinsics)]
fn ld16_win(_t: NeonToken, s: &[u8; WIN16_LEN], off: usize) -> uint8x16_t {
    let i = off & 0xFFFF;
    let a: &[u8; 16] = s[i..i + 16].try_into().unwrap();
    vld1q_u8(a)
}

#[attune(neon, import_intrinsics)]
fn ld16(_t: NeonToken, s: &[u8], off: usize) -> uint8x16_t {
    vld1q_u8(s[off..off + 16].try_into().unwrap())
}

#[attune(neon, import_intrinsics)]
fn st16(_t: NeonToken, s: &mut [u8], off: usize, v: uint8x16_t) {
    vst1q_u8((&mut s[off..off + 16]).try_into().unwrap(), v);
}

#[attune(neon, import_intrinsics)]
fn merge_idx(_t: NeonToken, m: u64) -> uint8x16_t {
    let t0 = &MERGE_TAB[0][(m & 0xFF) as usize];
    let t1 = &MERGE_TAB[1][((m >> 8) & 0xFF) as usize];
    vsubq_u8(vld1q_u8(t0), vld1q_u8(t1))
}

#[inline(always)]
fn tail_bits(bm: &[u8], off: usize, n: usize) -> u64 {
    let b0 = bm[off];
    let b1 = bm[off + usize::from(n > 8)];
    (u64::from(b0) | (u64::from(b1) << 8)) & ((1u64 << n) - 1)
}

#[attune(neon, import_intrinsics)]
fn merge_neon<const VV: bool>(
    t: NeonToken,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN16_LEN],
    r: &[u8; WIN16_LEN],
    p: u8,
    kr: u32,
) -> bool {
    let pv = vdupq_n_u8(p);
    let v240 = vdupq_n_u8(240);
    let mut j = 0usize;
    let mut nr = 0usize;

    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main64, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main64.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m = u64::from_le_bytes(*b);
        let pc = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(m))))
            .wrapping_mul(0x0101_0101_0101_0101);
        for g in 0..4 {
            let c = usize::from(((pc << 8) >> (16 * g)) as u8);
            let idx = merge_idx(t, m >> (16 * g));
            let nl = j - nr + 16 * g - c;
            let nr_g = nr + c;
            let x = if VV {
                vqtbl1q_u8(ld16_win(t, l, nl), vsubq_u8(v240, idx))
            } else {
                pv
            };
            let v = vqtbx1q_u8(x, ld16_win(t, r, nr_g), idx);
            let dst16: &mut [u8; 16] = (&mut o[16 * g..16 * g + 16]).try_into().unwrap();
            vst1q_u8(dst16, v);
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
        let x = if VV {
            vqtbl1q_u8(ld16_win(t, l, nl), vsubq_u8(v240, idx))
        } else {
            pv
        };
        let v = vqtbx1q_u8(x, ld16_win(t, r, nr), idx);
        vst1q_u8(o, v);
        j += 16;
        nr += m.count_ones() as usize;
    }

    let rem = out_tail.len();
    let mut tail_v = vdupq_n_u8(0);
    if rem != 0 {
        let m = tail_bits(bm_tail, 0, rem);
        let idx = merge_idx(t, m);
        let nl = j - nr;
        let x = if VV {
            vqtbl1q_u8(ld16_win(t, l, nl), vsubq_u8(v240, idx))
        } else {
            pv
        };
        tail_v = vqtbx1q_u8(x, ld16_win(t, r, nr), idx);
        nr += m.count_ones() as usize;
    }
    if nr != kr as usize {
        return false;
    }
    if rem != 0 {
        let mut tmp = [0u8; 16];
        vst1q_u8(&mut tmp, tail_v);
        out_tail.copy_from_slice(&tmp[..rem]);
    }
    true
}

#[attune(neon, import_intrinsics)]
fn merge_cc_neon(_t: NeonToken, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = vdupq_n_u8(p);
    let qv = vdupq_n_u8(q);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let sel = vld1q_u8(&CC_SEL);
    let (out16, out_tail) = out.as_chunks_mut::<16>();
    let (bm_main16, bm_tail) = bm.split_at(out16.len() * 2);
    let (bm2, _) = bm_main16.as_chunks::<2>();
    for (o, b) in out16.iter_mut().zip(bm2) {
        let m = u16::from_le_bytes(*b);
        let x = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(m)), sel);
        vst1q_u8(o, vbslq_u8(vtstq_u8(x, w), qv, pv));
    }
    let rem = out_tail.len();
    if rem != 0 {
        let m = tail_bits(bm_tail, 0, rem) as u16;
        let x = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(m)), sel);
        let v = vbslq_u8(vtstq_u8(x, w), qv, pv);
        let mut tmp = [0u8; 16];
        vst1q_u8(&mut tmp, v);
        out_tail.copy_from_slice(&tmp[..rem]);
    }
}

#[attune(neon, import_intrinsics)]
fn load_luts<const D: usize>(t: NeonToken, lut: &[u8]) -> (uint8x16x4_t, uint8x16x4_t) {
    let lo = uint8x16x4_t(
        ld16(t, lut, 0),
        ld16(t, lut, 16),
        ld16(t, lut, 32),
        ld16(t, lut, 48),
    );
    let hi = if D == 7 {
        uint8x16x4_t(
            ld16(t, lut, 64),
            ld16(t, lut, 80),
            ld16(t, lut, 96),
            ld16(t, lut, 112),
        )
    } else {
        lo
    };
    (lo, hi)
}

#[attune(neon, import_intrinsics)]
fn lut_map<const D: usize>(
    _t: NeonToken,
    x: uint8x16_t,
    lo: uint8x16x4_t,
    hi: uint8x16x4_t,
) -> uint8x16_t {
    match D {
        0..=4 => vqtbl1q_u8(lo.0, x),
        5 => vqtbl2q_u8(uint8x16x2_t(lo.0, lo.1), x),
        6 => vqtbl4q_u8(lo, x),
        _ => vorrq_u8(
            vqtbl4q_u8(hi, vsubq_u8(x, vdupq_n_u8(64))),
            vqtbl4q_u8(lo, x),
        ),
    }
}

macro_rules! low {
    ($a:expr, $m:expr) => {
        vandq_u8($a, $m)
    };
}
macro_rules! mid {
    ($r:literal, $a:expr, $m:expr) => {
        vandq_u8(vshrq_n_u8::<$r>($a), $m)
    };
}
macro_rules! top {
    ($r:literal, $a:expr) => {
        vshrq_n_u8::<$r>($a)
    };
}
macro_rules! cross {
    ($r:literal, $a:expr, $b:expr, $m:expr) => {
        vandq_u8(vsliq_n_u8::<{ 8 - $r }>(vshrq_n_u8::<$r>($a), $b), $m)
    };
}

#[attune(neon, import_intrinsics)]
fn vu_loop<const D: usize>(
    t: NeonToken,
    out: &mut [u8],
    src: &[u8],
    ln: usize,
    lut: &[u8],
    f: impl Fn([uint8x16_t; D]) -> [uint8x16_t; 8],
) {
    let (lo, hi) = load_luts::<D>(t, lut);
    for (ob, sb) in out.chunks_exact_mut(8 * ln).zip(src.chunks_exact(D * ln)) {
        let mut g = 0usize;
        while g < ln {
            let c: [uint8x16_t; D] = core::array::from_fn(|j| ld16(t, sb, g + j * ln));
            let rows = f(c);
            for (s, x) in rows.into_iter().enumerate() {
                st16(t, ob, g + s * ln, lut_map::<D>(t, x, lo, hi));
            }
            g += 16;
        }
    }
}

#[attune(neon, import_intrinsics)]
fn vert_unpack_neon(t: NeonToken, out: &mut [u8], src: &[u8], ln: usize, d: u8, lut: &[u8]) {
    let m = vdupq_n_u8((1u8 << d) - 1);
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

#[attune(neon, import_intrinsics)]
fn nat_unpack_neon(t: NeonToken, out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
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

#[attune(neon, import_intrinsics)]
fn nat_loop<const D: usize>(t: NeonToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = &NAT_UNPACK_TAB[D];
    let g0 = vld1q_u8(&tab[0]);
    let g1 = vld1q_u8(&tab[1]);
    let sh = vreinterpretq_s16_u8(vld1q_u8(&tab[2]));
    let mask = vld1q_u8(&tab[3]);
    let (lo, hi) = load_luts::<D>(t, lut);

    let mut o = 0usize;
    let mut s = 0usize;
    let k_total = out.len();
    let w = if D <= 4 { 8 } else { 16 };

    while k_total - o >= 16 && src.len() - s >= w {
        let v = if D <= 4 {
            let w64 = load64(src, s);
            vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(w64), vcreate_u64(0)))
        } else {
            ld16(t, src, s)
        };
        let a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g0)), sh);
        let b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g1)), sh);
        let x = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        st16(t, out, o, lut_map::<D>(t, vandq_u8(x, mask), lo, hi));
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
            vld1q_u8(&tmp)
        };
        let a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g0)), sh);
        let b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g1)), sh);
        let x = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        let y = lut_map::<D>(t, vandq_u8(x, mask), lo, hi);
        if rem < 16 {
            let mut tmp = [0u8; 16];
            vst1q_u8(&mut tmp, y);
            out[o..k_total].copy_from_slice(&tmp[..rem]);
            return;
        }
        st16(t, out, o, y);
        o += 16;
        s += 2 * D;
    }
}
