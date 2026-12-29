//! Native 512-bit AVX-512 (`zmm`, 16 `f32` lanes) adaptive superblock and
//! paired-8×8 reconstruction kernel for [`super::recon_run`].
//!
//! Bit-identical to the `f32x8` kernel and normative scalar [`super::inverse_ref`]:
//! every arithmetic step executes separate IEEE `f32` multiply/add/sub ops (no FMA)
//! in the exact same order, lane for lane.
//!
//! - Contiguous unmerged non-4×4-split `8×8` pairs run 2 blocks simultaneously
//!   in one `__m512`, with row/column EOB extent pruning and 64-byte stores.
//! - `16×16` superblocks run all 16 columns in one vertical `__m512` `pass16`
//!   (when the right half is active) and all 16 rows in one horizontal `__m512`
//!   `pass16`, using paired `transpose2` and 64-byte row stores.
//! - `16×8` superblocks run all 16 columns in one vertical `__m512` `pass8` and
//!   paired `transpose2` + 64-byte row stores.
//! - `8×16` superblocks run all 16 horizontal rows simultaneously in one
//!   `__m512` `pass8` with paired `transpose2`.

use super::{C1, C2, CA, S1, S2, SA, Src, make_src_ch};
use crate::lossy::dct::{AAN_C1, AAN_C2, AAN_C3, AAN_R2};
use crate::lossy::small::{Masks as Masks4, block4, haar_of_dc};
use crate::lossy::superblock::{Shape, Tables, unit_extent};
use crate::lossy::{LossyEntropy, NCH};
use archmage::prelude::*;

static PERM_LO: [u32; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27];
static PERM_HI: [u32; 16] = [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31];

struct Perm16 {
    plo: __m512i,
    phi: __m512i,
}

#[rite(import_intrinsics)]
fn perm16_new(_t: X64V4Token) -> Perm16 {
    Perm16 {
        plo: _mm512_loadu_si512(&PERM_LO),
        phi: _mm512_loadu_si512(&PERM_HI),
    }
}

#[rite(import_intrinsics)]
fn combine256(_t: X64V4Token, lo: __m256, hi: __m256) -> __m512 {
    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo), hi)
}

#[rite(import_intrinsics)]
fn combine256i(_t: X64V4Token, lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[rite(import_intrinsics)]
fn transpose2(_t: X64V4Token, r: &mut [__m512; 8], plo: __m512i, phi: __m512i) {
    let t0 = _mm512_unpacklo_ps(r[0], r[1]);
    let t1 = _mm512_unpackhi_ps(r[0], r[1]);
    let t2 = _mm512_unpacklo_ps(r[2], r[3]);
    let t3 = _mm512_unpackhi_ps(r[2], r[3]);
    let t4 = _mm512_unpacklo_ps(r[4], r[5]);
    let t5 = _mm512_unpackhi_ps(r[4], r[5]);
    let t6 = _mm512_unpacklo_ps(r[6], r[7]);
    let t7 = _mm512_unpackhi_ps(r[6], r[7]);
    let u0 = _mm512_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm512_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm512_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm512_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm512_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm512_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm512_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm512_shuffle_ps::<0xEE>(t5, t7);
    r[0] = _mm512_permutex2var_ps(u0, plo, u4);
    r[1] = _mm512_permutex2var_ps(u1, plo, u5);
    r[2] = _mm512_permutex2var_ps(u2, plo, u6);
    r[3] = _mm512_permutex2var_ps(u3, plo, u7);
    r[4] = _mm512_permutex2var_ps(u0, phi, u4);
    r[5] = _mm512_permutex2var_ps(u1, phi, u5);
    r[6] = _mm512_permutex2var_ps(u2, phi, u6);
    r[7] = _mm512_permutex2var_ps(u3, phi, u7);
}

#[rite(import_intrinsics)]
fn pass8_full(_t: X64V4Token, v: &mut [__m512]) {
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let c3 = _mm512_set1_ps(AAN_C3);
    let tmp10 = _mm512_add_ps(v[0], v[4]);
    let tmp11 = _mm512_sub_ps(v[0], v[4]);
    let tmp13 = _mm512_add_ps(v[2], v[6]);
    let tmp12 = _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(v[2], v[6]), r2), tmp13);
    let e0 = _mm512_add_ps(tmp10, tmp13);
    let e3 = _mm512_sub_ps(tmp10, tmp13);
    let e1 = _mm512_add_ps(tmp11, tmp12);
    let e2 = _mm512_sub_ps(tmp11, tmp12);
    let z13 = _mm512_add_ps(v[5], v[3]);
    let z10 = _mm512_sub_ps(v[5], v[3]);
    let z11 = _mm512_add_ps(v[1], v[7]);
    let z12 = _mm512_sub_ps(v[1], v[7]);
    let t7 = _mm512_add_ps(z11, z13);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(z11, z13), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, z12), c1);
    let t10 = _mm512_sub_ps(z5, _mm512_mul_ps(z12, c2));
    let t12 = _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3));
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    v[0] = _mm512_add_ps(e0, t7);
    v[7] = _mm512_sub_ps(e0, t7);
    v[1] = _mm512_add_ps(e1, t6);
    v[6] = _mm512_sub_ps(e1, t6);
    v[2] = _mm512_add_ps(e2, t5);
    v[5] = _mm512_sub_ps(e2, t5);
    v[3] = _mm512_add_ps(e3, t4);
    v[4] = _mm512_sub_ps(e3, t4);
}

#[rite(import_intrinsics)]
fn pass8_4(_t: X64V4Token, v: &mut [__m512]) {
    let z = _mm512_setzero_ps();
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let c3 = _mm512_set1_ps(AAN_C3);
    let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
    let tmp12 = _mm512_sub_ps(_mm512_mul_ps(v2, r2), v2);
    let e0 = _mm512_add_ps(v0, v2);
    let e3 = _mm512_sub_ps(v0, v2);
    let e1 = _mm512_add_ps(v0, tmp12);
    let e2 = _mm512_sub_ps(v0, tmp12);
    let z13 = v3;
    let z10 = _mm512_sub_ps(z, v3);
    let z11 = v1;
    let z12 = v1;
    let t7 = _mm512_add_ps(z11, z13);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(z11, z13), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, z12), c1);
    let t10 = _mm512_sub_ps(z5, _mm512_mul_ps(z12, c2));
    let t12 = _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3));
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    v[0] = _mm512_add_ps(e0, t7);
    v[7] = _mm512_sub_ps(e0, t7);
    v[1] = _mm512_add_ps(e1, t6);
    v[6] = _mm512_sub_ps(e1, t6);
    v[2] = _mm512_add_ps(e2, t5);
    v[5] = _mm512_sub_ps(e2, t5);
    v[3] = _mm512_add_ps(e3, t4);
    v[4] = _mm512_sub_ps(e3, t4);
}

#[rite(import_intrinsics)]
fn pass8_2(_t: X64V4Token, v: &mut [__m512]) {
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let (v0, v1) = (v[0], v[1]);
    let t7 = v1;
    let t11 = _mm512_mul_ps(v1, r2);
    let z5 = _mm512_mul_ps(v1, c1);
    let t10 = _mm512_sub_ps(z5, _mm512_mul_ps(v1, c2));
    let t6 = _mm512_sub_ps(z5, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    v[0] = _mm512_add_ps(v0, t7);
    v[7] = _mm512_sub_ps(v0, t7);
    v[1] = _mm512_add_ps(v0, t6);
    v[6] = _mm512_sub_ps(v0, t6);
    v[2] = _mm512_add_ps(v0, t5);
    v[5] = _mm512_sub_ps(v0, t5);
    v[3] = _mm512_add_ps(v0, t4);
    v[4] = _mm512_sub_ps(v0, t4);
}

#[rite(import_intrinsics)]
fn pass8_nz(t: X64V4Token, v: &mut [__m512; 8], nz: usize) {
    match nz {
        0 => {}
        1 => {
            let a = v[0];
            *v = [a; 8];
        }
        2 => pass8_2(t, v),
        3 | 4 => pass8_4(t, v),
        _ => pass8_full(t, v),
    }
}

#[rite(import_intrinsics)]
fn iiv4(_t: X64V4Token, p: [__m512; 4]) -> [__m512; 4] {
    let k2c0 = _mm512_set1_ps(C2[0]);
    let k2s0 = _mm512_set1_ps(S2[0]);
    let k2c1 = _mm512_set1_ps(C2[1]);
    let k2s1 = _mm512_set1_ps(S2[1]);
    let ca = _mm512_set1_ps(CA);
    let sa = _mm512_set1_ps(SA);
    let a0 = _mm512_sub_ps(_mm512_mul_ps(p[0], k2c0), _mm512_mul_ps(p[3], k2s0));
    let b0 = _mm512_add_ps(_mm512_mul_ps(p[0], k2s0), _mm512_mul_ps(p[3], k2c0));
    let a1 = _mm512_sub_ps(_mm512_mul_ps(p[1], k2c1), _mm512_mul_ps(p[2], k2s1));
    let b1 = _mm512_add_ps(_mm512_mul_ps(p[1], k2s1), _mm512_mul_ps(p[2], k2c1));
    let c0 = _mm512_add_ps(_mm512_mul_ps(a0, ca), _mm512_mul_ps(a1, sa));
    let c1 = _mm512_sub_ps(_mm512_mul_ps(a0, sa), _mm512_mul_ps(a1, ca));
    let d0 = _mm512_sub_ps(_mm512_mul_ps(b0, ca), _mm512_mul_ps(b1, sa));
    let d1 = _mm512_add_ps(_mm512_mul_ps(b0, sa), _mm512_mul_ps(b1, ca));
    [
        _mm512_add_ps(c0, d1),
        _mm512_sub_ps(c0, d1),
        _mm512_add_ps(c1, d0),
        _mm512_sub_ps(c1, d0),
    ]
}

#[rite(import_intrinsics)]
fn iiv4_2(_t: X64V4Token, p0: __m512, p1: __m512) -> [__m512; 4] {
    let a0 = _mm512_mul_ps(p0, _mm512_set1_ps(C2[0]));
    let b0 = _mm512_mul_ps(p0, _mm512_set1_ps(S2[0]));
    let a1 = _mm512_mul_ps(p1, _mm512_set1_ps(C2[1]));
    let b1 = _mm512_mul_ps(p1, _mm512_set1_ps(S2[1]));
    let ca = _mm512_set1_ps(CA);
    let sa = _mm512_set1_ps(SA);
    let c0 = _mm512_add_ps(_mm512_mul_ps(a0, ca), _mm512_mul_ps(a1, sa));
    let c1 = _mm512_sub_ps(_mm512_mul_ps(a0, sa), _mm512_mul_ps(a1, ca));
    let d0 = _mm512_sub_ps(_mm512_mul_ps(b0, ca), _mm512_mul_ps(b1, sa));
    let d1 = _mm512_add_ps(_mm512_mul_ps(b0, sa), _mm512_mul_ps(b1, ca));
    [
        _mm512_add_ps(c0, d1),
        _mm512_sub_ps(c0, d1),
        _mm512_add_ps(c1, d0),
        _mm512_sub_ps(c1, d0),
    ]
}

#[rite(import_intrinsics)]
fn iiv4_1(_t: X64V4Token, p0: __m512) -> [__m512; 4] {
    let a0 = _mm512_mul_ps(p0, _mm512_set1_ps(C2[0]));
    let b0 = _mm512_mul_ps(p0, _mm512_set1_ps(S2[0]));
    let ca = _mm512_set1_ps(CA);
    let sa = _mm512_set1_ps(SA);
    let c0 = _mm512_mul_ps(a0, ca);
    let c1 = _mm512_mul_ps(a0, sa);
    let d0 = _mm512_mul_ps(b0, ca);
    let d1 = _mm512_mul_ps(b0, sa);
    [
        _mm512_add_ps(c0, d1),
        _mm512_sub_ps(c0, d1),
        _mm512_add_ps(c1, d0),
        _mm512_sub_ps(c1, d0),
    ]
}

macro_rules! pass16_nz_inline {
    ($t:expr, $v:expr, $nz:expr) => {{
        let v: &mut [__m512; 16] = $v;
        let nz: usize = $nz;
        let z = _mm512_setzero_ps();
        let sign = _mm512_set1_ps(-0.0);
        match nz {
            0 => {}
            1 => {
                let a = v[0];
                *v = [a; 16];
            }
            2 => {
                let (v0, g0) = (v[0], v[1]);
                let c = iiv4_1($t, _mm512_mul_ps(g0, _mm512_set1_ps(C1[0])));
                let d = iiv4_1($t, _mm512_mul_ps(g0, _mm512_set1_ps(S1[0])));
                for i in 0..4 {
                    let o0 = _mm512_add_ps(c[i], d[3 - i]);
                    let o1 = _mm512_sub_ps(c[i], d[3 - i]);
                    v[2 * i] = _mm512_add_ps(v0, o0);
                    v[15 - 2 * i] = _mm512_sub_ps(v0, o0);
                    v[2 * i + 1] = _mm512_add_ps(v0, o1);
                    v[14 - 2 * i] = _mm512_sub_ps(v0, o1);
                }
            }
            3 | 4 => {
                let mut e = [v[0], v[2], z, z, z, z, z, z];
                pass8_2($t, &mut e);
                let (g0, g1) = (v[1], v[3]);
                let a0 = _mm512_mul_ps(g0, _mm512_set1_ps(C1[0]));
                let b0 = _mm512_mul_ps(g0, _mm512_set1_ps(S1[0]));
                let a1 = _mm512_mul_ps(g1, _mm512_set1_ps(C1[1]));
                let b1 = _mm512_mul_ps(g1, _mm512_set1_ps(S1[1]));
                let c = iiv4_2($t, a0, a1);
                let d = iiv4_2($t, b0, _mm512_xor_ps(b1, sign));
                for i in 0..4 {
                    let o0 = _mm512_add_ps(c[i], d[3 - i]);
                    let o1 = _mm512_sub_ps(c[i], d[3 - i]);
                    v[2 * i] = _mm512_add_ps(e[2 * i], o0);
                    v[15 - 2 * i] = _mm512_sub_ps(e[2 * i], o0);
                    v[2 * i + 1] = _mm512_add_ps(e[2 * i + 1], o1);
                    v[14 - 2 * i] = _mm512_sub_ps(e[2 * i + 1], o1);
                }
            }
            _ => {
                let mut e = [z; 8];
                let mut g = [z; 8];
                let half = if nz <= 8 { 4 } else { 8 };
                for m in 0..half {
                    e[m] = v[2 * m];
                    g[m] = v[2 * m + 1];
                }
                if nz <= 8 {
                    pass8_4($t, &mut e);
                } else {
                    pass8_full($t, &mut e);
                }
                let mut a = [z; 4];
                let mut b = [z; 4];
                if nz <= 8 {
                    for m in 0..4 {
                        a[m] = _mm512_mul_ps(g[m], _mm512_set1_ps(C1[m]));
                        b[m] = _mm512_mul_ps(g[m], _mm512_set1_ps(S1[m]));
                    }
                } else {
                    for m in 0..4 {
                        let kc = _mm512_set1_ps(C1[m]);
                        let ks = _mm512_set1_ps(S1[m]);
                        a[m] = _mm512_sub_ps(_mm512_mul_ps(g[m], kc), _mm512_mul_ps(g[7 - m], ks));
                        b[m] = _mm512_add_ps(_mm512_mul_ps(g[m], ks), _mm512_mul_ps(g[7 - m], kc));
                    }
                }
                let c = iiv4($t, a);
                let d = iiv4(
                    $t,
                    [
                        b[0],
                        _mm512_xor_ps(b[1], sign),
                        b[2],
                        _mm512_xor_ps(b[3], sign),
                    ],
                );
                let mut o = [z; 8];
                for i in 0..4 {
                    o[2 * i] = _mm512_add_ps(c[i], d[3 - i]);
                    o[2 * i + 1] = _mm512_sub_ps(c[i], d[3 - i]);
                }
                for y in 0..8 {
                    v[y] = _mm512_add_ps(e[y], o[y]);
                    v[15 - y] = _mm512_sub_ps(e[y], o[y]);
                }
            }
        }
    }};
}

#[rite(import_intrinsics)]
fn store_tile16(
    _t: X64V4Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    off: usize,
    tile: &[__m512; 8],
) {
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let dst: &mut [f32; 16] = (&mut band[base + y * stride..][..16]).try_into().unwrap();
        _mm512_storeu_ps(dst, tile[y]);
    }
}

#[rite(import_intrinsics)]
fn fill_tile16(_t: X64V4Token, band: &mut [f32], ch: usize, stride: usize, off: usize, v: __m512) {
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let dst: &mut [f32; 16] = (&mut band[base + y * stride..][..16]).try_into().unwrap();
        _mm512_storeu_ps(dst, v);
    }
}

#[rite(import_intrinsics)]
fn store_tile8_v4(
    _t: X64V4Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    off: usize,
    tile: &[__m256; 8],
) {
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let dst: &mut [f32; 8] = (&mut band[base + y * stride..][..8]).try_into().unwrap();
        _mm256_storeu_ps(dst, tile[y]);
    }
}

#[rite(import_intrinsics)]
fn fill_tile8_v4(
    _t: X64V4Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    off: usize,
    v: __m256,
) {
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let dst: &mut [f32; 8] = (&mut band[base + y * stride..][..8]).try_into().unwrap();
        _mm256_storeu_ps(dst, v);
    }
}

/// Paired 2-block unmerged 8×8 IDCT in one `__m512` (block `bx` in lanes 0..8,
/// block `bx + 1` in lanes 8..16).
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn recon_pair_8x8_v4(
    t: X64V4Token,
    k: &Perm16,
    tables: &Tables,
    mode: LossyEntropy,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx: usize,
    px0: usize,
    dq8: &[[f32; 64]; 3],
    top: &mut [f32],
    stride: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    let ba = r * bw + bx;
    let bb = ba + 1;
    let off = (bx - px0) * 8;
    let z = _mm512_setzero_ps();
    let z256i = _mm256_setzero_si256();
    for ch in 0..3 {
        let bca = ba * 3 + ch;
        let bcb = bb * 3 + ch;
        let ea = eobs[bca];
        let eb = eobs[bcb];
        let dqc = &dq8[ch];
        let qa = bca * 64;
        let qb = bcb * 64;
        if ea == 0 && eb == 0 {
            let da = match dc {
                Some(d) => d[bca],
                None => q[qa],
            };
            let db = match dc {
                Some(d) => d[bcb],
                None => q[qb],
            };
            if clear_dc {
                q[qa] = 0;
                q[qb] = 0;
            }
            let va = _mm256_set1_ps(da as f32 * dqc[0]);
            let vb = _mm256_set1_ps(db as f32 * dqc[0]);
            let v16 = combine256(t, va, vb);
            fill_tile16(t, top, ch, stride, off, v16);
            continue;
        }
        let (era, eca) = unit_extent(tables, mode, ea);
        let (erb, ecb) = unit_extent(tables, mode, eb);
        let er = (era.max(erb) as usize).max(1);
        let ec = (eca.max(ecb) as usize).max(1);
        let mut v = [z; 8];
        let era_u = (era as usize).max(usize::from(ea == 0 && dc.is_none()));
        let erb_u = (erb as usize).max(usize::from(eb == 0 && dc.is_none()));
        for y in 0..er {
            let ia = if y < era_u {
                let s: &[i32; 8] = q[qa + y * 8..qa + y * 8 + 8].try_into().unwrap();
                _mm256_loadu_si256(s)
            } else {
                z256i
            };
            let ib = if y < erb_u {
                let s: &[i32; 8] = q[qb + y * 8..qb + y * 8 + 8].try_into().unwrap();
                _mm256_loadu_si256(s)
            } else {
                z256i
            };
            let f: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
            let fv = _mm256_loadu_ps(f);
            let d = combine256(t, fv, fv);
            let x = _mm512_cvtepi32_ps(combine256i(t, ia, ib));
            v[y] = _mm512_mul_ps(x, d);
        }
        if let Some(d) = dc {
            let da = d[bca] as f32 * dqc[0];
            let db = d[bcb] as f32 * dqc[0];
            let dvec = combine256(t, _mm256_set1_ps(da), _mm256_set1_ps(db));
            v[0] = _mm512_mask_mov_ps(v[0], 0x0101, dvec);
        }
        if clear_q {
            for y in 0..era_u {
                let dst: &mut [i32; 8] = (&mut q[qa + y * 8..qa + y * 8 + 8]).try_into().unwrap();
                _mm256_storeu_si256(dst, z256i);
            }
            for y in 0..erb_u {
                let dst: &mut [i32; 8] = (&mut q[qb + y * 8..qb + y * 8 + 8]).try_into().unwrap();
                _mm256_storeu_si256(dst, z256i);
            }
        }
        pass8_nz(t, &mut v, er);
        transpose2(t, &mut v, k.plo, k.phi);
        pass8_nz(t, &mut v, ec);
        transpose2(t, &mut v, k.plo, k.phi);
        store_tile16(t, top, ch, stride, off, &v);
    }
}

/// 16-wide `zmm` `16×16` superblock channel inverse DCT.
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn group_channel_16x16_v4(
    t: X64V4Token,
    k: &Perm16,
    ch: usize,
    q: &mut [i32],
    s: &Src,
    dq: &[f32; 256],
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    if s.flat {
        let v = _mm512_set1_ps(s.llf[0][0]);
        fill_tile16(t, top, ch, stride, off, v);
        fill_tile16(t, bot, ch, stride, off, v);
        if clear_dc {
            for &b in &s.base[..4] {
                q[b] = 0;
            }
        }
        return;
    }
    let dq16: &[[f32; 16]] = dq.as_chunks::<16>().0;
    let z = _mm512_setzero_ps();
    let z256i = _mm256_setzero_si256();
    let has_d1 = s.vr[1] != 0;
    let mut d = [z; 16];

    let er0 = s.er[0] as usize;
    let er1 = if has_d1 { s.er[1] as usize } else { 0 };
    let er_top = er0.max(er1);
    for y in 0..er_top {
        let ia = if y < er0 {
            let src: &[i32; 8] = q[s.base[0] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let ib = if y < er1 {
            let src: &[i32; 8] = q[s.base[1] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let dv = _mm512_loadu_ps(&dq16[y]);
        d[y] = _mm512_mul_ps(_mm512_cvtepi32_ps(combine256i(t, ia, ib)), dv);
    }
    let er2 = s.er[2] as usize;
    let er3 = if has_d1 { s.er[3] as usize } else { 0 };
    let er_bot = er2.max(er3);
    for y in 0..er_bot {
        let ia = if y < er2 {
            let src: &[i32; 8] = q[s.base[2] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let ib = if y < er3 {
            let src: &[i32; 8] = q[s.base[3] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let dv = _mm512_loadu_ps(&dq16[8 + y]);
        d[8 + y] = _mm512_mul_ps(_mm512_cvtepi32_ps(combine256i(t, ia, ib)), dv);
    }
    if clear_q {
        for (p, &er_p) in [er0, er1, er2, er3].iter().enumerate() {
            let base = s.base[p];
            for y in 0..er_p {
                let dst: &mut [i32; 8] = (&mut q[base + y * 8..][..8]).try_into().unwrap();
                _mm256_storeu_si256(dst, z256i);
            }
            if clear_dc {
                q[base] = 0;
            }
        }
    }
    let r0_patch = _mm512_set_ps(
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        s.ori[1],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        s.llf[0][1],
        s.llf[0][0],
    );
    d[0] = _mm512_mask_mov_ps(d[0], if has_d1 { 0x0103 } else { 0x0003 }, r0_patch);
    let r1_patch = _mm512_set_ps(
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        s.llf[1][1],
        s.llf[1][0],
    );
    d[1] = _mm512_mask_mov_ps(d[1], 0x0003, r1_patch);
    let r8_patch = _mm512_set_ps(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s.ori[3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s.ori[2],
    );
    d[8] = _mm512_mask_mov_ps(d[8], if has_d1 { 0x0101 } else { 0x0001 }, r8_patch);

    let vr = (s.vr[0] as usize).max(s.vr[1] as usize);
    pass16_nz_inline!(t, &mut d, vr);

    let mut top_t: [__m512; 8] = [d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]];
    let mut bot_t: [__m512; 8] = [d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]];
    transpose2(t, &mut top_t, k.plo, k.phi);
    transpose2(t, &mut bot_t, k.plo, k.phi);

    let mut row16 = [z; 16];
    for u in 0..8 {
        row16[u] = combine256(
            t,
            _mm512_castps512_ps256(top_t[u]),
            _mm512_castps512_ps256(bot_t[u]),
        );
        row16[8 + u] = combine256(
            t,
            _mm512_extractf32x8_ps::<1>(top_t[u]),
            _mm512_extractf32x8_ps::<1>(bot_t[u]),
        );
    }
    let cn = s.cn as usize;
    pass16_nz_inline!(t, &mut row16, cn);

    let mut out_a: [__m512; 8] = [
        row16[0], row16[1], row16[2], row16[3], row16[4], row16[5], row16[6], row16[7],
    ];
    let mut out_b: [__m512; 8] = [
        row16[8], row16[9], row16[10], row16[11], row16[12], row16[13], row16[14], row16[15],
    ];
    transpose2(t, &mut out_a, k.plo, k.phi);
    transpose2(t, &mut out_b, k.plo, k.phi);

    let base_top = ch * 8 * stride + off;
    let base_bot = ch * 8 * stride + off;
    for y in 0..8 {
        let trow = combine256(
            t,
            _mm512_castps512_ps256(out_a[y]),
            _mm512_castps512_ps256(out_b[y]),
        );
        let brow = combine256(
            t,
            _mm512_extractf32x8_ps::<1>(out_a[y]),
            _mm512_extractf32x8_ps::<1>(out_b[y]),
        );
        let td: &mut [f32; 16] = (&mut top[base_top + y * stride..][..16])
            .try_into()
            .unwrap();
        _mm512_storeu_ps(td, trow);
        let bd: &mut [f32; 16] = (&mut bot[base_bot + y * stride..][..16])
            .try_into()
            .unwrap();
        _mm512_storeu_ps(bd, brow);
    }
}

/// 16-wide `zmm` `16×8` superblock channel inverse DCT.
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn group_channel_16x8_v4(
    t: X64V4Token,
    k: &Perm16,
    ch: usize,
    q: &mut [i32],
    s: &Src,
    dq: &[f32; 256],
    top: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    if s.flat {
        let v = _mm512_set1_ps(s.llf[0][0]);
        fill_tile16(t, top, ch, stride, off, v);
        if clear_dc {
            q[s.base[0]] = 0;
            q[s.base[1]] = 0;
        }
        return;
    }
    let dq16: &[[f32; 16]] = dq.as_chunks::<16>().0;
    let z = _mm512_setzero_ps();
    let z256i = _mm256_setzero_si256();
    let has_d1 = s.vr[1] != 0;
    let er0 = s.er[0] as usize;
    let er1 = if has_d1 { s.er[1] as usize } else { 0 };
    let er = er0.max(er1);
    let mut d = [z; 8];
    for y in 0..er {
        let ia = if y < er0 {
            let src: &[i32; 8] = q[s.base[0] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let ib = if y < er1 {
            let src: &[i32; 8] = q[s.base[1] + y * 8..][..8].try_into().unwrap();
            _mm256_loadu_si256(src)
        } else {
            z256i
        };
        let dv = _mm512_loadu_ps(&dq16[y]);
        d[y] = _mm512_mul_ps(_mm512_cvtepi32_ps(combine256i(t, ia, ib)), dv);
    }
    if clear_q {
        for (p, &er_p) in [er0, er1].iter().enumerate() {
            let base = s.base[p];
            for y in 0..er_p {
                let dst: &mut [i32; 8] = (&mut q[base + y * 8..][..8]).try_into().unwrap();
                _mm256_storeu_si256(dst, z256i);
            }
            if clear_dc {
                q[base] = 0;
            }
        }
    }
    let r0_patch = _mm512_set_ps(
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        s.ori[1],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        s.llf[0][1],
        s.llf[0][0],
    );
    d[0] = _mm512_mask_mov_ps(d[0], if has_d1 { 0x0103 } else { 0x0003 }, r0_patch);

    let vr = (s.vr[0] as usize).max(s.vr[1] as usize);
    pass8_nz(t, &mut d, vr);
    transpose2(t, &mut d, k.plo, k.phi);

    let mut row16 = [z; 16];
    for u in 0..8 {
        row16[u] = _mm512_castps256_ps512(_mm512_castps512_ps256(d[u]));
        row16[8 + u] = _mm512_castps256_ps512(_mm512_extractf32x8_ps::<1>(d[u]));
    }
    let cn = s.cn as usize;
    pass16_nz_inline!(t, &mut row16, cn);

    let mut out = [z; 8];
    for y in 0..8 {
        out[y] = combine256(
            t,
            _mm512_castps512_ps256(row16[y]),
            _mm512_castps512_ps256(row16[8 + y]),
        );
    }
    transpose2(t, &mut out, k.plo, k.phi);
    store_tile16(t, top, ch, stride, off, &out);
}

/// 16-row `zmm` `8×16` superblock channel inverse DCT (all 16 rows in one horizontal pass!).
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn group_channel_8x16_v4(
    t: X64V4Token,
    k: &Perm16,
    ch: usize,
    q: &mut [i32],
    s: &Src,
    dq: &[f32; 256],
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    if s.flat {
        let v = _mm256_set1_ps(s.llf[0][0]);
        fill_tile8_v4(t, top, ch, stride, off, v);
        fill_tile8_v4(t, bot, ch, stride, off, v);
        if clear_dc {
            q[s.base[0]] = 0;
            q[s.base[1]] = 0;
        }
        return;
    }
    let dq8: &[[f32; 8]] = dq.as_chunks::<8>().0;
    let z = _mm512_setzero_ps();
    let z256i = _mm256_setzero_si256();
    let mut d = [z; 16];
    let er0 = s.er[0] as usize;
    for y in 0..er0 {
        let src: &[i32; 8] = q[s.base[0] + y * 8..][..8].try_into().unwrap();
        let x = _mm256_cvtepi32_ps(_mm256_loadu_si256(src));
        let dv = _mm256_loadu_ps(&dq8[y * 2]);
        d[y] = _mm512_castps256_ps512(_mm256_mul_ps(x, dv));
    }
    let er1 = s.er[1] as usize;
    for y in 0..er1 {
        let src: &[i32; 8] = q[s.base[1] + y * 8..][..8].try_into().unwrap();
        let x = _mm256_cvtepi32_ps(_mm256_loadu_si256(src));
        let dv = _mm256_loadu_ps(&dq8[(8 + y) * 2]);
        d[8 + y] = _mm512_castps256_ps512(_mm256_mul_ps(x, dv));
    }
    if clear_q {
        for (p, &er_p) in [er0, er1].iter().enumerate() {
            let base = s.base[p];
            for y in 0..er_p {
                let dst: &mut [i32; 8] = (&mut q[base + y * 8..][..8]).try_into().unwrap();
                _mm256_storeu_si256(dst, z256i);
            }
            if clear_dc {
                q[base] = 0;
            }
        }
    }
    d[0] = _mm512_mask_mov_ps(d[0], 0x0001, _mm512_set1_ps(s.llf[0][0]));
    d[1] = _mm512_mask_mov_ps(d[1], 0x0001, _mm512_set1_ps(s.llf[1][0]));
    d[8] = _mm512_mask_mov_ps(d[8], 0x0001, _mm512_set1_ps(s.ori[1]));

    let vr0 = s.vr[0] as usize;
    pass16_nz_inline!(t, &mut d, vr0);

    let mut tb = [z; 8];
    for y in 0..8 {
        tb[y] = combine256(
            t,
            _mm512_castps512_ps256(d[y]),
            _mm512_castps512_ps256(d[8 + y]),
        );
    }
    transpose2(t, &mut tb, k.plo, k.phi);
    pass8_nz(t, &mut tb, s.cn as usize);
    transpose2(t, &mut tb, k.plo, k.phi);
    let mut top_out = [_mm256_setzero_ps(); 8];
    let mut bot_out = [_mm256_setzero_ps(); 8];
    for y in 0..8 {
        top_out[y] = _mm512_castps512_ps256(tb[y]);
        bot_out[y] = _mm512_extractf32x8_ps::<1>(tb[y]);
    }
    store_tile8_v4(t, top, ch, stride, off, &top_out);
    store_tile8_v4(t, bot, ch, stride, off, &bot_out);
}

#[arcane(import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recon_single_unmerged_v4(
    t: X64V4Token,
    tables: &Tables,
    mode: LossyEntropy,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    x: usize,
    px0: usize,
    dq8: &[[f32; 64]; 3],
    top: &mut [f32],
    stride: usize,
    small: crate::lossy::simd::Small<'_>,
    clear_q: bool,
) {
    let k8 = super::Kc::new(t);
    let k4 = Masks4::new(t);
    super::recon_unmerged_block::<X64V4Token>(
        t, &k8, &k4, tables, mode, q, dc, eobs, r, bw, x, px0, dq8, top, stride, small, clear_q,
    );
}

/// Full 512-bit AVX-512 `recon_run`: batches contiguous unmerged non-split
/// `8×8` pairs into `zmm` and runs `16×16`/`16×8`/`8×16` superblocks in `zmm`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn recon_run_v4(
    t: X64V4Token,
    dq8: &[[f32; 64]; 3],
    tables: &Tables,
    mode: LossyEntropy,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    px0: usize,
    rl: &[u8],
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    small: crate::lossy::simd::Small<'_>,
    clear_q: bool,
) -> (u32, u32) {
    let clear_dc = clear_q && dc.is_none();
    let k16 = perm16_new(t);
    let track_flat = bx1 - px0 <= 32;
    let mut flat_top = 0u32;
    let mut flat_bot = 0u32;
    let has_split = !small.split.is_empty();
    let mut x = bx0;
    while x < bx1 {
        let Some(sh) = Shape::from_role(rl[x]) else {
            if x + 1 < bx1 && Shape::from_role(rl[x + 1]).is_none() {
                let b0 = r * bw + x;
                let s0 = if has_split { small.split[b0] } else { 0 };
                let s1 = if has_split { small.split[b0 + 1] } else { 0 };
                if s0 == 0 && s1 == 0 {
                    recon_pair_8x8_v4(
                        t, &k16, tables, mode, q, dc, eobs, r, bw, x, px0, dq8, top, stride,
                        clear_q, clear_dc,
                    );
                    if track_flat {
                        let c0 = b0 * NCH;
                        if eobs[c0] == 0 && eobs[c0 + 1] == 0 && eobs[c0 + 2] == 0 {
                            flat_top |= 1u32 << (x - px0);
                        }
                        let c1 = (b0 + 1) * NCH;
                        if eobs[c1] == 0 && eobs[c1 + 1] == 0 && eobs[c1 + 2] == 0 {
                            flat_top |= 1u32 << (x + 1 - px0);
                        }
                    }
                    x += 2;
                    continue;
                }
            }
            recon_single_unmerged_v4(
                t, tables, mode, q, dc, eobs, r, bw, x, px0, dq8, top, stride, small, clear_q,
            );
            if track_flat {
                let b = (r * bw + x) * NCH;
                if eobs[b] == 0 && eobs[b + 1] == 0 && eobs[b + 2] == 0 {
                    flat_top |= 1u32 << (x - px0);
                }
            }
            x += 1;
            continue;
        };
        debug_assert_eq!((x - px0) % sh.pw(), 0);
        if r.is_multiple_of(sh.ph()) {
            let off = (x - px0) * 8;
            let mut all_flat = track_flat;
            match sh {
                Shape::S16x16 => {
                    for ch in 0..NCH {
                        let s = make_src_ch::<2, 2>(tables, mode, ch, q, dc, eobs, (r, x, bw));
                        all_flat &= s.flat;
                        group_channel_16x16_v4(
                            t,
                            &k16,
                            ch,
                            q,
                            &s,
                            &tables.dq[ch][0],
                            top,
                            bot,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        let bits = 0b11u32 << (x - px0);
                        flat_top |= bits;
                        flat_bot |= bits;
                    }
                }
                Shape::S16x8 => {
                    for ch in 0..NCH {
                        let s = make_src_ch::<2, 1>(tables, mode, ch, q, dc, eobs, (r, x, bw));
                        all_flat &= s.flat;
                        group_channel_16x8_v4(
                            t,
                            &k16,
                            ch,
                            q,
                            &s,
                            &tables.dq[ch][1],
                            top,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        flat_top |= 0b11u32 << (x - px0);
                    }
                }
                Shape::S8x16 => {
                    for ch in 0..NCH {
                        let s = make_src_ch::<1, 2>(tables, mode, ch, q, dc, eobs, (r, x, bw));
                        all_flat &= s.flat;
                        group_channel_8x16_v4(
                            t,
                            &k16,
                            ch,
                            q,
                            &s,
                            &tables.dq[ch][2],
                            top,
                            bot,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        let bits = 1u32 << (x - px0);
                        flat_top |= bits;
                        flat_bot |= bits;
                    }
                }
            }
        }
        x += sh.pw();
    }
    (flat_top, flat_bot)
}

// Keep unused imports quiet if small::block4/haar_of_dc are called via super::recon_unmerged_block.
#[allow(dead_code)]
fn _keep_imports() {
    let _ = (block4::<ScalarToken>, haar_of_dc);
}
