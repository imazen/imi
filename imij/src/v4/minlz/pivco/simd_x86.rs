// Pure-safe (`#![forbid(unsafe_code)]`) x86_64 AVX-512 (V4x) & AVX2 (V3) PivCo decode kernels.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::{avx512,avx2}` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman x86 primitives, adapted to strictly disjoint ping-pong slices
// with zero raw pointers.

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, load16};

macro_rules! table64 {
    ($n:expr, |$k:ident, $j:ident| $e:expr) => {{
        let mut t = [[0u8; 64]; $n];
        let mut $k = 0;
        while $k < $n {
            let mut $j = 0;
            while $j < 64 {
                t[$k][$j] = $e;
                $j += 1;
            }
            $k += 1;
        }
        t
    }};
}

static PERIODIC: [[u8; 64]; 4] = table64!(4, |d, i| (i & ((4 << d) - 1)) as u8);
static NAT_SHUF: [[u8; 64]; 6] = table64!(6, |d, i| ((d + 2) * (i / 8) + i % 8) as u8);

const NAT_CTRL: [u64; 6] = {
    let mut c = [0u64; 6];
    let mut d = 0;
    while d < 6 {
        let mut k = 0;
        while k < 8 {
            c[d] |= (((d + 2) * k) as u64) << (8 * k);
            k += 1;
        }
        d += 1;
    }
    c
};

static AVX2_SHUF: [[[u8; 16]; 256]; 2] = avx2_merge_tabs();

const fn avx2_merge_tabs() -> [[[u8; 16]; 256]; 2] {
    let mut t = [[[0u8; 16]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let pop = (m as u32).count_ones() as u8;
        let (mut rs, mut rc) = (0u8, 0u8);
        let mut i = 0;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                (t[0][m][i], rs) = (rs, rs + 1);
            } else {
                (t[0][m][i], rc) = (255 - rc, rc + 1);
            }
            t[0][m][8 + i] = pop;
            i += 1;
        }
        (rs, rc) = (0, 0);
        i = 0;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                (t[1][m][8 + i], rs) = (rs, rs + 1);
            } else {
                (t[1][m][8 + i], rc) = (247 - rc, rc + 1);
            }
            i += 1;
        }
        m += 1;
    }
    t
}

macro_rules! unroll8 {
    ($s:ident => $body:block) => {
        unroll8!(@ $s $body 0 1 2 3 4 5 6 7)
    };
    (@ $s:ident $body:block $($v:literal)*) => {
        $({
            let $s: usize = $v;
            $body
        })*
    };
}

#[inline(always)]
fn tail_bits_u64(bm: &[u8], off: usize, rem: usize) -> u64 {
    let nb = rem.div_ceil(8);
    let mut w = 0u64;
    for i in 0..nb {
        w |= u64::from(bm[off + i]) << (8 * i);
    }
    w & ((1u64 << rem) - 1)
}

#[inline(always)]
fn load32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

// ============================================================================
// AVX-512 V4x (F/BW/VL/VBMI/VBMI2/VPOPCNTDQ)
// ============================================================================

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_avx512(
    t: X64V4xToken,
    ops: &[Op],
    bufs: &mut ExecBufs<'_>,
) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op_512(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

/// Fixed 65536 + 64 window so `l[idx & 0xFFFF .. (idx & 0xFFFF) + 64]` is statically in-bounds.
const WIN64_LEN: usize = 65536 + 64;

#[attune(v4x, import_intrinsics)]
fn ld512_win(_t: X64V4xToken, s: &[u8; WIN64_LEN], off: usize) -> __m512i {
    let i = off & 0xFFFF;
    let a: &[u8; 64] = s[i..i + 64].try_into().unwrap();
    _mm512_loadu_si512(a)
}

#[attune(v4x, import_intrinsics)]
fn ld512(_t: X64V4xToken, s: &[u8], off: usize) -> __m512i {
    let a: &[u8; 64] = s[off..off + 64].try_into().unwrap();
    _mm512_loadu_si512(a)
}

#[attune(v4x, import_intrinsics)]
fn st512(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m512i) {
    let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
    _mm512_storeu_si512(a, v);
}

#[attune(v4x, import_intrinsics)]
fn ld128_512(_t: X64V4xToken, s: &[u8], off: usize) -> __m128i {
    let a: &[u8; 16] = s[off..off + 16].try_into().unwrap();
    _mm_loadu_si128(a)
}

#[attune(v4x, import_intrinsics)]
fn st128_512(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m128i) {
    let a: &mut [u8; 16] = (&mut s[off..off + 16]).try_into().unwrap();
    _mm_storeu_si128(a, v);
}

#[attune(v4x, import_intrinsics)]
fn load_lut_512<const D: usize>(t: X64V4xToken, lut: &[u8]) -> [__m512i; 4] {
    let mut out = [_mm512_setzero_si512(); 4];
    if D <= 5 {
        let mut tmp = [0u8; 64];
        let n = 1usize << D;
        tmp[..n].copy_from_slice(&lut[..n]);
        let v = _mm512_loadu_si512(&tmp);
        out[0] = _mm512_permutexvar_epi8(_mm512_loadu_si512(&PERIODIC[D - 2]), v);
    } else {
        let nv = (1usize << D) / 64;
        for (i, slot) in out.iter_mut().enumerate().take(nv) {
            *slot = ld512(t, lut, 64 * i);
        }
    }
    out
}

#[attune(v4x, import_intrinsics)]
fn lookup_512<const D: usize>(_t: X64V4xToken, v: __m512i, lut: &[__m512i; 4]) -> __m512i {
    if D == 7 {
        _mm512_permutex2var_epi8(lut[0], v, lut[1])
    } else {
        _mm512_permutexvar_epi8(v, lut[0])
    }
}

#[attune(v4x, import_intrinsics)]
fn lookup256_512(_t: X64V4xToken, c: __m512i, lut: &[__m512i; 4]) -> __m512i {
    let hib = _mm512_movepi8_mask(c);
    let lo = _mm512_permutex2var_epi8(lut[0], c, lut[1]);
    let hi = _mm512_permutex2var_epi8(lut[2], c, lut[3]);
    _mm512_mask_blend_epi8(hib, lo, hi)
}

#[attune(v4x, import_intrinsics)]
fn lookup_128<const D: usize>(t: X64V4xToken, v: __m128i, lut: &[__m512i; 4]) -> __m128i {
    match D {
        6 | 7 => _mm512_castsi512_si128(lookup_512::<D>(t, _mm512_castsi128_si512(v), lut)),
        5 => _mm256_castsi256_si128(_mm256_permutexvar_epi8(
            _mm256_castsi128_si256(v),
            _mm512_castsi512_si256(lut[0]),
        )),
        _ => _mm_permutexvar_epi8(v, _mm512_castsi512_si128(lut[0])),
    }
}

#[attune(v4x, import_intrinsics)]
fn exec_op_512(t: X64V4xToken, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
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
            if (vv && lo + WIN64_LEN > src_buf.len())
                || ro + WIN64_LEN > src_buf.len()
                || (vv && lo + k > alen)
                || ro + k > alen
                || out_off + k > out_buf.len()
            {
                return false;
            }
            let out = &mut out_buf[out_off..out_off + k];
            let r: &[u8; WIN64_LEN] = src_buf[ro..ro + WIN64_LEN].try_into().unwrap();
            let nr = if vv {
                let l: &[u8; WIN64_LEN] = src_buf[lo..lo + WIN64_LEN].try_into().unwrap();
                merge_512::<true>(t, out, bm, l, r, 0)
            } else {
                merge_512::<false>(t, out, bm, r, r, op.p)
            };
            nr == op.kr as usize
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
            merge_cc_512(t, out, bm, op.p, op.q);
            true
        }
        OP_V512 | OP_V128 => {
            let wide = op.kind == OP_V512;
            let blk = if wide { 512 } else { 128 };
            if !(2..=7).contains(&d) || !k.is_multiple_of(blk) {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k * d / 8) else {
                return false;
            };
            let p = usize::from(op.p);
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            if wide {
                vert_512(t, out, region, d, lut);
            } else {
                vert_128_512(t, out, region, d, lut);
            }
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
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            nat_512(t, out, region, d, lut);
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

#[allow(clippy::too_many_arguments)]
#[attune(v4x, import_intrinsics)]
fn expand_step_512<const VV: bool>(
    tok: X64V4xToken,
    m: u64,
    nm: u64,
    l: &[u8; WIN64_LEN],
    li: usize,
    r: &[u8; WIN64_LEN],
    ri: usize,
    cv: __m512i,
    z0: __m512i,
) -> __m512i {
    // `z0` is an opaque zero register hoisted outside the loop:
    // - XOR with `z0` folds the memory load into fast 1-uop `vpxorq [mem], z0, zmm`,
    //   preventing LLVM from emitting Zen 4/5's slow memory-form `vpexpandb [mem]`.
    // - Merging `VV` into `z0` prevents zero-masking `{z}` (Zen 4/5 false dep).
    let z = if VV {
        let lv = _mm512_xor_si512(ld512_win(tok, l, li), z0);
        _mm512_mask_expand_epi8(z0, nm, lv)
    } else {
        cv
    };
    let rv = _mm512_xor_si512(ld512_win(tok, r, ri), z0);
    _mm512_mask_expand_epi8(z, m, rv)
}

#[attune(v4x, import_intrinsics)]
fn merge_512<const VV: bool>(
    tok: X64V4xToken,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN64_LEN],
    r: &[u8; WIN64_LEN],
    c: u8,
) -> usize {
    let k = out.len();
    let cv = _mm512_set1_epi8(c as i8);
    let z0 = core::hint::black_box(_mm512_setzero_si512());
    let (mut li, mut ri) = (0usize, 0usize);

    let (out128, out_rest) = out.as_chunks_mut::<128>();
    let n128 = out128.len();
    let (bm_main, bm_rest) = bm.split_at(n128 * 16);
    let (bm16, _) = bm_main.as_chunks::<16>();
    for (o, b) in out128.iter_mut().zip(bm16) {
        let m0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let v0 = expand_step_512::<VV>(tok, m0, !m0, l, li, r, ri, cv, z0);
        let o0: &mut [u8; 64] = (&mut o[0..64]).try_into().unwrap();
        _mm512_storeu_si512(o0, v0);
        let p0 = m0.count_ones() as usize;
        li += 64 - p0;
        ri += p0;

        let m1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let v1 = expand_step_512::<VV>(tok, m1, !m1, l, li, r, ri, cv, z0);
        let o1: &mut [u8; 64] = (&mut o[64..128]).try_into().unwrap();
        _mm512_storeu_si512(o1, v1);
        let p1 = m1.count_ones() as usize;
        li += 64 - p1;
        ri += p1;
    }

    let mut oi = 0usize;
    let mut bi = 0usize;
    if out_rest.len() >= 64 {
        let m = u64::from_le_bytes(bm_rest[0..8].try_into().unwrap());
        let v = expand_step_512::<VV>(tok, m, !m, l, li, r, ri, cv, z0);
        let o0: &mut [u8; 64] = (&mut out_rest[0..64]).try_into().unwrap();
        _mm512_storeu_si512(o0, v);
        let p = m.count_ones() as usize;
        li += 64 - p;
        ri += p;
        oi = 64;
        bi = 8;
    }

    let rem = k & 63;
    if rem != 0 {
        let m = tail_bits_u64(bm_rest, bi, rem);
        let kv = (1u64 << rem) - 1;
        let v = expand_step_512::<VV>(tok, m, !m & kv, l, li, r, ri, cv, z0);
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        out_rest[oi..].copy_from_slice(&tmp[..rem]);
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v4x, import_intrinsics)]
fn merge_cc_512(_tok: X64V4xToken, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = _mm512_set1_epi8(p as i8);
    let qv = _mm512_set1_epi8(q as i8);
    let (out64, out_rem) = out.as_chunks_mut::<64>();
    let (bm_main, bm_rem) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m = u64::from_le_bytes(*b);
        _mm512_storeu_si512(o, _mm512_mask_blend_epi8(m, pv, qv));
    }
    let rem = out_rem.len();
    if rem != 0 {
        let m = tail_bits_u64(bm_rem, 0, rem);
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, _mm512_mask_blend_epi8(m, pv, qv));
        out_rem.copy_from_slice(&tmp[..rem]);
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => vert_dec_512::<2>(tok, out, src, lut),
        3 => vert_dec_512::<3>(tok, out, src, lut),
        4 => vert_dec_512::<4>(tok, out, src, lut),
        5 => vert_dec_512::<5>(tok, out, src, lut),
        6 => vert_dec_512::<6>(tok, out, src, lut),
        _ => vert_dec_512::<7>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_dec_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    for (ob, sb) in out
        .as_chunks_mut::<512>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(64 * D))
    {
        let mut c = [_mm512_setzero_si512(); 8];
        for (j, slot) in c.iter_mut().enumerate().take(D) {
            *slot = ld512(tok, sb, j * 64);
        }
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = if off == 0 {
                c[j]
            } else if off + D <= 8 {
                _mm512_srl_epi16(c[j], _mm_cvtsi64_si128(off as i64))
            } else {
                let a = _mm512_srl_epi16(c[j], _mm_cvtsi64_si128(off as i64));
                let b = _mm512_sll_epi16(c[j + 1], _mm_cvtsi64_si128((8 - off) as i64));
                _mm512_ternarylogic_epi32::<0xE4>(a, b, _mm512_set1_epi8((0xFFu8 >> off) as i8))
            };
            st512(tok, ob, s * 64, lookup_512::<D>(tok, v, &tab));
        });
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_128_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => vert_dec_128_512::<2>(tok, out, src, lut),
        3 => vert_dec_128_512::<3>(tok, out, src, lut),
        4 => vert_dec_128_512::<4>(tok, out, src, lut),
        5 => vert_dec_128_512::<5>(tok, out, src, lut),
        6 => vert_dec_128_512::<6>(tok, out, src, lut),
        _ => vert_dec_128_512::<7>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_dec_128_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    for (ob, sb) in out
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(16 * D))
    {
        let mut c = [_mm_setzero_si128(); 8];
        for (j, slot) in c.iter_mut().enumerate().take(D) {
            *slot = ld128_512(tok, sb, j * 16);
        }
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = if off == 0 {
                c[j]
            } else if off + D <= 8 {
                _mm_srl_epi16(c[j], _mm_cvtsi64_si128(off as i64))
            } else {
                let a = _mm_srl_epi16(c[j], _mm_cvtsi64_si128(off as i64));
                let b = _mm_sll_epi16(c[j + 1], _mm_cvtsi64_si128((8 - off) as i64));
                _mm_ternarylogic_epi32::<0xE4>(a, b, _mm_set1_epi8((0xFFu8 >> off) as i8))
            };
            st128_512(tok, ob, s * 16, lookup_128::<D>(tok, v, &tab));
        });
    }
}

#[attune(v4x, import_intrinsics)]
fn nat_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => nat_dec_512::<2>(tok, out, src, lut),
        3 => nat_dec_512::<3>(tok, out, src, lut),
        4 => nat_dec_512::<4>(tok, out, src, lut),
        5 => nat_dec_512::<5>(tok, out, src, lut),
        6 => nat_dec_512::<6>(tok, out, src, lut),
        7 => nat_dec_512::<7>(tok, out, src, lut),
        _ => nat_dec_512::<8>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
fn nat_codes_512<const D: usize>(
    tok: X64V4xToken,
    z: __m512i,
    shuf: __m512i,
    ctrl: __m512i,
    tab: &[__m512i; 4],
) -> __m512i {
    if D < 8 {
        let g = _mm512_permutexvar_epi8(shuf, z);
        let codes = _mm512_multishift_epi64_epi8(ctrl, g);
        lookup_512::<D>(tok, codes, tab)
    } else {
        lookup256_512(tok, z, tab)
    }
}

#[attune(v4x, import_intrinsics)]
fn nat_dec_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    let (shuf, ctrl) = if D < 8 {
        (
            _mm512_loadu_si512(&NAT_SHUF[D - 2]),
            _mm512_set1_epi64(NAT_CTRL[D - 2] as i64),
        )
    } else {
        (_mm512_setzero_si512(), _mm512_setzero_si512())
    };
    let k_total = out.len();
    let (mut oi, mut si) = (0usize, 0usize);

    while k_total - oi >= 64 && src.len() - si >= 64 {
        let z = ld512(tok, src, si);
        st512(tok, out, oi, nat_codes_512::<D>(tok, z, shuf, ctrl, &tab));
        oi += 64;
        si += 8 * D;
    }

    while oi < k_total {
        let rem = k_total - oi;
        let step_k = rem.min(64);
        let need = (step_k * D).div_ceil(8);
        let z = if src.len() - si >= 64 {
            ld512(tok, src, si)
        } else {
            let mut tmp = [0u8; 64];
            tmp[..need].copy_from_slice(&src[si..si + need]);
            _mm512_loadu_si512(&tmp)
        };
        let res = nat_codes_512::<D>(tok, z, shuf, ctrl, &tab);
        if rem < 64 {
            let mut tmp = [0u8; 64];
            _mm512_storeu_si512(&mut tmp, res);
            out[oi..k_total].copy_from_slice(&tmp[..rem]);
            return;
        }
        st512(tok, out, oi, res);
        oi += 64;
        si += 8 * D;
    }
}

// ============================================================================
// AVX2 V3 Fallback (merge_vv / merge_cv / merge_cc in AVX2; flats via scalar)
// ============================================================================

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_avx2(t: X64V3Token, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op_avx2(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(v3, import_intrinsics)]
fn shuf16_v3(_t: X64V3Token, m: u32, sh: u32) -> __m128i {
    let a = _mm_loadu_si128(&AVX2_SHUF[0][((m >> sh) & 0xFF) as usize]);
    let b = _mm_loadu_si128(&AVX2_SHUF[1][((m >> (sh + 8)) & 0xFF) as usize]);
    _mm_add_epi8(a, b)
}

#[attune(v3, import_intrinsics)]
fn shuf32_v3(t: X64V3Token, m: u32) -> (__m256i, usize) {
    let lo = shuf16_v3(t, m, 0);
    let hi = shuf16_v3(t, m, 16);
    let x = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    (x, (m & 0xFFFF).count_ones() as usize)
}

#[attune(v3, import_intrinsics)]
fn ld128_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m128i {
    let a: &[u8; 16] = s[off..off + 16].try_into().unwrap();
    _mm_loadu_si128(a)
}

#[attune(v3, import_intrinsics)]
fn st128_v3(_t: X64V3Token, s: &mut [u8], off: usize, v: __m128i) {
    let a: &mut [u8; 16] = (&mut s[off..off + 16]).try_into().unwrap();
    _mm_storeu_si128(a, v);
}

#[attune(v3, import_intrinsics)]
fn st256_v3(_t: X64V3Token, s: &mut [u8], off: usize, v: __m256i) {
    let a: &mut [u8; 32] = (&mut s[off..off + 32]).try_into().unwrap();
    _mm256_storeu_si256(a, v);
}

#[attune(v3, import_intrinsics)]
fn ld2_v3(t: X64V3Token, s: &[u8], off0: usize, off1: usize) -> __m256i {
    let a = ld128_v3(t, s, off0);
    let b = ld128_v3(t, s, off1);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
}

#[attune(v3, import_intrinsics)]
fn exec_op_avx2(t: X64V3Token, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
    let (k, bm_off, out_off) = (op.k as usize, op.bm as usize, op.out as usize);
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
            if (vv && lo + k > alen) || ro + k > alen || out_off + k > out_buf.len() {
                return false;
            }
            let out = &mut out_buf[out_off..out_off + k];
            let r = &src_buf[ro..ro + k + 32];
            let nr = if vv {
                let l = &src_buf[lo..lo + k + 32];
                merge_vv_v3(t, out, bm, l, r)
            } else {
                merge_cv_v3(t, out, bm, r, op.p)
            };
            nr == op.kr as usize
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
            merge_cc_v3(t, out, bm, op.p, op.q);
            true
        }
        _ => super::scalar::exec(core::slice::from_ref(op), bufs).is_ok(),
    }
}

#[attune(v3, import_intrinsics)]
fn merge_vv_v3(t: X64V3Token, out: &mut [u8], bm: &[u8], l: &[u8], r: &[u8]) -> usize {
    let k = out.len();
    let ones = _mm256_set1_epi8(-1);
    let (mut oi, mut bi, mut li, mut ri) = (0usize, 0usize, 0usize, 0usize);

    while k - oi >= 32 {
        let m = load32(bm, bi);
        let (x, lo_pc) = shuf32_v3(t, m);
        let y = _mm256_shuffle_epi8(ld2_v3(t, r, ri, ri + lo_pc), x);
        let z = _mm256_shuffle_epi8(
            ld2_v3(t, l, li, li + (16 - lo_pc)),
            _mm256_xor_si256(x, ones),
        );
        st256_v3(t, out, oi, _mm256_or_si256(y, z));
        let pc = m.count_ones() as usize;
        ri += pc;
        li += 32 - pc;
        oi += 32;
        bi += 4;
    }

    if (k - oi) >= 16 {
        let m = u32::from(load16(bm, bi));
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_v3(t, r, ri);
        let lv = ld128_v3(t, l, li);
        let y = _mm_shuffle_epi8(rv, x);
        let z = _mm_shuffle_epi8(lv, _mm_xor_si128(x, _mm256_castsi256_si128(ones)));
        st128_v3(t, out, oi, _mm_or_si128(y, z));
        let pc = m.count_ones() as usize;
        ri += pc;
        li += 16 - pc;
        oi += 16;
        bi += 2;
    }

    let rem = k - oi;
    if rem != 0 {
        let m = tail_bits_u64(bm, bi, rem) as u32;
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_v3(t, r, ri);
        let lv = ld128_v3(t, l, li);
        let y = _mm_shuffle_epi8(rv, x);
        let z = _mm_shuffle_epi8(lv, _mm_xor_si128(x, _mm256_castsi256_si128(ones)));
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(&mut tmp, _mm_or_si128(y, z));
        out[oi..k].copy_from_slice(&tmp[..rem]);
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v3, import_intrinsics)]
fn merge_cv_v3(t: X64V3Token, out: &mut [u8], bm: &[u8], r: &[u8], c: u8) -> usize {
    let k = out.len();
    let cv = _mm256_set1_epi8(c as i8);
    let (mut oi, mut bi, mut ri) = (0usize, 0usize, 0usize);

    while k - oi >= 32 {
        let m = load32(bm, bi);
        let (x, lo_pc) = shuf32_v3(t, m);
        let y = _mm256_shuffle_epi8(ld2_v3(t, r, ri, ri + lo_pc), x);
        st256_v3(t, out, oi, _mm256_blendv_epi8(y, cv, x));
        ri += m.count_ones() as usize;
        oi += 32;
        bi += 4;
    }

    if (k - oi) >= 16 {
        let m = u32::from(load16(bm, bi));
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_v3(t, r, ri);
        let y = _mm_blendv_epi8(_mm_shuffle_epi8(rv, x), _mm256_castsi256_si128(cv), x);
        st128_v3(t, out, oi, y);
        ri += m.count_ones() as usize;
        oi += 16;
        bi += 2;
    }

    let rem = k - oi;
    if rem != 0 {
        let m = tail_bits_u64(bm, bi, rem) as u32;
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_v3(t, r, ri);
        let y = _mm_blendv_epi8(_mm_shuffle_epi8(rv, x), _mm256_castsi256_si128(cv), x);
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(&mut tmp, y);
        out[oi..k].copy_from_slice(&tmp[..rem]);
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v3, import_intrinsics)]
fn merge_cc_v3(t: X64V3Token, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let k = out.len();
    let pv = _mm256_set1_epi8(p as i8);
    let qv = _mm256_set1_epi8(q as i8);
    let shuf = _mm256_setr_epi64x(
        0,
        0x0101_0101_0101_0101,
        0x0202_0202_0202_0202,
        0x0303_0303_0303_0303,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let (mut oi, mut bi) = (0usize, 0usize);

    while k - oi >= 32 {
        let m = load32(bm, bi);
        let x = _mm256_shuffle_epi8(_mm256_set1_epi32(m as i32), shuf);
        let mask = _mm256_cmpeq_epi8(_mm256_and_si256(x, bits), bits);
        st256_v3(t, out, oi, _mm256_blendv_epi8(pv, qv, mask));
        oi += 32;
        bi += 4;
    }

    if (k - oi) >= 16 {
        let m = u32::from(load16(bm, bi));
        let x = _mm_shuffle_epi8(_mm_cvtsi32_si128(m as i32), _mm256_castsi256_si128(shuf));
        let b128 = _mm256_castsi256_si128(bits);
        let mask = _mm_cmpeq_epi8(_mm_and_si128(x, b128), b128);
        st128_v3(
            t,
            out,
            oi,
            _mm_blendv_epi8(_mm256_castsi256_si128(pv), _mm256_castsi256_si128(qv), mask),
        );
        oi += 16;
        bi += 2;
    }

    let rem = k - oi;
    if rem != 0 {
        let m = tail_bits_u64(bm, bi, rem) as u32;
        let x = _mm_shuffle_epi8(_mm_cvtsi32_si128(m as i32), _mm256_castsi256_si128(shuf));
        let b128 = _mm256_castsi256_si128(bits);
        let mask = _mm_cmpeq_epi8(_mm_and_si128(x, b128), b128);
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(
            &mut tmp,
            _mm_blendv_epi8(_mm256_castsi256_si128(pv), _mm256_castsi256_si128(qv), mask),
        );
        out[oi..k].copy_from_slice(&tmp[..rem]);
    }
}
