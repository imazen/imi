// Pure-safe (`#![forbid(unsafe_code)]`) x86_64 AVX-512 (V4x) & AVX2 (V3) PivCo decode kernels.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::{avx512,avx2}` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman x86 primitives, adapted to strictly disjoint ping-pong slices
// with zero raw pointers.

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{
    ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, load16, vert_split,
};

// Rank scratch carries 64 bytes of slack for full-width partition stores.
const RANK_SLACK: usize = 64;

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

/// Full-width store at a u16 offset. PivCo ranks are at most 65535 bytes, so
/// all valid partition offsets fit u16. When the backing scratch exposes the
/// full 64 KiB plus slack, LLVM can use that type range to prove the store in
/// bounds; small test slices use the ordinarily checked form.
#[attune(v4x, import_intrinsics)]
fn st512_u16(_t: X64V4xToken, s: &mut [u8], off: u16, v: __m512i) {
    if s.len() >= u16::MAX as usize + 64 {
        let a: &mut [u8; 64] = (&mut s[off as usize..off as usize + 64])
            .try_into()
            .unwrap();
        _mm512_storeu_si512(a, v);
    } else {
        st512(_t, s, off as usize, v);
    }
}

/// Load counterpart of [`st512_u16`].
#[attune(v4x, import_intrinsics)]
fn ld512_u16(_t: X64V4xToken, s: &[u8], off: u16) -> __m512i {
    if s.len() >= u16::MAX as usize + 64 {
        let a: &[u8; 64] = s[off as usize..off as usize + 64].try_into().unwrap();
        _mm512_loadu_si512(a)
    } else {
        ld512(_t, s, off as usize)
    }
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
// AVX-512 V4x encode kernels (gather / partition)
// ============================================================================

#[inline(always)]
fn low64(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[attune(v4x, import_intrinsics)]
fn ld512_padded(_t: X64V4xToken, s: &[u8], off: usize, len: usize) -> __m512i {
    if len >= 64 {
        let a: &[u8; 64] = s[off..off + 64].try_into().unwrap();
        _mm512_loadu_si512(a)
    } else {
        let mut tmp = [0u8; 64];
        tmp[..len].copy_from_slice(&s[off..off + len]);
        _mm512_loadu_si512(&tmp)
    }
}

/// Stores a full vector when the slice has 64 bytes of spare capacity; otherwise stores to a
/// temporary and copies only the `valid` compressed output bytes. The spare bytes a full
/// store may overwrite are internal scratch positions that later partition steps rewrite.
#[attune(v4x, import_intrinsics)]
fn st512_compact(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m512i, valid: usize) {
    if off + 64 <= s.len() {
        let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
        _mm512_storeu_si512(a, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        s[off..off + valid].copy_from_slice(&tmp[..valid]);
    }
}

/// Masked variant of `st512_compact` for the in-place left compaction. In the direct form the
/// mask is the lane-valid mask, exactly as upstream; in the tail fallback only the compressed
/// valid prefix is copied, which is the only part later reads can observe.
#[attune(v4x, import_intrinsics)]
fn st512_compact_masked(
    _t: X64V4xToken,
    s: &mut [u8],
    off: usize,
    mask: u64,
    v: __m512i,
    valid: usize,
) {
    if off + 64 <= s.len() {
        let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
        _mm512_mask_storeu_epi8(a, mask, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        s[off..off + valid].copy_from_slice(&tmp[..valid]);
    }
}

#[inline(always)]
fn store_bm(bm: &mut [u8], off: usize, bits: u64, _lanes: usize) {
    // Bitmap scratch has 64 bytes of slack, so the whole little-endian word can be
    // stored even for a short tail. Only ceil(lanes/8) leading bytes are observable.
    bm[off..off + 8].copy_from_slice(&bits.to_le_bytes());
}

/// Bitmap-store counterpart of [`st512_u16`]. At 64 ranks per bitmap byte the
/// largest u16-rank bitmap offset is below 8192.
#[inline(always)]
fn store_bm_u16(bm: &mut [u8], off: u16, bits: u64, lanes: usize) {
    if bm.len() >= 8192 + 8 {
        // Valid bitmap offsets are below 8192. The mask is a no-op for them and
        // gives LLVM a power-of-two range proof for the fixed-width store.
        let off = off & 0x1fff;
        bm[off as usize..off as usize + 8].copy_from_slice(&bits.to_le_bytes());
    } else {
        store_bm(bm, off as usize, bits, lanes);
    }
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_avx512(t: X64V4xToken, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    let n = src.len();
    if n == 0 {
        return 0;
    }
    let lut = [
        ld512(t, s2r, 0),
        ld512(t, s2r, 64),
        ld512(t, s2r, 128),
        ld512(t, s2r, 192),
    ];
    let mut mx = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 128 <= n {
        let r0 = lookup256_512(t, ld512(t, src, i), &lut);
        let r1 = lookup256_512(t, ld512(t, src, i + 64), &lut);
        st512(t, ranks, i, r0);
        st512(t, ranks, i + 64, r1);
        mx = _mm512_max_epu8(_mm512_max_epu8(r0, r1), mx);
        i += 128;
    }
    if i + 64 <= n {
        let r = lookup256_512(t, ld512(t, src, i), &lut);
        mx = _mm512_max_epu8(r, mx);
        st512(t, ranks, i, r);
        i += 64;
    }
    let mut tail_mx = 0u8;
    if i < n {
        let rem = n - i;
        let x = ld512_padded(t, src, i, rem);
        let r = lookup256_512(t, x, &lut);
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, r);
        ranks[i..n].copy_from_slice(&tmp[..rem]);
        tail_mx = tmp[..rem].iter().copied().max().unwrap_or(0);
    }
    let y = _mm256_max_epu8(
        _mm512_extracti64x4_epi64::<1>(mx),
        _mm512_castsi512_si256(mx),
    );
    let mut x = _mm_max_epu8(_mm256_extracti32x4_epi32::<1>(y), _mm256_castsi256_si128(y));
    x = _mm_max_epu8(_mm_srli_si128::<8>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<4>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<2>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<1>(x), x);
    (_mm_cvtsi128_si32(x) as u8).max(tail_mx)
}

/// Partitions `ranks` in place by `rank > thr`, compacting the right side into `right` and
/// writing the bitmap. Returns the right count.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_full_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n + RANK_SLACK <= ranks.len());
    assert!(n + RANK_SLACK <= right.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let (mut nr, mut nl) = (0u16, 0u16);
    let (mut i, mut bi) = (0u16, 0u16);
    // Counted loop, as upstream: the trip count form keeps the hot loop free of
    // the overflow/end recalculation LLVM emits for `while i + 64 <= n`.
    for _ in 0..n >> 6 {
        let v = ld512_u16(t, ranks, i);
        let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
        // Compare the inverse mask too. This is one more vector comparison than
        // bitwise-notting k, but avoids the much slower k-mask GPR round trip.
        let kl = _mm512_mask_cmple_epu8_mask(u64::MAX, v, vt);
        store_bm_u16(bm, bi, k, 64);
        let p = k.count_ones() as u16;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        st512_u16(t, right, nr, rv);
        nr += p;
        let lv = _mm512_mask_compress_epi8(v, kl, v);
        st512_u16(t, ranks, nl, lv);
        nl += 64 - p;
        i += 64;
        bi += 8;
    }
    let rem = n - i as usize;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i as usize, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        let kl = _mm512_mask_cmple_epu8_mask(kv, v, vt);
        store_bm_u16(bm, bi, k, rem);
        let p = k.count_ones() as u16;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        st512_u16(t, right, nr, rv);
        nr += p;
        let lv = _mm512_mask_compress_epi8(v, kl, v);
        st512_u16(t, ranks, nl, lv);
    }
    usize::from(nr)
}

/// Writes the right compaction and bitmap of `ranks`, leaving `ranks` unchanged.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_right_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n + RANK_SLACK <= right.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let (mut nr, mut i, mut bi) = (0u16, 0u16, 0u16);
    for _ in 0..n >> 6 {
        let v = ld512_u16(t, ranks, i);
        let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
        store_bm_u16(bm, bi, k, 64);
        let p = k.count_ones() as u16;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        st512_u16(t, right, nr, rv);
        nr += p;
        i += 64;
        bi += 8;
    }
    let rem = n - i as usize;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i as usize, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        store_bm_u16(bm, bi, k, rem);
        let p = k.count_ones() as u16;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        st512_u16(t, right, nr, rv);
        nr += p;
    }
    usize::from(nr)
}

/// Writes only the partition bitmap of `ranks` and returns the number of set bits.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_none_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let (mut nr, mut i, mut bi) = (0usize, 0u16, 0u16);
    for _ in 0..n >> 6 {
        let v = ld512_u16(t, ranks, i);
        let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
        store_bm_u16(bm, bi, k, 64);
        nr += k.count_ones() as usize;
        i += 64;
        bi += 8;
    }
    let rem = n - i as usize;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i as usize, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        store_bm_u16(bm, bi, k, rem);
        nr += k.count_ones() as usize;
    }
    nr
}

// ============================================================================
// AVX-512 V4x encode kernels (flat-region bit packing)
// ============================================================================

/// packShufD2: 4 VPERMB index vectors: codes k, k+4, ..., k+60.
static PACK_SHUF_D2: [[u8; 64]; 4] = table64!(4, |k, j| if j < 16 { (k + 4 * j) as u8 } else { 0 });
/// packShufD4: 2 VPERMB index vectors: even, odd codes.
static PACK_SHUF_D4: [[u8; 64]; 2] = table64!(2, |k, j| if j < 32 { (k + 2 * j) as u8 } else { 0 });
/// packCompact, indexed by D (3, 5, 6, 7): bytes 0..D-1 of each qword, then zero.
static PACK_COMPACT: [[u8; 64]; 8] = table64!(8, |d, j| {
    if matches!(d, 3 | 5 | 6 | 7) && j < 8 * d {
        (j / d * 8 + j % d) as u8
    } else {
        0
    }
});
/// packD3: qwords: masks A..D, multishift controls A..D.
const PACK_D3: [u64; 8] = [
    0x0000000700000007,
    0x0000070000000700,
    0x0007000000070000,
    0x0700000007000000,
    0x0000000000081C00,
    0x0000000000292105,
    0x00000000002E120A,
    0x0000000000331700,
];

#[derive(Clone, Copy)]
struct PackGroup {
    a: [__m512i; 4],
    c3: [__m512i; 4],
    cmp: __m512i,
}

#[attune(v4x, import_intrinsics)]
fn pack_group_of<const D: usize>(_t: X64V4xToken) -> PackGroup {
    let z = _mm512_setzero_si512();
    let mut g = PackGroup {
        a: [z; 4],
        c3: [z; 4],
        cmp: z,
    };
    match D {
        2 => {
            for (a, tab) in g.a.iter_mut().zip(&PACK_SHUF_D2) {
                *a = _mm512_loadu_si512(tab);
            }
        }
        4 => {
            for (a, tab) in g.a.iter_mut().zip(&PACK_SHUF_D4) {
                *a = _mm512_loadu_si512(tab);
            }
        }
        3 => {
            for k in 0..4 {
                g.a[k] = _mm512_set1_epi64(PACK_D3[k] as i64);
                g.c3[k] = _mm512_set1_epi64(PACK_D3[4 + k] as i64);
            }
            g.cmp = _mm512_loadu_si512(&PACK_COMPACT[D]);
        }
        5..=7 => {
            g.cmp = _mm512_loadu_si512(&PACK_COMPACT[D]);
            g.a[0] = _mm512_set1_epi16(((1 << D) << 8 | 1) as i16);
            g.a[1] = _mm512_set1_epi32((1 << (2 * D)) << 16 | 1);
            g.a[2] = _mm512_set1_epi64(((1u64 << (4 * D)) - 1) as i64);
        }
        _ => {}
    }
    g
}

/// Packs the 64 codes in cb (zero past the valid ones) into the low 8*D bytes.
#[attune(v4x, import_intrinsics)]
fn pack_group<const D: usize>(_t: X64V4xToken, g: &PackGroup, cb: __m512i) -> __m512i {
    match D {
        2 => {
            let g0 = _mm512_permutexvar_epi8(g.a[0], cb);
            let g1 = _mm512_slli_epi32::<2>(_mm512_permutexvar_epi8(g.a[1], cb));
            let g2 = _mm512_slli_epi32::<4>(_mm512_permutexvar_epi8(g.a[2], cb));
            let g3 = _mm512_slli_epi32::<6>(_mm512_permutexvar_epi8(g.a[3], cb));
            _mm512_or_si512(_mm512_ternarylogic_epi32::<0xFE>(g0, g1, g2), g3)
        }
        4 => {
            let g0 = _mm512_permutexvar_epi8(g.a[0], cb);
            let g1 = _mm512_slli_epi32::<4>(_mm512_permutexvar_epi8(g.a[1], cb));
            _mm512_or_si512(g0, g1)
        }
        3 => {
            let g0 = _mm512_multishift_epi64_epi8(g.c3[0], _mm512_and_si512(g.a[0], cb));
            let g1 = _mm512_multishift_epi64_epi8(g.c3[1], _mm512_and_si512(g.a[1], cb));
            let g2 = _mm512_multishift_epi64_epi8(g.c3[2], _mm512_and_si512(g.a[2], cb));
            let g3 = _mm512_multishift_epi64_epi8(g.c3[3], _mm512_and_si512(g.a[3], cb));
            let o = _mm512_or_si512(_mm512_ternarylogic_epi32::<0xFE>(g0, g1, g2), g3);
            _mm512_permutexvar_epi8(g.cmp, o)
        }
        8 => cb,
        _ => {
            // ryg multiply-as-shift pyramid (pack_d5..7_avx512).
            let x = _mm512_maddubs_epi16(g.a[0], cb);
            let x = _mm512_madd_epi16(x, g.a[1]);
            let xs = _mm512_srl_epi64(x, _mm_cvtsi64_si128((32 - 4 * D) as i64));
            let x = _mm512_ternarylogic_epi64::<0xE4>(x, xs, g.a[2]);
            _mm512_permutexvar_epi8(g.cmp, x)
        }
    }
}

/// Masked byte store of the first `nbytes` of a packed vector. Uses the direct masked store
/// when 64 bytes of output allocation exist; otherwise stages through a temporary. Only the
/// masked bytes are ever written in the direct form.
#[attune(v4x, import_intrinsics)]
fn st512_pack_masked(
    _t: X64V4xToken,
    dst: &mut [u8],
    off: usize,
    mask: u64,
    v: __m512i,
    nbytes: usize,
) {
    if off + 64 <= dst.len() {
        let a: &mut [u8; 64] = (&mut dst[off..off + 64]).try_into().unwrap();
        _mm512_mask_storeu_epi8(a, mask, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        dst[off..off + nbytes].copy_from_slice(&tmp[..nbytes]);
    }
}

/// Packs vertical blocks of 8*64 values. In each block, code v sits in lane v%64 at bits
/// D*(v/64); lane l's D bytes are stored at a stride of 64.
#[attune(v4x, import_intrinsics)]
fn vert_pack512<const D: usize>(
    t: X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    blocks: usize,
    neg: __m512i,
) {
    for b in 0..blocks {
        let sb = &src[b * 512..];
        let db = &mut dst[b * 64 * D..];
        let mut cols = [neg; 8];
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = _mm512_add_epi8(ld512(t, sb, s * 64), neg);
            if off == 0 {
                cols[j] = v;
            } else {
                let x = _mm512_sll_epi16(v, _mm_cvtsi64_si128(off as i64));
                cols[j] = _mm512_ternarylogic_epi32::<0xF8>(
                    cols[j],
                    x,
                    _mm512_set1_epi8((0xFFu8 << off) as i8),
                );
                if off + D > 8 {
                    cols[j + 1] = _mm512_and_si512(
                        _mm512_srl_epi16(v, _mm_cvtsi64_si128((8 - off) as i64)),
                        _mm512_set1_epi8((0xFFu8 >> (8 - off)) as i8),
                    );
                }
            }
        });
        for (j, &c) in cols.iter().enumerate().take(D) {
            st512(t, db, j * 64, c);
        }
    }
}

/// The 16-lane vertical-block form of [`vert_pack512`].
#[attune(v4x, import_intrinsics)]
fn vert_pack128<const D: usize>(
    t: X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    blocks: usize,
    neg: __m128i,
) {
    for b in 0..blocks {
        let sb = &src[b * 128..];
        let db = &mut dst[b * 16 * D..];
        let mut cols = [neg; 8];
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = _mm_add_epi8(ld128_512(t, sb, s * 16), neg);
            if off == 0 {
                cols[j] = v;
            } else {
                let x = _mm_sll_epi16(v, _mm_cvtsi64_si128(off as i64));
                cols[j] = _mm_ternarylogic_epi32::<0xF8>(
                    cols[j],
                    x,
                    _mm_set1_epi8((0xFFu8 << off) as i8),
                );
                if off + D > 8 {
                    cols[j + 1] = _mm_and_si128(
                        _mm_srl_epi16(v, _mm_cvtsi64_si128((8 - off) as i64)),
                        _mm_set1_epi8((0xFFu8 >> (8 - off)) as i8),
                    );
                }
            }
        });
        for (j, &c) in cols.iter().enumerate().take(D) {
            st128_512(t, db, j * 16, c);
        }
    }
}

/// Packs codes in natural order, 64 per iteration plus one padded tail.
#[attune(v4x, import_intrinsics)]
fn nat_pack512<const D: usize>(t: X64V4xToken, dst: &mut [u8], src: &[u8], neg: __m512i) {
    let mut n = src.len();
    if n == 0 {
        return;
    }
    let g = pack_group_of::<D>(t);
    let ks = low64(8 * D);
    let (mut si, mut di) = (0usize, 0usize);
    while n >= 64 {
        let cb = _mm512_add_epi8(ld512(t, src, si), neg);
        let p = pack_group::<D>(t, &g, cb);
        match D {
            2 => {
                let a: &mut [u8; 16] = (&mut dst[di..di + 16]).try_into().unwrap();
                _mm_storeu_si128(a, _mm512_castsi512_si128(p));
            }
            4 => {
                let a: &mut [u8; 32] = (&mut dst[di..di + 32]).try_into().unwrap();
                _mm256_storeu_si256(a, _mm512_castsi512_si256(p));
            }
            8 => st512(t, dst, di, p),
            _ => st512_pack_masked(t, dst, di, ks, p, 8 * D),
        }
        si += 64;
        di += 8 * D;
        n -= 64;
    }
    if n != 0 {
        let rem = n;
        let mut inp = [0u8; 64];
        inp[..rem].copy_from_slice(&src[si..si + rem]);
        let x = _mm512_loadu_si512(&inp);
        let kv = low64(rem);
        let cb = _mm512_maskz_add_epi8(kv, x, neg);
        let p = pack_group::<D>(t, &g, cb);
        let bytes = (rem * D).div_ceil(8);
        let k = if D == 8 { kv } else { low64(bytes) };
        st512_pack_masked(t, dst, di, k, p, bytes);
    }
}

#[attune(v4x, import_intrinsics)]
fn pack_d_avx512<const D: usize>(t: X64V4xToken, dst: &mut [u8], ranks: &[u8], base: u8) {
    let n = ranks.len();
    let (n512, n128) = vert_split(n, D as u8);
    let neg = _mm512_set1_epi8(base.wrapping_neg() as i8);
    let (mut so, mut dof) = (0usize, 0usize);
    if D < 8 && (n512 | n128) != 0 {
        vert_pack512::<D>(t, &mut dst[dof..], &ranks[so..], n512 / 512, neg);
        so += n512;
        dof += n512 * D / 8;
        vert_pack128::<D>(
            t,
            &mut dst[dof..],
            &ranks[so..],
            n128 / 128,
            _mm512_castsi512_si128(neg),
        );
        so += n128;
        dof += n128 * D / 8;
    }
    nat_pack512::<D>(t, &mut dst[dof..], &ranks[so..], neg);
}

/// Packs `ranks[i]-base` in the exact PivCo vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_avx512(t: X64V4xToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() || !(2..=8).contains(&d) {
        return;
    }
    match d {
        2 => pack_d_avx512::<2>(t, dst, ranks, base),
        3 => pack_d_avx512::<3>(t, dst, ranks, base),
        4 => pack_d_avx512::<4>(t, dst, ranks, base),
        5 => pack_d_avx512::<5>(t, dst, ranks, base),
        6 => pack_d_avx512::<6>(t, dst, ranks, base),
        7 => pack_d_avx512::<7>(t, dst, ranks, base),
        _ => pack_d_avx512::<8>(t, dst, ranks, base),
    }
}

// ============================================================================
// AVX-512 GFNI/BITALG byte histogram
// ============================================================================
//
// A safe port of the histogram idea used by upstream MinLZ (itself a port of Harold
// Aptroot's MIT-licensed AVX-512 histogram). Bytes are binned by their top two bits with
// VPCOMPRESSB; within a bin, the low six bits select bit positions in per-row one-bit
// vectors. Full adders and an 8x8 bit transpose turn those bit planes into byte counts.
//
// Unlike upstream this walks unaligned rows and pads only the final partial row with
// zeroes, subtracting that padding from symbol zero at the end. The resulting counts are
// identical, while the safe implementation avoids upstream's raw-pointer alignment games.

const HIST_BIN_SIZE: usize = 16 << 10;
const HIST_BIN_LIMIT: usize = HIST_BIN_SIZE - 64;
/// Bin pitch with sixty-four bytes of store slack. Count masking is a no-op
/// under the kernel's bounds, but proves the full-vector stores in range.
const HIST_BIN_STRIDE: usize = HIST_BIN_SIZE + 64;
/// 1023 rows of 64 bytes: no u16 counter of one round can overflow.
const HIST_ROUND_ROWS: usize = 1023;
/// Four stride-spaced bins plus enough slack to 64-byte align their base.
pub(crate) const HIST_SCRATCH: usize = 4 * HIST_BIN_STRIDE + 64;

macro_rules! hist_table64 {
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

static HIST_TRANSPOSE: [[u8; 64]; 1] = hist_table64!(1, |_k, i| (i % 8 * 8 + i / 8) as u8);

struct HistConsts {
    aff: __m512i,
    gf: __m512i,
    one: __m512i,
    lo8: __m512i,
    tp: __m512i,
    top2: __m512i,
    b40: __m512i,
    b80: __m512i,
}

#[attune(v4x, import_intrinsics)]
fn hist_consts(t: X64V4xToken) -> HistConsts {
    HistConsts {
        aff: _mm512_set1_epi64(0x2010010204080000),
        gf: _mm512_set1_epi64(0x8040201008040201u64 as i64),
        one: _mm512_set1_epi64(1),
        lo8: _mm512_set1_epi16(0xFF),
        tp: ld512(t, &HIST_TRANSPOSE[0], 0),
        top2: _mm512_set1_epi8(0xC0u8 as i8),
        b40: _mm512_set1_epi8(0x40),
        b80: _mm512_set1_epi8(0x80u8 as i8),
    }
}

/// HIST_FA: returns (majority(a,b,c), a^b^c), in upstream's operand order.
#[attune(v4x, import_intrinsics)]
fn hist_fa(_t: X64V4xToken, a: __m512i, b: __m512i, c: __m512i) -> (__m512i, __m512i) {
    let c = _mm512_ternarylogic_epi32::<0x96>(c, b, a);
    (_mm512_ternarylogic_epi32::<0xB2>(b, c, a), c)
}

#[attune(v4x, import_intrinsics)]
fn hist_transpose(_t: X64V4xToken, c: &HistConsts, v: __m512i) -> __m512i {
    let v = _mm512_permutexvar_epi8(c.tp, v);
    _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(c.gf, v))
}

/// Bins a row whose bytes are all below 0x40. Every byte goes to bin zero, so no
/// compress or mask-count chain is needed.
#[attune(v4x, import_intrinsics)]
fn hist_bin1(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let x = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    st512(t, bins, cnt[0] & (HIST_BIN_SIZE - 1), x);
    cnt[0] += 64;
}

/// Bins a row whose bytes are all below 0x80 into bins zero and one.
#[attune(v4x, import_intrinsics)]
fn hist_bin2(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let k6 = _mm512_test_epi8_mask(c.b40, d);
    let k0 = _mm512_testn_epi8_mask(c.b40, d);
    let x = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    st512(
        t,
        bins,
        cnt[0] & (HIST_BIN_SIZE - 1),
        _mm512_mask_compress_epi8(x, k0, x),
    );
    st512(
        t,
        bins,
        HIST_BIN_STRIDE + (cnt[1] & (HIST_BIN_SIZE - 1)),
        _mm512_mask_compress_epi8(x, k6, x),
    );
    let p = k6.count_ones() as usize;
    cnt[1] += p;
    cnt[0] += 64 - p;
}

/// Bins one full 64-byte row by its top two bits. Every cnt entry is at most
/// HIST_BIN_LIMIT, so each full-vector store has 64 bytes of room even when only its
/// compressed prefix is meaningful.
#[attune(v4x, import_intrinsics)]
fn hist_bin4(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let top = _mm512_and_si512(c.top2, d);
    let ks = [
        _mm512_testn_epi8_mask(top, top),
        _mm512_cmpeq_epi8_mask(c.b40, top),
        _mm512_cmpeq_epi8_mask(c.b80, top),
        _mm512_cmpeq_epi8_mask(c.top2, top),
    ];
    let d = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    for (i, (&k, n)) in ks.iter().zip(cnt.iter_mut()).enumerate() {
        let v = _mm512_mask_compress_epi8(d, k, d);
        st512(t, bins, i * HIST_BIN_STRIDE + (*n & (HIST_BIN_SIZE - 1)), v);
        *n += k.count_ones() as usize;
    }
}

/// Consumes one bin of nb transformed six-bit morsels into hp's 64 u16 counters.
/// rows is exactly the 256 fixed rows of a bin.
#[attune(v4x, import_intrinsics)]
fn hist_consume(
    t: X64V4xToken,
    c: &HistConsts,
    rows_buf: &mut [[u8; 64]],
    nb: usize,
    hp: &mut [u16; 64],
) {
    let tail = nb & 63;
    if tail != 0 {
        rows_buf[nb >> 6][tail..].fill(0xFF);
    }
    let mut rows = nb.div_ceil(64);
    let mut rowi = 0usize;
    let z = _mm512_setzero_si512();
    let (mut h0, mut h1, mut w0, mut w1, mut w2) = (z, z, z, z, z);
    loop {
        let mr = rows.min(31); // 31 rows of popcounts <= 8 fit a byte
        rows -= mr;
        let mut w = z;
        for _ in 0..mr {
            let row = &rows_buf[rowi];
            rowi += 1;
            let mut x = [z; 8];
            for (r, x) in x.iter_mut().enumerate() {
                let bytes: &[u8; 8] = row[8 * r..8 * r + 8].try_into().unwrap();
                let m = _mm_cvtsi64_si128(i64::from_le_bytes(*bytes));
                *x = _mm512_sllv_epi64(c.one, _mm512_cvtepu8_epi64(m));
            }
            let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
            let (x1, x2) = hist_fa(t, x0, x1, x2);
            let (x4, x5) = hist_fa(t, x3, x4, x5);
            let (x7, n0) = hist_fa(t, x6, x7, w0);
            let (x5, n0) = hist_fa(t, x2, x5, n0);
            let (x4, x7) = hist_fa(t, x1, x4, x7);
            let (x5, n1) = hist_fa(t, x7, x5, w1);
            let (w3, n2) = hist_fa(t, x5, x4, w2);
            (w0, w1, w2) = (n0, n1, n2);
            w = _mm512_add_epi8(hist_transpose(t, c, w3), w);
        }
        h0 = _mm512_add_epi16(_mm512_and_si512(c.lo8, w), h0);
        h1 = _mm512_add_epi16(_mm512_srli_epi16::<8>(w), h1);
        if rows == 0 {
            break;
        }
    }
    let (t1, t2) = (hist_transpose(t, c, w1), hist_transpose(t, c, w2));
    let w0 = _mm512_add_epi8(_mm512_add_epi8(hist_transpose(t, c, w0), t1), t1);
    let w0 = _mm512_add_epi8(_mm512_slli_epi64::<2>(t2), w0);
    let h0 = _mm512_add_epi16(_mm512_and_si512(c.lo8, w0), _mm512_slli_epi16::<3>(h0));
    let h1 = _mm512_add_epi16(_mm512_srli_epi16::<8>(w0), _mm512_slli_epi16::<3>(h1));
    let (lo, hi) = hp.split_at_mut(32);
    let hp0: &mut [u16; 32] = lo.try_into().unwrap();
    let hp1: &mut [u16; 32] = hi.try_into().unwrap();
    let cur0 = _mm512_loadu_si512(&*hp0);
    let cur1 = _mm512_loadu_si512(&*hp1);
    _mm512_storeu_si512(hp0, _mm512_add_epi16(cur0, h0));
    _mm512_storeu_si512(hp1, _mm512_add_epi16(cur1, h1));
}

/// Consumes bins holding at least thr bytes.
#[attune(v4x, import_intrinsics)]
fn hist_flush(
    t: X64V4xToken,
    c: &HistConsts,
    bins: &mut [u8],
    cnt: &mut [usize; 4],
    thr: usize,
    h16: &mut [u16; 256],
) {
    for (b, (n, hp)) in cnt
        .iter_mut()
        .zip(h16.as_chunks_mut::<64>().0.iter_mut())
        .enumerate()
    {
        if *n >= thr {
            let bin = &mut bins[b * HIST_BIN_STRIDE..b * HIST_BIN_STRIDE + HIST_BIN_SIZE];
            let (rows, rest) = bin.as_chunks_mut::<64>();
            debug_assert!(rest.is_empty());
            hist_consume(t, c, rows, *n, hp);
            *n = 0;
        }
    }
}

/// Widens and adds one round's u16 counts into h.
#[attune(v4x, import_intrinsics)]
fn hist_widen(_t: X64V4xToken, h: &mut [u32; 256], h16: &[u16; 256]) {
    let lo16 = _mm512_set1_epi32(0xFFFF);
    for (o, v) in h
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(h16.as_chunks::<32>().0)
    {
        let vv = _mm512_loadu_si512(v);
        let (lo_o, hi_o) = o.split_at_mut(16);
        let o0: &mut [u32; 16] = lo_o.try_into().unwrap();
        let o1: &mut [u32; 16] = hi_o.try_into().unwrap();
        let lo = _mm512_add_epi32(_mm512_loadu_si512(&*o0), _mm512_and_si512(lo16, vv));
        let hi = _mm512_add_epi32(_mm512_loadu_si512(&*o1), _mm512_srli_epi32::<16>(vv));
        _mm512_storeu_si512(o0, lo);
        _mm512_storeu_si512(o1, hi);
    }
}

/// Adds the byte counts of src to h. scratch must have at least HIST_SCRATCH bytes.
#[attune(wrap, import_intrinsics)]
pub(crate) fn histogram_avx512(t: X64V4xToken, h: &mut [u32; 256], src: &[u8], scratch: &mut [u8]) {
    if src.is_empty() {
        return;
    }
    assert!(scratch.len() >= HIST_SCRATCH);
    let align = (scratch.as_ptr() as usize).wrapping_neg() & 63;
    let bins_len = 4 * HIST_BIN_STRIDE;
    let bins = &mut scratch[align..align + bins_len];
    let c = hist_consts(t);

    // Align the vector rows to cache lines. The short edge pieces are counted
    // directly; full rows then use aligned loads, matching the upstream kernel's
    // important property without masked raw-memory loads.
    let src_off = src.as_ptr() as usize & 63;
    let prefix = ((64 - src_off) & 63).min(src.len());
    for &b in &src[..prefix] {
        h[usize::from(b)] += 1;
    }
    let rest = &src[prefix..];
    let body_len = rest.len() & !63;
    let body = &rest[..body_len];
    for &b in &rest[body_len..] {
        h[usize::from(b)] += 1;
    }

    let mut pos = 0usize;
    let mut h16 = [0u16; 256];
    while pos < body.len() {
        h16.fill(0);
        let mut cnt = [0usize; 4];
        let rows = ((body.len() - pos) / 64).min(HIST_ROUND_ROWS);
        let round = &body[pos..pos + rows * 64];
        let mut row = 0usize;
        // Keep rows in specialized one/two/four-bin loops as upstream does.
        // Loading the next row before the current row's stores hides much of
        // the load latency, and long same-class input runs avoid reclassifying
        // every row through the complete branch ladder.
        'recheck: while row < rows {
            let mx = cnt.into_iter().fold(0, usize::max);
            if mx >= HIST_BIN_LIMIT {
                hist_flush(t, &c, bins, &mut cnt, HIST_BIN_LIMIT, &mut h16);
                continue;
            }
            let mut left = (((HIST_BIN_LIMIT - mx) >> 6) + 1).min(rows - row);
            let mut d;
            loop {
                d = ld512(t, round, 64 * row);
                if _mm512_test_epi8_mask(c.top2, d) != 0 {
                    break;
                }
                hist_bin1(t, &c, d, bins, &mut cnt);
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
            loop {
                let ahead_row = (row + 1).min(rows - 1);
                let nxt = ld512(t, round, 64 * ahead_row);
                if _mm512_movepi8_mask(d) != 0 {
                    break;
                }
                hist_bin2(t, &c, d, bins, &mut cnt);
                d = nxt;
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
            loop {
                let ahead_row = (row + 1).min(rows - 1);
                let nxt = ld512(t, round, 64 * ahead_row);
                hist_bin4(t, &c, d, bins, &mut cnt);
                d = nxt;
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
        }
        hist_flush(t, &c, bins, &mut cnt, 1, &mut h16);
        hist_widen(t, h, &h16);
        pos += rows * 64;
    }
}
// ============================================================================
// AVX2 encode kernels
// ============================================================================

#[allow(clippy::type_complexity)]
const fn p16_tabs() -> ([[u8; 16]; 256], [[u8; 32]; 256], [[u8; 16]; 256]) {
    let (mut ta, mut tb, mut tc) = ([[0; 16]; 256], [[0; 32]; 256], [[0x80; 16]; 256]);
    let mut m = 0;
    while m < 256 {
        let (mut al, mut ar, mut bl, mut br, mut nr) = (0usize, 15usize, 8usize, 15usize, 0usize);
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                ta[m][ar] = k as u8;
                tb[m][br] = 8 + k as u8;
                tc[m][nr] = k as u8;
                ar -= 1;
                br -= 1;
                nr += 1;
            } else {
                ta[m][al] = k as u8;
                tb[m][bl] = 8 + k as u8;
                al += 1;
                bl += 1;
            }
            k += 1;
        }
        m += 1;
    }
    (ta, tb, tc)
}

const fn pre_r() -> [[[u8; 16]; 256]; 9] {
    let mut t = [[[0x80; 16]; 256]; 9];
    let mut nlo = 0;
    while nlo < 9 {
        let mut m = 0;
        while m < 256 {
            let (mut pos, mut k) = (nlo, 0);
            while k < 8 {
                if (m >> k) & 1 != 0 {
                    t[nlo][m][pos] = 8 + k as u8;
                    pos += 1;
                }
                k += 1;
            }
            m += 1;
        }
        nlo += 1;
    }
    t
}

#[allow(clippy::type_complexity)]
const P16T: ([[u8; 16]; 256], [[u8; 32]; 256], [[u8; 16]; 256]) = p16_tabs();
static P16A: [[u8; 16]; 256] = P16T.0;
static P16B: [[u8; 32]; 256] = P16T.1;
static CTABR: [[u8; 16]; 256] = P16T.2;
static PRER: [[[u8; 16]; 256]; 9] = pre_r();

#[attune(v3, import_intrinsics)]
fn ld256_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m256i {
    let a: &[u8; 32] = s[off..off + 32].try_into().unwrap();
    _mm256_loadu_si256(a)
}

#[attune(v3, import_intrinsics)]
fn mask32_v3(_t: X64V3Token, v: __m256i, thr: __m256i) -> u32 {
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(thr, _mm256_max_epu8(v, thr))) as u32)
}

#[attune(v3, import_intrinsics)]
fn mask16_v3(_t: X64V3Token, v: __m128i, thr: __m128i) -> u32 {
    (_mm_movemask_epi8(_mm_cmpeq_epi8(thr, _mm_max_epu8(v, thr))) as u32) ^ 0xFFFF
}

/// Compacts 16 lanes as upstream's x86 `P16`: lefts forward from lane zero,
/// rights backward from lane fifteen.
#[attune(v3, import_intrinsics)]
fn p16_v3(_t: X64V3Token, v: __m128i, m: u32, sh: u32) -> __m128i {
    let a = ((m >> sh) & 0xFF) as usize;
    let b = ((m >> (sh + 8)) & 0xFF) as usize;
    let off = (a as u32).count_ones() as usize;
    let tb: &[u8; 16] = P16B[b][off..off + 16].try_into().unwrap();
    let av = _mm_loadu_si128(&P16A[a]);
    let bv = _mm_loadu_si128(tb);
    _mm_shuffle_epi8(v, _mm_or_si128(av, bv))
}

/// Compacts the right lanes of v in order to its low lanes.
#[attune(v3, import_intrinsics)]
fn pc16_v3(_t: X64V3Token, v: __m128i, m: u32, sh: u32) -> __m128i {
    let a = ((m >> sh) & 0xFF) as usize;
    let b = ((m >> (sh + 8)) & 0xFF) as usize;
    let pre = &PRER[(a as u32).count_ones() as usize][b];
    let av = _mm_loadu_si128(&CTABR[a]);
    let pv = _mm_loadu_si128(pre);
    _mm_shuffle_epi8(v, _mm_min_epu8(av, pv))
}

const PART_KIND_FULL: u8 = 0;
const PART_KIND_RIGHT: u8 = 1;
const PART_KIND_NONE: u8 = 2;

/// Scalar tail for the AVX2 partition kernels. `i` is a multiple of 16, hence
/// bitmap-byte aligned.
fn part_tail_scalar<const KIND: u8>(
    n: usize,
    mut i: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
    mut nl: usize,
    mut nr: usize,
) -> usize {
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        if KIND != PART_KIND_NONE {
            right[nr] = v;
        }
        if KIND == PART_KIND_FULL {
            ranks[nl] = v;
        }
        nr += g;
        nl += g ^ 1;
        i += 1;
    }
    nr
}

#[attune(v3, import_intrinsics)]
fn part_avx2<const KIND: u8>(
    t: X64V3Token,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let (mut i, mut nl, mut nr, mut bi) = (0usize, 0usize, 0usize, 0usize);

    while i + 32 <= n {
        let v0 = ld256_v3(t, ranks, i);
        let m = mask32_v3(t, v0, vthr);
        bm[bi..bi + 4].copy_from_slice(&m.to_le_bytes());
        if KIND != PART_KIND_NONE {
            let lo = (m & 0xFFFF).count_ones() as usize;
            let x0 = _mm256_castsi256_si128(v0);
            let x1 = ld128_v3(t, ranks, i + 16);
            if KIND == PART_KIND_FULL {
                // Full stores overlap: the next store overwrites the bytes after
                // the compacted lefts/right. Slack follows the final store.
                let c = p16_v3(t, x0, m, 0);
                st128_v3(t, ranks, nl, c);
                st128_v3(t, right, nr, _mm_shuffle_epi8(c, rev));
                let c = p16_v3(t, x1, m, 16);
                st128_v3(t, ranks, nl + 16 - lo, c);
                st128_v3(t, right, nr + lo, _mm_shuffle_epi8(c, rev));
            } else {
                st128_v3(t, right, nr, pc16_v3(t, x0, m, 0));
                st128_v3(t, right, nr + lo, pc16_v3(t, x1, m, 16));
            }
        }
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 32 - pc;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = ld128_v3(t, ranks, i);
        let m = mask16_v3(t, v, thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        if KIND == PART_KIND_FULL {
            let c = p16_v3(t, v, m, 0);
            st128_v3(t, ranks, nl, c);
            st128_v3(t, right, nr, _mm_shuffle_epi8(c, rev));
        } else if KIND == PART_KIND_RIGHT {
            st128_v3(t, right, nr, pc16_v3(t, v, m, 0));
        }
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 16 - pc;
        i += 16;
    }
    part_tail_scalar::<KIND>(n, i, ranks, right, bm, thr, nl, nr)
}

/// Partitions `ranks` in place by `rank > thr`, compacting the right side into `right`.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_full_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    part_avx2::<PART_KIND_FULL>(t, n, ranks, right, bm, thr)
}

/// Partitions without compacting the left side.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_right_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    part_right_readonly(t, n, ranks, right, bm, thr)
}

#[attune(v3, import_intrinsics)]
fn part_right_readonly(
    t: X64V3Token,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    // Copying the whole input would defeat the kernel. The vector loop never
    // writes ranks, so use a tiny mutable adapter only to reuse its control flow.
    // SAFETY-free aliasing rules prevent casting away immutability, therefore the
    // body is repeated in scalar/vector form here rather than transmuted.
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let (mut i, mut nr, mut bi) = (0usize, 0usize, 0usize);
    while i + 32 <= n {
        let v0 = ld256_v3(t, ranks, i);
        let m = mask32_v3(t, v0, vthr);
        bm[bi..bi + 4].copy_from_slice(&m.to_le_bytes());
        let lo = (m & 0xFFFF).count_ones() as usize;
        let x0 = _mm256_castsi256_si128(v0);
        let x1 = ld128_v3(t, ranks, i + 16);
        st128_v3(t, right, nr, pc16_v3(t, x0, m, 0));
        st128_v3(t, right, nr + lo, pc16_v3(t, x1, m, 16));
        nr += m.count_ones() as usize;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = ld128_v3(t, ranks, i);
        let m = mask16_v3(t, v, thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        st128_v3(t, right, nr, pc16_v3(t, v, m, 0));
        nr += m.count_ones() as usize;
        i += 16;
    }
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        right[nr] = v;
        nr += g;
        i += 1;
    }
    nr
}

/// Writes only the bitmap and returns the right count.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_none_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let (mut i, mut nr, mut bi) = (0usize, 0usize, 0usize);
    while i + 32 <= n {
        let m = mask32_v3(t, ld256_v3(t, ranks, i), vthr);
        bm[bi..bi + 4].copy_from_slice(&m.to_le_bytes());
        nr += m.count_ones() as usize;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let m = mask16_v3(t, ld128_v3(t, ranks, i), thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        nr += m.count_ones() as usize;
        i += 16;
    }
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let g = usize::from(ranks[i] > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        nr += g;
        i += 1;
    }
    nr
}

/// The byte-shuffle controls that compact each 128-bit lane's packed qwords
/// for multiply-as-shift natural packing.
static RYG_CMP_BYTES: [[u8; 32]; 9] = {
    let mut t = [[0x80u8; 32]; 9];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 32 {
            let e = k % 16;
            t[d][k] = if e < d {
                e as u8
            } else if e < 2 * d {
                (8 + e - d) as u8
            } else {
                0x80
            };
            k += 1;
        }
        d += 1;
    }
    t
};

#[attune(v3, import_intrinsics)]
fn sll16_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    _mm256_sll_epi16(v, _mm_cvtsi64_si128(n as i64))
}

#[attune(v3, import_intrinsics)]
fn srl16_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    _mm256_srl_epi16(v, _mm_cvtsi64_si128(n as i64))
}

#[attune(v3, import_intrinsics)]
fn srl64_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    _mm256_srl_epi64(v, _mm_cvtsi64_si128(n as i64))
}

#[attune(v3, import_intrinsics)]
fn ldw_v3(t: X64V3Token, s: &[u8], off: usize, w: usize) -> __m256i {
    if w == 32 {
        ld256_v3(t, s, off)
    } else {
        _mm256_castsi128_si256(ld128_v3(t, s, off))
    }
}

#[attune(v3, import_intrinsics)]
fn stw_v3(t: X64V3Token, s: &mut [u8], off: usize, w: usize, v: __m256i) {
    if w == 32 {
        st256_v3(t, s, off, v);
    } else {
        st128_v3(t, s, off, _mm256_castsi256_si128(v));
    }
}

/// Packs one vertical-block body. Code `s*stride+l` contributes D bits at
/// bit offset `s*D` of output lane l.
#[attune(v3, import_intrinsics)]
fn vert_body_v3<const D: usize>(
    t: X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    w: usize,
    stride: usize,
    off: usize,
    base: __m256i,
) {
    let mut cols = [_mm256_setzero_si256(); 8];
    unroll8!(s => {
        let (j, o) = ((s * D) >> 3, (s * D) & 7);
        let v = _mm256_subs_epu8(ldw_v3(t, src, stride * s + off, w), base);
        if o == 0 {
            cols[j] = v;
        } else {
            let hi_mask = _mm256_set1_epi8(((0xFFu16 << o) as u8) as i8);
            let x = _mm256_and_si256(sll16_v3(t, v, o), hi_mask);
            cols[j] = _mm256_or_si256(cols[j], x);
            if o + D > 8 {
                let lo_mask = _mm256_set1_epi8(((0xFFu16 >> (8 - o)) as u8) as i8);
                cols[j + 1] = _mm256_and_si256(srl16_v3(t, v, 8 - o), lo_mask);
            }
        }
    });
    for (j, &c) in cols.iter().enumerate().take(D) {
        stw_v3(t, dst, stride * j + off, w, c);
    }
}

/// Turns 16 or 32 codes in v into 2D packed bytes per 128-bit lane (or the
/// natural byte order for D=4/8), using upstream's multiply-as-shift form.
#[attune(v3, import_intrinsics)]
fn code16_v3<const D: usize>(t: X64V3Token, v: __m256i) -> __m256i {
    match D {
        8 => v,
        4 => {
            let v = _mm256_maddubs_epi16(_mm256_set1_epi16(0x1001), v);
            _mm256_packus_epi16(v, v)
        }
        _ => {
            let c0 = _mm256_set1_epi16((1usize | (1usize << (D + 8))) as i16);
            let c1 = _mm256_set1_epi32((1usize | (1usize << (2 * D + 16))) as i32);
            let c3 = _mm256_set1_epi64x(((1u64 << (4 * D)) - 1) as i64);
            let v = _mm256_madd_epi16(_mm256_maddubs_epi16(c0, v), c1);
            let xs = _mm256_andnot_si256(c3, srl64_v3(t, v, 32 - 4 * D));
            let v = _mm256_or_si256(_mm256_and_si256(v, c3), xs);
            let cmp = _mm256_loadu_si256(&RYG_CMP_BYTES[D]);
            _mm256_shuffle_epi8(v, cmp)
        }
    }
}

#[attune(v3, import_intrinsics)]
fn store_exact_v3(_t: X64V3Token, dst: &mut [u8], off: usize, n: usize, v: __m128i) {
    let mut tmp = [0u8; 16];
    _mm_storeu_si128(&mut tmp, v);
    dst[off..off + n].copy_from_slice(&tmp[..n]);
}

/// Natural-order packing for the tail of a flat region.
#[attune(v3, import_intrinsics)]
fn natural_v3<const D: usize>(t: X64V3Token, dst: &mut [u8], src: &[u8], base: __m256i) {
    let mut cnt = src.len();
    if cnt == 0 {
        return;
    }
    let (per32, per16) = if D == 8 { (32, 16) } else { (4 * D, 2 * D) };
    let end = (cnt * D).div_ceil(8);
    let (mut si, mut o) = (0usize, 0usize);
    while cnt >= 32 {
        if D != 4 && D != 8 && end - o < 2 * D + 16 {
            break;
        }
        let v = code16_v3::<D>(t, _mm256_subs_epu8(ld256_v3(t, src, si), base));
        match D {
            8 => st256_v3(t, dst, o, v),
            4 => {
                let x = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0x08>(v));
                st128_v3(t, dst, o, x);
            }
            _ => {
                st128_v3(t, dst, o, _mm256_castsi256_si128(v));
                st128_v3(t, dst, o + 2 * D, _mm256_extracti128_si256::<1>(v));
            }
        }
        si += 32;
        o += per32;
        cnt -= 32;
    }
    while cnt >= 16 {
        let x = _mm256_castsi128_si256(ld128_v3(t, src, si));
        let v = _mm256_castsi256_si128(code16_v3::<D>(t, _mm256_subs_epu8(x, base)));
        store_exact_v3(t, dst, o, per16, v);
        si += 16;
        o += per16;
        cnt -= 16;
    }
    if cnt > 0 {
        let mut inp = [0u8; 16];
        inp[..cnt].copy_from_slice(&src[si..si + cnt]);
        let x = _mm256_castsi128_si256(_mm_loadu_si128(&inp));
        let v = _mm256_castsi256_si128(code16_v3::<D>(t, _mm256_subs_epu8(x, base)));
        let bytes = if D == 8 { cnt } else { (cnt * D).div_ceil(8) };
        store_exact_v3(t, dst, o, bytes, v);
    }
}

/// Packs `ranks[i]-base` in the exact PivCo vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_avx2(t: X64V3Token, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() || !(2..=8).contains(&d) {
        return;
    }
    match d {
        2 => pack_d_avx2::<2>(t, dst, ranks, base),
        3 => pack_d_avx2::<3>(t, dst, ranks, base),
        4 => pack_d_avx2::<4>(t, dst, ranks, base),
        5 => pack_d_avx2::<5>(t, dst, ranks, base),
        6 => pack_d_avx2::<6>(t, dst, ranks, base),
        7 => pack_d_avx2::<7>(t, dst, ranks, base),
        _ => pack_d_avx2::<8>(t, dst, ranks, base),
    }
}

#[attune(v3, import_intrinsics)]
fn pack_d_avx2<const D: usize>(t: X64V3Token, dst: &mut [u8], ranks: &[u8], base: u8) {
    let n = ranks.len();
    let (n512, n128) = vert_split(n, D as u8);
    let vb = _mm256_set1_epi8(base as i8);
    let (mut so, mut dof) = (0usize, 0usize);
    if D < 8 {
        for _ in 0..n512 / 512 {
            if D == 7 {
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 16, 64, 0, vb);
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 16, 64, 16, vb);
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 16, 64, 32, vb);
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 16, 64, 48, vb);
            } else {
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 32, 64, 0, vb);
                vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 32, 64, 32, vb);
            }
            so += 512;
            dof += 512 * D / 8;
        }
        for _ in 0..n128 / 128 {
            vert_body_v3::<D>(t, &mut dst[dof..], &ranks[so..], 16, 16, 0, vb);
            so += 128;
            dof += 128 * D / 8;
        }
    }
    natural_v3::<D>(t, &mut dst[dof..], &ranks[so..], vb);
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_avx2(t: X64V3Token, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    // Pairwise table lookup: the high table holds rank<<8, so one u16 store
    // writes two adjacent rank bytes. This is upstream's AVX2 gather shape.
    let mut hi = [0u16; 256];
    for (h, &v) in hi.iter_mut().zip(s2r.iter()) {
        *h = u16::from(v) << 8;
    }
    let n = src.len();
    let mut i = 0usize;
    while i + 16 <= n {
        for p in (0..8).step_by(2) {
            let a = u16::from_le_bytes(src[i + p..i + p + 2].try_into().unwrap());
            let x = u16::from(s2r[usize::from(a as u8)]) + hi[usize::from(a >> 8)];
            ranks[i + p..i + p + 2].copy_from_slice(&x.to_le_bytes());
            let b = u16::from_le_bytes(src[i + 8 + p..i + 10 + p].try_into().unwrap());
            let y = u16::from(s2r[usize::from(b as u8)]) + hi[usize::from(b >> 8)];
            ranks[i + 8 + p..i + 10 + p].copy_from_slice(&y.to_le_bytes());
        }
        i += 16;
    }
    while i < n {
        ranks[i] = s2r[usize::from(src[i])];
        i += 1;
    }

    let n = src.len();
    if n < 32 {
        return ranks[..n].iter().copied().max().unwrap_or(0);
    }
    let mut m = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= n {
        m = _mm256_max_epu8(m, ld256_v3(t, ranks, i));
        i += 32;
    }
    m = _mm256_max_epu8(m, ld256_v3(t, ranks, n - 32));
    let mut x = _mm_max_epu8(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
    x = _mm_max_epu8(x, _mm_srli_si128::<8>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<4>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<2>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<1>(x));
    _mm_cvtsi128_si32(x) as u8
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

#[cfg(test)]
mod histogram_tests {
    use super::{HIST_SCRATCH, histogram_avx512};
    use archmage::prelude::*;

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn avx512_histogram_matches_scalar() {
        let Some(t) = X64V4xToken::summon() else {
            return;
        };
        let mut scratch = vec![0u8; HIST_SCRATCH];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for skew in [0usize, 1, 7, 31, 63] {
            let mut backing = vec![0u8; 20_000 + 64];
            for b in &mut backing {
                *b = (xorshift(&mut rng) % 251) as u8;
            }
            let src = &backing[skew..skew + 20_000];
            let mut want = [0u32; 256];
            let mut h = [0u32; 256];
            for &b in src {
                want[usize::from(b)] += 1;
            }
            histogram_avx512(t, &mut h, src, &mut scratch);
            assert_eq!(h, want, "unaligned skew={skew}");
        }
        for n in [
            1, 7, 63, 64, 65, 4095, 4096, 20_000, 65_472, 65_473, 150_000,
        ] {
            for kind in 0..5 {
                let mut src = vec![0u8; n];
                for b in &mut src {
                    let r = xorshift(&mut rng);
                    *b = match kind {
                        0 => r as u8,
                        1 => 0xC3,
                        2 => ((r & 3) << 6 | (r & 1)) as u8,
                        3 => (r % 64) as u8,
                        _ => {
                            if r.is_multiple_of(3000) {
                                r as u8
                            } else {
                                (r % 64) as u8
                            }
                        }
                    };
                }
                let mut want = [0u32; 256];
                for (i, x) in want.iter_mut().enumerate() {
                    *x = (i as u32).wrapping_mul(17);
                }
                let mut h = want;
                for _ in 0..2 {
                    for &b in &src {
                        want[usize::from(b)] = want[usize::from(b)].wrapping_add(1);
                    }
                    histogram_avx512(t, &mut h, &src, &mut scratch);
                }
                assert_eq!(h, want, "n={n} kind={kind}");
            }
        }
    }
}

#[cfg(test)]
mod partition_tests {
    use super::{
        part_full_avx2, part_full_avx512, part_none_avx2, part_none_avx512, part_right_avx2,
        part_right_avx512,
    };
    use archmage::prelude::*;

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn ref_partitions(n: usize, input: &[u8], thr: u8) -> (usize, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut bm = vec![0u8; n.div_ceil(8)];
        for (i, &v) in input[..n].iter().enumerate() {
            if v > thr {
                bm[i / 8] |= 1 << (i % 8);
                right.push(v);
            } else {
                left.push(v);
            }
        }
        let nr = right.len();
        (nr, left, right, bm)
    }

    #[test]
    fn avx512_gather_matches_scalar() {
        use super::gather_avx512;
        let Some(t) = X64V4xToken::summon() else {
            return;
        };
        let mut s2r = [0u8; 256];
        for (i, v) in s2r.iter_mut().enumerate() {
            *v = (i.wrapping_mul(73).wrapping_add(19) & 0xff) as u8;
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for n in [1, 7, 63, 64, 65, 127, 128, 129, 1023, 4095] {
            for align in 0..4usize {
                let mut storage = vec![0u8; n + align];
                for b in &mut storage[align..] {
                    *b = xorshift(&mut rng) as u8;
                }
                let src = &storage[align..];
                let mut ranks = vec![0xAA; n + 64];
                let mx = gather_avx512(t, &mut ranks, src, &s2r);
                let mut want_mx = 0u8;
                for (i, &b) in src.iter().enumerate() {
                    let want = s2r[usize::from(b)];
                    assert_eq!(ranks[i], want, "gather n={n} align={align} i={i}");
                    want_mx = want_mx.max(want);
                }
                assert_eq!(mx, want_mx, "gather max n={n} align={align}");
            }
        }
    }

    #[test]
    fn avx512_partitions_match_scalar() {
        let Some(t) = X64V4xToken::summon() else {
            return;
        };
        let mut rng = 0x853c_49e6_748f_ea9bu64;
        for n in [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1023, 4095] {
            let mut input = vec![0u8; n];
            for (i, b) in input.iter_mut().enumerate() {
                *b = if i % 3 == 0 {
                    xorshift(&mut rng) as u8
                } else {
                    (i % 251) as u8
                };
            }
            for thr in [0, 1, 17, 127, 254, 255] {
                let (want_nr, want_left, want_right, want_bm) = ref_partitions(n, &input, thr);

                let mut ranks = input.clone();
                ranks.resize(n + 64, 0xAA);
                let mut right = vec![0xAA; n + 64];
                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_full_avx512(t, n, &mut ranks, &mut right, &mut bm, thr);
                let nl = n - nr;
                assert_eq!(nr, want_nr, "full nr n={n} thr={thr}");
                assert_eq!(ranks[..nl], want_left[..], "full left n={n} thr={thr}");
                assert_eq!(right[..nr], want_right[..], "full right n={n} thr={thr}");
                assert_eq!(bm[..n.div_ceil(8)], want_bm[..], "full bm n={n} thr={thr}");

                let mut right = vec![0xAA; n + 64];
                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_right_avx512(t, n, &input, &mut right, &mut bm, thr);
                assert_eq!(nr, want_nr, "right nr n={n} thr={thr}");
                assert_eq!(right[..nr], want_right[..], "right data n={n} thr={thr}");
                assert_eq!(bm[..n.div_ceil(8)], want_bm[..], "right bm n={n} thr={thr}");

                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_none_avx512(t, n, &input, &mut bm, thr);
                assert_eq!(nr, want_nr, "none nr n={n} thr={thr}");
                assert_eq!(bm[..n.div_ceil(8)], want_bm[..], "none bm n={n} thr={thr}");
            }
        }
    }
    #[test]
    fn avx2_partitions_match_scalar() {
        let Some(t) = X64V3Token::summon() else {
            return;
        };
        let mut rng = 0x853c_49e6_748f_ea9bu64;
        for n in [
            0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 4095,
        ] {
            let mut input = vec![0u8; n];
            for (i, b) in input.iter_mut().enumerate() {
                *b = if i % 3 == 0 {
                    xorshift(&mut rng) as u8
                } else {
                    (i % 251) as u8
                };
            }
            for thr in [0, 1, 17, 127, 254, 255] {
                let (want_nr, want_left, want_right, want_bm) = ref_partitions(n, &input, thr);

                let mut ranks = input.clone();
                ranks.resize(n + 64, 0xAA);
                let mut right = vec![0xAA; n + 64];
                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_full_avx2(t, n, &mut ranks, &mut right, &mut bm, thr);
                let nl = n - nr;
                assert_eq!(nr, want_nr, "avx2 full nr n={n} thr={thr}");
                assert_eq!(ranks[..nl], want_left[..], "avx2 full left n={n} thr={thr}");
                assert_eq!(
                    right[..nr],
                    want_right[..],
                    "avx2 full right n={n} thr={thr}"
                );
                assert_eq!(
                    bm[..n.div_ceil(8)],
                    want_bm[..],
                    "avx2 full bm n={n} thr={thr}"
                );

                let mut right = vec![0xAA; n + 64];
                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_right_avx2(t, n, &input, &mut right, &mut bm, thr);
                assert_eq!(nr, want_nr, "avx2 right nr n={n} thr={thr}");
                assert_eq!(
                    right[..nr],
                    want_right[..],
                    "avx2 right data n={n} thr={thr}"
                );
                assert_eq!(
                    bm[..n.div_ceil(8)],
                    want_bm[..],
                    "avx2 right bm n={n} thr={thr}"
                );

                let mut bm = vec![0xAA; n.div_ceil(8) + 64];
                let nr = part_none_avx2(t, n, &input, &mut bm, thr);
                assert_eq!(nr, want_nr, "avx2 none nr n={n} thr={thr}");
                assert_eq!(
                    bm[..n.div_ceil(8)],
                    want_bm[..],
                    "avx2 none bm n={n} thr={thr}"
                );
            }
        }
    }
}
