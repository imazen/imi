//! Shared x86_64 AVX2 / AVX-512 VBMI predictor and 8-bit row-output kernels (`#[attune]`).
//!
//! Exports:
//! - 16-lane `u16` AVX2 predictor primitives reused by `crate::recon::avx2` (Tag 0).
//! - Unified `K`-channel (`K = 1..=4`) 16-lane `u8` AVX2 modular predictors (`0..=9`).
//! - Fused inverse color lift + 16×16 transpose + Gray8/RGB8/RGBA8 writers (AVX2 + VBMI).

use super::{
    P_AVG_WN, P_AVG_WNE, P_GRAD, P_MED, P_MOD_AVG_NNE, P_MOD_CLAMPED_GRAD, P_MOD_PLANAR3, P_N,
    P_PAETH, P_W, PAETH32,
};
use crate::adapt_color::AdaptWeights;
use crate::rans::NL;
use crate::rans::core_avx2::ld32;
use archmage::prelude::*;

// =============================================================================
// Shared 16-lane u16 AVX2 predictor primitives (Tag 0 recon.rs)
// =============================================================================

/// Floor average of 16 unsigned 16-bit lanes.
#[attune(v3, import_intrinsics)]
fn favg16(_t: X64V3Token, a: __m256i, b: __m256i) -> __m256i {
    let r = _mm256_avg_epu16(a, b);
    _mm256_sub_epi16(
        r,
        _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_set1_epi16(1)),
    )
}

/// Exact branchless MED predictor for 16 unsigned 16-bit lanes:
/// `(w + n) - clamp(nw, min(w, n), max(w, n))` (exact modulo 2^16 for all 1..=16 bits).
#[attune(v3, import_intrinsics)]
fn med16(_t: X64V3Token, w: __m256i, n: __m256i, nw: __m256i) -> __m256i {
    let lo = _mm256_min_epu16(w, n);
    let hi = _mm256_max_epu16(w, n);
    let clamped = _mm256_min_epu16(hi, _mm256_max_epu16(lo, nw));
    _mm256_sub_epi16(_mm256_add_epi16(w, n), clamped)
}

/// Paeth predictor for values < 2^14 (`i16` arithmetic cannot overflow).
#[attune(v3, import_intrinsics)]
fn paeth16(_t: X64V3Token, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    let pa = _mm256_abs_epi16(_mm256_sub_epi16(b, c));
    let pb = _mm256_abs_epi16(_mm256_sub_epi16(a, c));
    let pc = _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_add_epi16(a, b),
        _mm256_add_epi16(c, c),
    ));
    let a_ok = _mm256_and_si256(
        _mm256_cmpeq_epi16(_mm256_min_epi16(pa, pb), pa),
        _mm256_cmpeq_epi16(_mm256_min_epi16(pa, pc), pa),
    );
    let b_ok = _mm256_cmpeq_epi16(_mm256_min_epi16(pb, pc), pb);
    let r = _mm256_blendv_epi8(c, b, b_ok);
    _mm256_blendv_epi8(r, a, a_ok)
}

/// Paeth predictor for full 16-bit values using 32-bit intermediates.
#[attune(v3, import_intrinsics)]
fn paeth32(_t: X64V3Token, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    let lo_a = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a));
    let lo_b = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b));
    let lo_c = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(c));
    let hi_a = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(a));
    let hi_b = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(b));
    let hi_c = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(c));
    let halves = [(lo_a, lo_b, lo_c), (hi_a, hi_b, hi_c)];
    let mut res = [_mm256_setzero_si256(); 2];
    for (h, (a, b, c)) in halves.into_iter().enumerate() {
        let pa = _mm256_abs_epi32(_mm256_sub_epi32(b, c));
        let pb = _mm256_abs_epi32(_mm256_sub_epi32(a, c));
        let pc = _mm256_abs_epi32(_mm256_sub_epi32(
            _mm256_add_epi32(a, b),
            _mm256_add_epi32(c, c),
        ));
        let a_ok = _mm256_and_si256(
            _mm256_cmpeq_epi32(_mm256_min_epi32(pa, pb), pa),
            _mm256_cmpeq_epi32(_mm256_min_epi32(pa, pc), pa),
        );
        let b_ok = _mm256_cmpeq_epi32(_mm256_min_epi32(pb, pc), pb);
        res[h] = _mm256_blendv_epi8(_mm256_blendv_epi8(c, b, b_ok), a, a_ok);
    }
    _mm256_permute4x64_epi64::<0b11011000>(_mm256_packus_epi32(res[0], res[1]))
}

/// Compile-time specialized 16-lane `u16` predictor (`P_W..=P_AVG_WNE` + `PAETH32`).
#[attune(v3, import_intrinsics)]
pub(crate) fn predict_u16x16<const P: u8>(
    t: X64V3Token,
    w: __m256i,
    n: __m256i,
    nw: __m256i,
    ne: __m256i,
    mask: __m256i,
) -> __m256i {
    match P {
        P_W => w,
        P_N => n,
        P_AVG_WN => favg16(t, w, n),
        P_MED => med16(t, w, n, nw),
        P_GRAD => _mm256_and_si256(_mm256_sub_epi16(_mm256_add_epi16(w, n), nw), mask),
        P_PAETH => paeth16(t, w, n, nw),
        PAETH32 => paeth32(t, w, n, nw),
        P_AVG_WNE => favg16(t, w, ne),
        _ => unreachable!(),
    }
}

/// 16-lane masked unzigzag for `u16` residuals.
#[attune(v3, import_intrinsics)]
pub(crate) fn unzz16(_t: X64V3Token, u: __m256i, mask: __m256i) -> __m256i {
    let neg = _mm256_sub_epi16(
        _mm256_setzero_si256(),
        _mm256_and_si256(u, _mm256_set1_epi16(1)),
    );
    _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16::<1>(u), neg), mask)
}

// =============================================================================
// Shared 16-lane u8 modular spatial reconstruction (K = 1..=4, Tag 1 & Tag 4)
// =============================================================================

#[attune(v3, import_intrinsics)]
fn unzigzag16_u8(_t: X64V3Token, rv: __m128i) -> __m128i {
    let zero8 = _mm_setzero_si128();
    let one8 = _mm_set1_epi8(1);
    let m7f = _mm_set1_epi8(0x7F);
    let shr = _mm_and_si128(_mm_srli_epi16::<1>(rv), m7f);
    let neg = _mm_sub_epi8(zero8, _mm_and_si128(rv, one8));
    _mm_xor_si128(shr, neg)
}

/// Unified `K`-channel (`K = 1..=4`) lockstep AVX2 spatial reconstruction for all 10
/// modular-safe 8-bit predictors (`0..=9`). Interleaving `K` channels hides the 5–7 cycle
/// loop-carried `w -> cur` dependency chain while compiling cleanly to a single-channel
/// loop when `K == 1`.
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_k_avx2<const K: usize, const UNZIGZAG: bool>(
    t: X64V3Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; K],
    prev_pix: [&[[u8; NL]]; K],
    cur_pix: [&mut [[u8; NL]]; K],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = [_mm_setzero_si128(); K];
        for x in 0..lw {
            for c in 0..K {
                let rv = _mm_loadu_si128(&res[c][x]);
                let d = if UNZIGZAG { unzigzag16_u8(t, rv) } else { rv };
                w[c] = _mm_add_epi8(w[c], d);
                _mm_storeu_si128(&mut cur_pix[c][x], w[c]);
            }
        }
        return;
    }

    let mut w: [__m128i; K] = core::array::from_fn(|c| _mm_loadu_si128(&prev_pix[c][0]));
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let wid0 = ld32(t, &widths[..8]);
    let wid1 = ld32(t, &widths[8..]);

    macro_rules! ne_mask_edge {
        ($x:expr) => {{
            let next_col = _mm256_set1_epi32(($x + 1) as i32);
            let m0 = _mm256_cmpgt_epi32(wid0, next_col);
            let m1 = _mm256_cmpgt_epi32(wid1, next_col);
            let m16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
            _mm_packs_epi16(
                _mm256_castsi256_si128(m16),
                _mm256_extracti128_si256::<1>(m16),
            )
        }};
    }

    macro_rules! loop_no_ne_k {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                for c in 0..K {
                    let $n = _mm_loadu_si128(&prev_pix[c][x]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm_loadu_si128(&res[c][x]);
                    let dz8 = if UNZIGZAG { unzigzag16_u8(t, rv) } else { rv };
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
        }};
    }

    macro_rules! loop_with_ne_k {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                for c in 0..K {
                    let $n = _mm_loadu_si128(&prev_pix[c][x]);
                    let $ne = _mm_loadu_si128(&prev_pix[c][x + 1]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm_loadu_si128(&res[c][x]);
                    let dz8 = if UNZIGZAG { unzigzag16_u8(t, rv) } else { rv };
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
            for x in inner_w..lw {
                let x_next = (x + 1).min(lw - 1);
                let m8 = ne_mask_edge!(x);
                for c in 0..K {
                    let $n = _mm_loadu_si128(&prev_pix[c][x]);
                    let ne_raw = _mm_loadu_si128(&prev_pix[c][x_next]);
                    let $ne = _mm_blendv_epi8($n, ne_raw, m8);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm_loadu_si128(&res[c][x]);
                    let dz8 = if UNZIGZAG { unzigzag16_u8(t, rv) } else { rv };
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne_k!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => {
            let ones8 = _mm_set1_epi8(1);
            loop_no_ne_k!(|w, n, nw| {
                let _ = nw;
                let a = _mm_avg_epu8(w, n);
                let odd = _mm_and_si128(_mm_xor_si128(w, n), ones8);
                _mm_sub_epi8(a, odd)
            });
        }
        P_MED => loop_no_ne_k!(|w, n, nw| {
            let lo = _mm_min_epu8(w, n);
            let hi = _mm_max_epu8(w, n);
            let cl = _mm_min_epu8(hi, _mm_max_epu8(lo, nw));
            _mm_sub_epi8(_mm_add_epi8(w, n), cl)
        }),
        P_GRAD => loop_no_ne_k!(|w, n, nw| _mm_sub_epi8(_mm_add_epi8(w, n), nw)),
        P_PAETH => {
            let neg1 = _mm256_set1_epi16(-1);
            loop_no_ne_k!(|w, n, nw| {
                let w16 = _mm256_cvtepu8_epi16(w);
                let n16 = _mm256_cvtepu8_epi16(n);
                let nw16 = _mm256_cvtepu8_epi16(nw);
                let pa = _mm256_abs_epi16(_mm256_sub_epi16(n16, nw16));
                let pb = _mm256_abs_epi16(_mm256_sub_epi16(w16, nw16));
                let pc = _mm256_abs_epi16(_mm256_sub_epi16(
                    _mm256_add_epi16(w16, n16),
                    _mm256_add_epi16(nw16, nw16),
                ));
                let pick_w = _mm256_andnot_si256(
                    _mm256_or_si256(_mm256_cmpgt_epi16(pa, pb), _mm256_cmpgt_epi16(pa, pc)),
                    neg1,
                );
                let nb_or_nw = _mm256_blendv_epi8(n16, nw16, _mm256_cmpgt_epi16(pb, pc));
                let r16 = _mm256_blendv_epi8(nb_or_nw, w16, pick_w);
                _mm_packus_epi16(
                    _mm256_castsi256_si128(r16),
                    _mm256_extracti128_si256::<1>(r16),
                )
            });
        }
        P_AVG_WNE => {
            let ones8 = _mm_set1_epi8(1);
            loop_with_ne_k!(|w, n, nw, ne| {
                let _ = (n, nw);
                let a = _mm_avg_epu8(w, ne);
                let odd = _mm_and_si128(_mm_xor_si128(w, ne), ones8);
                _mm_sub_epi8(a, odd)
            });
        }
        P_MOD_CLAMPED_GRAD => {
            let zero8 = _mm_setzero_si128();
            loop_with_ne_k!(|w, n, nw, ne| {
                let dn = _mm_sub_epi8(n, w);
                let dnw = _mm_sub_epi8(nw, w);
                let dne = _mm_sub_epi8(ne, w);
                let dg = _mm_subs_epi8(dn, dnw);
                let lo = _mm_min_epi8(_mm_min_epi8(zero8, dn), dne);
                let hi = _mm_max_epi8(_mm_max_epi8(zero8, dn), dne);
                let cl = _mm_min_epi8(_mm_max_epi8(dg, lo), hi);
                _mm_add_epi8(w, cl)
            });
        }
        P_MOD_AVG_NNE => {
            let sign8 = _mm_set1_epi8(0x80u8 as i8);
            let m7f = _mm_set1_epi8(0x7F);
            let c64 = _mm_set1_epi8(64);
            loop_with_ne_k!(|w, n, nw, ne| {
                let _ = (w, nw);
                let d = _mm_sub_epi8(ne, n);
                let u = _mm_xor_si128(d, sign8);
                let half = _mm_and_si128(_mm_srli_epi16::<1>(u), m7f);
                let h = _mm_sub_epi8(half, c64);
                _mm_add_epi8(n, h)
            });
        }
        P_MOD_PLANAR3 => {
            let two16 = _mm256_set1_epi16(2);
            let mask_ff = _mm256_set1_epi16(0x00FF);
            loop_no_ne_k!(|w, n, nw| {
                let dn = _mm256_cvtepi8_epi16(_mm_sub_epi8(n, w));
                let dnw = _mm256_cvtepi8_epi16(_mm_sub_epi8(nw, w));
                let num = _mm256_add_epi16(
                    _mm256_add_epi16(dn, _mm256_slli_epi16::<1>(_mm256_sub_epi16(dn, dnw))),
                    two16,
                );
                let q = _mm256_and_si256(_mm256_srai_epi16::<2>(num), mask_ff);
                let q8 =
                    _mm_packus_epi16(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
                _mm_add_epi8(w, q8)
            });
        }
        _ => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

#[attune(v3, import_intrinsics)]
fn unzigzag16_u16(_t: X64V3Token, rv: __m256i) -> __m256i {
    let neg = _mm256_sub_epi16(
        _mm256_setzero_si256(),
        _mm256_and_si256(rv, _mm256_set1_epi16(1)),
    );
    _mm256_xor_si256(_mm256_srli_epi16::<1>(rv), neg)
}

/// Unified `K`-channel (`K = 1..=3`) lockstep 16-lane AVX2 modular spatial
/// reconstruction for 16-bit samples (`U16`/`F16`).
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_k_u16_avx2<const K: usize, const UNZIGZAG: bool>(
    t: X64V3Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u16; NL]]; K],
    prev_pix: [&[[u16; NL]]; K],
    cur_pix: [&mut [[u16; NL]]; K],
) {
    if lw == 0 {
        return;
    }
    let res: [&[[u16; NL]]; K] = res.map(|r| &r[..lw]);
    let cur_pix: [&mut [[u16; NL]]; K] = cur_pix.map(|c| &mut c[..lw]);
    if row == 0 {
        let mut w = [_mm256_setzero_si256(); K];
        for x in 0..lw {
            for c in 0..K {
                let rv = _mm256_loadu_si256(&res[c][x]);
                let d = if UNZIGZAG { unzigzag16_u16(t, rv) } else { rv };
                w[c] = _mm256_add_epi16(w[c], d);
                _mm256_storeu_si256(&mut cur_pix[c][x], w[c]);
            }
        }
        return;
    }

    let prev_pix: [&[[u16; NL]]; K] = prev_pix.map(|p| &p[..lw]);
    let mut w: [__m256i; K] = core::array::from_fn(|c| _mm256_loadu_si256(&prev_pix[c][0]));
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    assert!(inner_w < lw);
    let wid0 = ld32(t, &widths[..8]);
    let wid1 = ld32(t, &widths[8..]);

    macro_rules! loop_no_ne_k {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                for c in 0..K {
                    let $n = _mm256_loadu_si256(&prev_pix[c][x]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm256_loadu_si256(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_u16(t, rv) } else { rv };
                    let cur = _mm256_add_epi16(p, dz);
                    _mm256_storeu_si256(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
        }};
    }

    macro_rules! loop_with_ne_k {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            let mut n_cur = w;
            for x in 0..inner_w {
                for c in 0..K {
                    let $n = n_cur[c];
                    let $ne = _mm256_loadu_si256(&prev_pix[c][x + 1]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm256_loadu_si256(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_u16(t, rv) } else { rv };
                    let cur = _mm256_add_epi16(p, dz);
                    _mm256_storeu_si256(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                    n_cur[c] = $ne;
                }
            }
            for x in inner_w..lw {
                let x_next = (x + 1).min(lw - 1);
                let next_col = _mm256_set1_epi32((x + 1) as i32);
                let m0 = _mm256_cmpgt_epi32(wid0, next_col);
                let m1 = _mm256_cmpgt_epi32(wid1, next_col);
                let m16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
                for c in 0..K {
                    let $n = n_cur[c];
                    let ne_raw = _mm256_loadu_si256(&prev_pix[c][x_next]);
                    let $ne = _mm256_blendv_epi8($n, ne_raw, m16);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = _mm256_loadu_si256(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_u16(t, rv) } else { rv };
                    let cur = _mm256_add_epi16(p, dz);
                    _mm256_storeu_si256(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                    n_cur[c] = ne_raw;
                }
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne_k!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => loop_no_ne_k!(|w, n, nw| {
            let _ = nw;
            favg16(t, w, n)
        }),
        P_MED => loop_no_ne_k!(|w, n, nw| med16(t, w, n, nw)),
        P_GRAD => loop_no_ne_k!(|w, n, nw| _mm256_sub_epi16(_mm256_add_epi16(w, n), nw)),
        P_PAETH => loop_no_ne_k!(|w, n, nw| paeth32(t, w, n, nw)),
        P_AVG_WNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (n, nw);
            favg16(t, w, ne)
        }),
        P_MOD_CLAMPED_GRAD => {
            let zero16 = _mm256_setzero_si256();
            loop_with_ne_k!(|w, n, nw, ne| {
                let dn = _mm256_sub_epi16(n, w);
                let dnw = _mm256_sub_epi16(nw, w);
                let dne = _mm256_sub_epi16(ne, w);
                let dg = _mm256_subs_epi16(dn, dnw);
                let lo = _mm256_min_epi16(_mm256_min_epi16(zero16, dn), dne);
                let hi = _mm256_max_epi16(_mm256_max_epi16(zero16, dn), dne);
                let cl = _mm256_min_epi16(_mm256_max_epi16(dg, lo), hi);
                _mm256_add_epi16(w, cl)
            });
        }
        P_MOD_AVG_NNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (w, nw);
            _mm256_add_epi16(n, _mm256_srai_epi16::<1>(_mm256_sub_epi16(ne, n)))
        }),
        P_MOD_PLANAR3 => {
            let two32 = _mm256_set1_epi32(2);
            loop_no_ne_k!(|w, n, nw| {
                let dn16 = _mm256_sub_epi16(n, w);
                let dnw16 = _mm256_sub_epi16(nw, w);
                let dn_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dn16));
                let dn_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(dn16));
                let dnw_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dnw16));
                let dnw_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(dnw16));
                let q_lo = _mm256_srai_epi32::<2>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        dn_lo,
                        _mm256_slli_epi32::<1>(_mm256_sub_epi32(dn_lo, dnw_lo)),
                    ),
                    two32,
                ));
                let q_hi = _mm256_srai_epi32::<2>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        dn_hi,
                        _mm256_slli_epi32::<1>(_mm256_sub_epi32(dn_hi, dnw_hi)),
                    ),
                    two32,
                ));
                // Sign-extend low 16 bits before `packs_epi32` for exact mod-2^16 wrapping.
                let w_lo = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(q_lo));
                let w_hi = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(q_hi));
                let d16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(w_lo, w_hi));
                _mm256_add_epi16(w, d16)
            });
        }
        _ => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

// =============================================================================
// Shared 16-lane u8 transpose + inverse color transform + row writers
// =============================================================================

/// 16×16 byte transpose on one 128-bit channel (`out[l][x] = r[x][l]`).
#[attune(v3, import_intrinsics)]
fn transpose16_u8_sse(_t: X64V3Token, r: &[__m128i; 16]) -> [__m128i; 16] {
    let z = _mm_setzero_si128();
    let mut s1 = [z; 16];
    for i in 0..8 {
        let a = r[2 * i];
        let b = r[2 * i + 1];
        s1[i] = _mm_unpacklo_epi8(a, b);
        s1[8 + i] = _mm_unpackhi_epi8(a, b);
    }
    let mut s2 = [z; 16];
    for h in [0usize, 8] {
        for i in 0..4 {
            let a = s1[h + 2 * i];
            let b = s1[h + 2 * i + 1];
            s2[h + i] = _mm_unpacklo_epi16(a, b);
            s2[h + 4 + i] = _mm_unpackhi_epi16(a, b);
        }
    }
    let mut s3 = [z; 16];
    for q in [0usize, 4, 8, 12] {
        for i in 0..2 {
            let a = s2[q + 2 * i];
            let b = s2[q + 2 * i + 1];
            s3[q + i] = _mm_unpacklo_epi32(a, b);
            s3[q + 2 + i] = _mm_unpackhi_epi32(a, b);
        }
    }
    let mut out = [z; 16];
    for p in (0..16).step_by(2) {
        let a = s3[p];
        let b = s3[p + 1];
        out[p] = _mm_unpacklo_epi64(a, b);
        out[p + 1] = _mm_unpackhi_epi64(a, b);
    }
    out
}

/// Simultaneous 16×16 byte transpose of TWO 128-bit channels packed into the
/// low and high 128-bit lanes of each `__m256i` (all AVX2 unpacks are in-lane).
#[attune(v3, import_intrinsics)]
fn transpose16_u8_pair_avx2(_t: X64V3Token, r: &[__m256i; 16]) -> [__m256i; 16] {
    let z = _mm256_setzero_si256();
    let mut s1 = [z; 16];
    for i in 0..8 {
        let a = r[2 * i];
        let b = r[2 * i + 1];
        s1[i] = _mm256_unpacklo_epi8(a, b);
        s1[8 + i] = _mm256_unpackhi_epi8(a, b);
    }
    let mut s2 = [z; 16];
    for h in [0usize, 8] {
        for i in 0..4 {
            let a = s1[h + 2 * i];
            let b = s1[h + 2 * i + 1];
            s2[h + i] = _mm256_unpacklo_epi16(a, b);
            s2[h + 4 + i] = _mm256_unpackhi_epi16(a, b);
        }
    }
    let mut s3 = [z; 16];
    for q in [0usize, 4, 8, 12] {
        for i in 0..2 {
            let a = s2[q + 2 * i];
            let b = s2[q + 2 * i + 1];
            s3[q + i] = _mm256_unpacklo_epi32(a, b);
            s3[q + 2 + i] = _mm256_unpackhi_epi32(a, b);
        }
    }
    let mut out = [z; 16];
    for p in (0..16).step_by(2) {
        let a = s3[p];
        let b = s3[p + 1];
        out[p] = _mm256_unpacklo_epi64(a, b);
        out[p + 1] = _mm256_unpackhi_epi64(a, b);
    }
    out
}

#[attune(v3, import_intrinsics)]
fn pack_u16x16_to_u8(_t: X64V3Token, v: __m256i) -> __m128i {
    _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

#[attune(v3, import_intrinsics)]
fn store_rgb16_u8(
    _t: X64V3Token,
    r: __m128i,
    g: __m128i,
    b: __m128i,
    shuf: &[[__m128i; 3]; 3],
    dst: &mut [u8],
) {
    let dst: &mut [u8; 48] = (&mut dst[..48]).try_into().unwrap();
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &shuf[part];
        let v = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(r, tb[0]), _mm_shuffle_epi8(g, tb[1])),
            _mm_shuffle_epi8(b, tb[2]),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        _mm_storeu_si128(d, v);
    }
}

#[attune(v3, import_intrinsics)]
fn store_rgba16_paired(_t: X64V3Token, rb: __m256i, ga: __m256i, dst: &mut [u8]) {
    let lo = _mm256_unpacklo_epi8(rb, ga);
    let hi = _mm256_unpackhi_epi8(rb, ga);
    let rg0 = _mm256_castsi256_si128(lo);
    let ba0 = _mm256_extracti128_si256::<1>(lo);
    let rg1 = _mm256_castsi256_si128(hi);
    let ba1 = _mm256_extracti128_si256::<1>(hi);
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut dst[0..16]).unwrap(),
        _mm_unpacklo_epi16(rg0, ba0),
    );
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut dst[16..32]).unwrap(),
        _mm_unpackhi_epi16(rg0, ba0),
    );
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut dst[32..48]).unwrap(),
        _mm_unpacklo_epi16(rg1, ba1),
    );
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut dst[48..64]).unwrap(),
        _mm_unpackhi_epi16(rg1, ba1),
    );
}

/// Native 8-bit AVX2 16×16 transpose + Gray8 row writer.
#[attune(wrap, import_intrinsics)]
pub(super) fn write_row_gray_avx2(
    t: X64V3Token,
    pix_cur: &[[u8; NL]],
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    let zero8 = _mm_setzero_si128();
    let blocks = lw.div_ceil(16);
    let mut tmp = [0u8; 16];
    for bk in 0..blocks {
        let x0 = bk * 16;
        let n = 16.min(lw - x0);
        let mut g_rows = [zero8; 16];
        for i in 0..n {
            g_rows[i] = _mm_loadu_si128(&pix_cur[x0 + i]);
        }
        let lanes = transpose16_u8_sse(t, &g_rows);
        for l in 0..NL {
            let wl = widths[l] as usize;
            if wl <= x0 {
                continue;
            }
            let cnt = 16.min(wl - x0);
            let px = l * lw + x0;
            if cnt == 16 {
                let d: &mut [u8; 16] = (&mut out_row[px..px + 16]).try_into().unwrap();
                _mm_storeu_si128(d, lanes[l]);
            } else {
                _mm_storeu_si128(&mut tmp, lanes[l]);
                out_row[px..px + cnt].copy_from_slice(&tmp[..cnt]);
            }
        }
    }
}

/// Fused native 8-bit AVX2 inverse color transform + paired in-lane 16×16 transpose
/// + RGB/RGBA output writer (zero 16-bit widening for `decor` 0/1).
#[attune(wrap, import_intrinsics)]
pub(super) fn write_row_rgb_avx2<const NCH: usize>(
    t: X64V3Token,
    pix_cur: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    let zero = _mm256_setzero_si256();
    let zero8 = _mm_setzero_si128();
    let c128 = _mm256_set1_epi16(128);
    let mask_ff = _mm256_set1_epi16(0x00FF);
    let (v_gr, v_gb, v_rb) = if let Some(aw) = adapt {
        (
            _mm256_loadu_si256(&aw.gr),
            _mm256_loadu_si256(&aw.gb),
            _mm256_loadu_si256(&aw.rb),
        )
    } else {
        (zero, zero, zero)
    };
    let shuf: [[__m128i; 3]; 3] = core::array::from_fn(|part| {
        core::array::from_fn(|ch| _mm_loadu_si128(&crate::recon::RGB8_SHUF[part][ch]))
    });
    let g_all = &pix_cur[0][..lw];
    let r_all = &pix_cur[1][..lw];
    let b_all = &pix_cur[2][..lw];
    let a_all = if NCH == 4 { &pix_cur[3][..lw] } else { g_all };
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let blocks = lw.div_ceil(16);
    let full_blocks = lw / 16;
    let mut tmp = [0u8; 64];

    if NCH == 4 {
        for bk in 0..blocks {
            let x0 = bk * 16;
            let n = 16.min(lw - x0);
            let gs_sl = &g_all[x0..x0 + n];
            let rs_sl = &r_all[x0..x0 + n];
            let bs_sl = &b_all[x0..x0 + n];
            let as_sl = &a_all[x0..x0 + n];
            let (rb_rows, ga_rows) = if bk < full_blocks && adapt.is_none() {
                if decor == 1 {
                    let mut rb = [zero; 16];
                    let mut ga = [zero; 16];
                    for i in 0..16 {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_add_epi8(_mm_loadu_si128(&rs_sl[i]), g8);
                        let b8 = _mm_add_epi8(_mm_loadu_si128(&bs_sl[i]), g8);
                        let a8 = _mm_loadu_si128(&as_sl[i]);
                        rb[i] = _mm256_set_m128i(b8, r8);
                        ga[i] = _mm256_set_m128i(a8, g8);
                    }
                    (rb, ga)
                } else {
                    let mut rb = [zero; 16];
                    let mut ga = [zero; 16];
                    for i in 0..16 {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_loadu_si128(&rs_sl[i]);
                        let b8 = _mm_loadu_si128(&bs_sl[i]);
                        let a8 = _mm_loadu_si128(&as_sl[i]);
                        rb[i] = _mm256_set_m128i(b8, r8);
                        ga[i] = _mm256_set_m128i(a8, g8);
                    }
                    (rb, ga)
                }
            } else {
                let mut rb_rows = [zero; 16];
                let mut ga_rows = [zero; 16];
                if adapt.is_some() {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let gv = _mm256_cvtepu8_epi16(g8);
                        let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&rs_sl[i]));
                        let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&bs_sl[i]));
                        let a8 = _mm_loadu_si128(&as_sl[i]);
                        let gs = _mm256_sub_epi16(gv, c128);
                        let pr = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(v_gr, gs));
                        let rv = _mm256_and_si256(_mm256_add_epi16(ri, pr), mask_ff);
                        let rs = _mm256_sub_epi16(rv, c128);
                        let pb = _mm256_srai_epi16::<5>(_mm256_add_epi16(
                            _mm256_mullo_epi16(v_gb, gs),
                            _mm256_mullo_epi16(v_rb, rs),
                        ));
                        let bv = _mm256_and_si256(_mm256_add_epi16(bi, pb), mask_ff);
                        let r8 = pack_u16x16_to_u8(t, rv);
                        let b8 = pack_u16x16_to_u8(t, bv);
                        rb_rows[i] = _mm256_set_m128i(b8, r8);
                        ga_rows[i] = _mm256_set_m128i(a8, g8);
                    }
                } else if decor == 1 {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_add_epi8(_mm_loadu_si128(&rs_sl[i]), g8);
                        let b8 = _mm_add_epi8(_mm_loadu_si128(&bs_sl[i]), g8);
                        let a8 = _mm_loadu_si128(&as_sl[i]);
                        rb_rows[i] = _mm256_set_m128i(b8, r8);
                        ga_rows[i] = _mm256_set_m128i(a8, g8);
                    }
                } else {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_loadu_si128(&rs_sl[i]);
                        let b8 = _mm_loadu_si128(&bs_sl[i]);
                        let a8 = _mm_loadu_si128(&as_sl[i]);
                        rb_rows[i] = _mm256_set_m128i(b8, r8);
                        ga_rows[i] = _mm256_set_m128i(a8, g8);
                    }
                }
                (rb_rows, ga_rows)
            };

            let lanes_rb = transpose16_u8_pair_avx2(t, &rb_rows);
            let lanes_ga = transpose16_u8_pair_avx2(t, &ga_rows);
            if x0 + 16 <= min_w {
                for l in 0..NL {
                    let px = l * lw + x0;
                    store_rgba16_paired(t, lanes_rb[l], lanes_ga[l], &mut out_row[px * 4..]);
                }
            } else {
                for l in 0..NL {
                    let wl = widths[l] as usize;
                    if wl <= x0 {
                        continue;
                    }
                    let cnt = 16.min(wl - x0);
                    let px = l * lw + x0;
                    if cnt == 16 {
                        store_rgba16_paired(t, lanes_rb[l], lanes_ga[l], &mut out_row[px * 4..]);
                    } else {
                        store_rgba16_paired(t, lanes_rb[l], lanes_ga[l], &mut tmp);
                        out_row[px * 4..(px + cnt) * 4].copy_from_slice(&tmp[..cnt * 4]);
                    }
                }
            }
        }
    } else {
        for bk in 0..blocks {
            let x0 = bk * 16;
            let n = 16.min(lw - x0);
            let gs_sl = &g_all[x0..x0 + n];
            let rs_sl = &r_all[x0..x0 + n];
            let bs_sl = &b_all[x0..x0 + n];
            let (rg_rows, b_rows) = if bk < full_blocks && adapt.is_none() {
                if decor == 1 {
                    let mut rg = [zero; 16];
                    let mut bb = [zero8; 16];
                    for i in 0..16 {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_add_epi8(_mm_loadu_si128(&rs_sl[i]), g8);
                        let b8 = _mm_add_epi8(_mm_loadu_si128(&bs_sl[i]), g8);
                        rg[i] = _mm256_set_m128i(g8, r8);
                        bb[i] = b8;
                    }
                    (rg, bb)
                } else {
                    let mut rg = [zero; 16];
                    let mut bb = [zero8; 16];
                    for i in 0..16 {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_loadu_si128(&rs_sl[i]);
                        let b8 = _mm_loadu_si128(&bs_sl[i]);
                        rg[i] = _mm256_set_m128i(g8, r8);
                        bb[i] = b8;
                    }
                    (rg, bb)
                }
            } else {
                let mut rg_rows = [zero; 16];
                let mut b_rows = [zero8; 16];
                if adapt.is_some() {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let gv = _mm256_cvtepu8_epi16(g8);
                        let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&rs_sl[i]));
                        let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&bs_sl[i]));
                        let gs = _mm256_sub_epi16(gv, c128);
                        let pr = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(v_gr, gs));
                        let rv = _mm256_and_si256(_mm256_add_epi16(ri, pr), mask_ff);
                        let rs = _mm256_sub_epi16(rv, c128);
                        let pb = _mm256_srai_epi16::<5>(_mm256_add_epi16(
                            _mm256_mullo_epi16(v_gb, gs),
                            _mm256_mullo_epi16(v_rb, rs),
                        ));
                        let bv = _mm256_and_si256(_mm256_add_epi16(bi, pb), mask_ff);
                        let r8 = pack_u16x16_to_u8(t, rv);
                        let b8 = pack_u16x16_to_u8(t, bv);
                        rg_rows[i] = _mm256_set_m128i(g8, r8);
                        b_rows[i] = b8;
                    }
                } else if decor == 1 {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_add_epi8(_mm_loadu_si128(&rs_sl[i]), g8);
                        let b8 = _mm_add_epi8(_mm_loadu_si128(&bs_sl[i]), g8);
                        rg_rows[i] = _mm256_set_m128i(g8, r8);
                        b_rows[i] = b8;
                    }
                } else {
                    for i in 0..n {
                        let g8 = _mm_loadu_si128(&gs_sl[i]);
                        let r8 = _mm_loadu_si128(&rs_sl[i]);
                        let b8 = _mm_loadu_si128(&bs_sl[i]);
                        rg_rows[i] = _mm256_set_m128i(g8, r8);
                        b_rows[i] = b8;
                    }
                }
                (rg_rows, b_rows)
            };

            let lanes_rg = transpose16_u8_pair_avx2(t, &rg_rows);
            let lanes_b = transpose16_u8_sse(t, &b_rows);
            if x0 + 16 <= min_w {
                for l in 0..NL {
                    let r = _mm256_castsi256_si128(lanes_rg[l]);
                    let g = _mm256_extracti128_si256::<1>(lanes_rg[l]);
                    let b = lanes_b[l];
                    let px = l * lw + x0;
                    store_rgb16_u8(t, r, g, b, &shuf, &mut out_row[px * 3..]);
                }
            } else {
                for l in 0..NL {
                    let wl = widths[l] as usize;
                    if wl <= x0 {
                        continue;
                    }
                    let cnt = 16.min(wl - x0);
                    let r = _mm256_castsi256_si128(lanes_rg[l]);
                    let g = _mm256_extracti128_si256::<1>(lanes_rg[l]);
                    let b = lanes_b[l];
                    let px = l * lw + x0;
                    if cnt == 16 {
                        store_rgb16_u8(t, r, g, b, &shuf, &mut out_row[px * 3..]);
                    } else {
                        store_rgb16_u8(t, r, g, b, &shuf, &mut tmp);
                        out_row[px * 3..(px + cnt) * 3].copy_from_slice(&tmp[..cnt * 3]);
                    }
                }
            }
        }
    }
}

/// AVX-512 VBMI (`X64V4xToken`) native 8-bit RGB/RGBA inverse color transform +
/// 12-instruction `vpermt2b` 16×16 transpose + 2-instruction `vpermt2b` interleave.
/// Handles `decor == 0` (None), `decor == 1` (SubGreen), and `DECOR_ADAPT_PIX` (`adapt`).
#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn write_row_rgb_v4x<const NCH: usize>(
    _t: X64V4xToken,
    pix_cur: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    const fn tr(m: usize, hi: bool) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut p = 0;
        while p < 64 {
            let (l, s): (usize, usize) = (p / 16, p % 16);
            let s = if hi { s.wrapping_sub(8) } else { s };
            if s < 8 {
                t[p] = ((s / 4) * 64 + (s % 4) * 16 + 4 * m + l) as u8;
            }
            p += 1;
        }
        t
    }
    static TR_LO: [[u8; 64]; 4] = [tr(0, false), tr(1, false), tr(2, false), tr(3, false)];
    static TR_HI: [[u8; 64]; 4] = [tr(0, true), tr(1, true), tr(2, true), tr(3, true)];
    const HI_MASK: u64 = 0xFF00_FF00_FF00_FF00;

    const fn rgb1(l: usize) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut p = 0;
        while p < 48 {
            let (s, c) = (p / 3, p % 3);
            t[p] = match c {
                0 => (l * 16 + s) as u8,
                1 => (64 + l * 16 + s) as u8,
                _ => 0,
            };
            p += 1;
        }
        t
    }
    const fn rgb2(l: usize) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut p = 0;
        while p < 64 {
            t[p] = if p < 48 && p % 3 == 2 {
                (64 + l * 16 + p / 3) as u8
            } else {
                p as u8
            };
            p += 1;
        }
        t
    }
    static RGB1: [[u8; 64]; 4] = [rgb1(0), rgb1(1), rgb1(2), rgb1(3)];
    static RGB2: [[u8; 64]; 4] = [rgb2(0), rgb2(1), rgb2(2), rgb2(3)];

    const fn rgba(l: usize) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut p = 0;
        while p < 64 {
            let (s, c) = (p / 4, p % 4);
            t[p] = ((c % 2) * 64 + l * 16 + s) as u8;
            p += 1;
        }
        t
    }
    static RGBA: [[u8; 64]; 4] = [rgba(0), rgba(1), rgba(2), rgba(3)];
    const BA_MASK: u64 = 0xCCCC_CCCC_CCCC_CCCC;

    let tr_lo: [__m512i; 4] = core::array::from_fn(|m| _mm512_loadu_si512(&TR_LO[m]));
    let tr_hi: [__m512i; 4] = core::array::from_fn(|m| _mm512_loadu_si512(&TR_HI[m]));

    let g_all = &pix_cur[0][..lw];
    let r_all = &pix_cur[1][..lw];
    let b_all = &pix_cur[2][..lw];
    let a_all = if NCH == 4 { &pix_cur[3][..lw] } else { g_all };
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let blocks = lw.div_ceil(16);
    let full_blocks = lw / 16;
    let mut tmp = [0u8; 64];

    macro_rules! transpose4 {
        ($a:expr) => {{
            core::array::from_fn::<__m512i, 4, _>(|m| {
                let lo = _mm512_permutex2var_epi8($a[0], tr_lo[m], $a[1]);
                let hi = _mm512_permutex2var_epi8($a[2], tr_hi[m], $a[3]);
                _mm512_mask_blend_epi8(HI_MASK, lo, hi)
            })
        }};
    }

    macro_rules! emit_block {
        ($x0:expr, $lt_r:expr, $lt_g:expr, $lt_b:expr, $lt_a:expr) => {{
            if NCH == 3 {
                let rgb1_v: [__m512i; 4] = core::array::from_fn(|l| _mm512_loadu_si512(&RGB1[l]));
                let rgb2_v: [__m512i; 4] = core::array::from_fn(|l| _mm512_loadu_si512(&RGB2[l]));
                if $x0 + 22 <= min_w {
                    for l in 0..NL {
                        let (m, li) = (l / 4, l % 4);
                        let u = _mm512_permutex2var_epi8($lt_r[m], rgb1_v[li], $lt_g[m]);
                        let v = _mm512_permutex2var_epi8(u, rgb2_v[li], $lt_b[m]);
                        let px = l * lw + $x0;
                        let o: &mut [u8; 64] =
                            (&mut out_row[px * 3..px * 3 + 64]).try_into().unwrap();
                        _mm512_storeu_si512(o, v);
                    }
                } else {
                    for l in 0..NL {
                        let wl = widths[l] as usize;
                        if wl <= $x0 {
                            continue;
                        }
                        let cnt = 16.min(wl - $x0);
                        let (m, li) = (l / 4, l % 4);
                        let u = _mm512_permutex2var_epi8($lt_r[m], rgb1_v[li], $lt_g[m]);
                        let v = _mm512_permutex2var_epi8(u, rgb2_v[li], $lt_b[m]);
                        let px = l * lw + $x0;
                        if cnt == 16 && wl >= $x0 + 22 {
                            let o: &mut [u8; 64] =
                                (&mut out_row[px * 3..px * 3 + 64]).try_into().unwrap();
                            _mm512_storeu_si512(o, v);
                        } else if cnt == 16 {
                            _mm512_storeu_si512(&mut tmp, v);
                            let o: &mut [u8; 48] =
                                (&mut out_row[px * 3..px * 3 + 48]).try_into().unwrap();
                            *o = tmp[..48].try_into().unwrap();
                        } else {
                            let bytes = cnt * 3;
                            _mm512_storeu_si512(&mut tmp, v);
                            out_row[px * 3..px * 3 + bytes].copy_from_slice(&tmp[..bytes]);
                        }
                    }
                }
            } else {
                let rgba_v: [__m512i; 4] = core::array::from_fn(|l| _mm512_loadu_si512(&RGBA[l]));
                if $x0 + 16 <= min_w {
                    for l in 0..NL {
                        let (m, li) = (l / 4, l % 4);
                        let idx = rgba_v[li];
                        let rg = _mm512_permutex2var_epi8($lt_r[m], idx, $lt_g[m]);
                        let ba = _mm512_permutex2var_epi8($lt_b[m], idx, $lt_a[m]);
                        let v = _mm512_mask_blend_epi8(BA_MASK, rg, ba);
                        let px = l * lw + $x0;
                        let o: &mut [u8; 64] =
                            (&mut out_row[px * 4..px * 4 + 64]).try_into().unwrap();
                        _mm512_storeu_si512(o, v);
                    }
                } else {
                    for l in 0..NL {
                        let wl = widths[l] as usize;
                        if wl <= $x0 {
                            continue;
                        }
                        let cnt = 16.min(wl - $x0);
                        let (m, li) = (l / 4, l % 4);
                        let idx = rgba_v[li];
                        let rg = _mm512_permutex2var_epi8($lt_r[m], idx, $lt_g[m]);
                        let ba = _mm512_permutex2var_epi8($lt_b[m], idx, $lt_a[m]);
                        let v = _mm512_mask_blend_epi8(BA_MASK, rg, ba);
                        let px = l * lw + $x0;
                        if cnt == 16 {
                            let o: &mut [u8; 64] =
                                (&mut out_row[px * 4..px * 4 + 64]).try_into().unwrap();
                            _mm512_storeu_si512(o, v);
                        } else {
                            let bytes = cnt * 4;
                            _mm512_storeu_si512(&mut tmp, v);
                            out_row[px * 4..px * 4 + bytes].copy_from_slice(&tmp[..bytes]);
                        }
                    }
                }
            }
        }};
    }

    let z512 = _mm512_setzero_si512();
    let c128_512 = _mm512_set1_epi16(128);
    let mff_512 = _mm512_set1_epi16(0x00FF);
    let (v_gr512, v_gb512, v_rb512) = if let Some(aw) = adapt {
        let gr = _mm256_loadu_si256(&aw.gr);
        let gb = _mm256_loadu_si256(&aw.gb);
        let rb = _mm256_loadu_si256(&aw.rb);
        (
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(gr), gr),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(gb), gb),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(rb), rb),
        )
    } else {
        (z512, z512, z512)
    };

    macro_rules! adapt_pair32 {
        ($g32:expr, $r32:expr, $b32:expr) => {{
            let gv = _mm512_cvtepu8_epi16($g32);
            let ri = _mm512_cvtepu8_epi16($r32);
            let bi = _mm512_cvtepu8_epi16($b32);
            let gs = _mm512_sub_epi16(gv, c128_512);
            let pr = _mm512_srai_epi16::<5>(_mm512_mullo_epi16(v_gr512, gs));
            let rv = _mm512_and_si512(_mm512_add_epi16(ri, pr), mff_512);
            let rs = _mm512_sub_epi16(rv, c128_512);
            let pb = _mm512_srai_epi16::<5>(_mm512_add_epi16(
                _mm512_mullo_epi16(v_gb512, gs),
                _mm512_mullo_epi16(v_rb512, rs),
            ));
            let bv = _mm512_and_si512(_mm512_add_epi16(bi, pb), mff_512);
            (_mm512_cvtepi16_epi8(rv), _mm512_cvtepi16_epi8(bv))
        }};
    }

    macro_rules! load_lift4 {
        ($g_b:expr, $r_b:expr, $b_b:expr) => {{
            let ag: [__m512i; 4] = core::array::from_fn(|k| _mm512_loadu_si512(&$g_b[k]));
            let (ar, ab): ([__m512i; 4], [__m512i; 4]) = if adapt.is_some() {
                let mut ar = [z512; 4];
                let mut ab = [z512; 4];
                for k in 0..4 {
                    let g_lo = _mm512_castsi512_si256(ag[k]);
                    let g_hi = _mm512_extracti64x4_epi64::<1>(ag[k]);
                    let r_full = _mm512_loadu_si512(&$r_b[k]);
                    let b_full = _mm512_loadu_si512(&$b_b[k]);
                    let (rl, bl) = adapt_pair32!(
                        g_lo,
                        _mm512_castsi512_si256(r_full),
                        _mm512_castsi512_si256(b_full)
                    );
                    let (rh, bh) = adapt_pair32!(
                        g_hi,
                        _mm512_extracti64x4_epi64::<1>(r_full),
                        _mm512_extracti64x4_epi64::<1>(b_full)
                    );
                    ar[k] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(rl), rh);
                    ab[k] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(bl), bh);
                }
                (ar, ab)
            } else if decor == 1 {
                (
                    core::array::from_fn(|k| _mm512_add_epi8(_mm512_loadu_si512(&$r_b[k]), ag[k])),
                    core::array::from_fn(|k| _mm512_add_epi8(_mm512_loadu_si512(&$b_b[k]), ag[k])),
                )
            } else {
                (
                    core::array::from_fn(|k| _mm512_loadu_si512(&$r_b[k])),
                    core::array::from_fn(|k| _mm512_loadu_si512(&$b_b[k])),
                )
            };
            (ag, ar, ab)
        }};
    }

    for bk in 0..full_blocks {
        let x0 = bk * 16;
        let g_b: &[[u8; 64]] = bytemuck::cast_slice(&g_all[x0..x0 + 16]);
        let r_b: &[[u8; 64]] = bytemuck::cast_slice(&r_all[x0..x0 + 16]);
        let b_b: &[[u8; 64]] = bytemuck::cast_slice(&b_all[x0..x0 + 16]);
        let (ag, ar, ab) = load_lift4!(g_b, r_b, b_b);
        let lt_g = transpose4!(ag);
        let lt_r = transpose4!(ar);
        let lt_b = transpose4!(ab);
        let lt_a = if NCH == 4 {
            let a_b: &[[u8; 64]] = bytemuck::cast_slice(&a_all[x0..x0 + 16]);
            let aa: [__m512i; 4] = core::array::from_fn(|k| _mm512_loadu_si512(&a_b[k]));
            transpose4!(aa)
        } else {
            [z512; 4]
        };
        emit_block!(x0, lt_r, lt_g, lt_b, lt_a);
    }

    if full_blocks < blocks {
        let x0 = full_blocks * 16;
        let n = lw - x0;
        let mut pg = [[0u8; NL]; 16];
        let mut pr = [[0u8; NL]; 16];
        let mut pb = [[0u8; NL]; 16];
        let mut pa = [[0u8; NL]; 16];
        pg[..n].copy_from_slice(&g_all[x0..x0 + n]);
        pr[..n].copy_from_slice(&r_all[x0..x0 + n]);
        pb[..n].copy_from_slice(&b_all[x0..x0 + n]);
        if NCH == 4 {
            pa[..n].copy_from_slice(&a_all[x0..x0 + n]);
        }
        let g_b: &[[u8; 64]] = bytemuck::cast_slice(&pg);
        let r_b: &[[u8; 64]] = bytemuck::cast_slice(&pr);
        let b_b: &[[u8; 64]] = bytemuck::cast_slice(&pb);
        let (ag, ar, ab) = load_lift4!(g_b, r_b, b_b);
        let lt_g = transpose4!(ag);
        let lt_r = transpose4!(ar);
        let lt_b = transpose4!(ab);
        let lt_a = if NCH == 4 {
            let a_b: &[[u8; 64]] = bytemuck::cast_slice(&pa);
            let aa: [__m512i; 4] = core::array::from_fn(|k| _mm512_loadu_si512(&a_b[k]));
            transpose4!(aa)
        } else {
            [z512; 4]
        };
        emit_block!(x0, lt_r, lt_g, lt_b, lt_a);
    }
}
