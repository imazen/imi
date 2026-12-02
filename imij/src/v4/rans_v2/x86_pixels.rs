use super::x86::ld32;
use super::*;
use archmage::prelude::*;

#[rite(import_intrinsics)]
#[inline(always)]
fn unzigzag16_u8(_t: X64V3Token, rv: __m128i) -> __m128i {
    let zero8 = _mm_setzero_si128();
    let one8 = _mm_set1_epi8(1);
    let m7f = _mm_set1_epi8(0x7F);
    let shr = _mm_and_si128(_mm_srli_epi16::<1>(rv), m7f);
    let neg = _mm_sub_epi8(zero8, _mm_and_si128(rv, one8));
    _mm_xor_si128(shr, neg)
}

/// 16-lane AVX2 spatial reconstruction for all 10 modular-safe 8-bit predictors!
/// Pure 128-bit 8-bit arithmetic for `P_CLAMPED_GRAD`, `P_AVG_NNE`, `P_MED`, `P_GRAD`,
/// `P_AVG_WN`, `P_AVG_WNE`, `P_W`, `P_N` — hoisted `pred_id` and zero interior `ne` clamp.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_avx2(
    t: X64V3Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if row == 0 {
        let mut w = _mm_setzero_si128();
        for x in 0..lw {
            let d = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
            w = _mm_add_epi8(w, d);
            _mm_storeu_si128(&mut cur_pix[x], w);
        }
        return;
    }

    let mut w = _mm_loadu_si128(&prev_pix[0]);
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let wid0 = ld32(t, &widths[..8]);
    let wid1 = ld32(t, &widths[8..]);

    macro_rules! load_ne_edge {
        ($x:expr, $n:expr) => {{
            let x_next = ($x + 1).min(lw - 1);
            let ne_raw = _mm_loadu_si128(&prev_pix[x_next]);
            let next_col = _mm256_set1_epi32(($x + 1) as i32);
            let m0 = _mm256_cmpgt_epi32(wid0, next_col);
            let m1 = _mm256_cmpgt_epi32(wid1, next_col);
            let m16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
            let m8 = _mm_packs_epi16(
                _mm256_castsi256_si128(m16),
                _mm256_extracti128_si256::<1>(m16),
            );
            _mm_blendv_epi8($n, ne_raw, m8)
        }};
    }

    macro_rules! loop_no_ne {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                let $n = _mm_loadu_si128(&prev_pix[x]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                let cur = _mm_add_epi8(p, dz8);
                _mm_storeu_si128(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
        }};
    }

    macro_rules! loop_with_ne {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                let $n = _mm_loadu_si128(&prev_pix[x]);
                let $ne = _mm_loadu_si128(&prev_pix[x + 1]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                let cur = _mm_add_epi8(p, dz8);
                _mm_storeu_si128(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
            for x in inner_w..lw {
                let $n = _mm_loadu_si128(&prev_pix[x]);
                let $ne = load_ne_edge!(x, $n);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                let cur = _mm_add_epi8(p, dz8);
                _mm_storeu_si128(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => {
            let ones8 = _mm_set1_epi8(1);
            loop_no_ne!(|w, n, nw| {
                let _ = nw;
                let a = _mm_avg_epu8(w, n);
                let odd = _mm_and_si128(_mm_xor_si128(w, n), ones8);
                _mm_sub_epi8(a, odd)
            });
        }
        P_MED => loop_no_ne!(|w, n, nw| {
            let lo = _mm_min_epu8(w, n);
            let hi = _mm_max_epu8(w, n);
            let grad = _mm_sub_epi8(_mm_add_epi8(w, n), nw);
            let ge_hi = _mm_cmpeq_epi8(_mm_max_epu8(nw, hi), nw);
            let le_lo = _mm_cmpeq_epi8(_mm_min_epu8(nw, lo), nw);
            _mm_blendv_epi8(_mm_blendv_epi8(grad, hi, le_lo), lo, ge_hi)
        }),
        P_GRAD => loop_no_ne!(|w, n, nw| _mm_sub_epi8(_mm_add_epi8(w, n), nw)),
        P_PAETH => {
            let neg1 = _mm256_set1_epi16(-1);
            loop_no_ne!(|w, n, nw| {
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
            loop_with_ne!(|w, n, nw, ne| {
                let _ = (n, nw);
                let a = _mm_avg_epu8(w, ne);
                let odd = _mm_and_si128(_mm_xor_si128(w, ne), ones8);
                _mm_sub_epi8(a, odd)
            });
        }
        P_CLAMPED_GRAD => {
            // Pure 8-bit saturating signed subtract + clamp (exact for all u8x4!).
            let zero8 = _mm_setzero_si128();
            loop_with_ne!(|w, n, nw, ne| {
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
        P_AVG_NNE => {
            // Pure 8-bit arithmetic shift right by 1: ((d ^ 0x80) >> 1) - 64!
            let sign8 = _mm_set1_epi8(0x80u8 as i8);
            let m7f = _mm_set1_epi8(0x7F);
            let c64 = _mm_set1_epi8(64);
            loop_with_ne!(|w, n, nw, ne| {
                let _ = (w, nw);
                let d = _mm_sub_epi8(ne, n);
                let u = _mm_xor_si128(d, sign8);
                let half = _mm_and_si128(_mm_srli_epi16::<1>(u), m7f);
                let h = _mm_sub_epi8(half, c64);
                _mm_add_epi8(n, h)
            });
        }
        P_PLANAR3 => {
            let two16 = _mm256_set1_epi16(2);
            let mask_ff = _mm256_set1_epi16(0x00FF);
            loop_no_ne!(|w, n, nw| {
                let dn = _mm256_cvtepi8_epi16(_mm_sub_epi8(n, w));
                let dnw = _mm256_cvtepi8_epi16(_mm_sub_epi8(nw, w));
                // 3*dn - 2*dnw + 2 = dn + 2*(dn - dnw) + 2 (zero multiply!)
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
        _ => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

/// Multi-channel (`K = 2` or `K = 3`) lockstep AVX2 spatial reconstruction for channels
/// sharing the same `pred_id` on a row. Interleaves `K` independent `w -> cur` serial
/// dependency chains to hide the 6-7 cycle loop-carried latency on `P_CLAMPED_GRAD` / `P_MED`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_k_avx2<const K: usize>(
    t: X64V3Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; K],
    prev_pix: [&[[u8; NL]]; K],
    cur_pix: [&mut [[u8; NL]]; K],
) {
    if row == 0 {
        let mut w = [_mm_setzero_si128(); K];
        for x in 0..lw {
            for c in 0..K {
                let d = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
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
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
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
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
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
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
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
            let grad = _mm_sub_epi8(_mm_add_epi8(w, n), nw);
            let ge_hi = _mm_cmpeq_epi8(_mm_max_epu8(nw, hi), nw);
            let le_lo = _mm_cmpeq_epi8(_mm_min_epu8(nw, lo), nw);
            _mm_blendv_epi8(_mm_blendv_epi8(grad, hi, le_lo), lo, ge_hi)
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
        P_CLAMPED_GRAD => {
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
        P_AVG_NNE => {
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
        P_PLANAR3 => {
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

/// Fused AVX2 inverse color transform + 16x16 transpose + RGB/RGBA output writer.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn write_row_rgb_avx2<const NCH: usize>(
    t: X64V3Token,
    pix_cur: &[Vec<[u8; NL]>; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    let zero = _mm256_setzero_si256();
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
    let blocks = lw.div_ceil(16);
    let mut tmp = [0u8; 64];
    for bk in 0..blocks {
        let x0 = bk * 16;
        let n = 16.min(lw - x0);
        let mut r_rows = [zero; 16];
        let mut g_rows = [zero; 16];
        let mut b_rows = [zero; 16];
        let mut a_rows = [zero; 16];

        if adapt.is_some() {
            for i in 0..n {
                let x = x0 + i;
                let gv = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                let gs = _mm256_sub_epi16(gv, c128);
                let pr = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(v_gr, gs));
                let rv = _mm256_and_si256(_mm256_add_epi16(ri, pr), mask_ff);
                let rs = _mm256_sub_epi16(rv, c128);
                let pb = _mm256_srai_epi16::<5>(_mm256_add_epi16(
                    _mm256_mullo_epi16(v_gb, gs),
                    _mm256_mullo_epi16(v_rb, rs),
                ));
                let bv = _mm256_and_si256(_mm256_add_epi16(bi, pb), mask_ff);
                r_rows[i] = rv;
                g_rows[i] = gv;
                b_rows[i] = bv;
                if NCH == 4 {
                    a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                }
            }
        } else if decor == 1 {
            for i in 0..n {
                let x = x0 + i;
                let gv = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                r_rows[i] = _mm256_and_si256(_mm256_add_epi16(ri, gv), mask_ff);
                g_rows[i] = gv;
                b_rows[i] = _mm256_and_si256(_mm256_add_epi16(bi, gv), mask_ff);
                if NCH == 4 {
                    a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                }
            }
        } else {
            for i in 0..n {
                let x = x0 + i;
                g_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                r_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                b_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                if NCH == 4 {
                    a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                }
            }
        }

        let lanes_r = crate::recon::out_avx2::transpose16(t, &r_rows);
        let lanes_g = crate::recon::out_avx2::transpose16(t, &g_rows);
        let lanes_b = crate::recon::out_avx2::transpose16(t, &b_rows);
        let lanes_a = if NCH == 4 {
            crate::recon::out_avx2::transpose16(t, &a_rows)
        } else {
            [zero; 16]
        };

        for l in 0..NL {
            let wl = widths[l] as usize;
            if wl <= x0 {
                continue;
            }
            let cnt = 16.min(wl - x0);
            let ch = [lanes_r[l], lanes_g[l], lanes_b[l], lanes_a[l]];
            let px = l * lw + x0;
            if cnt == 16 {
                crate::recon::out_avx2::write8(
                    t,
                    &ch,
                    NCH,
                    &mut out_row[px * NCH..px * NCH + 16 * NCH],
                );
            } else {
                crate::recon::out_avx2::write8(t, &ch, NCH, &mut tmp[..16 * NCH]);
                out_row[px * NCH..(px + cnt) * NCH].copy_from_slice(&tmp[..cnt * NCH]);
            }
        }
    }
}
