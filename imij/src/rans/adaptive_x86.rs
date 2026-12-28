//! Tag 0 adaptive x86_64 row decoders (AVX2 and AVX-512) built on the shared
//! [`super::core_avx2`] and [`super::core_avx512`] primitives (`#[attune]` only).

pub(crate) mod avx2 {
    use super::super::core::{HybridUintSpec, LaneState, NL, Words};
    use super::super::core_avx2::{
        HybridKAvx2, all_run_skip_avx2, extra_phase, extra_phase_all, gather8, gather16, ld32,
        no_extra, no_extra_all, st32, token_update, token_update_all,
    };
    use super::super::{DecModel, LOG_M, TABLE};
    use archmage::prelude::*;

    pub(crate) use super::super::core_avx2::refill;

    const LOG_M_I32: i32 = LOG_M as i32;

    #[attune(v3, import_intrinsics)]
    fn token_idx(
        _t: X64V3Token,
        cmapv: __m256i,
        x: __m256i,
        run: &mut __m256i,
        sum: __m256i,
        inw: __m256i,
    ) -> (__m256i, __m256i) {
        let zero = _mm256_setzero_si256();
        let in_run = _mm256_and_si256(_mm256_cmpgt_epi32(*run, zero), inw);
        *run = _mm256_add_epi32(*run, in_run);
        let act = _mm256_andnot_si256(in_run, inw);
        let ex = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(sum)));
        let cls = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_sub_epi32(ex, _mm256_set1_epi32(126)), zero),
            _mm256_set1_epi32(15),
        );
        let ctx = _mm256_and_si256(_mm256_shuffle_epi8(cmapv, cls), _mm256_set1_epi32(3));
        let idx = _mm256_or_si256(
            _mm256_slli_epi32::<10>(ctx),
            _mm256_and_si256(x, _mm256_set1_epi32(1023)),
        );
        (act, idx)
    }

    #[attune(v3, import_intrinsics)]
    fn token_idx_all(_t: X64V3Token, cmapv: __m256i, x: __m256i, sum: __m256i) -> __m256i {
        let zero = _mm256_setzero_si256();
        let ex = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(sum)));
        let cls = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_sub_epi32(ex, _mm256_set1_epi32(126)), zero),
            _mm256_set1_epi32(15),
        );
        let ctx = _mm256_and_si256(_mm256_shuffle_epi8(cmapv, cls), _mm256_set1_epi32(3));
        _mm256_or_si256(
            _mm256_slli_epi32::<10>(ctx),
            _mm256_and_si256(x, _mm256_set1_epi32(1023)),
        )
    }

    #[attune(v3, import_intrinsics)]
    fn load16_pair(_t: X64V3Token, p: &[u16; NL]) -> (__m256i, __m256i) {
        let v = _mm256_loadu_si256(p);
        let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v));
        (lo, hi)
    }

    #[attune(v3, import_intrinsics)]
    fn store16_pair(_t: X64V3Token, dst: &mut [u16; NL], v0: __m256i, v1: __m256i) {
        let p = _mm256_permute4x64_epi64::<0b11011000>(_mm256_packus_epi32(v0, v1));
        _mm256_storeu_si256(dst, p);
    }

    struct Inst<'a, 'w> {
        cmapv: __m256i,
        hk: HybridKAvx2,
        dec: &'a [u32; TABLE],
        w: &'a Words<'w>,
        prev: &'a [[u16; NL]],
        cross: Option<&'a [[u16; NL]]>,
        x0: __m256i,
        x1: __m256i,
        r0: __m256i,
        r1: __m256i,
        w0: __m256i,
        w1: __m256i,
        wp: usize,
        xi: usize,
        row: usize,
    }

    #[attune(v3, import_intrinsics)]
    fn inst<'a, 'w>(
        t: X64V3Token,
        md: &'a DecModel,
        w: &'a Words<'w>,
        st: &LaneState,
        prev: &'a [[u16; NL]],
        cross: Option<&'a [[u16; NL]]>,
        row: usize,
    ) -> Inst<'a, 'w> {
        let mut cm = [0u8; 32];
        cm[..16].copy_from_slice(&md.ctx_map);
        cm[16..].copy_from_slice(&md.ctx_map);
        Inst {
            cmapv: _mm256_loadu_si256(&cm),
            hk: HybridKAvx2::from_spec(t, HybridUintSpec::new(md.vt, md.k, md.kr, md.m)),
            dec: &md.dec,
            w,
            prev,
            cross,
            x0: ld32(t, &st.x[..8]),
            x1: ld32(t, &st.x[8..]),
            r0: ld32(t, &st.run[..8]),
            r1: ld32(t, &st.run[8..]),
            w0: _mm256_setzero_si256(),
            w1: _mm256_setzero_si256(),
            wp: st.wp,
            xi: 0,
            row,
        }
    }

    #[attune(v3, import_intrinsics)]
    fn finish(t: X64V3Token, i: &Inst<'_, '_>, st: &mut LaneState) {
        st32(t, &mut st.x[..8], i.x0);
        st32(t, &mut st.x[8..], i.x1);
        st32(t, &mut st.run[..8], i.r0);
        st32(t, &mut st.run[8..], i.r1);
        st.wp = i.wp;
    }

    #[attune(v3, import_intrinsics)]
    fn neighbor_sum(t: X64V3Token, i: &Inst<'_, '_>, x: usize) -> (__m256i, __m256i) {
        let zero = _mm256_setzero_si256();
        let (mut s0, mut s1) = if i.row > 0 {
            let (n0, n1) = load16_pair(t, &i.prev[x]);
            if x > 0 {
                (_mm256_add_epi32(i.w0, n0), _mm256_add_epi32(i.w1, n1))
            } else {
                (_mm256_add_epi32(n0, n0), _mm256_add_epi32(n1, n1))
            }
        } else if x > 0 {
            (_mm256_add_epi32(i.w0, i.w0), _mm256_add_epi32(i.w1, i.w1))
        } else {
            (zero, zero)
        };
        if let Some(cr) = i.cross {
            let (c0, c1) = load16_pair(t, &cr[x]);
            s0 = _mm256_add_epi32(s0, c0);
            s1 = _mm256_add_epi32(s1, c1);
        }
        (s0, s1)
    }

    #[attune(v3, import_intrinsics)]
    #[cold]
    #[inline(never)]
    fn step_slow(
        t: X64V3Token,
        i: &mut Inst<'_, '_>,
        wid0: __m256i,
        wid1: __m256i,
        lw: usize,
        out: &mut [[u16; NL]],
    ) {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi32(-1);
        let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
        let x = i.xi;
        let colv = _mm256_set1_epi32(x as i32);
        let inw0 = _mm256_cmpgt_epi32(wid0, colv);
        let inw1 = _mm256_cmpgt_epi32(wid1, colv);
        let busy0 = _mm256_or_si256(_mm256_cmpgt_epi32(i.r0, zero), _mm256_xor_si256(inw0, ones));
        let busy1 = _mm256_or_si256(_mm256_cmpgt_epi32(i.r1, zero), _mm256_xor_si256(inw1, ones));
        let bm0 = _mm256_movemask_ps(_mm256_castsi256_ps(busy0));
        let bm1 = _mm256_movemask_ps(_mm256_castsi256_ps(busy1));
        if (bm0 & bm1) == 0xFF {
            let kk = all_run_skip_avx2(
                t,
                &mut i.r0,
                &mut i.r1,
                wid0,
                wid1,
                colv,
                inw0,
                inw1,
                lw - x,
            );
            if kk > 0 {
                for step_row in &mut out[x..x + kk] {
                    *step_row = [0u16; NL];
                }
                i.w0 = zero;
                i.w1 = zero;
                i.xi += kk;
                return;
            }
        }
        let (s0, s1) = neighbor_sum(t, i, x);
        let idle0 = bm0 == 0xFF;
        let idle1 = bm1 == 0xFF;
        let (mut x0, mut x1, mut r0, mut r1) = (i.x0, i.x1, i.r0, i.r1);
        let mut wp = i.wp;
        let (w0, w1);
        if !idle0 && !idle1 {
            let (a0, i0) = token_idx(t, i.cmapv, x0, &mut r0, s0, inw0);
            let (a1, i1) = token_idx(t, i.cmapv, x1, &mut r1, s1, inw1);
            let (e0, e1) = gather16::<TABLE>(t, i.dec, i0, i1);
            token_update::<LOG_M_I32>(t, e0, a0, i.w, &mut wp, &mut x0);
            token_update::<LOG_M_I32>(t, e1, a1, i.w, &mut wp, &mut x1);
            let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
            if _mm256_testz_si256(hi, hi_mask) != 0 {
                w0 = no_extra(t, &i.hk, &mut r0, a0, e0);
                w1 = no_extra(t, &i.hk, &mut r1, a1, e1);
            } else {
                w0 = extra_phase(t, &i.hk, i.w, &mut wp, &mut x0, &mut r0, a0, e0);
                w1 = extra_phase(t, &i.hk, i.w, &mut wp, &mut x1, &mut r1, a1, e1);
            }
        } else {
            let (xa, ra, sa, ia_, idle_x) = if idle0 {
                (&mut x1, &mut r1, s1, inw1, 0)
            } else {
                (&mut x0, &mut r0, s0, inw0, 1)
            };
            let (a, ix) = token_idx(t, i.cmapv, *xa, ra, sa, ia_);
            let e = gather8::<TABLE>(t, i.dec, ix);
            token_update::<LOG_M_I32>(t, e, a, i.w, &mut wp, xa);
            let v = if _mm256_testz_si256(_mm256_and_si256(e, a), hi_mask) != 0 {
                no_extra(t, &i.hk, ra, a, e)
            } else {
                extra_phase(t, &i.hk, i.w, &mut wp, xa, ra, a, e)
            };
            if idle_x == 0 {
                let in_run0 = _mm256_and_si256(_mm256_cmpgt_epi32(r0, zero), inw0);
                r0 = _mm256_add_epi32(r0, in_run0);
                w0 = zero;
                w1 = v;
            } else {
                let in_run1 = _mm256_and_si256(_mm256_cmpgt_epi32(r1, zero), inw1);
                r1 = _mm256_add_epi32(r1, in_run1);
                w0 = v;
                w1 = zero;
            }
        }
        store16_pair(t, &mut out[x], w0, w1);
        (i.x0, i.x1, i.r0, i.r1, i.w0, i.w1, i.wp) = (x0, x1, r0, r1, w0, w1, wp);
        i.xi += 1;
    }

    macro_rules! avx2_step_inw {
        ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $lw:expr, $out_c:expr) => {{
            let zero = _mm256_setzero_si256();
            let ones = _mm256_set1_epi32(-1);
            let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
            let or_r = _mm256_or_si256($inst.r0, $inst.r1);
            if _mm256_testz_si256(or_r, or_r) != 0 {
                let x = $inst.xi;
                let (s0, s1) = neighbor_sum($t, &$inst, x);
                let i0 = token_idx_all($t, $inst.cmapv, $inst.x0, s0);
                let i1 = token_idx_all($t, $inst.cmapv, $inst.x1, s1);
                let (e0, e1) = gather16::<TABLE>($t, $inst.dec, i0, i1);
                token_update_all::<LOG_M_I32>($t, e0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                token_update_all::<LOG_M_I32>($t, e1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                let hi = _mm256_or_si256(e0, e1);
                let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                    (
                        no_extra_all($t, &$inst.hk, &mut $inst.r0, e0),
                        no_extra_all($t, &$inst.hk, &mut $inst.r1, e1),
                    )
                } else {
                    (
                        extra_phase_all(
                            $t,
                            &$inst.hk,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x0,
                            &mut $inst.r0,
                            e0,
                        ),
                        extra_phase_all(
                            $t,
                            &$inst.hk,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x1,
                            &mut $inst.r1,
                            e1,
                        ),
                    )
                };
                store16_pair($t, &mut $out_c[x], w0, w1);
                $inst.w0 = w0;
                $inst.w1 = w1;
                $inst.xi = x + 1;
            } else {
                let in_r0 = _mm256_cmpgt_epi32($inst.r0, zero);
                let in_r1 = _mm256_cmpgt_epi32($inst.r1, zero);
                if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(in_r0, in_r1))) == 0xFF {
                    step_slow($t, &mut $inst, $wid0, $wid1, $lw, $out_c);
                } else {
                    $inst.r0 = _mm256_add_epi32($inst.r0, in_r0);
                    $inst.r1 = _mm256_add_epi32($inst.r1, in_r1);
                    let a0 = _mm256_xor_si256(in_r0, ones);
                    let a1 = _mm256_xor_si256(in_r1, ones);
                    let x = $inst.xi;
                    let (s0, s1) = neighbor_sum($t, &$inst, x);
                    let i0 = token_idx_all($t, $inst.cmapv, $inst.x0, s0);
                    let i1 = token_idx_all($t, $inst.cmapv, $inst.x1, s1);
                    let (e0, e1) = gather16::<TABLE>($t, $inst.dec, i0, i1);
                    token_update::<LOG_M_I32>($t, e0, a0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                    token_update::<LOG_M_I32>($t, e1, a1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                    let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
                    let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                        (
                            no_extra($t, &$inst.hk, &mut $inst.r0, a0, e0),
                            no_extra($t, &$inst.hk, &mut $inst.r1, a1, e1),
                        )
                    } else {
                        (
                            extra_phase(
                                $t,
                                &$inst.hk,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x0,
                                &mut $inst.r0,
                                a0,
                                e0,
                            ),
                            extra_phase(
                                $t,
                                &$inst.hk,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x1,
                                &mut $inst.r1,
                                a1,
                                e1,
                            ),
                        )
                    };
                    store16_pair($t, &mut $out_c[x], w0, w1);
                    $inst.w0 = w0;
                    $inst.w1 = w1;
                    $inst.xi = x + 1;
                }
            }
        }};
    }

    macro_rules! avx2_step_masked {
        ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $act0:expr, $act1:expr, $lw:expr, $out_c:expr) => {{
            let zero = _mm256_setzero_si256();
            let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
            let in_r0 = _mm256_and_si256(_mm256_cmpgt_epi32($inst.r0, zero), $act0);
            let in_r1 = _mm256_and_si256(_mm256_cmpgt_epi32($inst.r1, zero), $act1);
            let a0 = _mm256_andnot_si256(in_r0, $act0);
            let a1 = _mm256_andnot_si256(in_r1, $act1);
            let any_a = _mm256_or_si256(a0, a1);
            if _mm256_testz_si256(any_a, any_a) != 0 {
                step_slow($t, &mut $inst, $wid0, $wid1, $lw, $out_c);
            } else {
                $inst.r0 = _mm256_add_epi32($inst.r0, in_r0);
                $inst.r1 = _mm256_add_epi32($inst.r1, in_r1);
                let x = $inst.xi;
                let (s0, s1) = neighbor_sum($t, &$inst, x);
                let i0 = token_idx_all($t, $inst.cmapv, $inst.x0, s0);
                let i1 = token_idx_all($t, $inst.cmapv, $inst.x1, s1);
                let (e0, e1) = gather16::<TABLE>($t, $inst.dec, i0, i1);
                token_update::<LOG_M_I32>($t, e0, a0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                token_update::<LOG_M_I32>($t, e1, a1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
                let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                    (
                        no_extra($t, &$inst.hk, &mut $inst.r0, a0, e0),
                        no_extra($t, &$inst.hk, &mut $inst.r1, a1, e1),
                    )
                } else {
                    (
                        extra_phase(
                            $t,
                            &$inst.hk,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x0,
                            &mut $inst.r0,
                            a0,
                            e0,
                        ),
                        extra_phase(
                            $t,
                            &$inst.hk,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x1,
                            &mut $inst.r1,
                            a1,
                            e1,
                        ),
                    )
                };
                store16_pair($t, &mut $out_c[x], w0, w1);
                $inst.w0 = w0;
                $inst.w1 = w1;
                $inst.xi = x + 1;
            }
        }};
    }

    #[attune(wrap, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_row(
        t: X64V3Token,
        md: &DecModel,
        words: &Words<'_>,
        st: &mut LaneState,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[u16],
        cross: Option<&[u16]>,
        out: &mut [u16],
    ) {
        let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
        let zero = _mm256_setzero_si256();
        let all_active = widths.iter().all(|&w| w > 0);
        let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
        let is_two_tier = min_w > 0
            && min_w < lw
            && widths.contains(&(lw as u32))
            && widths
                .iter()
                .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
        let prev_c = &prev.as_chunks::<NL>().0[..lw];
        let cross_c = cross.map(|c| &c.as_chunks::<NL>().0[..lw]);
        let out_c = &mut out.as_chunks_mut::<NL>().0[..lw];
        let mut a = inst(t, md, words, st, prev_c, cross_c, row);
        if all_active {
            while a.xi < min_w {
                avx2_step_inw!(t, a, wid0, wid1, lw, out_c);
            }
        } else if min_w > 0 {
            let act0 = _mm256_cmpgt_epi32(wid0, zero);
            let act1 = _mm256_cmpgt_epi32(wid1, zero);
            while a.xi < min_w {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, out_c);
            }
        }
        if is_two_tier {
            let lwv = _mm256_set1_epi32(lw as i32);
            let act0 = _mm256_cmpeq_epi32(wid0, lwv);
            let act1 = _mm256_cmpeq_epi32(wid1, lwv);
            while a.xi < lw {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, out_c);
            }
        }
        while a.xi < lw {
            step_slow(t, &mut a, wid0, wid1, lw, out_c);
        }
        finish(t, &a, st);
    }

    #[attune(wrap, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_row2(
        t: X64V3Token,
        md: [&DecModel; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneState; 2],
        widths: &[u32; NL],
        lw: usize,
        rows: [usize; 2],
        prev: [&[u16]; 2],
        cross: [Option<&[u16]>; 2],
        out: [&mut [u16]; 2],
    ) {
        let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
        let zero = _mm256_setzero_si256();
        let all_active = widths.iter().all(|&w| w > 0);
        let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
        let is_two_tier = min_w > 0
            && min_w < lw
            && widths.contains(&(lw as u32))
            && widths
                .iter()
                .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
        let [sa, sb] = st;
        let [oa, ob] = out;
        let pa_c = &prev[0].as_chunks::<NL>().0[..lw];
        let pb_c = &prev[1].as_chunks::<NL>().0[..lw];
        let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
        let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
        let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
        let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
        if all_active {
            while a.xi < min_w && b.xi < min_w {
                avx2_step_inw!(t, a, wid0, wid1, lw, oa_c);
                avx2_step_inw!(t, b, wid0, wid1, lw, ob_c);
            }
            while a.xi < min_w {
                avx2_step_inw!(t, a, wid0, wid1, lw, oa_c);
            }
            while b.xi < min_w {
                avx2_step_inw!(t, b, wid0, wid1, lw, ob_c);
            }
        } else if min_w > 0 {
            let act0 = _mm256_cmpgt_epi32(wid0, zero);
            let act1 = _mm256_cmpgt_epi32(wid1, zero);
            while a.xi < min_w && b.xi < min_w {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, oa_c);
                avx2_step_masked!(t, b, wid0, wid1, act0, act1, lw, ob_c);
            }
            while a.xi < min_w {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, oa_c);
            }
            while b.xi < min_w {
                avx2_step_masked!(t, b, wid0, wid1, act0, act1, lw, ob_c);
            }
        }
        if is_two_tier {
            let lwv = _mm256_set1_epi32(lw as i32);
            let act0 = _mm256_cmpeq_epi32(wid0, lwv);
            let act1 = _mm256_cmpeq_epi32(wid1, lwv);
            while a.xi < lw && b.xi < lw {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, oa_c);
                avx2_step_masked!(t, b, wid0, wid1, act0, act1, lw, ob_c);
            }
            while a.xi < lw {
                avx2_step_masked!(t, a, wid0, wid1, act0, act1, lw, oa_c);
            }
            while b.xi < lw {
                avx2_step_masked!(t, b, wid0, wid1, act0, act1, lw, ob_c);
            }
        }
        while a.xi < lw {
            step_slow(t, &mut a, wid0, wid1, lw, oa_c);
        }
        while b.xi < lw {
            step_slow(t, &mut b, wid0, wid1, lw, ob_c);
        }
        finish(t, &a, sa);
        finish(t, &b, sb);
    }
}

pub(crate) mod avx512 {
    use super::super::core::{HybridUintSpec, LaneState, NL, Words};
    use super::super::core_avx512::{
        HybridK512, all_run_skip512, finish_step512, gather_dec512, ld32,
    };
    use super::super::{DecModel, LOG_M, TABLE};
    use archmage::prelude::*;

    #[attune(v4, import_intrinsics)]
    fn ld16(_t: X64V4Token, p: &[u16; NL]) -> __m512i {
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(p))
    }

    #[attune(v4, import_intrinsics)]
    fn idx_from_sum(_t: X64V4Token, cmapv: __m512i, x: __m512i, sum: __m512i) -> __m512i {
        let cls = _mm512_min_epu32(
            _mm512_sub_epi32(_mm512_set1_epi32(32), _mm512_lzcnt_epi32(sum)),
            _mm512_set1_epi32(15),
        );
        let ctx = _mm512_permutexvar_epi32(cls, cmapv);
        _mm512_or_si512(
            _mm512_slli_epi32::<LOG_M>(ctx),
            _mm512_and_si512(x, _mm512_set1_epi32(1023)),
        )
    }

    struct Inst<'a, 'w> {
        dec: &'a [u32; TABLE],
        w: &'a Words<'w>,
        prev: &'a [[u16; NL]],
        cross: Option<&'a [[u16; NL]]>,
        cmapv: __m512i,
        hk: HybridK512,
        x: __m512i,
        run: __m512i,
        uw: __m512i,
        wp: usize,
        xi: usize,
        row: usize,
    }

    #[attune(v4, import_intrinsics)]
    fn inst<'a, 'w>(
        t: X64V4Token,
        md: &'a DecModel,
        w: &'a Words<'w>,
        st: &LaneState,
        prev: &'a [[u16; NL]],
        cross: Option<&'a [[u16; NL]]>,
        row: usize,
    ) -> Inst<'a, 'w> {
        let cm: [u32; 16] = core::array::from_fn(|i| md.ctx_map[i] as u32 & 3);
        Inst {
            dec: &md.dec,
            w,
            prev,
            cross,
            cmapv: _mm512_loadu_si512(&cm),
            hk: HybridK512::from_spec(t, HybridUintSpec::new(md.vt, md.k, md.kr, md.m)),
            x: _mm512_loadu_si512(&st.x),
            run: _mm512_loadu_si512(&st.run),
            uw: _mm512_setzero_si512(),
            wp: st.wp,
            xi: 0,
            row,
        }
    }

    #[attune(v4, import_intrinsics)]
    fn finish(_t: X64V4Token, i: &Inst<'_, '_>, st: &mut LaneState) {
        _mm512_storeu_si512(&mut st.x, i.x);
        _mm512_storeu_si512(&mut st.run, i.run);
        st.wp = i.wp;
    }

    #[attune(v4, import_intrinsics)]
    fn neighbor_sum(t: X64V4Token, i: &Inst<'_, '_>, xi: usize) -> __m512i {
        let mut sum = if i.row > 0 {
            let n = ld16(t, &i.prev[xi]);
            if xi > 0 {
                _mm512_add_epi32(i.uw, n)
            } else {
                _mm512_add_epi32(n, n)
            }
        } else if xi > 0 {
            _mm512_add_epi32(i.uw, i.uw)
        } else {
            _mm512_setzero_si512()
        };
        if let Some(cr) = i.cross {
            sum = _mm512_add_epi32(sum, ld16(t, &cr[xi]));
        }
        sum
    }

    #[attune(v4, import_intrinsics)]
    #[cold]
    #[inline(never)]
    fn step_slow(
        t: X64V4Token,
        i: &mut Inst<'_, '_>,
        widv: __m512i,
        lw: usize,
        out: &mut [[u16; NL]],
    ) {
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi32(1);
        let xi = i.xi;
        let colv = _mm512_set1_epi32(xi as i32);
        let inw: __mmask16 = _mm512_cmpgt_epu32_mask(widv, colv);
        let running: __mmask16 = _mm512_cmpgt_epu32_mask(i.run, zero);
        if (running | !inw) == 0xFFFF {
            let k = all_run_skip512(t, &mut i.run, widv, colv, inw, lw - xi);
            if k > 0 {
                for step_row in &mut out[xi..xi + k] {
                    *step_row = [0u16; NL];
                }
                i.uw = zero;
                i.xi += k;
                return;
            }
        }
        let in_run = running & inw;
        i.run = _mm512_mask_sub_epi32(i.run, in_run, i.run, one);
        let act = inw & !in_run;
        let sum = neighbor_sum(t, i, xi);
        let idx = idx_from_sum(t, i.cmapv, i.x, sum);
        let e = gather_dec512::<TABLE>(t, i.dec, idx);
        let val = finish_step512::<LOG_M>(t, &i.hk, e, act, i.w, &mut i.x, &mut i.run, &mut i.wp);
        i.uw = val;
        _mm256_storeu_si256(&mut out[xi], _mm512_cvtepi32_epi16(val));
        i.xi = xi + 1;
    }

    macro_rules! avx512_prep_idx {
        ($t:expr, $i:expr, $active:expr, $act:ident, $idx:ident) => {
            let one = _mm512_set1_epi32(1);
            let running: __mmask16 = _mm512_test_epi32_mask($i.run, $i.run) & $active;
            let $act: __mmask16 = $active & !running;
            if running != 0 {
                $i.run = _mm512_mask_sub_epi32($i.run, running, $i.run, one);
            }
            let sum = neighbor_sum($t, &$i, $i.xi);
            let $idx = idx_from_sum($t, $i.cmapv, $i.x, sum);
        };
    }

    macro_rules! avx512_finish {
        ($t:expr, $i:expr, $act:expr, $e:expr, $out:expr) => {{
            let xi = $i.xi;
            let val = finish_step512::<LOG_M>(
                $t,
                &$i.hk,
                $e,
                $act,
                $i.w,
                &mut $i.x,
                &mut $i.run,
                &mut $i.wp,
            );
            $i.uw = val;
            _mm256_storeu_si256(&mut $out[xi], _mm512_cvtepi32_epi16(val));
            $i.xi = xi + 1;
        }};
    }

    macro_rules! avx512_step_inw {
        ($t:expr, $i:expr, $widv:expr, $active:expr, $lw:expr, $out:expr) => {{
            let running: __mmask16 = _mm512_test_epi32_mask($i.run, $i.run) & $active;
            if running == $active {
                step_slow($t, &mut $i, $widv, $lw, $out);
            } else {
                avx512_prep_idx!($t, $i, $active, act, idx);
                let e = gather_dec512::<TABLE>($t, $i.dec, idx);
                avx512_finish!($t, $i, act, e, $out);
            }
        }};
    }

    #[attune(wrap, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_row(
        t: X64V4Token,
        md: &DecModel,
        words: &Words<'_>,
        st: &mut LaneState,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[u16],
        cross: Option<&[u16]>,
        out: &mut [u16],
    ) {
        let widv = ld32(t, widths);
        let active: __mmask16 = _mm512_cmpgt_epu32_mask(widv, _mm512_setzero_si512());
        let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
        let active_full: __mmask16 = _mm512_cmpeq_epu32_mask(widv, _mm512_set1_epi32(lw as i32));
        let is_two_tier = min_w > 0
            && min_w < lw
            && active_full != 0
            && widths
                .iter()
                .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
        let prev_c = &prev.as_chunks::<NL>().0[..lw];
        let cross_c = cross.map(|c| &c.as_chunks::<NL>().0[..lw]);
        let out_c = &mut out.as_chunks_mut::<NL>().0[..lw];
        let mut a = inst(t, md, words, st, prev_c, cross_c, row);
        while a.xi < min_w {
            avx512_step_inw!(t, a, widv, active, lw, out_c);
        }
        if is_two_tier {
            while a.xi < lw {
                avx512_step_inw!(t, a, widv, active_full, lw, out_c);
            }
        }
        while a.xi < lw {
            step_slow(t, &mut a, widv, lw, out_c);
        }
        finish(t, &a, st);
    }

    #[attune(wrap, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_row2(
        t: X64V4Token,
        md: [&DecModel; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneState; 2],
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: [&[u16]; 2],
        cross: [Option<&[u16]>; 2],
        out: [&mut [u16]; 2],
    ) {
        let widv = ld32(t, widths);
        let active: __mmask16 = _mm512_cmpgt_epu32_mask(widv, _mm512_setzero_si512());
        let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
        let active_full: __mmask16 = _mm512_cmpeq_epu32_mask(widv, _mm512_set1_epi32(lw as i32));
        let is_two_tier = min_w > 0
            && min_w < lw
            && active_full != 0
            && widths
                .iter()
                .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
        let [sa, sb] = st;
        let [oa, ob] = out;
        let pa_c = &prev[0].as_chunks::<NL>().0[..lw];
        let pb_c = &prev[1].as_chunks::<NL>().0[..lw];
        let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
        let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
        let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, row);
        let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, row);
        while a.xi < min_w && b.xi < min_w {
            let run_a: __mmask16 = _mm512_test_epi32_mask(a.run, a.run) & active;
            let run_b: __mmask16 = _mm512_test_epi32_mask(b.run, b.run) & active;
            if run_a != active && run_b != active {
                avx512_prep_idx!(t, a, active, act_a, idx_a);
                avx512_prep_idx!(t, b, active, act_b, idx_b);
                let ea = gather_dec512::<TABLE>(t, a.dec, idx_a);
                let eb = gather_dec512::<TABLE>(t, b.dec, idx_b);
                avx512_finish!(t, a, act_a, ea, oa_c);
                avx512_finish!(t, b, act_b, eb, ob_c);
            } else {
                avx512_step_inw!(t, a, widv, active, lw, oa_c);
                avx512_step_inw!(t, b, widv, active, lw, ob_c);
            }
        }
        while a.xi < min_w {
            avx512_step_inw!(t, a, widv, active, lw, oa_c);
        }
        while b.xi < min_w {
            avx512_step_inw!(t, b, widv, active, lw, ob_c);
        }
        if is_two_tier {
            while a.xi < lw && b.xi < lw {
                let run_a: __mmask16 = _mm512_test_epi32_mask(a.run, a.run) & active_full;
                let run_b: __mmask16 = _mm512_test_epi32_mask(b.run, b.run) & active_full;
                if run_a != active_full && run_b != active_full {
                    avx512_prep_idx!(t, a, active_full, act_a, idx_a);
                    avx512_prep_idx!(t, b, active_full, act_b, idx_b);
                    let ea = gather_dec512::<TABLE>(t, a.dec, idx_a);
                    let eb = gather_dec512::<TABLE>(t, b.dec, idx_b);
                    avx512_finish!(t, a, act_a, ea, oa_c);
                    avx512_finish!(t, b, act_b, eb, ob_c);
                } else {
                    avx512_step_inw!(t, a, widv, active_full, lw, oa_c);
                    avx512_step_inw!(t, b, widv, active_full, lw, ob_c);
                }
            }
            while a.xi < lw {
                avx512_step_inw!(t, a, widv, active_full, lw, oa_c);
            }
            while b.xi < lw {
                avx512_step_inw!(t, b, widv, active_full, lw, ob_c);
            }
        }
        while a.xi < lw {
            step_slow(t, &mut a, widv, lw, oa_c);
        }
        while b.xi < lw {
            step_slow(t, &mut b, widv, lw, ob_c);
        }
        finish(t, &a, sa);
        finish(t, &b, sb);
    }

    #[attune(v4, import_intrinsics)]
    #[inline(never)]
    fn step_inw_one(
        t: X64V4Token,
        i: &mut Inst<'_, '_>,
        widv: __m512i,
        active: __mmask16,
        lw: usize,
        out: &mut [[u16; NL]],
    ) {
        avx512_step_inw!(t, *i, widv, active, lw, out);
    }

    /// Register-promoted, const-cross-specialized 3-way interior loop (`row > 0`, `xi >= 1`, `xi < min_w`).
    #[attune(v4, import_intrinsics)]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row3_inner<const CA: bool, const CB: bool, const CC: bool>(
        t: X64V4Token,
        a: &mut Inst<'_, '_>,
        b: &mut Inst<'_, '_>,
        c: &mut Inst<'_, '_>,
        widv: __m512i,
        active: __mmask16,
        lw: usize,
        min_w: usize,
        oa_c: &mut [[u16; NL]],
        ob_c: &mut [[u16; NL]],
        oc_c: &mut [[u16; NL]],
    ) {
        let one = _mm512_set1_epi32(1);
        let (a_dec, b_dec, c_dec) = (a.dec, b.dec, c.dec);
        let (a_w, b_w, c_w) = (a.w, b.w, c.w);
        let (a_prev, b_prev, c_prev) = (a.prev, b.prev, c.prev);
        let a_cr = if CA { a.cross.unwrap() } else { a_prev };
        let b_cr = if CB { b.cross.unwrap() } else { b_prev };
        let c_cr = if CC { c.cross.unwrap() } else { c_prev };
        let (a_cmap, b_cmap, c_cmap) = (a.cmapv, b.cmapv, c.cmapv);
        let (a_hk, b_hk, c_hk) = (a.hk, b.hk, c.hk);

        let (mut ax, mut bx, mut cx) = (a.x, b.x, c.x);
        let (mut ar, mut br, mut cr_r) = (a.run, b.run, c.run);
        let (mut auw, mut buw, mut cuw) = (a.uw, b.uw, c.uw);
        let (mut awp, mut bwp, mut cwp) = (a.wp, b.wp, c.wp);
        let (mut axi, mut bxi, mut cxi) = (a.xi, b.xi, c.xi);

        macro_rules! prep_inner {
            ($has_cr:expr, $prev:expr, $cr:expr, $cmap:expr, $xi:expr, $uw:expr, $x:expr, $r:ident, $running:expr, $act:ident, $idx:ident) => {
                let $act: __mmask16 = active & !$running;
                if $running != 0 {
                    $r = _mm512_mask_sub_epi32($r, $running, $r, one);
                }
                let mut sum = _mm512_add_epi32($uw, ld16(t, &$prev[$xi]));
                if $has_cr {
                    sum = _mm512_add_epi32(sum, ld16(t, &$cr[$xi]));
                }
                let $idx = idx_from_sum(t, $cmap, $x, sum);
            };
        }

        while axi < min_w && bxi < min_w && cxi < min_w {
            let run_a = _mm512_test_epi32_mask(ar, ar) & active;
            let run_b = _mm512_test_epi32_mask(br, br) & active;
            let run_c = _mm512_test_epi32_mask(cr_r, cr_r) & active;
            if run_a != active && run_b != active && run_c != active {
                prep_inner!(
                    CA, a_prev, a_cr, a_cmap, axi, auw, ax, ar, run_a, act_a, idx_a
                );
                prep_inner!(
                    CB, b_prev, b_cr, b_cmap, bxi, buw, bx, br, run_b, act_b, idx_b
                );
                prep_inner!(
                    CC, c_prev, c_cr, c_cmap, cxi, cuw, cx, cr_r, run_c, act_c, idx_c
                );
                let ea = gather_dec512::<TABLE>(t, a_dec, idx_a);
                let eb = gather_dec512::<TABLE>(t, b_dec, idx_b);
                let ec = gather_dec512::<TABLE>(t, c_dec, idx_c);
                auw = finish_step512::<LOG_M>(t, &a_hk, ea, act_a, a_w, &mut ax, &mut ar, &mut awp);
                _mm256_storeu_si256(&mut oa_c[axi], _mm512_cvtepi32_epi16(auw));
                axi += 1;
                buw = finish_step512::<LOG_M>(t, &b_hk, eb, act_b, b_w, &mut bx, &mut br, &mut bwp);
                _mm256_storeu_si256(&mut ob_c[bxi], _mm512_cvtepi32_epi16(buw));
                bxi += 1;
                cuw =
                    finish_step512::<LOG_M>(t, &c_hk, ec, act_c, c_w, &mut cx, &mut cr_r, &mut cwp);
                _mm256_storeu_si256(&mut oc_c[cxi], _mm512_cvtepi32_epi16(cuw));
                cxi += 1;
            } else {
                (a.x, a.run, a.uw, a.wp, a.xi) = (ax, ar, auw, awp, axi);
                (b.x, b.run, b.uw, b.wp, b.xi) = (bx, br, buw, bwp, bxi);
                (c.x, c.run, c.uw, c.wp, c.xi) = (cx, cr_r, cuw, cwp, cxi);
                step_inw_one(t, a, widv, active, lw, oa_c);
                step_inw_one(t, b, widv, active, lw, ob_c);
                step_inw_one(t, c, widv, active, lw, oc_c);
                (ax, ar, auw, awp, axi) = (a.x, a.run, a.uw, a.wp, a.xi);
                (bx, br, buw, bwp, bxi) = (b.x, b.run, b.uw, b.wp, b.xi);
                (cx, cr_r, cuw, cwp, cxi) = (c.x, c.run, c.uw, c.wp, c.xi);
            }
        }
        (a.x, a.run, a.uw, a.wp, a.xi) = (ax, ar, auw, awp, axi);
        (b.x, b.run, b.uw, b.wp, b.xi) = (bx, br, buw, bwp, bxi);
        (c.x, c.run, c.uw, c.wp, c.xi) = (cx, cr_r, cuw, cwp, cxi);
    }

    #[attune(v4, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row3_phase(
        t: X64V4Token,
        a: &mut Inst<'_, '_>,
        b: &mut Inst<'_, '_>,
        c: &mut Inst<'_, '_>,
        widv: __m512i,
        active: __mmask16,
        lw: usize,
        end_w: usize,
        rows: [usize; 3],
        has_cross: (bool, bool, bool),
        oa_c: &mut [[u16; NL]],
        ob_c: &mut [[u16; NL]],
        oc_c: &mut [[u16; NL]],
    ) {
        if rows[0] > 0 && rows[1] > 0 && rows[2] > 0 && a.xi < end_w && b.xi < end_w && c.xi < end_w
        {
            if a.xi == 0 {
                step_inw_one(t, a, widv, active, lw, oa_c);
            }
            if b.xi == 0 {
                step_inw_one(t, b, widv, active, lw, ob_c);
            }
            if c.xi == 0 {
                step_inw_one(t, c, widv, active, lw, oc_c);
            }
            if a.xi < end_w && b.xi < end_w && c.xi < end_w {
                match has_cross {
                    (false, false, false) => {
                        decode_row3_inner::<false, false, false>(
                            t, a, b, c, widv, active, lw, end_w, oa_c, ob_c, oc_c,
                        );
                    }
                    (true, true, false) => {
                        decode_row3_inner::<true, true, false>(
                            t, a, b, c, widv, active, lw, end_w, oa_c, ob_c, oc_c,
                        );
                    }
                    (true, false, false) => {
                        decode_row3_inner::<true, false, false>(
                            t, a, b, c, widv, active, lw, end_w, oa_c, ob_c, oc_c,
                        );
                    }
                    (false, true, false) => {
                        decode_row3_inner::<false, true, false>(
                            t, a, b, c, widv, active, lw, end_w, oa_c, ob_c, oc_c,
                        );
                    }
                    _ => {
                        while a.xi < end_w && b.xi < end_w && c.xi < end_w {
                            let run_a: __mmask16 = _mm512_test_epi32_mask(a.run, a.run) & active;
                            let run_b: __mmask16 = _mm512_test_epi32_mask(b.run, b.run) & active;
                            let run_c: __mmask16 = _mm512_test_epi32_mask(c.run, c.run) & active;
                            if run_a != active && run_b != active && run_c != active {
                                avx512_prep_idx!(t, *a, active, act_a, idx_a);
                                avx512_prep_idx!(t, *b, active, act_b, idx_b);
                                avx512_prep_idx!(t, *c, active, act_c, idx_c);
                                let ea = gather_dec512::<TABLE>(t, a.dec, idx_a);
                                let eb = gather_dec512::<TABLE>(t, b.dec, idx_b);
                                let ec = gather_dec512::<TABLE>(t, c.dec, idx_c);
                                avx512_finish!(t, *a, act_a, ea, oa_c);
                                avx512_finish!(t, *b, act_b, eb, ob_c);
                                avx512_finish!(t, *c, act_c, ec, oc_c);
                            } else {
                                step_inw_one(t, a, widv, active, lw, oa_c);
                                step_inw_one(t, b, widv, active, lw, ob_c);
                                step_inw_one(t, c, widv, active, lw, oc_c);
                            }
                        }
                    }
                }
            }
        } else {
            while a.xi < end_w && b.xi < end_w && c.xi < end_w {
                let run_a: __mmask16 = _mm512_test_epi32_mask(a.run, a.run) & active;
                let run_b: __mmask16 = _mm512_test_epi32_mask(b.run, b.run) & active;
                let run_c: __mmask16 = _mm512_test_epi32_mask(c.run, c.run) & active;
                if run_a != active && run_b != active && run_c != active {
                    avx512_prep_idx!(t, *a, active, act_a, idx_a);
                    avx512_prep_idx!(t, *b, active, act_b, idx_b);
                    avx512_prep_idx!(t, *c, active, act_c, idx_c);
                    let ea = gather_dec512::<TABLE>(t, a.dec, idx_a);
                    let eb = gather_dec512::<TABLE>(t, b.dec, idx_b);
                    let ec = gather_dec512::<TABLE>(t, c.dec, idx_c);
                    avx512_finish!(t, *a, act_a, ea, oa_c);
                    avx512_finish!(t, *b, act_b, eb, ob_c);
                    avx512_finish!(t, *c, act_c, ec, oc_c);
                } else {
                    step_inw_one(t, a, widv, active, lw, oa_c);
                    step_inw_one(t, b, widv, active, lw, ob_c);
                    step_inw_one(t, c, widv, active, lw, oc_c);
                }
            }
        }
        while a.xi < end_w {
            step_inw_one(t, a, widv, active, lw, oa_c);
        }
        while b.xi < end_w {
            step_inw_one(t, b, widv, active, lw, ob_c);
        }
        while c.xi < end_w {
            step_inw_one(t, c, widv, active, lw, oc_c);
        }
    }

    #[attune(wrap, import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_row3(
        t: X64V4Token,
        md: [&DecModel; 3],
        words: [&Words<'_>; 3],
        st: [&mut LaneState; 3],
        widths: &[u32; NL],
        lw: usize,
        rows: [usize; 3],
        prev: [&[u16]; 3],
        cross: [Option<&[u16]>; 3],
        out: [&mut [u16]; 3],
    ) {
        let widv = ld32(t, widths);
        let active: __mmask16 = _mm512_cmpgt_epu32_mask(widv, _mm512_setzero_si512());
        let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
        let active_full: __mmask16 = _mm512_cmpeq_epu32_mask(widv, _mm512_set1_epi32(lw as i32));
        let is_two_tier = min_w > 0
            && min_w < lw
            && active_full != 0
            && widths
                .iter()
                .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
        let [sa, sb, sc] = st;
        let [oa, ob, oc] = out;
        let pa_c = &prev[0].as_chunks::<NL>().0[..lw];
        let pb_c = &prev[1].as_chunks::<NL>().0[..lw];
        let pc_c = &prev[2].as_chunks::<NL>().0[..lw];
        let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let cc_c = cross[2].map(|c| &c.as_chunks::<NL>().0[..lw]);
        let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
        let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
        let oc_c = &mut oc.as_chunks_mut::<NL>().0[..lw];
        let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
        let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
        let mut c = inst(t, md[2], words[2], sc, pc_c, cc_c, rows[2]);
        let has_cross = (ca_c.is_some(), cb_c.is_some(), cc_c.is_some());

        if min_w > 0 {
            decode_row3_phase(
                t, &mut a, &mut b, &mut c, widv, active, lw, min_w, rows, has_cross, oa_c, ob_c,
                oc_c,
            );
        }
        if is_two_tier {
            decode_row3_phase(
                t,
                &mut a,
                &mut b,
                &mut c,
                widv,
                active_full,
                lw,
                lw,
                rows,
                has_cross,
                oa_c,
                ob_c,
                oc_c,
            );
        }
        while a.xi < lw {
            step_slow(t, &mut a, widv, lw, oa_c);
        }
        while b.xi < lw {
            step_slow(t, &mut b, widv, lw, ob_c);
        }
        while c.xi < lw {
            step_slow(t, &mut c, widv, lw, oc_c);
        }
        finish(t, &a, sa);
        finish(t, &b, sb);
        finish(t, &c, sc);
    }
}
