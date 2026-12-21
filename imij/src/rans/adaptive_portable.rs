//! Portable (magetypes) lossless row decoder: one canonical body compiled
//! for NEON, wasm128, and scalar tiers. Bit-identical to
//! `rans::decode_row_scalar` — same per-lane rANS order, context classes,
//! renorm points, and stream-word consumption order.
//!
//! One `decode_row_impl<const U32: bool>` body covers both storage widths:
//! state/refill/emit logic is shared; only the context-term vector loads
//! (u16x16 widen vs u32x8 load+clamp) and the emit stores differ, and those
//! are gated on the const parameter, so each monomorphization keeps exactly
//! its own storage path. `Px` is implemented only for `u16` and `u32`
//! storage, so `decode_row::<S>` selects the instantiation on
//! `core::mem::size_of::<S>()` — a constant per monomorphization; in
//! observed optimized code the inactive storage path is removed.
//!
//! Vectorized (u32x8 halves of the 16 lanes): width/run/active masks, run
//! countdown, context-term loads and sums, class computation via the
//! f32-exponent trick (exact for sums < 2^24), the rANS state update, and
//! the renorm-need mask. Per-lane scalar work remains for ctx_map/table
//! gathers, extra-bit pulls (wasm128 has no per-lane variable shifts),
//! emit stores, and renorm word loads — matching the NEON lossy kernel's
//! vector-scalar split.

#[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
use crate::mask_of;
use crate::px::Px;
use crate::rans::{DecModel, LOG_M, LaneState, M, NCTX, NL, RANS_L, Words};
use archmage::prelude::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::core_wasm::{refill_scalar, refill_wasm128};

// WASM has no per-lane integer shifts. Extract each of the eight fixed lanes
// once, then reassemble vectors so extra-bit refills still use ordered swizzles.
// Callers bound each width to 0..=16, including the second half of wide tokens.
// Retain the original strict-package path: cold 4K worker tests regressed there;
// the measured gains apply to relaxed packages. This adds no wire-mode choice.
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[magetypes(define(u32x8), wasm128, scalar)]
fn pull_integer(
    token: Token,
    value: magetypes::simd::generic::u32x8<Token>,
    widths: magetypes::simd::generic::u32x8<Token>,
) -> (
    magetypes::simd::generic::u32x8<Token>,
    magetypes::simd::generic::u32x8<Token>,
) {
    let values = value.to_array();
    let widths = widths.to_array();
    let bits = core::array::from_fn(|i| values[i] & (1u32.wrapping_shl(widths[i]).wrapping_sub(1)));
    let shifted = core::array::from_fn(|i| values[i].wrapping_shr(widths[i]));
    (
        u32x8::from_array_t(token, shifted),
        u32x8::from_array_t(token, bits),
    )
}

#[allow(clippy::too_many_arguments)]
#[magetypes(define(u32x8, i32x8, u16x16), neon, wasm128, scalar)]
fn decode_row_impl<const U32: bool>(
    token: Token,
    md: &DecModel,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    // Storage views: exactly one pair is real (non-empty); the other is
    // `&[]`/`&mut []` passed by the caller and never touched because every
    // use sits behind `if U32` / `if !U32`.
    prev16: &[u16],
    cross16: Option<&[u16]>,
    out16: &mut [u16],
    prev32: &[u32],
    cross32: Option<&[u32]>,
    out32: &mut [u32],
) {
    let lim = u32x8::splat_t(token, RANS_L);
    let zero = u32x8::zero_t(token);
    let one = u32x8::splat_t(token, 1);
    let m10 = u32x8::splat_t(token, M - 1);
    let c126 = i32x8::splat_t(token, 126);
    let czero = i32x8::zero_t(token);
    let c15 = i32x8::splat_t(token, 15);
    let c16 = u32x8::splat_t(token, 1 << 16);
    let sh = md.ctx_shift;
    let wv = [
        u32x8::from_slice_t(token, &widths[..8]),
        u32x8::from_slice_t(token, &widths[8..]),
    ];

    #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
    let mut sym_l = [0u32; NL];
    #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
    let mut extra = [0u32; NL];
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    let (mut bases, mut bit_widths, mut runs) = ([0u32; NL], [0u32; NL], [0u32; NL]);
    let mut e_arr = [0u32; NL];
    let mut cls_arr = [0i32; NL];

    let mut wp = st.wp;
    for px in 0..lw {
        let pxv = u32x8::splat_t(token, px as u32);
        let xv = [
            u32x8::from_slice_t(token, &st.x[..8]),
            u32x8::from_slice_t(token, &st.x[8..]),
        ];
        #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
        let mut xv = xv;
        let mut amask = 0u32;
        let mut act = [zero, zero];
        for h in 0..2 {
            let rv = u32x8::from_slice_t(token, &st.run[8 * h..8 * h + 8]);
            let inrun = rv.simd_gt(zero);
            let inw = pxv.simd_lt(wv[h]);
            // Width is checked before the run gate: lanes past their width
            // keep run[l] untouched, so only in-width lanes decrement.
            (rv + (inw & inrun)).store((&mut st.run[8 * h..8 * h + 8]).try_into().unwrap());
            act[h] = inw & inrun.not();
            amask |= act[h].bitmask() << (8 * h);
        }

        // No active entropy lanes: run counters were already decremented in
        // width, and every output is zero. Preserve states and stream position.
        #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
        if amask == 0 {
            if U32 {
                out32[px * NL..px * NL + NL].fill(0);
            } else {
                out16[px * NL..px * NL + NL].fill(0);
            }
            continue;
        }

        // Context sums: (x>0,row>0) -> uw+un; edges double the live term.
        let ka = u32x8::splat_t(
            token,
            if px > 0 { 1 } else { 0 } + if row == 0 && px > 0 { 1 } else { 0 },
        );
        let kb = u32x8::splat_t(
            token,
            if row > 0 { 1 } else { 0 } + if px == 0 && row > 0 { 1 } else { 0 },
        );
        // u16 storage: materialize all three terms once per pixel as a
        // widened u16x16 (values < 2^16, no clamp needed). u32 storage
        // loads per half below with the model shift and 2^16 clamp.
        let mut uw16 = u16x16::zero_t(token);
        let mut un16 = u16x16::zero_t(token);
        let mut cv16 = u16x16::zero_t(token);
        if !U32 {
            if px > 0 {
                uw16 = u16x16::from_slice_t(token, &out16[(px - 1) * NL..px * NL])
                    .shr_logical_uniform(sh);
            }
            if row > 0 {
                un16 = u16x16::from_slice_t(token, &prev16[px * NL..px * NL + NL])
                    .shr_logical_uniform(sh);
            }
            if let Some(c) = cross16 {
                cv16 =
                    u16x16::from_slice_t(token, &c[px * NL..px * NL + NL]).shr_logical_uniform(sh);
            }
        }
        let term32 = |v: u32x8| v.shr_logical_uniform(sh).min(c16);
        for h in 0..2 {
            let at = px * NL + 8 * h;
            let (uw, un, cv) = if U32 {
                (
                    if px > 0 {
                        term32(u32x8::from_slice_t(token, &out32[at - NL..at]))
                    } else {
                        zero
                    },
                    if row > 0 {
                        term32(u32x8::from_slice_t(token, &prev32[at..at + 8]))
                    } else {
                        zero
                    },
                    if let Some(c) = cross32 {
                        term32(u32x8::from_slice_t(token, &c[at..at + 8]))
                    } else {
                        zero
                    },
                )
            } else {
                (
                    if h == 0 {
                        uw16.widen_low()
                    } else {
                        uw16.widen_high()
                    },
                    if h == 0 {
                        un16.widen_low()
                    } else {
                        un16.widen_high()
                    },
                    if h == 0 {
                        cv16.widen_low()
                    } else {
                        cv16.widen_high()
                    },
                )
            };
            let sum = uw * ka + un * kb + cv;
            // class = min(bit_length(sum), 15): the f32 exponent of an
            // integer < 2^24 converts exactly, so field-126 = bit_length.
            let e = sum
                .bitcast_i32x8()
                .to_f32x8()
                .bitcast_i32x8()
                .shr_logical_const::<23>()
                - c126;
            cls_arr[8 * h..8 * h + 8].copy_from_slice(&e.clamp(czero, c15).to_array());
        }

        // Scalar gather: ctx_map + decode table per active lane; dead lanes
        // emit 0 now (exactly the scalar pass-1 behavior).
        for l in 0..NL {
            if amask & (1 << l) == 0 {
                // Relaxed SIMD emits every lane in the vector output pass.
                #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
                if U32 {
                    out32[px * NL + l] = 0;
                } else {
                    out16[px * NL + l] = 0;
                }
                continue;
            }
            let ctx = md.ctx_map[cls_arr[l] as usize] as usize & (NCTX - 1);
            e_arr[l] = md.dec[(ctx << LOG_M) | (st.x[l] & (M - 1)) as usize];
            let symbol = ((e_arr[l] >> 20) & 255) as usize;
            #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
            {
                sym_l[l] = symbol as u32;
                extra[l] = 0;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
            {
                let (base, bits, run) = md.tok[symbol];
                bases[l] = base;
                bit_widths[l] = bits;
                runs[l] = if run { u32::MAX } else { 0 };
            }
        }

        // rANS update + renorm-need, then ordered word refill.
        for h in 0..2 {
            let ev = u32x8::from_slice_t(token, &e_arr[8 * h..8 * h + 8]);
            let nx = ((ev & m10) + one) * xv[h].shr_logical_const::<10>() // LOG_M
                + (ev.shr_logical_const::<10>() & m10);
            // `act` is a comparison mask (lane-uniform), so the relaxed
            // lane-select is bit-identical; `wasm_relaxed` falls back to
            // `blend` on every strict build and tier.
            let xx =
                incant!(crate::wasm_relaxed::sel_u32x8(token, act[h], nx, xv[h]) without token);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let filled = incant!(refill(token, xx, act[h] & xx.simd_lt(lim), words, &mut wp) without token);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    xv[h] = filled;
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                filled.store((&mut st.x[8 * h..8 * h + 8]).try_into().unwrap());
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let need = (act[h] & xx.simd_lt(lim)).bitmask();
                xx.store((&mut st.x[8 * h..8 * h + 8]).try_into().unwrap());
                let mut m = need;
                let mut r = 0usize;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    st.x[8 * h + i] = (st.x[8 * h + i] << 16) | words.word(wp + r) as u32;
                    r += 1;
                    m &= m - 1;
                }
                wp += r;
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
        {
            let bit_widths = [
                u32x8::from_slice_t(token, &bit_widths[..8]),
                u32x8::from_slice_t(token, &bit_widths[8..]),
            ];
            let sixteen = u32x8::splat_t(token, 16);
            let mut extras = [zero; 2];
            // Direct tokens need neither extra-bit shifts nor refills. Keep
            // emission shared, but avoid executing sixteen zero-width pulls.
            let any_bits = ((bit_widths[0] & act[0]) | (bit_widths[1] & act[1])).simd_gt(zero);
            if any_bits.bitmask() != 0 {
                for h in 0..2 {
                    let n = bit_widths[h].min(sixteen);
                    let mask = act[h] & n.simd_gt(zero);
                    let (shifted, bits) = incant!(pull_integer(token, xv[h], n) without token);
                    let shifted = u32x8::blend(mask, shifted, xv[h]);
                    xv[h] = incant!(refill(token, shifted, mask & shifted.simd_lt(lim), words, &mut wp) without token);
                    extras[h] = bits & mask;
                }
                let high = [
                    act[0] & bit_widths[0].simd_gt(sixteen),
                    act[1] & bit_widths[1].simd_gt(sixteen),
                ];
                if (high[0] | high[1]).bitmask() != 0 {
                    for h in 0..2 {
                        let n = (bit_widths[h] - sixteen) & high[h];
                        let (shifted, bits) = incant!(pull_integer(token, xv[h], n) without token);
                        let shifted = u32x8::blend(high[h], shifted, xv[h]);
                        xv[h] = incant!(refill(token, shifted, high[h] & shifted.simd_lt(lim), words, &mut wp) without token);
                        extras[h] |= bits.shl_const::<16>();
                    }
                }
            }
            for h in 0..2 {
                xv[h].store((&mut st.x[8 * h..8 * h + 8]).try_into().unwrap());
                let base = u32x8::from_slice_t(token, &bases[8 * h..8 * h + 8]);
                let run_mask = act[h] & u32x8::from_slice_t(token, &runs[8 * h..8 * h + 8]);
                let value = base + extras[h];
                let previous = u32x8::from_slice_t(token, &st.run[8 * h..8 * h + 8]);
                u32x8::blend(run_mask, value, previous)
                    .store((&mut st.run[8 * h..8 * h + 8]).try_into().unwrap());
                let output = value & act[h] & run_mask.not();
                let at = px * NL + 8 * h;
                if U32 {
                    output.store((&mut out32[at..at + 8]).try_into().unwrap());
                } else {
                    out16[at..at + 8].copy_from_slice(&output.to_array().map(|v| v as u16));
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
        {
            // Extra-bit pulls, low half (nb <= 16) — per-lane scalar shifts.
            let mut m = amask;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                let nb = md.tok[sym_l[l] as usize].1.min(16);
                if nb > 0 {
                    extra[l] = st.x[l] & mask_of(nb);
                    st.x[l] >>= nb;
                    if st.x[l] < RANS_L {
                        st.x[l] = (st.x[l] << 16) | words.word(wp) as u32;
                        wp += 1;
                    }
                }
            }
            // High half (nb > 16) + emit.
            let mut m = amask;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                let nb = md.tok[sym_l[l] as usize].1;
                if nb > 16 {
                    let n2 = nb - 16;
                    extra[l] |= (st.x[l] & mask_of(n2)) << 16;
                    st.x[l] >>= n2;
                    if st.x[l] < RANS_L {
                        st.x[l] = (st.x[l] << 16) | words.word(wp) as u32;
                        wp += 1;
                    }
                }
                let (base, _, is_run) = md.tok[sym_l[l] as usize];
                let u = base.wrapping_add(extra[l]);
                if is_run {
                    st.run[l] = u;
                    if U32 {
                        out32[px * NL + l] = 0;
                    } else {
                        out16[px * NL + l] = 0;
                    }
                } else if U32 {
                    out32[px * NL + l] = u;
                } else {
                    out16[px * NL + l] = u as u16;
                }
            }
        }
    }
    st.wp = wp;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sel_v128(
    m: core::arch::wasm32::v128,
    a: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    #[cfg(target_feature = "relaxed-simd")]
    {
        i32x4_relaxed_laneselect(a, b, m)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        v128_bitselect(a, b, m)
    }
}

/// Deduplicated single-`v128` constants for `decode_row_u16_wasm128` and its
/// tail loop: 12 `v128`s instead of 21 (eliminating 9 duplicate `u32x8` pairs).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmRowU16Consts {
    lim: core::arch::wasm32::v128,
    one: core::arch::wasm32::v128,
    m10: core::arch::wasm32::v128,
    m255: core::arch::wasm32::v128,
    nb_mask: core::arch::wasm32::v128,
    nb_gt1: core::arch::wasm32::v128,
    c126: core::arch::wasm32::v128,
    c15_u8: core::arch::wasm32::v128,
    c3_u8: core::arch::wasm32::v128,
    vt: core::arch::wasm32::v128,
    vtm1: core::arch::wasm32::v128,
    cmapv: core::arch::wasm32::v128,
    mpow: u32,
    mmask: u32,
    mpow_v: core::arch::wasm32::v128,
    mmask_v: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmRowU16Consts {
    #[inline(always)]
    fn new(token: archmage::Wasm128Token, md: &DecModel) -> Self {
        use core::arch::wasm32::*;
        use magetypes::simd::generic::u8x16;
        let h = |v: u32| i32x4_splat(core::hint::black_box(v as i32));
        let mpow = 1u32 << md.m;
        let mmask = mpow - 1;
        Self {
            lim: h(RANS_L),
            one: h(1),
            m10: h(M - 1),
            m255: h(255),
            nb_mask: h(0xF000_0000),
            nb_gt1: h(0xE000_0000),
            c126: h(126),
            c15_u8: u8x16_splat(core::hint::black_box(15)),
            c3_u8: u8x16_splat(core::hint::black_box(3)),
            vt: i32x4_splat(md.vt as i32),
            vtm1: i32x4_splat((md.vt - 1) as i32),
            cmapv: u8x16::load_t(token, &md.ctx_map).into_repr(),
            mpow,
            mmask,
            mpow_v: i32x4_splat(mpow as i32),
            mmask_v: i32x4_splat(mmask as i32),
        }
    }
}

/// Branchless per-half extra-bits pull + ordered swizzle refill for
/// `decode_row_u16_wasm128` when at least one active lane in the half has
/// `nb > 0` (`u16` storage guarantees `nb <= 15`, and `TokenCfg::v1`
/// guarantees `rk == k`, `rm == m`, and `base = ((1 << m) | (tt & mask)) << nb`).
/// Uses a pure-SIMD 1-bit path when all active lanes have `nb <= 1`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pull_half_u16_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmRowU16Consts,
    words: &Words<'_>,
    wp: &mut usize,
    x: &mut [core::arch::wasm32::v128; 2],
    u: &mut [core::arch::wasm32::v128; 2],
    e_act: [core::arch::wasm32::v128; 2],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u32x8;
    let zero = i32x4_splat(0);
    // Pure-SIMD fast path: every active lane has nb in {0, 1}.
    if !v128_any_true(v128_and(v128_or(e_act[0], e_act[1]), kc.nb_gt1)) {
        let mut sx = [zero; 2];
        let mut need = [zero; 2];
        for q in 0..2 {
            let nb = u32x4_shr(e_act[q], 28);
            let has = i32x4_sub(zero, nb);
            let ex = v128_and(x[q], nb);
            let shifted_u = v128_or(
                i32x4_shl(v128_or(kc.mpow_v, v128_and(u[q], kc.mmask_v)), 1),
                ex,
            );
            u[q] = sel_v128(has, shifted_u, u[q]);
            sx[q] = sel_v128(has, u32x4_shr(x[q], 1), x[q]);
            need[q] = v128_and(has, u32x4_lt(sx[q], kc.lim));
        }
        *x = refill_wasm128(
            token,
            u32x8::from_repr_t(token, sx),
            u32x8::from_repr_t(token, need),
            words,
            wp,
        )
        .into_repr();
        return;
    }
    let nr = [u32x4_shr(e_act[0], 28), u32x4_shr(e_act[1], 28)];
    let mpow = kc.mpow;
    let mmask = kc.mmask;
    #[inline(always)]
    fn lane(xv: u32, uv: u32, n: u32, mpow: u32, mmask: u32) -> (i32, i32) {
        let ex = xv & ((1u32 << n) - 1);
        let nx = xv >> n;
        let nu = if n != 0 {
            ((mpow | (uv & mmask)) << n) | ex
        } else {
            uv
        };
        (nx as i32, nu as i32)
    }
    let (x0, u0) = lane(
        u32x4_extract_lane::<0>(x[0]),
        u32x4_extract_lane::<0>(u[0]),
        u32x4_extract_lane::<0>(nr[0]),
        mpow,
        mmask,
    );
    let (x1, u1) = lane(
        u32x4_extract_lane::<1>(x[0]),
        u32x4_extract_lane::<1>(u[0]),
        u32x4_extract_lane::<1>(nr[0]),
        mpow,
        mmask,
    );
    let (x2, u2) = lane(
        u32x4_extract_lane::<2>(x[0]),
        u32x4_extract_lane::<2>(u[0]),
        u32x4_extract_lane::<2>(nr[0]),
        mpow,
        mmask,
    );
    let (x3, u3) = lane(
        u32x4_extract_lane::<3>(x[0]),
        u32x4_extract_lane::<3>(u[0]),
        u32x4_extract_lane::<3>(nr[0]),
        mpow,
        mmask,
    );
    let (x4, u4) = lane(
        u32x4_extract_lane::<0>(x[1]),
        u32x4_extract_lane::<0>(u[1]),
        u32x4_extract_lane::<0>(nr[1]),
        mpow,
        mmask,
    );
    let (x5, u5) = lane(
        u32x4_extract_lane::<1>(x[1]),
        u32x4_extract_lane::<1>(u[1]),
        u32x4_extract_lane::<1>(nr[1]),
        mpow,
        mmask,
    );
    let (x6, u6) = lane(
        u32x4_extract_lane::<2>(x[1]),
        u32x4_extract_lane::<2>(u[1]),
        u32x4_extract_lane::<2>(nr[1]),
        mpow,
        mmask,
    );
    let (x7, u7) = lane(
        u32x4_extract_lane::<3>(x[1]),
        u32x4_extract_lane::<3>(u[1]),
        u32x4_extract_lane::<3>(nr[1]),
        mpow,
        mmask,
    );
    let nx = [i32x4(x0, x1, x2, x3), i32x4(x4, x5, x6, x7)];
    let need = [
        v128_and(i32x4_ne(nr[0], zero), u32x4_lt(nx[0], kc.lim)),
        v128_and(i32x4_ne(nr[1], zero), u32x4_lt(nx[1], kc.lim)),
    ];
    *x = refill_wasm128(
        token,
        u32x8::from_repr_t(token, nx),
        u32x8::from_repr_t(token, need),
        words,
        wp,
    )
    .into_repr();
    *u = [i32x4(u0, u1, u2, u3), i32x4(u4, u5, u6, u7)];
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pull_half_u16_wasm128_outline(
    token: archmage::Wasm128Token,
    kc: &WasmRowU16Consts,
    words: &Words<'_>,
    wp: &mut usize,
    x: &mut [core::arch::wasm32::v128; 2],
    u: &mut [core::arch::wasm32::v128; 2],
    e_act: [core::arch::wasm32::v128; 2],
) {
    pull_half_u16_wasm128(token, kc, words, wp, x, u, e_act);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gather_u16_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmRowU16Consts,
    row: usize,
    px: usize,
    prev_c: &[[u16; NL]],
    cross_c: Option<&[[u16; NL]]>,
    dec: &[u32; crate::rans::TABLE],
    w0: [core::arch::wasm32::v128; 2],
    w1: [core::arch::wasm32::v128; 2],
    x0: [core::arch::wasm32::v128; 2],
    x1: [core::arch::wasm32::v128; 2],
) -> ([core::arch::wasm32::v128; 2], [core::arch::wasm32::v128; 2]) {
    use crate::rans::TABLE;
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u16x16;

    let zero = [i32x4_splat(0); 2];

    let (mut s0, mut s1) = if row > 0 {
        let n16 = u16x16::load_t(token, &prev_c[px]);
        let (n0, n1) = (n16.widen_low().into_repr(), n16.widen_high().into_repr());
        if px > 0 {
            (
                [i32x4_add(w0[0], n0[0]), i32x4_add(w0[1], n0[1])],
                [i32x4_add(w1[0], n1[0]), i32x4_add(w1[1], n1[1])],
            )
        } else {
            (
                [i32x4_add(n0[0], n0[0]), i32x4_add(n0[1], n0[1])],
                [i32x4_add(n1[0], n1[0]), i32x4_add(n1[1], n1[1])],
            )
        }
    } else if px > 0 {
        (
            [i32x4_add(w0[0], w0[0]), i32x4_add(w0[1], w0[1])],
            [i32x4_add(w1[0], w1[0]), i32x4_add(w1[1], w1[1])],
        )
    } else {
        (zero, zero)
    };
    if let Some(cr) = cross_c {
        let c16 = u16x16::load_t(token, &cr[px]);
        let (c0, c1) = (c16.widen_low().into_repr(), c16.widen_high().into_repr());
        s0[0] = i32x4_add(s0[0], c0[0]);
        s0[1] = i32x4_add(s0[1], c0[1]);
        s1[0] = i32x4_add(s1[0], c1[0]);
        s1[1] = i32x4_add(s1[1], c1[1]);
    }
    let cls0 = [
        i32x4_sub(u32x4_shr(f32x4_convert_i32x4(s0[0]), 23), kc.c126),
        i32x4_sub(u32x4_shr(f32x4_convert_i32x4(s0[1]), 23), kc.c126),
    ];
    let cls1 = [
        i32x4_sub(u32x4_shr(f32x4_convert_i32x4(s1[0]), 23), kc.c126),
        i32x4_sub(u32x4_shr(f32x4_convert_i32x4(s1[1]), 23), kc.c126),
    ];
    let c_u8 = u8x16_min(
        u8x16_narrow_i16x8(
            i16x8_narrow_i32x4(cls0[0], cls0[1]),
            i16x8_narrow_i32x4(cls1[0], cls1[1]),
        ),
        kc.c15_u8,
    );
    let ctx_u8 = v128_and(
        crate::rans::core_wasm::swizzle_wasm(kc.cmapv, c_u8),
        kc.c3_u8,
    );
    let idx0 = v128_or(
        u16x8_shl(u16x8_extend_low_u8x16(ctx_u8), 10),
        u16x8_narrow_i32x4(v128_and(x0[0], kc.m10), v128_and(x0[1], kc.m10)),
    );
    let idx1 = v128_or(
        u16x8_shl(u16x8_extend_high_u8x16(ctx_u8), 10),
        u16x8_narrow_i32x4(v128_and(x1[0], kc.m10), v128_and(x1[1], kc.m10)),
    );
    let e0 = [
        i32x4(
            dec[u16x8_extract_lane::<0>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<1>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<2>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<3>(idx0) as usize & (TABLE - 1)] as i32,
        ),
        i32x4(
            dec[u16x8_extract_lane::<4>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<5>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<6>(idx0) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<7>(idx0) as usize & (TABLE - 1)] as i32,
        ),
    ];
    let e1 = [
        i32x4(
            dec[u16x8_extract_lane::<0>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<1>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<2>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<3>(idx1) as usize & (TABLE - 1)] as i32,
        ),
        i32x4(
            dec[u16x8_extract_lane::<4>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<5>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<6>(idx1) as usize & (TABLE - 1)] as i32,
            dec[u16x8_extract_lane::<7>(idx1) as usize & (TABLE - 1)] as i32,
        ),
    ];
    (e0, e1)
}

/// Register-resident wasm128 16-bit row decoder (strict + relaxed):
/// - deduplicated single-`v128` constants (`WasmRowU16Consts`) + register-resident
///   `x`, `run`, `west` across the entire row and tail;
/// - fast `px < min_w && run == 0` loop with zero per-pixel masks or `md.tok` loads;
/// - multi-column skip when all active lanes are inside zero runs;
/// - single `i8x16_swizzle` context-map lookup for all 16 lanes;
/// - pure-SIMD `nb <= 1` extra-bit pull + branchless direct-extract `nb >= 2`
///   pull + ordered swizzle refill;
/// - single-instruction `u16x8_narrow_i32x4` stores.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_row_u16_wasm128(
    token: archmage::Wasm128Token,
    md: &DecModel,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev16: &[u16],
    cross16: Option<&[u16]>,
    out16: &mut [u16],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{u16x16, u32x8};

    if lw == 0 {
        return;
    }
    let prev_c = if row > 0 {
        &prev16.as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let cross_c = cross16.map(|c| &c.as_chunks::<NL>().0[..lw]);
    let out_c = &mut out16.as_chunks_mut::<NL>().0[..lw];

    let kc = WasmRowU16Consts::new(token, md);
    let zero = i32x4_splat(0);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let dec = &md.dec;

    let mut x0 = u32x8::from_slice_t(token, &st.x[..8]).into_repr();
    let mut x1 = u32x8::from_slice_t(token, &st.x[8..]).into_repr();
    let mut r0 = u32x8::from_slice_t(token, &st.run[..8]).into_repr();
    let mut r1 = u32x8::from_slice_t(token, &st.run[8..]).into_repr();
    let mut w0 = [zero; 2];
    let mut w1 = [zero; 2];
    let mut wp = st.wp;

    #[inline(always)]
    fn any_nz2(a: [v128; 2], b: [v128; 2]) -> bool {
        v128_any_true(v128_or(v128_or(a[0], a[1]), v128_or(b[0], b[1])))
    }

    #[inline(always)]
    fn any_nz(a: [v128; 2]) -> bool {
        v128_any_true(v128_or(a[0], a[1]))
    }

    #[inline(always)]
    fn reduce_min_v2(a: [v128; 2]) -> u32 {
        let m4 = u32x4_min(a[0], a[1]);
        let m2 = u32x4_min(m4, i32x4_shuffle::<2, 3, 0, 1>(m4, m4));
        let m1 = u32x4_min(m2, i32x4_shuffle::<1, 0, 3, 2>(m2, m2));
        u32x4_extract_lane::<0>(m1)
    }

    #[inline(always)]
    fn store16(token: archmage::Wasm128Token, dst: &mut [u16; NL], lo: [v128; 2], hi: [v128; 2]) {
        u16x16::from_repr_t(
            token,
            [
                u16x8_narrow_i32x4(lo[0], lo[1]),
                u16x8_narrow_i32x4(hi[0], hi[1]),
            ],
        )
        .store(dst);
    }

    #[inline(always)]
    fn rans_step(kc: &WasmRowU16Consts, e: [v128; 2], x: [v128; 2]) -> [v128; 2] {
        [
            i32x4_add(
                i32x4_mul(
                    i32x4_add(v128_and(e[0], kc.m10), kc.one),
                    u32x4_shr(x[0], 10),
                ),
                v128_and(u32x4_shr(e[0], 10), kc.m10),
            ),
            i32x4_add(
                i32x4_mul(
                    i32x4_add(v128_and(e[1], kc.m10), kc.one),
                    u32x4_shr(x[1], 10),
                ),
                v128_and(u32x4_shr(e[1], 10), kc.m10),
            ),
        ]
    }

    let mut px = 0usize;
    while px < min_w {
        if !any_nz2(r0, r1) {
            // Fast path: all 16 lanes in width and not in a run.
            let (e0, e1) =
                gather_u16_wasm128(token, &kc, row, px, prev_c, cross_c, dec, w0, w1, x0, x1);
            let nx0 = rans_step(&kc, e0, x0);
            let nx1 = rans_step(&kc, e1, x1);
            x0 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, nx0),
                u32x8::from_repr_t(token, [u32x4_lt(nx0[0], kc.lim), u32x4_lt(nx0[1], kc.lim)]),
                words,
                &mut wp,
            )
            .into_repr();
            x1 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, nx1),
                u32x8::from_repr_t(token, [u32x4_lt(nx1[0], kc.lim), u32x4_lt(nx1[1], kc.lim)]),
                words,
                &mut wp,
            )
            .into_repr();
            let sym0 = [
                v128_and(u32x4_shr(e0[0], 20), kc.m255),
                v128_and(u32x4_shr(e0[1], 20), kc.m255),
            ];
            let sym1 = [
                v128_and(u32x4_shr(e1[0], 20), kc.m255),
                v128_and(u32x4_shr(e1[1], 20), kc.m255),
            ];
            let ir0 = [u32x4_gt(sym0[0], kc.vtm1), u32x4_gt(sym0[1], kc.vtm1)];
            let ir1 = [u32x4_gt(sym1[0], kc.vtm1), u32x4_gt(sym1[1], kc.vtm1)];
            let mut u0 = [
                i32x4_sub(sym0[0], v128_and(ir0[0], kc.vt)),
                i32x4_sub(sym0[1], v128_and(ir0[1], kc.vt)),
            ];
            let mut u1 = [
                i32x4_sub(sym1[0], v128_and(ir1[0], kc.vt)),
                i32x4_sub(sym1[1], v128_and(ir1[1], kc.vt)),
            ];
            if v128_any_true(v128_and(v128_or(e0[0], e0[1]), kc.nb_mask)) {
                pull_half_u16_wasm128(token, &kc, words, &mut wp, &mut x0, &mut u0, e0);
            }
            if v128_any_true(v128_and(v128_or(e1[0], e1[1]), kc.nb_mask)) {
                pull_half_u16_wasm128(token, &kc, words, &mut wp, &mut x1, &mut u1, e1);
            }
            r0 = [v128_and(u0[0], ir0[0]), v128_and(u0[1], ir0[1])];
            r1 = [v128_and(u1[0], ir1[0]), v128_and(u1[1], ir1[1])];
            w0 = [v128_andnot(u0[0], ir0[0]), v128_andnot(u0[1], ir0[1])];
            w1 = [v128_andnot(u1[0], ir1[0]), v128_andnot(u1[1], ir1[1])];
            store16(token, &mut out_c[px], w0, w1);
            px += 1;
        } else {
            let ir0 = [u32x4_gt(r0[0], zero), u32x4_gt(r0[1], zero)];
            let ir1 = [u32x4_gt(r1[0], zero), u32x4_gt(r1[1], zero)];
            let act0 = [v128_not(ir0[0]), v128_not(ir0[1])];
            let act1 = [v128_not(ir1[0]), v128_not(ir1[1])];
            if !any_nz2(act0, act1) {
                // Multi-column all-run skip inside min_w.
                let min_run =
                    reduce_min_v2([u32x4_min(r0[0], r1[0]), u32x4_min(r0[1], r1[1])]) as usize;
                let kk = min_run.min(min_w - px);
                let kv = i32x4_splat(kk as i32);
                r0 = [i32x4_sub(r0[0], kv), i32x4_sub(r0[1], kv)];
                r1 = [i32x4_sub(r1[0], kv), i32x4_sub(r1[1], kv)];
                for row_out in &mut out_c[px..px + kk] {
                    *row_out = [0u16; NL];
                }
                w0 = [zero; 2];
                w1 = [zero; 2];
                px += kk;
                continue;
            }
            r0 = [i32x4_add(r0[0], ir0[0]), i32x4_add(r0[1], ir0[1])];
            r1 = [i32x4_add(r1[0], ir1[0]), i32x4_add(r1[1], ir1[1])];
            let (e0, e1) =
                gather_u16_wasm128(token, &kc, row, px, prev_c, cross_c, dec, w0, w1, x0, x1);
            let nx0 = rans_step(&kc, e0, x0);
            let nx1 = rans_step(&kc, e1, x1);
            let xx0 = [
                sel_v128(act0[0], nx0[0], x0[0]),
                sel_v128(act0[1], nx0[1], x0[1]),
            ];
            let xx1 = [
                sel_v128(act1[0], nx1[0], x1[0]),
                sel_v128(act1[1], nx1[1], x1[1]),
            ];
            x0 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, xx0),
                u32x8::from_repr_t(
                    token,
                    [
                        v128_and(act0[0], u32x4_lt(xx0[0], kc.lim)),
                        v128_and(act0[1], u32x4_lt(xx0[1], kc.lim)),
                    ],
                ),
                words,
                &mut wp,
            )
            .into_repr();
            x1 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, xx1),
                u32x8::from_repr_t(
                    token,
                    [
                        v128_and(act1[0], u32x4_lt(xx1[0], kc.lim)),
                        v128_and(act1[1], u32x4_lt(xx1[1], kc.lim)),
                    ],
                ),
                words,
                &mut wp,
            )
            .into_repr();
            let sym0 = [
                v128_and(u32x4_shr(e0[0], 20), kc.m255),
                v128_and(u32x4_shr(e0[1], 20), kc.m255),
            ];
            let sym1 = [
                v128_and(u32x4_shr(e1[0], 20), kc.m255),
                v128_and(u32x4_shr(e1[1], 20), kc.m255),
            ];
            let rn0 = [
                v128_and(act0[0], u32x4_gt(sym0[0], kc.vtm1)),
                v128_and(act0[1], u32x4_gt(sym0[1], kc.vtm1)),
            ];
            let rn1 = [
                v128_and(act1[0], u32x4_gt(sym1[0], kc.vtm1)),
                v128_and(act1[1], u32x4_gt(sym1[1], kc.vtm1)),
            ];
            let mut u0 = [
                i32x4_sub(sym0[0], v128_and(rn0[0], kc.vt)),
                i32x4_sub(sym0[1], v128_and(rn0[1], kc.vt)),
            ];
            let mut u1 = [
                i32x4_sub(sym1[0], v128_and(rn1[0], kc.vt)),
                i32x4_sub(sym1[1], v128_and(rn1[1], kc.vt)),
            ];
            let ea0 = [v128_and(e0[0], act0[0]), v128_and(e0[1], act0[1])];
            if any_nz([v128_and(ea0[0], kc.nb_mask), v128_and(ea0[1], kc.nb_mask)]) {
                pull_half_u16_wasm128(token, &kc, words, &mut wp, &mut x0, &mut u0, ea0);
            }
            let ea1 = [v128_and(e1[0], act1[0]), v128_and(e1[1], act1[1])];
            if any_nz([v128_and(ea1[0], kc.nb_mask), v128_and(ea1[1], kc.nb_mask)]) {
                pull_half_u16_wasm128(token, &kc, words, &mut wp, &mut x1, &mut u1, ea1);
            }
            r0 = [
                sel_v128(rn0[0], u0[0], r0[0]),
                sel_v128(rn0[1], u0[1], r0[1]),
            ];
            r1 = [
                sel_v128(rn1[0], u1[0], r1[0]),
                sel_v128(rn1[1], u1[1], r1[1]),
            ];
            w0 = [
                v128_andnot(v128_and(u0[0], act0[0]), rn0[0]),
                v128_andnot(v128_and(u0[1], act0[1]), rn0[1]),
            ];
            w1 = [
                v128_andnot(v128_and(u1[0], act1[0]), rn1[0]),
                v128_andnot(v128_and(u1[1], act1[1]), rn1[1]),
            ];
            store16(token, &mut out_c[px], w0, w1);
            px += 1;
        }
    }

    // Tail columns past at least one lane's width (common whenever image width
    // is not a multiple of 16, e.g. DC spans with lane 15 width < lw or 0).
    if px < lw {
        decode_row_u16_tail_wasm128(
            token, &kc, dec, words, st, widths, px, lw, row, prev_c, cross_c, out_c, x0, x1, r0,
            r1, w0, w1, wp,
        );
        return;
    }

    u32x8::from_repr_t(token, x0).store((&mut st.x[..8]).try_into().unwrap());
    u32x8::from_repr_t(token, x1).store((&mut st.x[8..]).try_into().unwrap());
    u32x8::from_repr_t(token, r0).store((&mut st.run[..8]).try_into().unwrap());
    u32x8::from_repr_t(token, r1).store((&mut st.run[8..]).try_into().unwrap());
    st.wp = wp;
}

/// Register-resident wasm128 tail loop for rows where `min_w < lw` (e.g.
/// non-multiple-of-16 DC spans where lane 15 has width `< lw` or `0`):
/// takes live state by value so `x0/1`, `r0/1`, `w0/1`, and `wp` stay in
/// registers across every pixel, includes a zero-run fast path, and inlines
/// `pull_half_u16_wasm128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_row_u16_tail_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmRowU16Consts,
    dec: &[u32; crate::rans::TABLE],
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    mut px: usize,
    lw: usize,
    row: usize,
    prev_c: &[[u16; NL]],
    cross_c: Option<&[[u16; NL]]>,
    out_c: &mut [[u16; NL]],
    mut x0: [core::arch::wasm32::v128; 2],
    mut x1: [core::arch::wasm32::v128; 2],
    mut r0: [core::arch::wasm32::v128; 2],
    mut r1: [core::arch::wasm32::v128; 2],
    mut w0: [core::arch::wasm32::v128; 2],
    mut w1: [core::arch::wasm32::v128; 2],
    mut wp: usize,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{u16x16, u32x8};

    let zero = i32x4_splat(0);
    let all_ones = i32x4_splat(-1);
    let wv0 = u32x8::from_slice_t(token, &widths[..8]).into_repr();
    let wv1 = u32x8::from_slice_t(token, &widths[8..]).into_repr();

    #[inline(always)]
    fn any_nz2(a: [v128; 2], b: [v128; 2]) -> bool {
        v128_any_true(v128_or(v128_or(a[0], a[1]), v128_or(b[0], b[1])))
    }

    #[inline(always)]
    fn rans_step(kc: &WasmRowU16Consts, e: [v128; 2], x: [v128; 2]) -> [v128; 2] {
        [
            i32x4_add(
                i32x4_mul(
                    i32x4_add(v128_and(e[0], kc.m10), kc.one),
                    u32x4_shr(x[0], 10),
                ),
                v128_and(u32x4_shr(e[0], 10), kc.m10),
            ),
            i32x4_add(
                i32x4_mul(
                    i32x4_add(v128_and(e[1], kc.m10), kc.one),
                    u32x4_shr(x[1], 10),
                ),
                v128_and(u32x4_shr(e[1], 10), kc.m10),
            ),
        ]
    }

    while px < lw {
        let pxv = i32x4_splat(px as i32);
        let inw0 = [u32x4_lt(pxv, wv0[0]), u32x4_lt(pxv, wv0[1])];
        let inw1 = [u32x4_lt(pxv, wv1[0]), u32x4_lt(pxv, wv1[1])];
        if !any_nz2(r0, r1) {
            // Fast path: no active runs in any lane (common in DC images).
            let (e0, e1) =
                gather_u16_wasm128(token, kc, row, px, prev_c, cross_c, dec, w0, w1, x0, x1);
            let nx0 = rans_step(kc, e0, x0);
            let nx1 = rans_step(kc, e1, x1);
            let xx0 = [
                sel_v128(inw0[0], nx0[0], x0[0]),
                sel_v128(inw0[1], nx0[1], x0[1]),
            ];
            let xx1 = [
                sel_v128(inw1[0], nx1[0], x1[0]),
                sel_v128(inw1[1], nx1[1], x1[1]),
            ];
            x0 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, xx0),
                u32x8::from_repr_t(
                    token,
                    [
                        v128_and(inw0[0], u32x4_lt(xx0[0], kc.lim)),
                        v128_and(inw0[1], u32x4_lt(xx0[1], kc.lim)),
                    ],
                ),
                words,
                &mut wp,
            )
            .into_repr();
            x1 = refill_wasm128(
                token,
                u32x8::from_repr_t(token, xx1),
                u32x8::from_repr_t(
                    token,
                    [
                        v128_and(inw1[0], u32x4_lt(xx1[0], kc.lim)),
                        v128_and(inw1[1], u32x4_lt(xx1[1], kc.lim)),
                    ],
                ),
                words,
                &mut wp,
            )
            .into_repr();
            let sym0 = [
                v128_and(u32x4_shr(e0[0], 20), kc.m255),
                v128_and(u32x4_shr(e0[1], 20), kc.m255),
            ];
            let sym1 = [
                v128_and(u32x4_shr(e1[0], 20), kc.m255),
                v128_and(u32x4_shr(e1[1], 20), kc.m255),
            ];
            let rn0 = [
                v128_and(inw0[0], u32x4_gt(sym0[0], kc.vtm1)),
                v128_and(inw0[1], u32x4_gt(sym0[1], kc.vtm1)),
            ];
            let rn1 = [
                v128_and(inw1[0], u32x4_gt(sym1[0], kc.vtm1)),
                v128_and(inw1[1], u32x4_gt(sym1[1], kc.vtm1)),
            ];
            let mut u0 = [
                i32x4_sub(sym0[0], v128_and(rn0[0], kc.vt)),
                i32x4_sub(sym0[1], v128_and(rn0[1], kc.vt)),
            ];
            let mut u1 = [
                i32x4_sub(sym1[0], v128_and(rn1[0], kc.vt)),
                i32x4_sub(sym1[1], v128_and(rn1[1], kc.vt)),
            ];
            let ea0 = [v128_and(e0[0], inw0[0]), v128_and(e0[1], inw0[1])];
            if v128_any_true(v128_and(v128_or(ea0[0], ea0[1]), kc.nb_mask)) {
                pull_half_u16_wasm128(token, kc, words, &mut wp, &mut x0, &mut u0, ea0);
            }
            let ea1 = [v128_and(e1[0], inw1[0]), v128_and(e1[1], inw1[1])];
            if v128_any_true(v128_and(v128_or(ea1[0], ea1[1]), kc.nb_mask)) {
                pull_half_u16_wasm128(token, kc, words, &mut wp, &mut x1, &mut u1, ea1);
            }
            r0 = [v128_and(u0[0], rn0[0]), v128_and(u0[1], rn0[1])];
            r1 = [v128_and(u1[0], rn1[0]), v128_and(u1[1], rn1[1])];
            w0 = [
                v128_andnot(v128_and(u0[0], inw0[0]), rn0[0]),
                v128_andnot(v128_and(u0[1], inw0[1]), rn0[1]),
            ];
            w1 = [
                v128_andnot(v128_and(u1[0], inw1[0]), rn1[0]),
                v128_andnot(v128_and(u1[1], inw1[1]), rn1[1]),
            ];
            u16x16::from_repr_t(
                token,
                [
                    u16x8_narrow_i32x4(w0[0], w0[1]),
                    u16x8_narrow_i32x4(w1[0], w1[1]),
                ],
            )
            .store(&mut out_c[px]);
            px += 1;
            continue;
        }
        let ir0 = [u32x4_gt(r0[0], zero), u32x4_gt(r0[1], zero)];
        let ir1 = [u32x4_gt(r1[0], zero), u32x4_gt(r1[1], zero)];
        let act0 = [v128_andnot(inw0[0], ir0[0]), v128_andnot(inw0[1], ir0[1])];
        let act1 = [v128_andnot(inw1[0], ir1[0]), v128_andnot(inw1[1], ir1[1])];
        if !any_nz2(act0, act1) {
            let m0 = [
                sel_v128(inw0[0], u32x4_min(r0[0], i32x4_sub(wv0[0], pxv)), all_ones),
                sel_v128(inw0[1], u32x4_min(r0[1], i32x4_sub(wv0[1], pxv)), all_ones),
            ];
            let m1 = [
                sel_v128(inw1[0], u32x4_min(r1[0], i32x4_sub(wv1[0], pxv)), all_ones),
                sel_v128(inw1[1], u32x4_min(r1[1], i32x4_sub(wv1[1], pxv)), all_ones),
            ];
            let m4 = u32x4_min(u32x4_min(m0[0], m0[1]), u32x4_min(m1[0], m1[1]));
            let m2 = u32x4_min(m4, i32x4_shuffle::<2, 3, 0, 1>(m4, m4));
            let m1v = u32x4_min(m2, i32x4_shuffle::<1, 0, 3, 2>(m2, m2));
            let kk = (u32x4_extract_lane::<0>(m1v) as usize).min(lw - px);
            if kk > 0 {
                let kv = i32x4_splat(kk as i32);
                r0 = [
                    i32x4_sub(r0[0], v128_and(kv, inw0[0])),
                    i32x4_sub(r0[1], v128_and(kv, inw0[1])),
                ];
                r1 = [
                    i32x4_sub(r1[0], v128_and(kv, inw1[0])),
                    i32x4_sub(r1[1], v128_and(kv, inw1[1])),
                ];
                for row_out in &mut out_c[px..px + kk] {
                    *row_out = [0u16; NL];
                }
                w0 = [zero; 2];
                w1 = [zero; 2];
                px += kk;
                continue;
            }
        }
        r0 = [
            i32x4_add(r0[0], v128_and(inw0[0], ir0[0])),
            i32x4_add(r0[1], v128_and(inw0[1], ir0[1])),
        ];
        r1 = [
            i32x4_add(r1[0], v128_and(inw1[0], ir1[0])),
            i32x4_add(r1[1], v128_and(inw1[1], ir1[1])),
        ];
        let (e0, e1) = gather_u16_wasm128(token, kc, row, px, prev_c, cross_c, dec, w0, w1, x0, x1);
        let nx0 = rans_step(kc, e0, x0);
        let nx1 = rans_step(kc, e1, x1);
        let xx0 = [
            sel_v128(act0[0], nx0[0], x0[0]),
            sel_v128(act0[1], nx0[1], x0[1]),
        ];
        let xx1 = [
            sel_v128(act1[0], nx1[0], x1[0]),
            sel_v128(act1[1], nx1[1], x1[1]),
        ];
        x0 = refill_wasm128(
            token,
            u32x8::from_repr_t(token, xx0),
            u32x8::from_repr_t(
                token,
                [
                    v128_and(act0[0], u32x4_lt(xx0[0], kc.lim)),
                    v128_and(act0[1], u32x4_lt(xx0[1], kc.lim)),
                ],
            ),
            words,
            &mut wp,
        )
        .into_repr();
        x1 = refill_wasm128(
            token,
            u32x8::from_repr_t(token, xx1),
            u32x8::from_repr_t(
                token,
                [
                    v128_and(act1[0], u32x4_lt(xx1[0], kc.lim)),
                    v128_and(act1[1], u32x4_lt(xx1[1], kc.lim)),
                ],
            ),
            words,
            &mut wp,
        )
        .into_repr();
        let sym0 = [
            v128_and(u32x4_shr(e0[0], 20), kc.m255),
            v128_and(u32x4_shr(e0[1], 20), kc.m255),
        ];
        let sym1 = [
            v128_and(u32x4_shr(e1[0], 20), kc.m255),
            v128_and(u32x4_shr(e1[1], 20), kc.m255),
        ];
        let rn0 = [
            v128_and(act0[0], u32x4_gt(sym0[0], kc.vtm1)),
            v128_and(act0[1], u32x4_gt(sym0[1], kc.vtm1)),
        ];
        let rn1 = [
            v128_and(act1[0], u32x4_gt(sym1[0], kc.vtm1)),
            v128_and(act1[1], u32x4_gt(sym1[1], kc.vtm1)),
        ];
        let mut u0 = [
            i32x4_sub(sym0[0], v128_and(rn0[0], kc.vt)),
            i32x4_sub(sym0[1], v128_and(rn0[1], kc.vt)),
        ];
        let mut u1 = [
            i32x4_sub(sym1[0], v128_and(rn1[0], kc.vt)),
            i32x4_sub(sym1[1], v128_and(rn1[1], kc.vt)),
        ];
        let ea0 = [v128_and(e0[0], act0[0]), v128_and(e0[1], act0[1])];
        if v128_any_true(v128_and(v128_or(ea0[0], ea0[1]), kc.nb_mask)) {
            pull_half_u16_wasm128_outline(token, kc, words, &mut wp, &mut x0, &mut u0, ea0);
        }
        let ea1 = [v128_and(e1[0], act1[0]), v128_and(e1[1], act1[1])];
        if v128_any_true(v128_and(v128_or(ea1[0], ea1[1]), kc.nb_mask)) {
            pull_half_u16_wasm128_outline(token, kc, words, &mut wp, &mut x1, &mut u1, ea1);
        }
        r0 = [
            sel_v128(rn0[0], u0[0], r0[0]),
            sel_v128(rn0[1], u0[1], r0[1]),
        ];
        r1 = [
            sel_v128(rn1[0], u1[0], r1[0]),
            sel_v128(rn1[1], u1[1], r1[1]),
        ];
        w0 = [
            v128_andnot(v128_and(u0[0], act0[0]), rn0[0]),
            v128_andnot(v128_and(u0[1], act0[1]), rn0[1]),
        ];
        w1 = [
            v128_andnot(v128_and(u1[0], act1[0]), rn1[0]),
            v128_andnot(v128_and(u1[1], act1[1]), rn1[1]),
        ];
        u16x16::from_repr_t(
            token,
            [
                u16x8_narrow_i32x4(w0[0], w0[1]),
                u16x8_narrow_i32x4(w1[0], w1[1]),
            ],
        )
        .store(&mut out_c[px]);
        px += 1;
    }

    u32x8::from_repr_t(token, x0).store((&mut st.x[..8]).try_into().unwrap());
    u32x8::from_repr_t(token, x1).store((&mut st.x[8..]).try_into().unwrap());
    u32x8::from_repr_t(token, r0).store((&mut st.run[..8]).try_into().unwrap());
    u32x8::from_repr_t(token, r1).store((&mut st.run[8..]).try_into().unwrap());
    st.wp = wp;
}

/// Decode one row through the best available portable tier.
///
/// `Px` is implemented only for `u16` and `u32` storage; dispatch is on
/// `size_of::<S>()`, constant per monomorphization, so each instantiation
/// calls exactly one arm. In observed optimized code the inactive storage
/// path is removed from each monomorph.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row<S: Px>(
    md: &DecModel,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[S],
    cross: Option<&[S]>,
    out: &mut [S],
) {
    if core::mem::size_of::<S>() == 2 {
        let prev16 = S::slice16(prev).unwrap_or(&[]);
        let out16 = S::slice16_mut(out).unwrap_or(&mut []);
        let cross16 = cross.and_then(|c| S::slice16(c));
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if md.vt > 0
                && md.ctx_shift == 0
                && md.m <= 4
                && md.k == md.kr
                && let Some(token) = archmage::Wasm128Token::summon()
            {
                decode_row_u16_wasm128(
                    token, md, words, st, widths, lw, row, prev16, cross16, out16,
                );
                return;
            }
            crate::rans::decode_row_scalar(md, words, st, widths, lw, row, prev16, cross16, out16);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        incant!(
            decode_row_impl::<false>(
                md,
                words,
                st,
                widths,
                lw,
                row,
                prev16,
                cross16,
                out16,
                &[],
                None,
                &mut []
            ),
            [neon, wasm128, scalar]
        );
    } else if core::mem::size_of::<S>() == 4 {
        let prev32 = S::slice32(prev).unwrap_or(&[]);
        let out32 = S::slice32_mut(out).unwrap_or(&mut []);
        let cross32 = cross.and_then(|c| S::slice32(c));
        incant!(
            decode_row_impl::<true>(
                md,
                words,
                st,
                widths,
                lw,
                row,
                &[],
                None,
                &mut [],
                prev32,
                cross32,
                out32
            ),
            [neon, wasm128, scalar]
        );
    }
}

#[cfg(all(
    test,
    feature = "encode",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
mod refill_tests {
    use super::*;
    use archmage::SimdToken;
    use magetypes::simd::generic::u32x8;

    #[cfg(target_feature = "relaxed-simd")]
    #[test]
    fn wasm_integer_pulls_match_exact_division_for_all_widths() {
        let token = archmage::Wasm128Token::summon().expect("requires SIMD128 test target");
        let edges = [
            0,
            1,
            65535,
            65536,
            (1 << 24) - 1,
            (1 << 24) + 1,
            1 << 31,
            u32::MAX,
        ];
        for offset in 0..17 {
            for rotation in 0..edges.len() {
                let values = core::array::from_fn(|i| edges[(i + rotation) % edges.len()]);
                let widths = core::array::from_fn(|i| ((offset + i * 3) % 17) as u32);
                let (shifted, bits) = pull_integer_wasm128(
                    token,
                    u32x8::from_array_t(token, values),
                    u32x8::from_array_t(token, widths),
                );
                let expected_shift =
                    core::array::from_fn(|i| (u64::from(values[i]) / (1u64 << widths[i])) as u32);
                let expected_bits =
                    core::array::from_fn(|i| (u64::from(values[i]) % (1u64 << widths[i])) as u32);
                assert_eq!(shifted.to_array(), expected_shift);
                assert_eq!(bits.to_array(), expected_bits);
            }
        }
    }

    #[test]
    fn wasm_refills_match_ordered_words_for_every_mask_and_tail() {
        let token = archmage::Wasm128Token::summon().expect("requires SIMD128 test target");
        for len in [0, 1, 2, 7, 8, 15, 16, 17, 63, 64] {
            let body: alloc::vec::Vec<_> = (0..2 * len).map(|i| (i * 37 + 19) as u8).collect();
            let words = Words::from_body(&body).unwrap();
            for start in 0..len + 80 {
                for mask in 0..256u32 {
                    let values = [0, 1, 65535, 65536, u32::MAX, 719, 1441, 16385];
                    let mut expected = values;
                    let mut expected_wp = start;
                    for (lane, value) in expected.iter_mut().enumerate() {
                        if mask & (1 << lane) != 0 {
                            *value = (*value << 16) | words.word(expected_wp) as u32;
                            expected_wp += 1;
                        }
                    }
                    let need =
                        core::array::from_fn(
                            |lane| if mask & (1 << lane) != 0 { u32::MAX } else { 0 },
                        );
                    let mut actual_wp = start;
                    let actual = refill_wasm128(
                        token,
                        u32x8::from_array_t(token, values),
                        u32x8::from_array_t(token, need),
                        &words,
                        &mut actual_wp,
                    )
                    .to_array();
                    assert_eq!(actual, expected, "len={len} start={start} mask={mask}");
                    assert_eq!(actual_wp, expected_wp);
                }
            }
        }
    }
}

#[cfg(all(test, feature = "encode"))]
mod row_state_tests {
    use super::*;
    use crate::rans::{CLASSES, TABLE, decode_row_scalar};
    use alloc::{boxed::Box, vec};

    fn next(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed as u32
    }

    fn compare<S: Px>(
        seed: &mut u64,
        width: usize,
        row: usize,
        cross: bool,
        shift: u32,
        all_runs: bool,
        zero_bits: bool,
    ) {
        let dec: Box<[u32; TABLE]> = (0..TABLE)
            .map(|i| {
                let context = i >> LOG_M;
                let slot = i & (M as usize - 1);
                let symbol = ((slot >> 7) + context) % 8;
                127 | ((slot as u32 & 127) << 10) | ((symbol as u32) << 20)
            })
            .collect::<alloc::vec::Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let mut model = DecModel {
            dec,
            tok: vec![
                (1, 0, false),
                (2, 1, false),
                (32, 5, false),
                (65536, 17, false),
                (u32::MAX, 31, false),
                (u32::MAX, 32, false),
                (0, 3, true),
                (3, 0, true),
            ],
            ctx_shift: shift,
            ctx_map: core::array::from_fn::<_, CLASSES, _>(|i| (i % NCTX) as u8),
            k: 0,
            kr: 0,
            m: 0,
            vt: 0,
            cross,
        };
        if zero_bits {
            for token in &mut model.tok {
                token.1 = 0;
            }
        }
        let body: alloc::vec::Vec<_> = (0..512).map(|_| next(seed) as u8).collect();
        let words = Words::from_body(&body).unwrap();
        let widths = core::array::from_fn(|_| (next(seed) as usize % (width + 1)) as u32);
        let initial_x = core::array::from_fn(|_| next(seed) | RANS_L);
        let initial_run =
            core::array::from_fn(|_| if all_runs { u32::MAX } else { next(seed) % 9 });
        let start = (next(seed) % 320) as usize;
        let mut expected = LaneState {
            x: initial_x,
            run: initial_run,
            wp: start,
        };
        let mut actual = LaneState {
            x: initial_x,
            run: initial_run,
            wp: start,
        };
        let prev: alloc::vec::Vec<_> = (0..width * NL).map(|_| S::put(next(seed))).collect();
        let cross_values: alloc::vec::Vec<_> =
            (0..width * NL).map(|_| S::put(next(seed))).collect();
        let cross_values = cross.then_some(cross_values.as_slice());
        let mut a = vec![S::put(77); width * NL];
        let mut b = a.clone();
        decode_row_scalar(
            &model,
            &words,
            &mut expected,
            &widths,
            width,
            row,
            &prev,
            cross_values,
            &mut a,
        );
        decode_row(
            &model,
            &words,
            &mut actual,
            &widths,
            width,
            row,
            &prev,
            cross_values,
            &mut b,
        );
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.get() == b.get()),
            "output width={width} row={row} cross={cross} shift={shift}"
        );
        assert_eq!(actual.x, expected.x);
        assert_eq!(actual.run, expected.run);
        assert_eq!(actual.wp, expected.wp);
    }

    #[test]
    fn row_local_state_matches_scalar_with_runs_widths_cross_and_padded_words() {
        let mut seed = 0x8b2a_1934_74e1_7265;
        for _ in 0..12 {
            for width in [0, 1, 2, 17, 64] {
                for row in [0, 3] {
                    for cross in [false, true] {
                        for shift in [0, 3, 15] {
                            compare::<u16>(&mut seed, width, row, cross, shift, false, false);
                            compare::<u32>(&mut seed, width, row, cross, shift, false, false);
                        }
                    }
                }
            }
        }
        for width in [1, 17, 64] {
            for row in [0, 3] {
                for cross in [false, true] {
                    for shift in [16, 23, 31] {
                        compare::<u32>(&mut seed, width, row, cross, shift, false, false);
                    }
                }
            }
        }
        for width in [1, 2, 17, 64] {
            for row in [0, 3] {
                for cross in [false, true] {
                    compare::<u16>(&mut seed, width, row, cross, 0, true, false);
                    compare::<u32>(&mut seed, width, row, cross, 15, true, false);
                }
            }
        }
    }
    #[test]
    fn zero_extra_rows_match_scalar_with_mixed_runs() {
        let mut seed = 0x913b_742a_1cc2_1d85;
        for width in [1, 2, 17, 64] {
            for row in [0, 3] {
                for cross in [false, true] {
                    for shift in [0, 15] {
                        compare::<u16>(&mut seed, width, row, cross, shift, false, true);
                        compare::<u32>(&mut seed, width, row, cross, shift, false, true);
                    }
                }
            }
        }
    }

    #[test]
    fn real_models_u16_match_scalar_across_widths_runs_and_extra_bits() {
        use crate::rans::{Model, weights_to_freq};
        use crate::tokens::TokenCfg;
        let mut seed = 0x42a9_77c1_e310_5b9d;
        for &(depth, k, m) in &[(8u32, 4u32, 2u32), (8, 2, 2), (12, 4, 1), (16, 4, 2)] {
            let tc = TokenCfg::v1(k, m, depth);
            let alpha = tc.alphabet() as usize;
            let run_end = crate::rans::run_cap_end(&tc).min(alpha);
            let mut weights = vec![vec![0u32; alpha]; NCTX];
            let mut freq = vec![vec![0u32; alpha]; NCTX];
            for c in 0..NCTX {
                for s in 0..run_end {
                    weights[c][s] = 1 + (next(&mut seed) % 32);
                }
                freq[c] = weights_to_freq(&weights[c]).unwrap();
            }
            let model = Model {
                tc,
                ctx_map: core::array::from_fn(|i| ((i * 3 + depth as usize) % NCTX) as u8),
                freq,
                weights,
                prec: vec![4; NCTX],
                cross: true,
                ctx_shift: 0,
                seeds: [None; NCTX],
            };
            let dm = model.dec_model();
            let body: alloc::vec::Vec<_> = (0..1024).map(|_| next(&mut seed) as u8).collect();
            let words = Words::from_body(&body).unwrap();
            for width in [0usize, 1, 2, 15, 16, 17, 64] {
                for row in [0usize, 2] {
                    for cross in [false, true] {
                        for mode in [0u8, 1, 2] {
                            let widths = match mode {
                                0 => [width as u32; NL],
                                1 => core::array::from_fn(|l| (width.saturating_sub(l % 3)) as u32),
                                _ => core::array::from_fn(|_| {
                                    (next(&mut seed) as usize % (width + 1)) as u32
                                }),
                            };
                            let init_x = core::array::from_fn(|_| next(&mut seed) | RANS_L);
                            let init_run = core::array::from_fn(|_| match mode {
                                0 => 0,
                                1 => 4 + (next(&mut seed) % 6),
                                _ => next(&mut seed) % 7,
                            });
                            let start = (next(&mut seed) % 200) as usize;
                            let mut expected = LaneState {
                                x: init_x,
                                run: init_run,
                                wp: start,
                            };
                            let mut actual = LaneState {
                                x: init_x,
                                run: init_run,
                                wp: start,
                            };
                            let prev: alloc::vec::Vec<u16> =
                                (0..width * NL).map(|_| next(&mut seed) as u16).collect();
                            let cross_v: alloc::vec::Vec<u16> =
                                (0..width * NL).map(|_| next(&mut seed) as u16).collect();
                            let cross_opt = cross.then_some(cross_v.as_slice());
                            let mut a = vec![77u16; width * NL];
                            let mut b = a.clone();
                            decode_row_scalar(
                                &dm,
                                &words,
                                &mut expected,
                                &widths,
                                width,
                                row,
                                &prev,
                                cross_opt,
                                &mut a,
                            );
                            decode_row(
                                &dm,
                                &words,
                                &mut actual,
                                &widths,
                                width,
                                row,
                                &prev,
                                cross_opt,
                                &mut b,
                            );
                            assert_eq!(
                                a, b,
                                "real model mismatch depth={depth} k={k} m={m} w={width} r={row} cross={cross} mode={mode}"
                            );
                            assert_eq!(actual.x, expected.x);
                            assert_eq!(actual.run, expected.run);
                            assert_eq!(actual.wp, expected.wp);
                        }
                    }
                }
            }
        }
    }
}
