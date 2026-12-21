//! Portable (magetypes) run-level stripe entropy decoder: one canonical
//! body compiled for the wasm128 and scalar tiers. Bit-identical to the
//! scalar lane loop in `decode_stripe_raw` — same per-lane rANS order,
//! context classes, renorm points, and stream-word consumption order —
//! and to the NEON kernel it mirrors (`entropy_neon.rs`, owned by the
//! kernels lane; this file is the portable copy so wasm32 can run it).
//!
//! The 16 lanes are two `u32x8` halves; per-half lane order is ascending,
//! so word consumption order matches scalar/NEON exactly. Vectorized:
//! context index math (i32x8 domain — every operand is < 2^24, so the
//! f32-exponent bit-length trick is exact and signed `to_f32x8` is safe),
//! the rANS state update, store masks, and channel/block transitions.
//! Per-lane scalar work remains for `cmap`/`dec` gathers, extra-bit pulls,
//! renorm word loads, and `q`/`eobs` stores — wasm128 has no per-lane
//! variable shifts and no gather/scatter.

use super::coef::{EOB_CTX, MAX_TABLES, NRAW_PAD, REM_CLASSES, ZIGZAG, ZRL, rl_value};
use crate::mask_of;
use crate::rans::{LOG_M, NL, RANS_L, Words};
use archmage::prelude::*;

#[allow(clippy::too_many_arguments)]
#[magetypes(define(u32x8, i32x8), wasm128, scalar)]
fn decode_stripe_impl(
    token: Token,
    words: &Words<'_>,
    x0: [u32; NL],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
    bw: usize,
    nby: usize,
    active: usize,
    ch0: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) -> usize {
    let zero = u32x8::zero_t(token);
    let izero = i32x8::zero_t(token);
    let one = u32x8::splat_t(token, 1);
    let m255 = u32x8::splat_t(token, 255);
    let c1023 = u32x8::splat_t(token, 1023);
    let lim = u32x8::splat_t(token, RANS_L);
    let c126 = i32x8::splat_t(token, 126);
    let c127 = u32x8::splat_t(token, 127);
    let zrl = u32x8::splat_t(token, ZRL);
    let four = u32x8::splat_t(token, 4);
    let nl16 = u32x8::splat_t(token, NL as u32);
    let bwv = u32x8::splat_t(token, bw as u32);
    let endv = u32x8::splat_t(token, (nby * bw) as u32);
    let nchv = u32x8::splat_t(token, nch);
    let ch0_i = i32x8::splat_t(token, ch0 as i32);
    let rcm_i = i32x8::splat_t(token, REM_CLASSES as i32 - 1);
    let eob_ctx_v = i32x8::splat_t(token, EOB_CTX as i32);
    let ione = i32x8::splat_t(token, 1);

    // Bit length per lane (0 for 0): the f32 exponent of a positive
    // integer < 2^24 converts exactly, so field-126 is the bit length.
    // Operands are luma (<= 127) and eob-k+1 (1..=64), always in range.
    macro_rules! bitlen {
        ($v:expr) => {{
            let v = $v;
            let e = v.to_f32x8().bitcast_i32x8().shr_logical_const::<23>() - c126;
            incant!(crate::wasm_relaxed::sel_i32x8(token, v.simd_ne(izero), e, izero) without token)
        }};
    }

    let lane_v = [
        u32x8::from_array_t(token, [0, 1, 2, 3, 4, 5, 6, 7]),
        u32x8::from_array_t(token, [8, 9, 10, 11, 12, 13, 14, 15]),
    ];
    let active_v = u32x8::splat_t(token, active as u32);
    let mut x = [
        u32x8::from_slice_t(token, &x0[..8]),
        u32x8::from_slice_t(token, &x0[8..]),
    ];
    // Lane state: k | eob << 8 | ch << 16 | luma << 24.
    let mut st = [zero, zero];
    let mut bx = lane_v;
    let mut bi = lane_v;
    let mut live = if nby == 0 {
        [zero, zero]
    } else {
        [lane_v[0].simd_lt(active_v), lane_v[1].simd_lt(active_v)]
    };
    let mut wp = 0usize;

    loop {
        if !(live[0] | live[1]).any_true() {
            break;
        }

        // Token phase: context, table lookup, rANS update + refill.
        let mut e = [zero, zero];
        let mut nb = [[0u32; 8]; 2];
        let mut anynb = false;
        for h in 0..2 {
            if !live[h].any_true() {
                continue;
            }
            let sti = st[h].bitcast_i32x8();
            let k = sti & i32x8::splat_t(token, 255);
            let eob = sti.shr_logical_const::<8>() & i32x8::splat_t(token, 255);
            // Absolute channel (contexts) = group's first channel + relative.
            let ch = (sti.shr_logical_const::<16>() & i32x8::splat_t(token, 255)) + ch0_i;
            let luma = sti.shr_logical_const::<24>();
            let is_eob = k.simd_eq(izero);
            let rawe = (ch * i32x8::splat_t(token, 8)) + bitlen!(luma);
            let rem1 = eob - k + ione;
            let rc = (bitlen!(rem1) - ione).min(rcm_i);
            // EOB_CTX + (ch * 63 + k - 1) * 6 + rc
            let ck = ch * i32x8::splat_t(token, 63) + k - ione;
            let rawa = ck * i32x8::splat_t(token, 6) + eob_ctx_v + rc;
            let raw = incant!(crate::wasm_relaxed::sel_i32x8(token, is_eob, rawe, rawa) without token)
                & live[h].bitcast_i32x8();
            let ra = raw.to_array();
            let xa = x[h].to_array();
            let ev: [u32; 8] = core::array::from_fn(|i| {
                let tb = cmap[ra[i] as usize & (NRAW_PAD - 1)] as usize;
                dec[((tb << LOG_M) | (xa[i] & 1023) as usize) & ((MAX_TABLES << LOG_M) - 1)]
            });
            let ev = u32x8::from_array_t(token, ev);
            e[h] = ev;
            let ea = ev.to_array();
            let lm = live[h].bitmask();
            for i in 0..8 {
                nb[h][i] = if lm & (1 << i) != 0 { ea[i] >> 27 } else { 0 };
                anynb |= nb[h][i] != 0;
            }
            let f = (ev & c1023) + one;
            let bias = ev.shr_logical_const::<10>() & c1023;
            let nx = f * x[h].shr_logical_const::<10>() + bias;
            let xx =
                incant!(crate::wasm_relaxed::sel_u32x8(token, live[h], nx, x[h]) without token);
            // Ordered refill: needing lanes take consecutive stream words.
            let mut need = (live[h] & xx.simd_lt(lim)).bitmask();
            if need != 0 {
                let mut xa = xx.to_array();
                let mut r = 0usize;
                while need != 0 {
                    let i = need.trailing_zeros() as usize;
                    xa[i] = (xa[i] << 16) | words.word(wp + r) as u32;
                    r += 1;
                    need &= need - 1;
                }
                wp += r;
                x[h] = u32x8::from_array_t(token, xa);
            } else {
                x[h] = xx;
            }
        }

        // Extra bits, scalar per lane in lane order: low part (<= 16),
        // then the high part for counts > 16.
        let mut extra = [0u32; NL];
        if anynb {
            for h in 0..2 {
                let mut xa = x[h].to_array();
                for i in 0..8 {
                    let n = nb[h][i].min(16);
                    if n > 0 {
                        extra[8 * h + i] = xa[i] & mask_of(n);
                        xa[i] >>= n;
                        if xa[i] < RANS_L {
                            xa[i] = (xa[i] << 16) | words.word(wp) as u32;
                            wp += 1;
                        }
                    }
                }
                x[h] = u32x8::from_array_t(token, xa);
            }
            for h in 0..2 {
                let mut xa = x[h].to_array();
                for i in 0..8 {
                    if nb[h][i] > 16 {
                        let n = nb[h][i] - 16;
                        extra[8 * h + i] |= (xa[i] & mask_of(n)) << 16;
                        xa[i] >>= n;
                        if xa[i] < RANS_L {
                            xa[i] = (xa[i] << 16) | words.word(wp) as u32;
                            wp += 1;
                        }
                    }
                }
                x[h] = u32x8::from_array_t(token, xa);
            }
        }

        // Apply: value stores (scalar) and state transitions (vector).
        for h in 0..2 {
            let lh = live[h];
            if !lh.any_true() {
                continue;
            }
            let k = st[h] & m255;
            let eob = st[h].shr_logical_const::<8>() & m255;
            let ch = st[h].shr_logical_const::<16>() & m255;
            let luma = st[h].shr_logical_const::<24>();
            let sym = e[h].shr_logical_const::<20>() & c127;
            let is_eob = k.simd_eq(zero);
            let is_zrl = sym.simd_eq(zrl);
            let adv = incant!(crate::wasm_relaxed::sel_u32x8(token, is_zrl, four, sym.shr_logical_const::<5>()) without token);
            let p = k + adv;
            let bc = bi[h] * nchv + ch;
            let not_eob = is_eob.not();
            let past = p.simd_gt(eob);
            let coef_lane = lh & not_eob & (is_zrl | past).not();
            let eob_lane = lh & is_eob;
            let mut mc = coef_lane.bitmask();
            let mut me = eob_lane.bitmask();
            if mc | me != 0 {
                let (bca, pa, sa) = (bc.to_array(), p.to_array(), sym.to_array());
                while mc != 0 {
                    let i = mc.trailing_zeros() as usize;
                    q[((bca[i] as usize) << 6) + ZIGZAG[pa[i] as usize & 63] as usize] =
                        rl_value(sa[i] & 31, extra[8 * h + i]);
                    mc &= mc - 1;
                }
                while me != 0 {
                    let i = me.trailing_zeros() as usize;
                    eobs[bca[i] as usize] = sa[i] as u8;
                    me &= me - 1;
                }
            }
            // Transitions: an EOB token starts the channel; a coefficient
            // at p >= eob or a ZRL past eob ends it (channel wraps).
            let neob =
                incant!(crate::wasm_relaxed::sel_u32x8(token, eob_lane, sym, eob) without token);
            let nluma = incant!(crate::wasm_relaxed::sel_u32x8(token, eob_lane & ch.simd_eq(zero), sym, luma) without token);
            let end_ac = incant!(crate::wasm_relaxed::sel_u32x8(token, is_zrl, past, p.simd_ge(eob)) without token);
            let next_ch = lh & ((is_eob & sym.simd_eq(zero)) | (not_eob & end_ac));
            // Next k: 1 after an EOB token, p after ZRL, p + 1 otherwise;
            // cleared when the channel ended. Dead lanes keep their k.
            let kac =
                incant!(crate::wasm_relaxed::sel_u32x8(token, is_zrl, p, p + one) without token);
            let eob_k =
                incant!(crate::wasm_relaxed::sel_u32x8(token, is_eob, one, kac) without token);
            let nk = incant!(crate::wasm_relaxed::sel_u32x8(token, lh, eob_k & next_ch.not(), k) without token);
            // Subtracting the all-ones mask adds 1.
            let nchn = ch - next_ch;
            let wrap = nchn.simd_eq(nchv);
            let nchn = nchn & wrap.not();
            st[h] = nk | neob.shl_const::<8>() | nchn.shl_const::<16>() | nluma.shl_const::<24>();
            // Next block: +16 columns on wrap, or the lane's first column
            // of the next block-row when the row is full.
            let sixteen = wrap & nl16;
            let nbx = bx[h] + sixteen;
            let nbi = bi[h] + sixteen;
            let roww = wrap & nbx.simd_ge(bwv);
            let rs = bi[h] - bx[h] + bwv + lane_v[h];
            bx[h] =
                incant!(crate::wasm_relaxed::sel_u32x8(token, roww, lane_v[h], nbx) without token);
            bi[h] = incant!(crate::wasm_relaxed::sel_u32x8(token, roww, rs, nbi) without token);
            let fin = roww & bi[h].simd_ge(endv);
            live[h] = lh & fin.not();
        }
        // Past the end of the stream the decode is already invalid.
        if wp > words.len {
            break;
        }
    }
    wp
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn any_nz_v2(a: [core::arch::wasm32::v128; 2]) -> bool {
    core::arch::wasm32::v128_any_true(core::arch::wasm32::v128_or(a[0], a[1]))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn gather_dec_v2(
    rr: [core::arch::wasm32::v128; 2],
    xr: [core::arch::wasm32::v128; 2],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
) -> [core::arch::wasm32::v128; 2] {
    use core::arch::wasm32::*;
    const DM: usize = (MAX_TABLES << LOG_M) - 1;
    const CM: usize = NRAW_PAD - 1;
    #[inline(always)]
    fn lane_dec(cmap: &[u8; NRAW_PAD], dec: &[u32; MAX_TABLES << LOG_M], r: u32, xv: u32) -> i32 {
        let tb = cmap[r as usize & CM] as usize;
        dec[((tb << LOG_M) | (xv & 1023) as usize) & DM] as i32
    }
    let lo = i32x4(
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<0>(rr[0]),
            u32x4_extract_lane::<0>(xr[0]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<1>(rr[0]),
            u32x4_extract_lane::<1>(xr[0]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<2>(rr[0]),
            u32x4_extract_lane::<2>(xr[0]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<3>(rr[0]),
            u32x4_extract_lane::<3>(xr[0]),
        ),
    );
    let hi = i32x4(
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<0>(rr[1]),
            u32x4_extract_lane::<0>(xr[1]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<1>(rr[1]),
            u32x4_extract_lane::<1>(xr[1]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<2>(rr[1]),
            u32x4_extract_lane::<2>(xr[1]),
        ),
        lane_dec(
            cmap,
            dec,
            u32x4_extract_lane::<3>(rr[1]),
            u32x4_extract_lane::<3>(xr[1]),
        ),
    );
    [lo, hi]
}

/// Deduplicated single-`v128` constants for `decode_stripe_wasm128`.
/// Cuts hoisted constant storage from 36 `v128`s to 13 `v128`s (`c127` serves
/// `rem1` exponent bias, `sym & 127`, and `ZRL == 127`; `* 63` and `* 6` use
/// shift-adds).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmStripeConsts {
    c1: core::arch::wasm32::v128,
    c4: core::arch::wasm32::v128,
    c16: core::arch::wasm32::v128,
    c31: core::arch::wasm32::v128,
    c126: core::arch::wasm32::v128,
    c127: core::arch::wasm32::v128,
    c255: core::arch::wasm32::v128,
    c1023: core::arch::wasm32::v128,
    rcm: core::arch::wasm32::v128,
    eob_ctx: core::arch::wasm32::v128,
    lim: core::arch::wasm32::v128,
    not1: core::arch::wasm32::v128,
    nchv: core::arch::wasm32::v128,
    ch0v: core::arch::wasm32::v128,
    q_dummy: core::arch::wasm32::v128,
    e_dummy: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const _: () = assert!(ZRL == 127);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmStripeConsts {
    #[inline(always)]
    fn new(ch0: u32, nch: u32, q_dummy: usize, e_dummy: usize) -> Self {
        use core::arch::wasm32::i32x4_splat;
        let h = |v: i32| i32x4_splat(core::hint::black_box(v));
        Self {
            c1: h(1),
            c4: h(4),
            c16: h(16),
            c31: h(31),
            c126: h(126),
            c127: h(127),
            c255: h(255),
            c1023: h(1023),
            rcm: h(REM_CLASSES as i32 - 1),
            eob_ctx: h(EOB_CTX as i32),
            lim: h(RANS_L as i32),
            not1: h(!1i32),
            nchv: i32x4_splat(nch as i32),
            ch0v: i32x4_splat(ch0 as i32),
            q_dummy: i32x4_splat(q_dummy as i32),
            e_dummy: i32x4_splat(e_dummy as i32),
        }
    }
}

/// Phase 1a: context computation, 8-lane `cmap`/`dec` gather, and pre-refill
/// rANS state update for one half (zero dependency on `wp`, so both halves
/// execute before Phase 1b for 16-way memory-level parallelism).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sym_gather_half_wasm128<const ALL_LIVE: bool>(
    kc: &WasmStripeConsts,
    st: [core::arch::wasm32::v128; 2],
    lh: [core::arch::wasm32::v128; 2],
    x: [core::arch::wasm32::v128; 2],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
) -> (
    [core::arch::wasm32::v128; 2],
    [core::arch::wasm32::v128; 2],
    [core::arch::wasm32::v128; 2],
    [core::arch::wasm32::v128; 2],
) {
    use core::arch::wasm32::*;
    let zero = i32x4_splat(0);
    if !ALL_LIVE && !any_nz_v2(lh) {
        return ([zero; 2], x, [zero; 2], [zero; 2]);
    }
    #[inline(always)]
    fn raw_q(kc: &WasmStripeConsts, zero: v128, st: v128, lh: v128, all_live: bool) -> v128 {
        let kv = v128_and(st, kc.c255);
        let eob = v128_and(u32x4_shr(st, 8), kc.c255);
        let ch = i32x4_add(v128_and(u32x4_shr(st, 16), kc.c255), kc.ch0v);
        let luma = u32x4_shr(st, 24);
        let is_eob = i32x4_eq(kv, zero);
        let luma_bl = i32x4_max(
            i32x4_sub(u32x4_shr(f32x4_convert_i32x4(luma), 23), kc.c126),
            zero,
        );
        let rawe = i32x4_add(i32x4_shl(ch, 3), luma_bl);
        let rem1 = i32x4_max(i32x4_add(i32x4_sub(eob, kv), kc.c1), kc.c1);
        let rc = i32x4_min(
            i32x4_sub(u32x4_shr(f32x4_convert_i32x4(rem1), 23), kc.c127),
            kc.rcm,
        );
        // EOB_CTX + (ch * 63 + k - 1) * 6 + rc via shift-adds.
        let ck = i32x4_sub(i32x4_add(i32x4_sub(i32x4_shl(ch, 6), ch), kv), kc.c1);
        let ck6 = i32x4_add(i32x4_shl(ck, 2), i32x4_shl(ck, 1));
        let rawa = i32x4_add(i32x4_add(ck6, kc.eob_ctx), rc);
        let raw = sel_v128(is_eob, rawe, rawa);
        if all_live { raw } else { v128_and(raw, lh) }
    }
    let raw = [
        raw_q(kc, zero, st[0], lh[0], ALL_LIVE),
        raw_q(kc, zero, st[1], lh[1], ALL_LIVE),
    ];
    let ev = gather_dec_v2(raw, x, cmap, dec);
    let mut xx = [zero; 2];
    let mut need = [zero; 2];
    let mut nb = [zero; 2];
    for q in 0..2 {
        let f = i32x4_add(v128_and(ev[q], kc.c1023), kc.c1);
        let bias = v128_and(u32x4_shr(ev[q], 10), kc.c1023);
        let nx = i32x4_add(i32x4_mul(f, u32x4_shr(x[q], 10)), bias);
        if ALL_LIVE {
            xx[q] = nx;
            need[q] = u32x4_lt(nx, kc.lim);
            nb[q] = u32x4_shr(ev[q], 27);
        } else {
            xx[q] = sel_v128(lh[q], nx, x[q]);
            need[q] = v128_and(lh[q], u32x4_lt(xx[q], kc.lim));
            nb[q] = u32x4_shr(v128_and(ev[q], lh[q]), 27);
        }
    }
    (ev, xx, need, nb)
}

/// Pure-SIMD 1-bit extra pull + signed coefficient value for a half where
/// every active lane has `nb <= 1` (`|v| <= 6`: `cls <= 5` -> `mag = cls + 1`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pull_val_le1_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmStripeConsts,
    words: &Words<'_>,
    wp: &mut usize,
    x: &mut [core::arch::wasm32::v128; 2],
    ev: [core::arch::wasm32::v128; 2],
    nb: [core::arch::wasm32::v128; 2],
) -> [core::arch::wasm32::v128; 2] {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u32x8;
    let zero = i32x4_splat(0);
    if !any_nz_v2(nb) {
        return [zero; 2];
    }
    let mut sx = [zero; 2];
    let mut need = [zero; 2];
    let mut val = [zero; 2];
    for q in 0..2 {
        // Since nb[i] is 0 or 1: has = 0 - nb (0 or -1), ex = x & nb (0 or 1).
        let has = i32x4_sub(zero, nb[q]);
        let ex = v128_and(x[q], nb[q]);
        sx[q] = sel_v128(has, u32x4_shr(x[q], 1), x[q]);
        need[q] = v128_and(has, u32x4_lt(sx[q], kc.lim));
        let cls = v128_and(u32x4_shr(ev[q], 20), kc.c31);
        let mag = i32x4_add(cls, kc.c1);
        let sign = i32x4_sub(zero, ex);
        val[q] = i32x4_sub(v128_xor(mag, sign), sign);
    }
    *x = crate::rans::core_wasm::refill_wasm128(
        token,
        u32x8::from_repr_t(token, sx),
        u32x8::from_repr_t(token, need),
        words,
        wp,
    )
    .into_repr();
    val
}

/// Branchless direct lane-extract pull + signed coefficient value for a half
/// where `2 <= max(nb) <= 16` (`nb = 1 + (cls - 5)` for `cls >= 6`, so
/// `pow >> 1 == 1 << (cls - 5)`). Zero stack array spills.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pull_val_u16_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmStripeConsts,
    words: &Words<'_>,
    wp: &mut usize,
    x: &mut [core::arch::wasm32::v128; 2],
    ev: [core::arch::wasm32::v128; 2],
    nb: [core::arch::wasm32::v128; 2],
) -> [core::arch::wasm32::v128; 2] {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u32x8;
    let zero = i32x4_splat(0);
    let cls0 = v128_and(u32x4_shr(ev[0], 20), kc.c31);
    let cls1 = v128_and(u32x4_shr(ev[1], 20), kc.c31);
    #[inline(always)]
    fn lane_val(xv: u32, n: u32, cls: u32) -> (i32, i32) {
        let pow = 1u32 << n;
        let ex = xv & (pow - 1);
        let nx = xv >> n;
        let mag = if n <= 1 {
            cls + 1
        } else {
            5 + (pow >> 1) + (ex >> 1)
        };
        let sign = 0u32.wrapping_sub(ex & 1);
        let val = (mag ^ sign).wrapping_sub(sign);
        (nx as i32, val as i32)
    }
    let (x0, v0) = lane_val(
        u32x4_extract_lane::<0>(x[0]),
        u32x4_extract_lane::<0>(nb[0]),
        u32x4_extract_lane::<0>(cls0),
    );
    let (x1, v1) = lane_val(
        u32x4_extract_lane::<1>(x[0]),
        u32x4_extract_lane::<1>(nb[0]),
        u32x4_extract_lane::<1>(cls0),
    );
    let (x2, v2) = lane_val(
        u32x4_extract_lane::<2>(x[0]),
        u32x4_extract_lane::<2>(nb[0]),
        u32x4_extract_lane::<2>(cls0),
    );
    let (x3, v3) = lane_val(
        u32x4_extract_lane::<3>(x[0]),
        u32x4_extract_lane::<3>(nb[0]),
        u32x4_extract_lane::<3>(cls0),
    );
    let (x4, v4) = lane_val(
        u32x4_extract_lane::<0>(x[1]),
        u32x4_extract_lane::<0>(nb[1]),
        u32x4_extract_lane::<0>(cls1),
    );
    let (x5, v5) = lane_val(
        u32x4_extract_lane::<1>(x[1]),
        u32x4_extract_lane::<1>(nb[1]),
        u32x4_extract_lane::<1>(cls1),
    );
    let (x6, v6) = lane_val(
        u32x4_extract_lane::<2>(x[1]),
        u32x4_extract_lane::<2>(nb[1]),
        u32x4_extract_lane::<2>(cls1),
    );
    let (x7, v7) = lane_val(
        u32x4_extract_lane::<3>(x[1]),
        u32x4_extract_lane::<3>(nb[1]),
        u32x4_extract_lane::<3>(cls1),
    );
    let nx = [i32x4(x0, x1, x2, x3), i32x4(x4, x5, x6, x7)];
    let need = [
        v128_and(i32x4_ne(nb[0], zero), u32x4_lt(nx[0], kc.lim)),
        v128_and(i32x4_ne(nb[1], zero), u32x4_lt(nx[1], kc.lim)),
    ];
    *x = crate::rans::core_wasm::refill_wasm128(
        token,
        u32x8::from_repr_t(token, nx),
        u32x8::from_repr_t(token, need),
        words,
        wp,
    )
    .into_repr();
    [i32x4(v0, v1, v2, v3), i32x4(v4, v5, v6, v7)]
}

/// Cold out-of-line pull for steps where at least one lane has `nb > 16`:
/// pulls low `<= 16` bits for half 0 then half 1, then high `nb - 16` bits
/// for half 0 then half 1 (exact normative word order), returning signed
/// coefficient values for both halves.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pull_val_wide_wasm128(
    token: archmage::Wasm128Token,
    words: &Words<'_>,
    wp: &mut usize,
    xv0: &mut [core::arch::wasm32::v128; 2],
    xv1: &mut [core::arch::wasm32::v128; 2],
    e0: [core::arch::wasm32::v128; 2],
    e1: [core::arch::wasm32::v128; 2],
    nb0: [core::arch::wasm32::v128; 2],
    nb1: [core::arch::wasm32::v128; 2],
) -> ([core::arch::wasm32::v128; 2], [core::arch::wasm32::v128; 2]) {
    use magetypes::simd::generic::u32x8;
    let mut xa = [
        u32x8::from_repr_t(token, *xv0).to_array(),
        u32x8::from_repr_t(token, *xv1).to_array(),
    ];
    let nba = [
        u32x8::from_repr_t(token, nb0).to_array(),
        u32x8::from_repr_t(token, nb1).to_array(),
    ];
    let ea = [
        u32x8::from_repr_t(token, e0).to_array(),
        u32x8::from_repr_t(token, e1).to_array(),
    ];
    let mut ex = [[0u32; 8]; 2];
    for h in 0..2 {
        for i in 0..8 {
            let n = nba[h][i].min(16);
            if n > 0 {
                ex[h][i] = xa[h][i] & mask_of(n);
                xa[h][i] >>= n;
                if xa[h][i] < RANS_L {
                    xa[h][i] = (xa[h][i] << 16) | words.word(*wp) as u32;
                    *wp += 1;
                }
            }
        }
    }
    for h in 0..2 {
        for i in 0..8 {
            if nba[h][i] > 16 {
                let n = nba[h][i] - 16;
                ex[h][i] |= (xa[h][i] & mask_of(n)) << 16;
                xa[h][i] >>= n;
                if xa[h][i] < RANS_L {
                    xa[h][i] = (xa[h][i] << 16) | words.word(*wp) as u32;
                    *wp += 1;
                }
            }
        }
    }
    *xv0 = u32x8::from_array_t(token, xa[0]).into_repr();
    *xv1 = u32x8::from_array_t(token, xa[1]).into_repr();
    let v0: [u32; 8] = core::array::from_fn(|i| rl_value((ea[0][i] >> 20) & 31, ex[0][i]) as u32);
    let v1: [u32; 8] = core::array::from_fn(|i| rl_value((ea[1][i] >> 20) & 31, ex[1][i]) as u32);
    (
        u32x8::from_array_t(token, v0).into_repr(),
        u32x8::from_array_t(token, v1).into_repr(),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn wrap_half_wasm128(
    token: archmage::Wasm128Token,
    lane_base: u32,
    mut wm: u32,
    bx: &mut [u32; 8],
    bi: &mut [u32; 8],
    bi_nch: &mut [core::arch::wasm32::v128; 2],
    live: &mut [core::arch::wasm32::v128; 2],
    bw_u32: u32,
    end_bi: u32,
    nch: u32,
) {
    use magetypes::simd::generic::u32x8;
    let mut bna = u32x8::from_repr_t(token, *bi_nch).to_array();
    let mut la = u32x8::from_repr_t(token, *live).to_array();
    let mut dead = false;
    while wm != 0 {
        let i = wm.trailing_zeros() as usize;
        wm &= wm - 1;
        let lane = lane_base + i as u32;
        let nbx = bx[i] + NL as u32;
        let nbi = bi[i] + NL as u32;
        if nbx >= bw_u32 {
            let rs = bi[i] - bx[i] + bw_u32 + lane;
            bx[i] = lane;
            bi[i] = rs;
            bna[i] = rs * nch;
            if rs >= end_bi {
                la[i] = 0;
                dead = true;
            }
        } else {
            bx[i] = nbx;
            bi[i] = nbi;
            bna[i] = nbi * nch;
        }
    }
    *bi_nch = u32x8::from_array_t(token, bna).into_repr();
    if dead {
        *live = u32x8::from_array_t(token, la).into_repr();
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_half_wasm128<const ALL_LIVE: bool>(
    token: archmage::Wasm128Token,
    kc: &WasmStripeConsts,
    lane_base: u32,
    st: &mut [core::arch::wasm32::v128; 2],
    live: &mut [core::arch::wasm32::v128; 2],
    ev: [core::arch::wasm32::v128; 2],
    val: [core::arch::wasm32::v128; 2],
    bx: &mut [u32; 8],
    bi: &mut [u32; 8],
    bi_nch: &mut [core::arch::wasm32::v128; 2],
    bw_u32: u32,
    end_bi: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) {
    use core::arch::wasm32::*;
    let lh = *live;
    if !ALL_LIVE && !any_nz_v2(lh) {
        return;
    }
    let zero = i32x4_splat(0);
    let mut wrap = [zero; 2];

    for hq in 0..2 {
        let sth = st[hq];
        let k = v128_and(sth, kc.c255);
        let eob = v128_and(u32x4_shr(sth, 8), kc.c255);
        let ch = v128_and(u32x4_shr(sth, 16), kc.c255);
        let luma = u32x4_shr(sth, 24);
        let sym = v128_and(u32x4_shr(ev[hq], 20), kc.c127);
        let is_eob = i32x4_eq(k, zero);
        let is_zrl = i32x4_eq(sym, kc.c127);
        let adv = sel_v128(is_zrl, kc.c4, u32x4_shr(sym, 5));
        let p = i32x4_add(k, adv);
        let bc = i32x4_add(bi_nch[hq], ch);
        let not_eob = v128_not(is_eob);
        let past = u32x4_gt(p, eob);
        let (coef_lane, eob_lane) = if ALL_LIVE {
            (v128_andnot(not_eob, v128_or(is_zrl, past)), is_eob)
        } else {
            (
                v128_andnot(v128_and(lh[hq], not_eob), v128_or(is_zrl, past)),
                v128_and(lh[hq], is_eob),
            )
        };

        // Branchless direct register lane-extract stores (zero stack spills,
        // zero unpredictable per-lane bitmask loops).
        if v128_any_true(coef_lane) {
            let qd = sel_v128(coef_lane, i32x4_shl(bc, 6), kc.q_dummy);
            let vq = val[hq];
            q[u32x4_extract_lane::<0>(qd) as usize
                + ZIGZAG[u32x4_extract_lane::<0>(p) as usize & 63] as usize] =
                i32x4_extract_lane::<0>(vq);
            q[u32x4_extract_lane::<1>(qd) as usize
                + ZIGZAG[u32x4_extract_lane::<1>(p) as usize & 63] as usize] =
                i32x4_extract_lane::<1>(vq);
            q[u32x4_extract_lane::<2>(qd) as usize
                + ZIGZAG[u32x4_extract_lane::<2>(p) as usize & 63] as usize] =
                i32x4_extract_lane::<2>(vq);
            q[u32x4_extract_lane::<3>(qd) as usize
                + ZIGZAG[u32x4_extract_lane::<3>(p) as usize & 63] as usize] =
                i32x4_extract_lane::<3>(vq);
        }
        if v128_any_true(eob_lane) {
            let ed = sel_v128(eob_lane, bc, kc.e_dummy);
            eobs[u32x4_extract_lane::<0>(ed) as usize] = u32x4_extract_lane::<0>(sym) as u8;
            eobs[u32x4_extract_lane::<1>(ed) as usize] = u32x4_extract_lane::<1>(sym) as u8;
            eobs[u32x4_extract_lane::<2>(ed) as usize] = u32x4_extract_lane::<2>(sym) as u8;
            eobs[u32x4_extract_lane::<3>(ed) as usize] = u32x4_extract_lane::<3>(sym) as u8;
        }

        let neob = sel_v128(eob_lane, sym, eob);
        let nluma = sel_v128(v128_and(eob_lane, i32x4_eq(ch, zero)), sym, luma);
        let end_ac = sel_v128(is_zrl, past, u32x4_ge(p, eob));
        let next_ch_raw = v128_or(
            v128_and(is_eob, i32x4_eq(sym, zero)),
            v128_and(not_eob, end_ac),
        );
        let next_ch = if ALL_LIVE {
            next_ch_raw
        } else {
            v128_and(lh[hq], next_ch_raw)
        };
        let kac = sel_v128(is_zrl, p, i32x4_add(p, kc.c1));
        let eob_k = sel_v128(is_eob, kc.c1, kac);
        let nk_live = v128_andnot(eob_k, next_ch);
        let nk = if ALL_LIVE {
            nk_live
        } else {
            sel_v128(lh[hq], nk_live, k)
        };
        let nchn = i32x4_sub(ch, next_ch);
        let wq = i32x4_eq(nchn, kc.nchv);
        wrap[hq] = wq;
        let nchn = v128_andnot(nchn, wq);
        st[hq] = v128_or(
            v128_or(nk, i32x4_shl(neob, 8)),
            v128_or(i32x4_shl(nchn, 16), i32x4_shl(nluma, 24)),
        );
    }
    if any_nz_v2(wrap) {
        let wm = (i32x4_bitmask(wrap[0]) as u32) | ((i32x4_bitmask(wrap[1]) as u32) << 4);
        wrap_half_wasm128(
            token, lane_base, wm, bx, bi, bi_nch, live, bw_u32, end_bi, nch,
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_wasm128<const ALL_LIVE: bool>(
    token: archmage::Wasm128Token,
    kc: &WasmStripeConsts,
    words: &Words<'_>,
    wp: &mut usize,
    xv0: &mut [core::arch::wasm32::v128; 2],
    xv1: &mut [core::arch::wasm32::v128; 2],
    st0: &mut [core::arch::wasm32::v128; 2],
    st1: &mut [core::arch::wasm32::v128; 2],
    live0: &mut [core::arch::wasm32::v128; 2],
    live1: &mut [core::arch::wasm32::v128; 2],
    bx0: &mut [u32; 8],
    bx1: &mut [u32; 8],
    bi0: &mut [u32; 8],
    bi1: &mut [u32; 8],
    bi_nch0: &mut [core::arch::wasm32::v128; 2],
    bi_nch1: &mut [core::arch::wasm32::v128; 2],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
    bw_u32: u32,
    end_bi: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u32x8;
    let zero = i32x4_splat(0);

    // Phase 1a: gather all 16 table entries before touching `wp` (16-way MLP).
    let (e0, xx0, need0, nb0) =
        sym_gather_half_wasm128::<ALL_LIVE>(kc, *st0, *live0, *xv0, cmap, dec);
    let (e1, xx1, need1, nb1) =
        sym_gather_half_wasm128::<ALL_LIVE>(kc, *st1, *live1, *xv1, cmap, dec);

    // Phase 1b: sequential `wp` refills.
    *xv0 = crate::rans::core_wasm::refill_wasm128(
        token,
        u32x8::from_repr_t(token, xx0),
        u32x8::from_repr_t(token, need0),
        words,
        wp,
    )
    .into_repr();
    *xv1 = crate::rans::core_wasm::refill_wasm128(
        token,
        u32x8::from_repr_t(token, xx1),
        u32x8::from_repr_t(token, need1),
        words,
        wp,
    )
    .into_repr();

    // Phase 2: extra-bit pull + signed coefficient value computation.
    let nb_or = [v128_or(nb0[0], nb1[0]), v128_or(nb0[1], nb1[1])];
    let (val0, val1) = if !any_nz_v2(nb_or) {
        ([zero; 2], [zero; 2])
    } else if !v128_any_true(v128_and(v128_or(nb_or[0], nb_or[1]), kc.not1)) {
        // Common fast path: all 16 lanes have nb <= 1 (|v| <= 6).
        let v0 = pull_val_le1_wasm128(token, kc, words, wp, xv0, e0, nb0);
        let v1 = pull_val_le1_wasm128(token, kc, words, wp, xv1, e1, nb1);
        (v0, v1)
    } else if !v128_any_true(v128_or(
        u32x4_gt(nb_or[0], kc.c16),
        u32x4_gt(nb_or[1], kc.c16),
    )) {
        // Medium path: 2 <= max(nb) <= 16; each half still takes the pure-SIMD
        // 1-bit path if that half has no lane with nb >= 2.
        let v0 = if !v128_any_true(v128_and(v128_or(nb0[0], nb0[1]), kc.not1)) {
            pull_val_le1_wasm128(token, kc, words, wp, xv0, e0, nb0)
        } else {
            pull_val_u16_wasm128(token, kc, words, wp, xv0, e0, nb0)
        };
        let v1 = if !v128_any_true(v128_and(v128_or(nb1[0], nb1[1]), kc.not1)) {
            pull_val_le1_wasm128(token, kc, words, wp, xv1, e1, nb1)
        } else {
            pull_val_u16_wasm128(token, kc, words, wp, xv1, e1, nb1)
        };
        (v0, v1)
    } else {
        pull_val_wide_wasm128(token, words, wp, xv0, xv1, e0, e1, nb0, nb1)
    };

    // Phase 3: branchless register-extract stores and state transitions.
    apply_half_wasm128::<ALL_LIVE>(
        token, kc, 0, st0, live0, e0, val0, bx0, bi0, bi_nch0, bw_u32, end_bi, nch, q, eobs,
    );
    apply_half_wasm128::<ALL_LIVE>(
        token, kc, 8, st1, live1, e1, val1, bx1, bi1, bi_nch1, bw_u32, end_bi, nch, q, eobs,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_tail_wasm128(
    token: archmage::Wasm128Token,
    kc: &WasmStripeConsts,
    words: &Words<'_>,
    mut wp: usize,
    mut xv0: [core::arch::wasm32::v128; 2],
    mut xv1: [core::arch::wasm32::v128; 2],
    mut st0: [core::arch::wasm32::v128; 2],
    mut st1: [core::arch::wasm32::v128; 2],
    mut live0: [core::arch::wasm32::v128; 2],
    mut live1: [core::arch::wasm32::v128; 2],
    mut bx0: [u32; 8],
    mut bx1: [u32; 8],
    mut bi0: [u32; 8],
    mut bi1: [u32; 8],
    mut bi_nch0: [core::arch::wasm32::v128; 2],
    mut bi_nch1: [core::arch::wasm32::v128; 2],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
    bw_u32: u32,
    end_bi: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) -> usize {
    use core::arch::wasm32::v128_or;
    while wp <= words.len && any_nz_v2([v128_or(live0[0], live1[0]), v128_or(live0[1], live1[1])]) {
        step_wasm128::<false>(
            token,
            kc,
            words,
            &mut wp,
            &mut xv0,
            &mut xv1,
            &mut st0,
            &mut st1,
            &mut live0,
            &mut live1,
            &mut bx0,
            &mut bx1,
            &mut bi0,
            &mut bi1,
            &mut bi_nch0,
            &mut bi_nch1,
            cmap,
            dec,
            bw_u32,
            end_bi,
            nch,
            q,
            eobs,
        );
    }
    wp
}

/// Compact register-resident wasm128 run-level stripe decoder:
/// - splits Phase 1a (16-lane `cmap`/`dec` gather) from Phase 1b (`wp` refill)
///   for 16-way memory-level parallelism;
/// - uses deduplicated single-`v128` constants (13 `v128`s vs 36) and
///   shift-add context math (`* 63`, `* 6`);
/// - dedicates a zero-mask `ALL_LIVE` hot loop (`i32x4_all_true`) with an
///   out-of-line cold tail loop;
/// - computes signed `rl_value` directly in SIMD on `nb <= 1` and branchless
///   register-extract `pull_val_u16` on `2..=16`, storing to `q`/`eobs` via
///   branchless direct lane extracts (zero `.to_array()` stack spills).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_stripe_wasm128(
    token: archmage::Wasm128Token,
    words: &Words<'_>,
    x0: [u32; NL],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
    bw: usize,
    nby: usize,
    active: usize,
    ch0: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) -> usize {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u32x8;

    let zero = [i32x4_splat(0); 2];
    let kc = WasmStripeConsts::new(
        ch0,
        nch,
        q.len().saturating_sub(64),
        eobs.len().saturating_sub(1),
    );

    let active_v = u32x8::splat_t(token, active as u32);
    let l0 = u32x8::from_array_t(token, [0, 1, 2, 3, 4, 5, 6, 7]);
    let l1 = u32x8::from_array_t(token, [8, 9, 10, 11, 12, 13, 14, 15]);
    let mut xv0 = u32x8::from_slice_t(token, &x0[..8]).into_repr();
    let mut xv1 = u32x8::from_slice_t(token, &x0[8..]).into_repr();
    let mut st0 = zero;
    let mut st1 = zero;
    let mut bx0 = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut bx1 = [8u32, 9, 10, 11, 12, 13, 14, 15];
    let mut bi0 = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut bi1 = [8u32, 9, 10, 11, 12, 13, 14, 15];
    let mut bi_nch0 =
        u32x8::from_array_t(token, core::array::from_fn(|i| i as u32 * nch)).into_repr();
    let mut bi_nch1 =
        u32x8::from_array_t(token, core::array::from_fn(|i| (8 + i) as u32 * nch)).into_repr();
    let mut live0 = if nby == 0 {
        zero
    } else {
        l0.simd_lt(active_v).into_repr()
    };
    let mut live1 = if nby == 0 {
        zero
    } else {
        l1.simd_lt(active_v).into_repr()
    };
    let end_bi = (nby * bw) as u32;
    let bw_u32 = bw as u32;
    let mut wp = 0usize;

    // Hot loop: all 16 lanes active (~95%+ of steps).
    while i32x4_all_true(v128_and(
        v128_and(live0[0], live0[1]),
        v128_and(live1[0], live1[1]),
    )) {
        step_wasm128::<true>(
            token,
            &kc,
            words,
            &mut wp,
            &mut xv0,
            &mut xv1,
            &mut st0,
            &mut st1,
            &mut live0,
            &mut live1,
            &mut bx0,
            &mut bx1,
            &mut bi0,
            &mut bi1,
            &mut bi_nch0,
            &mut bi_nch1,
            cmap,
            dec,
            bw_u32,
            end_bi,
            nch,
            q,
            eobs,
        );
        if wp > words.len {
            return wp;
        }
    }
    // Tail loop: partial live lanes (by-value so all SIMD state stays in registers).
    if any_nz_v2([v128_or(live0[0], live1[0]), v128_or(live0[1], live1[1])]) {
        wp = drain_tail_wasm128(
            token, &kc, words, wp, xv0, xv1, st0, st1, live0, live1, bx0, bx1, bi0, bi1, bi_nch0,
            bi_nch1, cmap, dec, bw_u32, end_bi, nch, q, eobs,
        );
    }
    wp
}

/// Decodes the stripe's lane streams into `q` (raster order) / `eobs`,
/// zeroed by the caller, with 64 / 1 spare slots at the end. Returns the
/// number of words consumed. Same contract as `entropy_neon::decode_stripe`
/// and the scalar loop in `decode_stripe_raw`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_stripe(
    words: &Words<'_>,
    x0: [u32; NL],
    cmap: &[u8; NRAW_PAD],
    dec: &[u32; MAX_TABLES << LOG_M],
    bw: usize,
    nby: usize,
    active: usize,
    ch0: u32,
    nch: u32,
    q: &mut [i32],
    eobs: &mut [u8],
) -> usize {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(token) = archmage::Wasm128Token::summon() {
        return decode_stripe_wasm128(
            token, words, x0, cmap, dec, bw, nby, active, ch0, nch, q, eobs,
        );
    }
    incant!(
        decode_stripe_impl(words, x0, cmap, dec, bw, nby, active, ch0, nch, q, eobs),
        [wasm128, scalar]
    )
}

/// Hostile-input sweeps for the wrapper: degenerate tables,
/// boundary lane/geometry shapes, and truncated/empty word streams. The
/// impls trust `x >= RANS_L` (enforced by `Words::from_bytes` upstream),
/// so sweeps keep that contract; `q`/`eobs` are sized to the exact
/// caller contract (plus only the documented spare slots) so any stray
/// store fails bounds-checking instead of landing in slack space.
///
/// Compiled only where the module is: wasm32 (all builds) — so
/// `cargo test --target wasm32-wasip1` runs them against the production
/// wasm128 tier — and any other arch's `cfg(test)` build that compiles
/// this module for the scalar tier.
#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;

    fn dec_of(fill: u32) -> Box<[u32; MAX_TABLES << LOG_M]> {
        vec![fill; MAX_TABLES << LOG_M]
            .into_boxed_slice()
            .try_into()
            .unwrap()
    }

    fn bodies() -> Vec<Vec<u8>> {
        // Odd-length bodies are rejected upstream by `from_body`.
        let mut v: Vec<Vec<u8>> = vec![vec![], vec![0, 7], vec![0xff; 2], vec![0; 8]];
        let mut s = 0x243f6a88u32;
        v.push(
            (0..514)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect(),
        );
        v
    }

    /// rANS initial states, all at/above `RANS_L` (contract floor).
    fn states() -> Vec<[u32; NL]> {
        let mut v = vec![[RANS_L; NL], [u32::MAX; NL]];
        let mut alt = [RANS_L; NL];
        for (l, x) in alt.iter_mut().enumerate() {
            if l % 3 == 1 {
                *x = u32::MAX - l as u32;
            } else if l % 3 == 2 {
                *x = RANS_L + l as u32;
            }
        }
        v.push(alt);
        v
    }

    /// `dec` entries are `(freq - 1) | bias << 10 | sym << 20 | nb << 27`.
    /// Hostile fills keep `freq - 1 = 0` (freq 1 — a bigger factor times
    /// `x >> 10` overflows u32, a panic the scalar loop shares) and bound
    /// `sym` below the `mask_of` limit; `nb` ranges hit both extra-bit
    /// pull legs and `sym` 127 reaches ZRL / max-token paths.
    const D_SYM63_NB7: u32 = 0x03F0_0000;
    const D_SYM127_NB7: u32 = 0x07F0_0000;

    #[test]
    fn hostile_runlevel() {
        let (d0, d1, d2) = (dec_of(0), dec_of(D_SYM63_NB7), dec_of(D_SYM127_NB7));
        let cm = [0u8; NRAW_PAD];
        let mut pat = [0u8; NRAW_PAD];
        for (i, b) in pat.iter_mut().enumerate() {
            *b = (i % MAX_TABLES) as u8;
        }
        for (bw, nby) in [(1usize, 1usize), (16, 2), (3, 5), (17, 1)] {
            // Caller contract: `active == bw.min(NL)` — lanes own columns
            // l + 16k, so active may never exceed bw.
            for active in [0usize, 1, bw.min(9), bw.min(16)] {
                for x0 in states() {
                    for body in bodies() {
                        for (dec, cmap) in [(&*d0, &cm), (&*d1, &pat), (&*d2, &cm)] {
                            let w = Words::from_body(&body).unwrap();
                            let mut q = vec![0i32; nby * bw * 3 * 64 + 64];
                            let mut eobs = vec![0u8; nby * bw * 3 + 1];
                            // No assertion on `wp`: hostile streams may
                            // overconsume past `len` — callers treat that
                            // as corruption. The sweep only pins "no
                            // panic, no out-of-contract store".
                            let _ = decode_stripe(
                                &w, x0, cmap, dec, bw, nby, active, 0, 3, &mut q, &mut eobs,
                            );
                        }
                    }
                }
            }
        }
    }
}
