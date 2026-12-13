//! Shared scalar rANS decode primitives and Tag 0 scalar row decoder.

use super::core::{LaneState, NL, Words, renorm_one};
use super::{DecModel, LOG_M, M, NCTX, TABLE, class_of, ctx_sum, ctx_term};

/// Decodes one rANS symbol from `dec` at compile-time scale `1 << LOG_M`,
/// advances and renormalizes `x`, and returns the packed LUT entry.
#[inline(always)]
pub(crate) fn decode_sym_scalar<const LOG_M: u32>(
    dec: &[u32],
    tbl_mask: usize,
    ctx: usize,
    x: &mut u32,
    wp: &mut usize,
    words: &Words<'_>,
) -> u32 {
    let m_mask = (1u32 << LOG_M) - 1;
    let idx = ((ctx << LOG_M) | (*x & m_mask) as usize) & tbl_mask;
    let e = dec[idx];
    let f = (e & 1023) + 1;
    let bias = (e >> 10) & 1023;
    *x = f * (*x >> LOG_M) + bias;
    renorm_one(x, wp, words);
    e
}

/// Fast all-run skip: when every remaining in-width lane is inside a zero run,
/// returns the step count `k > 0` that can be bulk-zeroed and decrements all
/// active lanes' run counters by `k`.
#[inline(always)]
pub(crate) fn all_run_skip_scalar(
    widths: &[u32; NL],
    run: &mut [u32; NL],
    x: usize,
    lw: usize,
) -> usize {
    let mut min_run = lw - x;
    for l in 0..NL {
        let rem_w = (widths[l] as usize).saturating_sub(x);
        if rem_w > 0 {
            min_run = min_run.min(run[l] as usize).min(rem_w);
        }
    }
    if min_run > 0 {
        for l in 0..NL {
            if (x as u32) < widths[l] {
                run[l] -= min_run as u32;
            }
        }
    }
    min_run
}

/// Scalar reference for Tag 0 adaptive: decodes one row (`lw` steps) of one slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row_scalar<S: crate::px::Px>(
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
    let sh = md.ctx_shift;
    let dec = &*md.dec;
    let mut uw = [0u32; NL];
    let mut sym_l = [0u32; NL];
    let mut nb_l = [0u32; NL];
    let mut act = [false; NL];
    let mut x = 0usize;
    while x < lw {
        let min_run = all_run_skip_scalar(widths, &mut st.run, x, lw);
        if min_run > 0 {
            out[x * NL..(x + min_run) * NL].fill(S::default());
            uw = [0; NL];
            x += min_run;
            continue;
        }
        let base_off = x * NL;
        // Phase 0: token decode + renorm across all 16 lanes.
        for l in 0..NL {
            if x as u32 >= widths[l] {
                act[l] = false;
                out[base_off + l] = S::default();
                uw[l] = 0;
                continue;
            }
            if st.run[l] > 0 {
                st.run[l] -= 1;
                act[l] = false;
                out[base_off + l] = S::default();
                uw[l] = 0;
                continue;
            }
            act[l] = true;
            let un = if row > 0 {
                ctx_term(prev[base_off + l].get(), sh)
            } else {
                0
            };
            let mut sum = ctx_sum(uw[l], un, x, row);
            if let Some(cr) = cross {
                sum += ctx_term(cr[base_off + l].get(), sh);
            }
            let ctx = md.ctx_map[class_of(sum)] as usize & (NCTX - 1);
            let e =
                decode_sym_scalar::<LOG_M>(dec, TABLE - 1, ctx, &mut st.x[l], &mut st.wp, words);
            let sym = (e >> 20) & 255;
            sym_l[l] = sym;
            nb_l[l] = md.tok[sym as usize].1;
        }
        // Phase 1: low extra bits (up to 16) + renorm across active lanes.
        let mut ebits = [0u32; NL];
        let mut any_hi = false;
        for l in 0..NL {
            if !act[l] {
                continue;
            }
            let nb = nb_l[l];
            let n1 = nb.min(16);
            if n1 > 0 {
                ebits[l] = st.x[l] & crate::mask_of(n1);
                st.x[l] >>= n1;
                renorm_one(&mut st.x[l], &mut st.wp, words);
            }
            if nb > 16 {
                any_hi = true;
            }
        }
        // Phase 2: high extra bits (> 16, wide tokens only) + renorm.
        if any_hi {
            for l in 0..NL {
                if !act[l] || nb_l[l] <= 16 {
                    continue;
                }
                let n2 = nb_l[l] - 16;
                ebits[l] |= (st.x[l] & crate::mask_of(n2)) << 16;
                st.x[l] >>= n2;
                renorm_one(&mut st.x[l], &mut st.wp, words);
            }
        }
        // Emit values and arm runs.
        for l in 0..NL {
            if !act[l] {
                continue;
            }
            let (base, _, is_run) = md.tok[sym_l[l] as usize];
            let u = base.wrapping_add(ebits[l]);
            if is_run {
                st.run[l] = u;
                out[base_off + l] = S::default();
                uw[l] = 0;
            } else {
                let stored = S::put(u);
                out[base_off + l] = stored;
                uw[l] = ctx_term(stored.get(), sh);
            }
        }
        x += 1;
    }
    let _ = M;
}
