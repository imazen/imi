use super::*;

#[inline(always)]
fn renorm_one(x: &mut u32, wp: &mut usize, words: &Words<'_>) {
    if *x < RANS_L {
        *x = (*x << 16) | u32::from(words.word(*wp));
        *wp += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_scalar<const LOG_M: u32>(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    let m_mask = (1u32 << LOG_M) - 1;
    let dec = md.dec.as_slice();
    let tbl_mask = dec.len() - 1;
    let has_cross = cross.is_some();
    let mut sym_l = [0u32; NL];
    let mut extra = [0u32; NL];
    let mut act = [false; NL];
    let mut prev_w = [0u32; NL];
    let mut x = 0usize;
    while x < lw {
        // Fast all-run skip when every active lane is inside a zero run.
        let mut min_run = lw - x;
        for l in 0..NL {
            let rem_w = (widths[l] as usize).saturating_sub(x);
            if rem_w > 0 {
                min_run = min_run.min(st.run[l] as usize).min(rem_w);
            }
        }
        if min_run > 0 {
            for l in 0..NL {
                if (x as u32) < widths[l] {
                    st.run[l] -= min_run as u32;
                }
            }
            for step in &mut out[x..x + min_run] {
                *step = [0u8; NL];
            }
            prev_w = [0u32; NL];
            x += min_run;
            continue;
        }

        let x_prev = x.saturating_sub(1);
        let x_next = (x + 1).min(lw - 1);
        let mut any_extra = false;
        for l in 0..NL {
            act[l] = false;
            if x as u32 >= widths[l] {
                out[x][l] = 0;
                prev_w[l] = 0;
                continue;
            }
            if st.run[l] > 0 {
                st.run[l] -= 1;
                out[x][l] = 0;
                prev_w[l] = 0;
                continue;
            }
            act[l] = true;
            let uw = if x > 0 { prev_w[l] } else { 0 };
            let un = if row > 0 { u32::from(prev[x][l]) } else { 0 };
            let unw = if row > 0 {
                if x > 0 {
                    u32::from(prev[x_prev][l])
                } else {
                    un
                }
            } else {
                0
            };
            let une = if row > 0 {
                if (x + 1) < widths[l] as usize {
                    u32::from(prev[x_next][l])
                } else {
                    un
                }
            } else {
                0
            };
            let u_cr = cross.map_or(0, |c| u32::from(c[x][l]));
            let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, x, row);
            let ctx = md.ctx_map[raw] as usize;
            let xs = st.x[l];
            let e = dec[((ctx << LOG_M) | (xs & m_mask) as usize) & tbl_mask];
            let mut nx = ((e & 1023) + 1) * (xs >> LOG_M) + ((e >> 10) & 1023);
            renorm_one(&mut nx, &mut st.wp, words);
            st.x[l] = nx;
            sym_l[l] = (e >> 20) & 255;
            extra[l] = 0;
            if (e >> 28) != 0 {
                any_extra = true;
            }
        }
        if any_extra {
            for l in 0..NL {
                if !act[l] {
                    continue;
                }
                let nb = md.tok[sym_l[l] as usize].1;
                if nb > 0 {
                    extra[l] = st.x[l] & crate::mask_of(nb);
                    st.x[l] >>= nb;
                    renorm_one(&mut st.x[l], &mut st.wp, words);
                }
            }
        }
        for l in 0..NL {
            if !act[l] {
                continue;
            }
            let (base, _, is_run) = md.tok[sym_l[l] as usize];
            let u = base.wrapping_add(extra[l]);
            if is_run {
                st.run[l] = u;
                out[x][l] = 0;
                prev_w[l] = 0;
            } else {
                out[x][l] = u as u8;
                prev_w[l] = u;
            }
        }
        x += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_scalar(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if row == 0 {
        let mut w = [0u8; NL];
        for x in 0..lw {
            for l in 0..NL {
                let d = unzigzag(u32::from(res[x][l]), 255) as u8;
                w[l] = w[l].wrapping_add(d);
                cur_pix[x][l] = w[l];
            }
        }
        return;
    }
    let mut w = prev_pix[0];
    let mut nw = w;
    for x in 0..lw {
        let n = prev_pix[x];
        let x_next = (x + 1).min(lw - 1);
        for l in 0..NL {
            let ne = if (x + 1) < widths[l] as usize {
                prev_pix[x_next][l]
            } else {
                n[l]
            };
            let p = predict8(pred_id, w[l], n[l], nw[l], ne);
            let d = unzigzag(u32::from(res[x][l]), 255) as u8;
            let c = p.wrapping_add(d);
            cur_pix[x][l] = c;
            w[l] = c;
            nw[l] = n[l];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_dispatch(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V4xToken::summon() {
            avx512::decode_row_avx512_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86::decode_row_avx2_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon_rans::decode_row_neon_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    match md.dec {
        DecTableV2::M8(_) => {
            decode_row_scalar::<8>(md, words, st, widths, lw, row, prev, cross, out)
        }
        DecTableV2::M9(_) => {
            decode_row_scalar::<9>(md, words, st, widths, lw, row, prev, cross, out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row2_dispatch(
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V4xToken::summon() {
            avx512::decode_row2_avx512_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86::decode_row2_avx2_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon_rans::decode_row2_neon_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    let [sa, sb] = st;
    let [oa, ob] = out;
    decode_row_dispatch(md[0], words[0], sa, widths, lw, row, prev[0], cross, oa);
    decode_row_dispatch(md[1], words[1], sb, widths, lw, row, prev[1], cross, ob);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_dispatch(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86_pixels::unpredict_row_avx2(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon::unpredict_row_neon(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            wasm::unpredict_row_wasm(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    unpredict_row_scalar(pred_id, lw, row, widths, res, prev_pix, cur_pix);
}

/// Reconstruct 3 RGB/G-R'-B' channels together, interleaving matching predictors (`K = 3`
/// or `K = 2`) on x86_64 AVX2 to hide the serial pixel-prediction dependency chain.
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_rgb_dispatch(
    preds: [u8; 3],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; 3],
    prev_pix: [&[[u8; NL]]; 3],
    cur_pix: [&mut [[u8; NL]]; 3],
) {
    let [c0, c1, c2] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            if row == 0 || (preds[0] == preds[1] && preds[1] == preds[2]) {
                x86_pixels::unpredict_row_k_avx2::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res,
                    prev_pix,
                    [c0, c1, c2],
                );
                return;
            }
            if preds[1] == preds[2] {
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res[0],
                    prev_pix[0],
                    c0,
                );
                x86_pixels::unpredict_row_k_avx2::<2>(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    [res[1], res[2]],
                    [prev_pix[1], prev_pix[2]],
                    [c1, c2],
                );
                return;
            }
            if preds[0] == preds[1] {
                x86_pixels::unpredict_row_k_avx2::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1]],
                    [prev_pix[0], prev_pix[1]],
                    [c0, c1],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[2],
                    lw,
                    row,
                    widths,
                    res[2],
                    prev_pix[2],
                    c2,
                );
                return;
            }
            if preds[0] == preds[2] {
                x86_pixels::unpredict_row_k_avx2::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[2]],
                    [prev_pix[0], prev_pix[2]],
                    [c0, c2],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    res[1],
                    prev_pix[1],
                    c1,
                );
                return;
            }
            x86_pixels::unpredict_row_avx2(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
            x86_pixels::unpredict_row_avx2(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
            x86_pixels::unpredict_row_avx2(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            if row == 0 || (preds[0] == preds[1] && preds[1] == preds[2]) {
                neon::unpredict_row_k_neon::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res,
                    prev_pix,
                    [c0, c1, c2],
                );
                return;
            }
            if preds[1] == preds[2] {
                neon::unpredict_row_neon(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
                neon::unpredict_row_k_neon::<2>(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    [res[1], res[2]],
                    [prev_pix[1], prev_pix[2]],
                    [c1, c2],
                );
                return;
            }
            if preds[0] == preds[1] {
                neon::unpredict_row_k_neon::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1]],
                    [prev_pix[0], prev_pix[1]],
                    [c0, c1],
                );
                neon::unpredict_row_neon(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
                return;
            }
            if preds[0] == preds[2] {
                neon::unpredict_row_k_neon::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[2]],
                    [prev_pix[0], prev_pix[2]],
                    [c0, c2],
                );
                neon::unpredict_row_neon(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
                return;
            }
            neon::unpredict_row_neon(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
            neon::unpredict_row_neon(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
            neon::unpredict_row_neon(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
            return;
        }
    }
    unpredict_row_dispatch(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_dispatch(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_dispatch(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
}

/// Reconstruct all 4 RGBA channels (`[G, R', B', A]`) together, interleaving matching
/// predictors (`K = 4`, `3 + 1`, `2 + 2`, `2 + 1 + 1`) on x86_64 AVX2 to hide serial
/// pixel-prediction dependency latency.
#[allow(clippy::too_many_arguments)]
fn unpredict_rgba_dispatch(
    preds: [u8; 4],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; 4],
    prev_pix: [&[[u8; NL]]; 4],
    cur_pix: [&mut [[u8; NL]]; 4],
) {
    let [c0, c1, c2, c3] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            if row == 0 || (preds[0] == preds[1] && preds[1] == preds[2] && preds[2] == preds[3]) {
                x86_pixels::unpredict_row_k_avx2::<4>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res,
                    prev_pix,
                    [c0, c1, c2, c3],
                );
                return;
            }
            // Group 3 matching channels + 1 odd channel out.
            if preds[0] == preds[1] && preds[1] == preds[2] {
                x86_pixels::unpredict_row_k_avx2::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1], res[2]],
                    [prev_pix[0], prev_pix[1], prev_pix[2]],
                    [c0, c1, c2],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[3],
                    lw,
                    row,
                    widths,
                    res[3],
                    prev_pix[3],
                    c3,
                );
                return;
            }
            if preds[0] == preds[1] && preds[1] == preds[3] {
                x86_pixels::unpredict_row_k_avx2::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1], res[3]],
                    [prev_pix[0], prev_pix[1], prev_pix[3]],
                    [c0, c1, c3],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[2],
                    lw,
                    row,
                    widths,
                    res[2],
                    prev_pix[2],
                    c2,
                );
                return;
            }
            if preds[0] == preds[2] && preds[2] == preds[3] {
                x86_pixels::unpredict_row_k_avx2::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[2], res[3]],
                    [prev_pix[0], prev_pix[2], prev_pix[3]],
                    [c0, c2, c3],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    res[1],
                    prev_pix[1],
                    c1,
                );
                return;
            }
            if preds[1] == preds[2] && preds[2] == preds[3] {
                x86_pixels::unpredict_row_k_avx2::<3>(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    [res[1], res[2], res[3]],
                    [prev_pix[1], prev_pix[2], prev_pix[3]],
                    [c1, c2, c3],
                );
                x86_pixels::unpredict_row_avx2(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res[0],
                    prev_pix[0],
                    c0,
                );
                return;
            }
            // Group 2+2 or 2+1+1 matching pairs across all 4 channels.
            let mut cur_opt = [Some(c0), Some(c1), Some(c2), Some(c3)];
            let mut done = [false; 4];
            for i in 0..4 {
                if done[i] {
                    continue;
                }
                if let Some(j) = (i + 1..4).find(|&j| !done[j] && preds[j] == preds[i]) {
                    done[i] = true;
                    done[j] = true;
                    let ci = cur_opt[i].take().unwrap();
                    let cj = cur_opt[j].take().unwrap();
                    x86_pixels::unpredict_row_k_avx2::<2>(
                        t,
                        preds[i],
                        lw,
                        row,
                        widths,
                        [res[i], res[j]],
                        [prev_pix[i], prev_pix[j]],
                        [ci, cj],
                    );
                }
            }
            for i in 0..4 {
                if let Some(ci) = cur_opt[i].take() {
                    x86_pixels::unpredict_row_avx2(
                        t,
                        preds[i],
                        lw,
                        row,
                        widths,
                        res[i],
                        prev_pix[i],
                        ci,
                    );
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            if row == 0 || (preds[0] == preds[1] && preds[1] == preds[2] && preds[2] == preds[3]) {
                neon::unpredict_row_k_neon::<4>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res,
                    prev_pix,
                    [c0, c1, c2, c3],
                );
                return;
            }
            if preds[0] == preds[1] && preds[1] == preds[2] {
                neon::unpredict_row_k_neon::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1], res[2]],
                    [prev_pix[0], prev_pix[1], prev_pix[2]],
                    [c0, c1, c2],
                );
                neon::unpredict_row_neon(t, preds[3], lw, row, widths, res[3], prev_pix[3], c3);
                return;
            }
            if preds[0] == preds[1] && preds[1] == preds[3] {
                neon::unpredict_row_k_neon::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1], res[3]],
                    [prev_pix[0], prev_pix[1], prev_pix[3]],
                    [c0, c1, c3],
                );
                neon::unpredict_row_neon(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
                return;
            }
            if preds[0] == preds[2] && preds[2] == preds[3] {
                neon::unpredict_row_k_neon::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[2], res[3]],
                    [prev_pix[0], prev_pix[2], prev_pix[3]],
                    [c0, c2, c3],
                );
                neon::unpredict_row_neon(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
                return;
            }
            if preds[1] == preds[2] && preds[2] == preds[3] {
                neon::unpredict_row_k_neon::<3>(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    [res[1], res[2], res[3]],
                    [prev_pix[1], prev_pix[2], prev_pix[3]],
                    [c1, c2, c3],
                );
                neon::unpredict_row_neon(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
                return;
            }
            let mut cur_opt = [Some(c0), Some(c1), Some(c2), Some(c3)];
            let mut done = [false; 4];
            for i in 0..4 {
                if done[i] {
                    continue;
                }
                if let Some(j) = (i + 1..4).find(|&j| !done[j] && preds[j] == preds[i]) {
                    done[i] = true;
                    done[j] = true;
                    let ci = cur_opt[i].take().unwrap();
                    let cj = cur_opt[j].take().unwrap();
                    neon::unpredict_row_k_neon::<2>(
                        t,
                        preds[i],
                        lw,
                        row,
                        widths,
                        [res[i], res[j]],
                        [prev_pix[i], prev_pix[j]],
                        [ci, cj],
                    );
                }
            }
            for i in 0..4 {
                if let Some(ci) = cur_opt[i].take() {
                    neon::unpredict_row_neon(t, preds[i], lw, row, widths, res[i], prev_pix[i], ci);
                }
            }
            return;
        }
    }
    unpredict_row_dispatch(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_dispatch(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_dispatch(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
    unpredict_row_dispatch(preds[3], lw, row, widths, res[3], prev_pix[3], c3);
}

// =============================================================================
// Full Stripe Decoder
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_stripe(
    hdr: &RansV2Header,
    (width, rows): (usize, usize),
    channels: Channels,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut RansV2Scratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let nch = channels.count();
    if hdr.models.len() != nch
        || !matches!(channels, Channels::Gray | Channels::Rgb | Channels::Rgba)
    {
        return Err(BAD_RANS_V2);
    }
    let row_bytes = width.checked_mul(nch).ok_or(Error::TooLarge)?;
    let extent = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(Error::TooLarge)?;
    if width == 0 || stride < row_bytes || output.len() < extent {
        return Err(Error::InvalidInput("rANS V2 output extent/stride"));
    }
    let (lw, widths, active) = lane_widths(width);
    let mut r = ByteReader::new(bytes);
    let bucket_sel = r.u8()?;
    let mut b_idx = [0usize; 4];
    for s in 0..nch {
        let b = ((bucket_sel >> (2 * s)) & 3) as usize;
        if b >= hdr.buckets as usize {
            return Err(BAD_RANS_V2);
        }
        b_idx[s] = b;
    }
    let decor = r.u8()?;
    let adapt = match decor {
        0 => None,
        1 if nch >= 3 => None,
        DECOR_ADAPT_PIX if nch >= 3 => Some(AdaptWeights::read_from(&mut r, active)?),
        _ => return Err(BAD_RANS_V2),
    };

    scratch.prepare(nch, lw, rows);
    let pred_bytes = rows.saturating_sub(1).div_ceil(2);
    for s in 0..nch {
        scratch.preds[s][0] = P_W;
        if pred_bytes > 0 {
            let pb = r.bytes(pred_bytes)?;
            for dy in 1..rows {
                let idx = dy - 1;
                let nib = if idx & 1 == 0 {
                    pb[idx >> 1] & 0x0f
                } else {
                    pb[idx >> 1] >> 4
                };
                if nib >= NUM_PREDS {
                    return Err(BAD_RANS_V2);
                }
                scratch.preds[s][dy] = nib;
            }
            if (rows - 1) & 1 != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
                return Err(BAD_RANS_V2);
            }
        }
    }

    let mut states: [LaneStateV2; 4] = core::array::from_fn(|_| LaneStateV2 {
        x: [RANS_L; NL],
        run: [0; NL],
        wp: 0,
    });
    let mut word_slices: [&[u8]; 4] = [&[]; 4];
    let mut n_words = [0usize; 4];
    for s in 0..nch {
        let init_raw = r.bytes(active * 4)?;
        for l in 0..active {
            let v = u32::from_le_bytes(init_raw[l * 4..l * 4 + 4].try_into().unwrap());
            if v < RANS_L {
                return Err(BAD_RANS_V2);
            }
            states[s].x[l] = v;
        }
        let nw = r.var_usize()?;
        let wb = r.bytes(nw.checked_mul(2).ok_or(BAD_RANS_V2)?)?;
        word_slices[s] = wb;
        n_words[s] = nw;
    }
    if r.remaining() != 0 {
        return Err(BAD_RANS_V2);
    }

    let words: [Words<'_>; 4] = [
        Words::from_body(word_slices[0])?,
        Words::from_body(word_slices[1])?,
        Words::from_body(word_slices[2])?,
        Words::from_body(word_slices[3])?,
    ];

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let avx512_tok = if nch >= 3 {
        use archmage::SimdToken;
        archmage::X64V4xToken::summon()
    } else {
        None
    };
    #[cfg(target_arch = "aarch64")]
    let neon_row3_tok = if nch == 3 {
        use archmage::SimdToken;
        archmage::NeonToken::summon()
    } else {
        None
    };
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let use_row3 = avx512_tok.is_some();
    #[cfg(target_arch = "aarch64")]
    let use_row3 = neon_row3_tok.is_some();
    #[cfg(not(any(
        all(target_arch = "x86_64", feature = "avx512"),
        target_arch = "aarch64"
    )))]
    let use_row3 = false;

    if use_row3 {
        decode_row_dispatch(
            &hdr.models[0][b_idx[0]],
            &words[0],
            &mut states[0],
            &widths,
            lw,
            0,
            &scratch.res_prev[0],
            None,
            &mut scratch.res_cur[0],
        );
    }

    for dy in 0..rows {
        check_row()?;
        if nch == 1 {
            decode_row_dispatch(
                &hdr.models[0][b_idx[0]],
                &words[0],
                &mut states[0],
                &widths,
                lw,
                dy,
                &scratch.res_prev[0],
                None,
                &mut scratch.res_cur[0],
            );
            unpredict_row_dispatch(
                scratch.preds[0][dy],
                lw,
                dy,
                &widths,
                &scratch.res_cur[0],
                &scratch.pix_prev[0],
                &mut scratch.pix_cur[0],
            );
        } else if nch == 3 {
            // Slot 0 (G) first so slots 1 & 2 can use it as cross-channel context.
            if !use_row3 {
                decode_row_dispatch(
                    &hdr.models[0][b_idx[0]],
                    &words[0],
                    &mut states[0],
                    &widths,
                    lw,
                    dy,
                    &scratch.res_prev[0],
                    None,
                    &mut scratch.res_cur[0],
                );
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            let decoded_row3 = if let Some(t512) = avx512_tok
                && dy + 1 < rows
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [st0, st1, st2, _] = &mut states;
                avx512::decode_row3_avx512_dispatch(
                    t512,
                    [
                        &hdr.models[1][b_idx[1]],
                        &hdr.models[2][b_idx[2]],
                        &hdr.models[0][b_idx[0]],
                    ],
                    [&words[1], &words[2], &words[0]],
                    [st1, st2, st0],
                    &widths,
                    lw,
                    [dy, dy, dy + 1],
                    [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                    [Some(rc0), Some(rc0), None],
                    [rc1, rc2, &mut scratch.res_next0],
                );
                true
            } else {
                false
            };
            #[cfg(target_arch = "aarch64")]
            let decoded_row3 = if let Some(tneon) = neon_row3_tok
                && dy + 1 < rows
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [st0, st1, st2, _] = &mut states;
                neon_rans::decode_row3_neon_dispatch(
                    tneon,
                    [
                        &hdr.models[1][b_idx[1]],
                        &hdr.models[2][b_idx[2]],
                        &hdr.models[0][b_idx[0]],
                    ],
                    [&words[1], &words[2], &words[0]],
                    [st1, st2, st0],
                    &widths,
                    lw,
                    [dy, dy, dy + 1],
                    [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                    [Some(rc0), Some(rc0), None],
                    [rc1, rc2, &mut scratch.res_next0],
                );
                true
            } else {
                false
            };
            #[cfg(not(any(
                all(target_arch = "x86_64", feature = "avx512"),
                target_arch = "aarch64"
            )))]
            let decoded_row3 = false;
            if !decoded_row3 {
                // Lockstep 2-slot decode for R' (slot 1) and B' (slot 2) sharing cross = slot 0!
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, st1, st2, _] = &mut states;
                decode_row2_dispatch(
                    [&hdr.models[1][b_idx[1]], &hdr.models[2][b_idx[2]]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [rc1, rc2],
                );
            }
            let [pc0, pc1, pc2, _] = &mut scratch.pix_cur;
            unpredict_rgb_dispatch(
                [
                    scratch.preds[0][dy],
                    scratch.preds[1][dy],
                    scratch.preds[2][dy],
                ],
                lw,
                dy,
                &widths,
                [
                    &scratch.res_cur[0],
                    &scratch.res_cur[1],
                    &scratch.res_cur[2],
                ],
                [
                    &scratch.pix_prev[0],
                    &scratch.pix_prev[1],
                    &scratch.pix_prev[2],
                ],
                [pc0, pc1, pc2],
            );
        } else {
            // 4-channel RGBA8: whole-row zero-run Alpha fastpath + 4-way AVX-512 / 2x2 AVX2 decode
            // + 4-way interleaved spatial reconstruction.
            let alpha_all_zero = (0..active).all(|l| states[3].run[l] >= widths[l]);
            if alpha_all_zero {
                for l in 0..active {
                    states[3].run[l] -= widths[l];
                }
                scratch.res_cur[3][..lw].fill([0u8; NL]);
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            let decoded_avx512 = if let Some(t512) = avx512_tok {
                let [rc0, rc1, rc2, rc3] = &mut scratch.res_cur;
                let [st0, st1, st2, st3] = &mut states;
                if dy + 1 < rows {
                    if !alpha_all_zero {
                        avx512::decode_row4_avx512_dispatch(
                            t512,
                            [
                                &hdr.models[1][b_idx[1]],
                                &hdr.models[2][b_idx[2]],
                                &hdr.models[0][b_idx[0]],
                                &hdr.models[3][b_idx[3]],
                            ],
                            [&words[1], &words[2], &words[0], &words[3]],
                            [st1, st2, st0, st3],
                            &widths,
                            lw,
                            [dy, dy, dy + 1, dy],
                            [
                                &scratch.res_prev[1],
                                &scratch.res_prev[2],
                                rc0,
                                &scratch.res_prev[3],
                            ],
                            [Some(rc0), Some(rc0), None, None],
                            [rc1, rc2, &mut scratch.res_next0, rc3],
                        );
                    } else {
                        avx512::decode_row3_avx512_dispatch(
                            t512,
                            [
                                &hdr.models[1][b_idx[1]],
                                &hdr.models[2][b_idx[2]],
                                &hdr.models[0][b_idx[0]],
                            ],
                            [&words[1], &words[2], &words[0]],
                            [st1, st2, st0],
                            &widths,
                            lw,
                            [dy, dy, dy + 1],
                            [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                            [Some(rc0), Some(rc0), None],
                            [rc1, rc2, &mut scratch.res_next0],
                        );
                    }
                } else if !alpha_all_zero {
                    avx512::decode_row3_avx512_dispatch(
                        t512,
                        [
                            &hdr.models[1][b_idx[1]],
                            &hdr.models[2][b_idx[2]],
                            &hdr.models[3][b_idx[3]],
                        ],
                        [&words[1], &words[2], &words[3]],
                        [st1, st2, st3],
                        &widths,
                        lw,
                        [dy, dy, dy],
                        [
                            &scratch.res_prev[1],
                            &scratch.res_prev[2],
                            &scratch.res_prev[3],
                        ],
                        [Some(rc0), Some(rc0), None],
                        [rc1, rc2, rc3],
                    );
                } else {
                    avx512::decode_row2_avx512_dispatch(
                        t512,
                        [&hdr.models[1][b_idx[1]], &hdr.models[2][b_idx[2]]],
                        [&words[1], &words[2]],
                        [st1, st2],
                        &widths,
                        lw,
                        dy,
                        [&scratch.res_prev[1], &scratch.res_prev[2]],
                        Some(rc0),
                        [rc1, rc2],
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
            let decoded_avx512 = false;
            if !decoded_avx512 {
                // Non-AVX-512 (AVX2 / scalar): pair [G, A] (both cross=None), then [R', B'].
                if !alpha_all_zero {
                    let [rc0, _, _, rc3] = &mut scratch.res_cur;
                    let [st0, _, _, st3] = &mut states;
                    decode_row2_dispatch(
                        [&hdr.models[0][b_idx[0]], &hdr.models[3][b_idx[3]]],
                        [&words[0], &words[3]],
                        [st0, st3],
                        &widths,
                        lw,
                        dy,
                        [&scratch.res_prev[0], &scratch.res_prev[3]],
                        None,
                        [rc0, rc3],
                    );
                } else {
                    decode_row_dispatch(
                        &hdr.models[0][b_idx[0]],
                        &words[0],
                        &mut states[0],
                        &widths,
                        lw,
                        dy,
                        &scratch.res_prev[0],
                        None,
                        &mut scratch.res_cur[0],
                    );
                }
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, st1, st2, _] = &mut states;
                decode_row2_dispatch(
                    [&hdr.models[1][b_idx[1]], &hdr.models[2][b_idx[2]]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [rc1, rc2],
                );
            }

            let alpha_pred = scratch.preds[3][dy];
            if alpha_all_zero && (dy == 0 || alpha_pred == P_N || alpha_pred == P_W) {
                let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur;
                unpredict_rgb_dispatch(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur[0],
                        &scratch.res_cur[1],
                        &scratch.res_cur[2],
                    ],
                    [
                        &scratch.pix_prev[0],
                        &scratch.pix_prev[1],
                        &scratch.pix_prev[2],
                    ],
                    [pc0, pc1, pc2],
                );
                if dy == 0 {
                    pc3[..lw].fill([0u8; NL]);
                } else if alpha_pred == P_N {
                    pc3[..lw].copy_from_slice(&scratch.pix_prev[3][..lw]);
                } else {
                    let first = scratch.pix_prev[3][0];
                    pc3[..lw].fill(first);
                }
            } else {
                let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur;
                unpredict_rgba_dispatch(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                        alpha_pred,
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur[0],
                        &scratch.res_cur[1],
                        &scratch.res_cur[2],
                        &scratch.res_cur[3],
                    ],
                    [
                        &scratch.pix_prev[0],
                        &scratch.pix_prev[1],
                        &scratch.pix_prev[2],
                        &scratch.pix_prev[3],
                    ],
                    [pc0, pc1, pc2, pc3],
                );
            }
        }

        // Write de-interleaved + inverse-color-lifted output row.
        let dst = &mut output[dy * stride..][..width * nch];
        #[cfg(target_arch = "x86_64")]
        let wrote_fast = {
            use archmage::SimdToken;
            #[cfg_attr(not(feature = "avx512"), allow(unused_mut))]
            let mut done = false;
            #[cfg(feature = "avx512")]
            if matches!(channels, Channels::Rgb | Channels::Rgba)
                && let Some(t4x) = archmage::X64V4xToken::summon()
            {
                done = match channels {
                    Channels::Rgb => x86_pixels::write_row_rgb_v4x::<3>(
                        t4x,
                        &scratch.pix_cur,
                        decor,
                        adapt.as_ref(),
                        &widths,
                        lw,
                        dst,
                    ),
                    Channels::Rgba => x86_pixels::write_row_rgb_v4x::<4>(
                        t4x,
                        &scratch.pix_cur,
                        decor,
                        adapt.as_ref(),
                        &widths,
                        lw,
                        dst,
                    ),
                    _ => false,
                };
            }
            if done {
                true
            } else if let Some(t) = archmage::X64V3Token::summon() {
                match channels {
                    Channels::Gray => {
                        x86_pixels::write_row_gray_avx2(t, &scratch.pix_cur[0], &widths, lw, dst);
                    }
                    Channels::Rgb => {
                        x86_pixels::write_row_rgb_avx2::<3>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    Channels::Rgba => {
                        x86_pixels::write_row_rgb_avx2::<4>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    _ => return Err(BAD_RANS_V2),
                }
                true
            } else {
                false
            }
        };
        #[cfg(target_arch = "aarch64")]
        let wrote_fast = {
            use archmage::SimdToken;
            if let Some(t) = archmage::NeonToken::summon() {
                match channels {
                    Channels::Gray => {
                        neon::write_row_neon::<1>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    Channels::Rgb => {
                        neon::write_row_neon::<3>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    Channels::Rgba => {
                        neon::write_row_neon::<4>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    _ => return Err(BAD_RANS_V2),
                }
                true
            } else {
                false
            }
        };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let wrote_fast = {
            use archmage::SimdToken;
            if let Some(t) = archmage::Wasm128Token::summon() {
                match channels {
                    Channels::Gray => {
                        wasm::write_row_wasm::<1>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    Channels::Rgb => {
                        wasm::write_row_wasm::<3>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    Channels::Rgba => {
                        wasm::write_row_wasm::<4>(
                            t,
                            &scratch.pix_cur,
                            decor,
                            adapt.as_ref(),
                            &widths,
                            lw,
                            dst,
                        );
                    }
                    _ => return Err(BAD_RANS_V2),
                }
                true
            } else {
                false
            }
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let wrote_fast = false;
        if !wrote_fast {
            match channels {
                Channels::Gray => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        for lx in 0..w_l {
                            dst[x0 + lx] = scratch.pix_cur[0][lx][l];
                        }
                    }
                }
                Channels::Rgb => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        if let Some(ref aw) = adapt {
                            let wgr = i32::from(aw.gr[l]);
                            let wgb = i32::from(aw.gb[l]);
                            let wrb = i32::from(aw.rb[l]);
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let rp = scratch.pix_cur[1][lx][l];
                                let bp = scratch.pix_cur[2][lx][l];
                                let gs = i32::from(g) - 128;
                                let r = (i32::from(rp) + ((wgr * gs) >> 5)) as u8;
                                let rs = i32::from(r) - 128;
                                let b = (i32::from(bp) + ((wgb * gs + wrb * rs) >> 5)) as u8;
                                let p = (x0 + lx) * 3;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                            }
                        } else if decor == 1 {
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let r = scratch.pix_cur[1][lx][l].wrapping_add(g);
                                let b = scratch.pix_cur[2][lx][l].wrapping_add(g);
                                let p = (x0 + lx) * 3;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                            }
                        } else {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * 3;
                                dst[p] = scratch.pix_cur[1][lx][l];
                                dst[p + 1] = scratch.pix_cur[0][lx][l];
                                dst[p + 2] = scratch.pix_cur[2][lx][l];
                            }
                        }
                    }
                }
                Channels::Rgba => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        if let Some(ref aw) = adapt {
                            let wgr = i32::from(aw.gr[l]);
                            let wgb = i32::from(aw.gb[l]);
                            let wrb = i32::from(aw.rb[l]);
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let rp = scratch.pix_cur[1][lx][l];
                                let bp = scratch.pix_cur[2][lx][l];
                                let a = scratch.pix_cur[3][lx][l];
                                let gs = i32::from(g) - 128;
                                let r = (i32::from(rp) + ((wgr * gs) >> 5)) as u8;
                                let rs = i32::from(r) - 128;
                                let b = (i32::from(bp) + ((wgb * gs + wrb * rs) >> 5)) as u8;
                                let p = (x0 + lx) * 4;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                                dst[p + 3] = a;
                            }
                        } else if decor == 1 {
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let r = scratch.pix_cur[1][lx][l].wrapping_add(g);
                                let b = scratch.pix_cur[2][lx][l].wrapping_add(g);
                                let a = scratch.pix_cur[3][lx][l];
                                let p = (x0 + lx) * 4;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                                dst[p + 3] = a;
                            }
                        } else {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * 4;
                                dst[p] = scratch.pix_cur[1][lx][l];
                                dst[p + 1] = scratch.pix_cur[0][lx][l];
                                dst[p + 2] = scratch.pix_cur[2][lx][l];
                                dst[p + 3] = scratch.pix_cur[3][lx][l];
                            }
                        }
                    }
                }
                _ => return Err(BAD_RANS_V2),
            }
        }

        for s in 0..nch {
            core::mem::swap(&mut scratch.res_prev[s], &mut scratch.res_cur[s]);
            core::mem::swap(&mut scratch.pix_prev[s], &mut scratch.pix_cur[s]);
        }
        if use_row3 && dy + 1 < rows {
            core::mem::swap(&mut scratch.res_cur[0], &mut scratch.res_next0);
        }
    }

    // Verify exact stream consumption & terminal states across all slots.
    for s in 0..nch {
        if states[s].wp != n_words[s] {
            return Err(BAD_RANS_V2);
        }
        for l in 0..active {
            if states[s].run[l] != 0 {
                return Err(BAD_RANS_V2);
            }
        }
    }
    Ok(())
}
