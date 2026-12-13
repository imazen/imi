use super::*;
use crate::rans::core_scalar::{all_run_skip_scalar, decode_sym_scalar};
use crate::rans::renorm_one;

#[allow(clippy::too_many_arguments)]
fn decode_row_scalar<const LOG_M: u32>(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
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
        let min_run = all_run_skip_scalar(widths, &mut st.run, x, lw);
        if min_run > 0 {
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
            let e = decode_sym_scalar::<LOG_M>(dec, tbl_mask, ctx, &mut st.x[l], &mut st.wp, words);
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
fn decode_row_dispatch(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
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
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    if md[0].dec.is_m8() == md[1].dec.is_m8() {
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
    }
    let [sa, sb] = st;
    let [oa, ob] = out;
    decode_row_dispatch(md[0], words[0], sa, widths, lw, row, prev[0], cross, oa);
    decode_row_dispatch(md[1], words[1], sb, widths, lw, row, prev[1], cross, ob);
}

// =============================================================================
// Full Group Decoder (Section 2.6 layout after `model_select`)
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group_after_select(
    r: &mut ByteReader<'_>,
    info: &ImageInfo,
    layout: &Layout,
    adaptive_color_allowed: bool,
    slot_models: &[&DecModelV2],
    (width, rows): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut CresScratch,
    check_row: &impl Fn() -> Result<(), Error>,
) -> Result<(), Error> {
    let channels = info.channels;
    let out_ch = channels.count();
    let ns = slot_models.len();
    let const_alpha: Option<u8> = if channels == Channels::Rgba
        && ns == 3
        && layout.maps.len() == 4
        && layout.maps[3].mode == crate::mapping::MapMode::Const
        && layout.maps[3].value <= 255
    {
        Some(layout.maps[3].value as u8)
    } else {
        None
    };
    let valid_shape = match channels {
        Channels::Gray => ns == 1,
        Channels::Rgb => ns == 3,
        Channels::Rgba => ns == 4 || const_alpha.is_some(),
        _ => false,
    };
    if !valid_shape || width == 0 || rows == 0 {
        return Err(BAD_ADAPTIVE);
    }
    let row_bytes = width.checked_mul(out_ch).ok_or(Error::TooLarge)?;
    let extent = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(Error::TooLarge)?;
    if stride < row_bytes || output.len() < extent {
        return Err(Error::InvalidInput("V4 adaptive output extent/stride"));
    }
    let (lw, widths, active) = lane_widths(width);

    // 2. decor & 3. optional adapt_weights
    let decor = r.u8()?;
    let adapt = match decor {
        0 => None,
        1 if ns >= 3 => None,
        DECOR_ADAPT_PIX if ns >= 3 => {
            if !adaptive_color_allowed {
                return Err(Error::Corrupt(
                    "adaptive color stripe without the feature adaptive_color",
                ));
            }
            Some(AdaptWeights::read_from(r, active)?)
        }
        _ => return Err(Error::Corrupt("bad decorrelation mode")),
    };

    scratch.prepare(out_ch, lw, rows)?;
    if let Some(a) = const_alpha {
        scratch.pix_cur[3][..lw].fill([a; NL]);
    }
    let pred_bytes = rows.saturating_sub(1).div_ceil(2);

    // 4. Per-slot (4a. predictors + 4c. rANS stream) per Section 2.6
    let mut states: [LaneState; 4] = core::array::from_fn(|_| LaneState::new());
    let mut word_slices: [&[u8]; 4] = [&[]; 4];
    let mut n_words = [0usize; 4];
    for s in 0..ns {
        scratch.preds[s][0] = P_W;
        if pred_bytes > 0 {
            let pb = r.bytes(pred_bytes)?;
            if (rows - 1) & 1 != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
                return Err(Error::Corrupt("nonzero unused predictor nibble"));
            }
            for dy in 1..rows {
                let idx = dy - 1;
                let nib = if idx & 1 == 0 {
                    pb[idx >> 1] & 0x0f
                } else {
                    pb[idx >> 1] >> 4
                };
                if !PredSet::Mod10.admits(nib, false) {
                    return Err(Error::Corrupt("bad predictor"));
                }
                scratch.preds[s][dy] = nib;
            }
        }
        let init_raw = r.bytes(active * 4)?;
        for l in 0..active {
            let v = u32::from_le_bytes(init_raw[l * 4..l * 4 + 4].try_into().unwrap());
            if v < RANS_L {
                return Err(Error::Corrupt("bad initial state"));
            }
            states[s].x[l] = v;
        }
        let nw = r.var_usize()?;
        let wb = r.bytes(
            nw.checked_mul(2)
                .ok_or(Error::Corrupt("V4 adaptive word count overflow"))?,
        )?;
        word_slices[s] = wb;
        n_words[s] = nw;
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("V4 adaptive group trailing bytes"));
    }

    let words: [Words<'_>; 4] = [
        Words::from_body(word_slices[0])?,
        Words::from_body(word_slices[1])?,
        Words::from_body(word_slices[2])?,
        Words::from_body(word_slices[3])?,
    ];

    // Homogeneous log_m across all slots in this group (true for all normal files)
    // enables overlapped 3-way / 4-way SIMD gather pipelines without runtime checks
    // inside row kernels. Heterogeneous L8+L9 mixes fall back cleanly per slot.
    #[cfg(any(
        all(target_arch = "x86_64", feature = "avx512"),
        target_arch = "aarch64"
    ))]
    let same_log_m = slot_models[1..ns]
        .iter()
        .all(|m| m.dec.is_m8() == slot_models[0].dec.is_m8());

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let avx512_tok = if same_log_m && ns >= 3 {
        use archmage::SimdToken;
        archmage::X64V4xToken::summon()
    } else {
        None
    };
    #[cfg(target_arch = "aarch64")]
    let neon_row3_tok = if same_log_m && ns == 3 {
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
            slot_models[0],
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
        if ns == 1 {
            decode_row_dispatch(
                slot_models[0],
                &words[0],
                &mut states[0],
                &widths,
                lw,
                dy,
                &scratch.res_prev[0],
                None,
                &mut scratch.res_cur[0],
            );
            crate::predict::unpredict_row_u8::<true>(
                scratch.preds[0][dy],
                lw,
                dy,
                &widths,
                &scratch.res_cur[0],
                &scratch.pix_prev[0],
                &mut scratch.pix_cur[0],
            );
        } else if ns == 3 {
            // Slot 0 (G) first so slots 1 & 2 can use it as cross-channel context.
            if !use_row3 {
                decode_row_dispatch(
                    slot_models[0],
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
                    [slot_models[1], slot_models[2], slot_models[0]],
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
                    [slot_models[1], slot_models[2], slot_models[0]],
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
                    [slot_models[1], slot_models[2]],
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
            crate::predict::unpredict_rgb_u8::<true>(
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
                                slot_models[1],
                                slot_models[2],
                                slot_models[0],
                                slot_models[3],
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
                            [slot_models[1], slot_models[2], slot_models[0]],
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
                        [slot_models[1], slot_models[2], slot_models[3]],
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
                        [slot_models[1], slot_models[2]],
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
                // Non-AVX-512 (AVX2 / NEON / scalar): pair [G, A] (both cross=None), then [R', B'].
                if !alpha_all_zero {
                    let [rc0, _, _, rc3] = &mut scratch.res_cur;
                    let [st0, _, _, st3] = &mut states;
                    decode_row2_dispatch(
                        [slot_models[0], slot_models[3]],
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
                        slot_models[0],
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
                    [slot_models[1], slot_models[2]],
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
                crate::predict::unpredict_rgb_u8::<true>(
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
                crate::predict::unpredict_rgba_u8::<true>(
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
        let dst = &mut output[dy * stride..][..width * out_ch];
        crate::predict::write_row_u8(
            channels,
            [
                &scratch.pix_cur[0],
                &scratch.pix_cur[1],
                &scratch.pix_cur[2],
                &scratch.pix_cur[3],
            ],
            decor,
            adapt.as_ref(),
            &widths,
            active,
            lw,
            dst,
        )?;

        for s in 0..ns {
            core::mem::swap(&mut scratch.res_prev[s], &mut scratch.res_cur[s]);
            core::mem::swap(&mut scratch.pix_prev[s], &mut scratch.pix_cur[s]);
        }
        if use_row3 && dy + 1 < rows {
            core::mem::swap(&mut scratch.res_cur[0], &mut scratch.res_next0);
        }
    }

    // Mandatory strict terminal-state validation across all slots and all 16 lanes.
    for s in 0..ns {
        if states[s].wp != n_words[s] {
            return Err(Error::Corrupt("V4 adaptive rANS word count mismatch"));
        }
        for l in 0..NL {
            if states[s].run[l] != 0 || states[s].x[l] != RANS_L {
                return Err(Error::Corrupt("V4 adaptive rANS terminal state mismatch"));
            }
        }
    }
    Ok(())
}
