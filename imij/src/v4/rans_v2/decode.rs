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
            crate::predict::unpredict_row_u8::<true>(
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
        let dst = &mut output[dy * stride..][..width * nch];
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
