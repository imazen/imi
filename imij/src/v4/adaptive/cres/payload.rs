use super::*;
use alloc::vec;

/// Encode one `P_CRES_*` group body AFTER `model_select` (steps 2, 3, 4a, 4c of Section 2.6).
///
/// Kept independent of `model_count` / `model_offset` so callers can prepend
/// `model_select` cheaply for both pure `P_CRES_*` tables and unified
/// `P_NSUM_STD + P_CRES_*` tables without re-encoding the rANS streams.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_stripe_body_after_select(
    st: &AnalyzedStripe,
    width: usize,
    rows: usize,
    nch: usize,
    cfg: CresConfig,
    depth: u8,
    ctx_shift: u8,
    bucket_idx: &[usize],
    enc_tables: &[Vec<EncTable>],
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (lw, widths, active) = lane_widths(width);
    let tc = token_cfg_for_depth(cfg.k_low, depth);

    let mut out = Vec::with_capacity(rows * width * usize::from(depth / 8));
    // 2. decor & 3. optional adapt_weights
    out.push(st.decor);
    if let Some(ref aw) = st.adapt {
        aw.write_to(&mut out, active);
    }

    let pred_bytes = rows.saturating_sub(1).div_ceil(2);

    // 4. Per-slot (4a. packed 4-bit predictors for dy=1..rows + 4c. 16-lane rANS stream)
    #[derive(Clone, Copy)]
    struct LaneStep {
        raw_ctx: u8,
        tok: u8,
        extra: u16,
        nb: u8,
    }

    for s in 0..nch {
        check_cancel(pulse)?;
        // 4a. Per-row predictors for dy = 1..rows (row 0 is implicit P_W)
        let pred_start = out.len();
        out.resize(pred_start + pred_bytes, 0);
        for dy in 1..rows {
            let idx = dy - 1;
            let nib = st.preds[s][dy] & 0x0f;
            if idx & 1 == 0 {
                out[pred_start + (idx >> 1)] |= nib;
            } else {
                out[pred_start + (idx >> 1)] |= nib << 4;
            }
        }

        // 4c. 16-lane interleaved rANS stream
        let et = &enc_tables[s][bucket_idx[s]];
        let res_g = if s == 1 || s == 2 {
            Some(st.res_zz[0].as_slice())
        } else {
            None
        };
        let total_steps = rows * lw;
        let mut events: Vec<[Option<LaneStep>; NL]> = vec![[None; NL]; total_steps];

        for l in 0..active {
            let x0 = l * lw;
            let w_l = widths[l] as usize;
            let mut run_len = 0u32;
            let mut run_start = 0usize;
            let mut run_ctx = 0usize;

            for dy in 0..rows {
                check_cancel(pulse)?;
                for lx in 0..w_l {
                    let i = dy * width + x0 + lx;
                    let step_idx = dy * lw + lx;
                    let zz = u32::from(st.res_zz[s][i]);
                    let raw = analysis::raw_ctx_at(
                        &st.res_zz[s],
                        res_g,
                        width,
                        x0,
                        w_l,
                        dy,
                        lx,
                        ctx_shift,
                    );

                    if zz == 0 {
                        if run_len == 0 {
                            run_start = step_idx;
                            run_ctx = raw;
                        }
                        run_len += 1;
                        if run_len == RUN_CAP {
                            let (tok, ex, nb) = tc.run(run_len);
                            events[run_start][l] = Some(LaneStep {
                                raw_ctx: run_ctx as u8,
                                tok: tok as u8,
                                extra: ex as u16,
                                nb: nb as u8,
                            });
                            run_len = 0;
                        }
                    } else {
                        if run_len > 0 {
                            if run_len >= RUN_MIN {
                                let (tok, ex, nb) = tc.run(run_len);
                                events[run_start][l] = Some(LaneStep {
                                    raw_ctx: run_ctx as u8,
                                    tok: tok as u8,
                                    extra: ex as u16,
                                    nb: nb as u8,
                                });
                            } else {
                                let end_ls = dy * w_l + lx;
                                for ls in (end_ls - run_len as usize)..end_ls {
                                    let rdy = ls / w_l;
                                    let rlx = ls % w_l;
                                    let rraw = analysis::raw_ctx_at(
                                        &st.res_zz[s],
                                        res_g,
                                        width,
                                        x0,
                                        w_l,
                                        rdy,
                                        rlx,
                                        ctx_shift,
                                    );
                                    events[rdy * lw + rlx][l] = Some(LaneStep {
                                        raw_ctx: rraw as u8,
                                        tok: 0,
                                        extra: 0,
                                        nb: 0,
                                    });
                                }
                            }
                            run_len = 0;
                        }
                        let (tok, ex, nb) = tc.value(zz);
                        events[step_idx][l] = Some(LaneStep {
                            raw_ctx: raw as u8,
                            tok: tok as u8,
                            extra: ex as u16,
                            nb: nb as u8,
                        });
                    }
                }
            }
            if run_len > 0 {
                if run_len >= RUN_MIN {
                    let (tok, ex, nb) = tc.run(run_len);
                    events[run_start][l] = Some(LaneStep {
                        raw_ctx: run_ctx as u8,
                        tok: tok as u8,
                        extra: ex as u16,
                        nb: nb as u8,
                    });
                } else {
                    let end_ls = rows * w_l;
                    for ls in (end_ls - run_len as usize)..end_ls {
                        let rdy = ls / w_l;
                        let rlx = ls % w_l;
                        let rraw = analysis::raw_ctx_at(
                            &st.res_zz[s],
                            res_g,
                            width,
                            x0,
                            w_l,
                            rdy,
                            rlx,
                            ctx_shift,
                        );
                        events[rdy * lw + rlx][l] = Some(LaneStep {
                            raw_ctx: rraw as u8,
                            tok: 0,
                            extra: 0,
                            nb: 0,
                        });
                    }
                }
            }
        }

        // Reverse-encode in exact opposite order of decode:
        // Decode step order: token (l=0..active), then extra (l=0..active).
        // So encode reverse order: extra (l=active-1..0), then token (l=active-1..0).
        let mut x_st = [RANS_L; NL];
        let mut rev_words: Vec<u16> = Vec::with_capacity(rows * width / 4 + 64);
        for (i, step) in events.iter().rev().enumerate() {
            if i % 1024 == 0 {
                check_cancel(pulse)?;
            }
            for l in (0..active).rev() {
                if let Some(ev) = step[l] {
                    encode_extra(
                        &mut x_st[l],
                        u32::from(ev.extra),
                        u32::from(ev.nb),
                        &mut rev_words,
                    );
                }
            }
            for l in (0..active).rev() {
                if let Some(ev) = step[l] {
                    et.encode_sym(
                        &mut x_st[l],
                        ev.raw_ctx as usize,
                        ev.tok as usize,
                        &mut rev_words,
                    );
                }
            }
        }

        for &x_lane in &x_st[..active] {
            out.extend_from_slice(&x_lane.to_le_bytes());
        }
        put_varint(&mut out, rev_words.len() as u64);
        for &w in rev_words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    Ok(out)
}
