use super::*;

pub(super) struct AnalyzedStripe {
    pub(super) decor: u8,
    pub(super) adapt: Option<AdaptWeights>,
    pub(super) preds: Vec<Vec<u8>>, // [slot][row]
    /// Per-slot `[raw_ctx][tok]` histogram.
    pub(super) hists: Vec<Vec<Vec<u64>>>,
    /// Per-slot residual planes `[slot][row * width + x]` (u16 zigzag).
    pub(super) res_zz: Vec<Vec<u16>>,
}

fn fit_adapt_weights(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    nch: usize,
    pulse: &dyn Pulse,
) -> Result<AdaptWeights, Error> {
    let (lw, widths, active) = lane_widths(width);
    let mut gr = [0i16; NL];
    let mut gb = [0i16; NL];
    let mut rb = [0i16; NL];
    for l in 0..active {
        let x0 = l * lw;
        let w_l = widths[l] as usize;
        let (mut s_gg, mut s_gr, mut s_gb, mut s_rr, mut s_rb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for dy in 0..rows {
            check_cancel(pulse)?;
            let row = &pixels[dy * stride..][..width * nch];
            let mut pr = f64::from(row[x0 * nch]);
            let mut pg = f64::from(row[x0 * nch + 1]);
            let mut pb = f64::from(row[x0 * nch + 2]);
            for lx in 1..w_l {
                let p = (x0 + lx) * nch;
                let r = f64::from(row[p]);
                let g = f64::from(row[p + 1]);
                let b = f64::from(row[p + 2]);
                let (dg, dr, db) = (g - pg, r - pr, b - pb);
                s_gg += dg * dg;
                s_gr += dg * dr;
                s_gb += dg * db;
                s_rr += dr * dr;
                s_rb += dr * db;
                pr = r;
                pg = g;
                pb = b;
            }
        }
        gr[l] = if s_gg > 1.0 {
            libm::round((s_gr / s_gg) * 32.0).clamp(-127.0, 127.0) as i16
        } else {
            32
        };
        let det = s_gg * s_rr - s_gr * s_gr;
        if det.abs() > 16.0 {
            gb[l] =
                libm::round(((s_rr * s_gb - s_gr * s_rb) / det) * 32.0).clamp(-127.0, 127.0) as i16;
            rb[l] =
                libm::round(((s_gg * s_rb - s_gr * s_gb) / det) * 32.0).clamp(-127.0, 127.0) as i16;
        } else if s_gg > 1.0 {
            gb[l] = libm::round((s_gb / s_gg) * 32.0).clamp(-127.0, 127.0) as i16;
            rb[l] = 0;
        } else {
            gb[l] = 32;
            rb[l] = 0;
        }
    }
    Ok(AdaptWeights { gr, gb, rb })
}

fn transform_planes(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    coded_slots: usize,
    decor: u8,
    adapt: Option<&AdaptWeights>,
    pulse: &dyn Pulse,
) -> Result<Vec<Vec<u8>>, Error> {
    let nch = channels.count();
    let (lw, widths, active) = lane_widths(width);
    let mut planes = vec![vec![0u8; rows * width]; coded_slots];
    match channels {
        Channels::Gray => {
            for dy in 0..rows {
                check_cancel(pulse)?;
                planes[0][dy * width..(dy + 1) * width]
                    .copy_from_slice(&pixels[dy * stride..][..width]);
            }
        }
        Channels::Rgb | Channels::Rgba => {
            for dy in 0..rows {
                check_cancel(pulse)?;
                let row = &pixels[dy * stride..][..width * nch];
                for l in 0..active {
                    let x0 = l * lw;
                    let w_l = widths[l] as usize;
                    if let Some(aw) = adapt {
                        let (wgr, wgb, wrb) = (
                            i32::from(aw.gr[l]),
                            i32::from(aw.gb[l]),
                            i32::from(aw.rb[l]),
                        );
                        for lx in 0..w_l {
                            let p = (x0 + lx) * nch;
                            let (r, g, b) = (row[p], row[p + 1], row[p + 2]);
                            let (gs, rs) = (i32::from(g) - 128, i32::from(r) - 128);
                            let idx = dy * width + x0 + lx;
                            planes[0][idx] = g;
                            planes[1][idx] = (i32::from(r) - ((wgr * gs) >> 5)) as u8;
                            planes[2][idx] = (i32::from(b) - ((wgb * gs + wrb * rs) >> 5)) as u8;
                            if coded_slots == 4 {
                                planes[3][idx] = row[p + 3];
                            }
                        }
                    } else if decor == 1 {
                        for lx in 0..w_l {
                            let p = (x0 + lx) * nch;
                            let (r, g, b) = (row[p], row[p + 1], row[p + 2]);
                            let idx = dy * width + x0 + lx;
                            planes[0][idx] = g;
                            planes[1][idx] = r.wrapping_sub(g);
                            planes[2][idx] = b.wrapping_sub(g);
                            if coded_slots == 4 {
                                planes[3][idx] = row[p + 3];
                            }
                        }
                    } else {
                        for lx in 0..w_l {
                            let p = (x0 + lx) * nch;
                            let idx = dy * width + x0 + lx;
                            planes[0][idx] = row[p + 1];
                            planes[1][idx] = row[p];
                            planes[2][idx] = row[p + 2];
                            if coded_slots == 4 {
                                planes[3][idx] = row[p + 3];
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(planes)
}

fn decor_sad(
    planes: &[Vec<u8>],
    width: usize,
    rows: usize,
    pulse: &dyn Pulse,
) -> Result<u64, Error> {
    let mut total = 0u64;
    for p in planes {
        for dy in 1..rows {
            check_cancel(pulse)?;
            let row = &p[dy * width..(dy + 1) * width];
            let prev = &p[(dy - 1) * width..dy * width];
            for x in 1..width {
                let pred = predict::med(
                    u32::from(row[x - 1]),
                    u32::from(prev[x]),
                    u32::from(prev[x - 1]),
                ) as u8;
                total += u64::from((row[x].wrapping_sub(pred) as i8).unsigned_abs());
            }
        }
    }
    Ok(total)
}

pub(super) fn analyze_stripe(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    coded_slots: usize,
    cfg: CresConfig,
    pulse: &dyn Pulse,
) -> Result<AnalyzedStripe, Error> {
    check_cancel(pulse)?;
    let nch = channels.count();
    let (lw, widths, active) = lane_widths(width);
    let tc = token_cfg(cfg.k_low);
    let asz = active_alphabet(tc);

    // Select best decorrelation mode (0=none, 1=SG, 4=DECOR_ADAPT_PIX).
    let (decor, adapt, planes) = if coded_slots >= 3 {
        let p0 = transform_planes(
            pixels,
            stride,
            width,
            rows,
            channels,
            coded_slots,
            0,
            None,
            pulse,
        )?;
        let p1 = transform_planes(
            pixels,
            stride,
            width,
            rows,
            channels,
            coded_slots,
            1,
            None,
            pulse,
        )?;
        let aw = fit_adapt_weights(pixels, stride, width, rows, nch, pulse)?;
        let p4 = transform_planes(
            pixels,
            stride,
            width,
            rows,
            channels,
            coded_slots,
            DECOR_ADAPT_PIX,
            Some(&aw),
            pulse,
        )?;
        let s0 = decor_sad(&p0, width, rows, pulse)?;
        let s1 = decor_sad(&p1, width, rows, pulse)?;
        let s4 = decor_sad(&p4, width, rows, pulse)? + (aw.byte_len(active) as u64) * 8;
        if s4 <= s1 && s4 <= s0 {
            (DECOR_ADAPT_PIX, Some(aw), p4)
        } else if s1 <= s0 {
            (1, None, p1)
        } else {
            (0, None, p0)
        }
    } else {
        (
            0,
            None,
            transform_planes(
                pixels,
                stride,
                width,
                rows,
                channels,
                coded_slots,
                0,
                None,
                pulse,
            )?,
        )
    };

    let mut preds = vec![vec![0u8; rows]; coded_slots];
    let mut res_zz = vec![vec![0u16; rows * width]; coded_slots];
    let mut hists = vec![vec![vec![0u64; asz]; RAW_CLASSES]; coded_slots];

    for s in 0..coded_slots {
        let p = &planes[s];
        preds[s][0] = P_W;
        // Row 0: P_W per lane
        for l in 0..active {
            let x0 = l * lw;
            let w_l = widths[l] as usize;
            let mut w_val = 0u8;
            for lx in 0..w_l {
                let cur = p[x0 + lx];
                res_zz[s][x0 + lx] = zigzag8(cur.wrapping_sub(w_val)) as u16;
                w_val = cur;
            }
        }
        // Rows 1..rows: pick best of 10 modular-safe predictors per row
        for dy in 1..rows {
            check_cancel(pulse)?;
            let mut best_p = P_MED;
            let mut best_cost = u64::MAX;
            for pr_id in 0..NUM_PREDS {
                let mut cost = 0u64;
                for l in 0..active {
                    let x0 = l * lw;
                    let w_l = widths[l] as usize;
                    for lx in 0..w_l {
                        let x = x0 + lx;
                        let i = dy * width + x;
                        let n = p[i - width];
                        let w = if lx > 0 { p[i - 1] } else { n };
                        let nw = if lx > 0 { p[i - width - 1] } else { n };
                        let ne = if lx + 1 < w_l { p[i - width + 1] } else { n };
                        let pr = predict8(pr_id, w, n, nw, ne);
                        let e = p[i].wrapping_sub(pr) as i8;
                        cost += u64::from(e.unsigned_abs());
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_p = pr_id;
                }
            }
            preds[s][dy] = best_p;
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                for lx in 0..w_l {
                    let x = x0 + lx;
                    let i = dy * width + x;
                    let n = p[i - width];
                    let w = if lx > 0 { p[i - 1] } else { n };
                    let nw = if lx > 0 { p[i - width - 1] } else { n };
                    let ne = if lx + 1 < w_l { p[i - width + 1] } else { n };
                    let pr = predict8(best_p, w, n, nw, ne);
                    res_zz[s][i] = zigzag8(p[i].wrapping_sub(pr)) as u16;
                }
            }
        }

        // Walk lane streams in exact decode order to build Grid3Res histograms!
        let has_cross = s == 1 || s == 2;
        for l in 0..active {
            let x0 = l * lw;
            let w_l = widths[l] as usize;
            let mut run_len = 0u32;
            let mut run_ctx = 0usize;
            for dy in 0..rows {
                check_cancel(pulse)?;
                for lx in 0..w_l {
                    let x = x0 + lx;
                    let i = dy * width + x;
                    let zz = u32::from(res_zz[s][i]);
                    let uw = if lx > 0 {
                        u32::from(res_zz[s][i - 1])
                    } else {
                        0
                    };
                    let un = if dy > 0 {
                        u32::from(res_zz[s][i - width])
                    } else {
                        0
                    };
                    let unw = if dy > 0 {
                        if lx > 0 {
                            u32::from(res_zz[s][i - width - 1])
                        } else {
                            un
                        }
                    } else {
                        0
                    };
                    let une = if dy > 0 {
                        if lx + 1 < w_l {
                            u32::from(res_zz[s][i - width + 1])
                        } else {
                            un
                        }
                    } else {
                        0
                    };
                    let u_cr = if has_cross {
                        u32::from(res_zz[0][i])
                    } else {
                        0
                    };
                    let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, lx, dy);
                    if zz == 0 {
                        if run_len == 0 {
                            run_ctx = raw;
                        }
                        run_len += 1;
                        if run_len == RUN_CAP {
                            let (tok, _, _) = tc.run(run_len);
                            hists[s][run_ctx][tok as usize] += 1;
                            run_len = 0;
                        }
                    } else {
                        if run_len > 0 {
                            if run_len >= RUN_MIN {
                                let (tok, _, _) = tc.run(run_len);
                                hists[s][run_ctx][tok as usize] += 1;
                            } else {
                                // Emit individual zeros at their exact step contexts!
                                emit_short_zero_hist(
                                    &res_zz[s],
                                    if has_cross { Some(&res_zz[0]) } else { None },
                                    width,
                                    x0,
                                    w_l,
                                    dy,
                                    lx,
                                    run_len,
                                    &mut hists[s],
                                );
                            }
                            run_len = 0;
                        }
                        let (tok, _, _) = tc.value(zz);
                        hists[s][raw][tok as usize] += 1;
                    }
                }
            }
            if run_len > 0 {
                if run_len >= RUN_MIN {
                    let (tok, _, _) = tc.run(run_len);
                    hists[s][run_ctx][tok as usize] += 1;
                } else {
                    emit_short_zero_hist(
                        &res_zz[s],
                        if has_cross { Some(&res_zz[0]) } else { None },
                        width,
                        x0,
                        w_l,
                        rows,
                        0,
                        run_len,
                        &mut hists[s],
                    );
                }
            }
        }
    }

    Ok(AnalyzedStripe {
        decor,
        adapt,
        preds,
        hists,
        res_zz,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_short_zero_hist(
    res_s: &[u16],
    res_g: Option<&[u16]>,
    width: usize,
    x0: usize,
    w_l: usize,
    end_dy: usize,
    end_lx: usize,
    run_len: u32,
    hist: &mut [Vec<u64>],
) {
    let end_step = end_dy * w_l + end_lx;
    let start_step = end_step - run_len as usize;
    let has_cross = res_g.is_some();
    for step in start_step..end_step {
        let dy = step / w_l;
        let lx = step % w_l;
        let x = x0 + lx;
        let i = dy * width + x;
        let uw = if lx > 0 { u32::from(res_s[i - 1]) } else { 0 };
        let un = if dy > 0 {
            u32::from(res_s[i - width])
        } else {
            0
        };
        let unw = if dy > 0 {
            if lx > 0 {
                u32::from(res_s[i - width - 1])
            } else {
                un
            }
        } else {
            0
        };
        let une = if dy > 0 {
            if lx + 1 < w_l {
                u32::from(res_s[i - width + 1])
            } else {
                un
            }
        } else {
            0
        };
        let u_cr = res_g.map_or(0, |g| u32::from(g[i]));
        let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, lx, dy);
        hist[raw][0] += 1;
    }
}
