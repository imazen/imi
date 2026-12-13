//! Scalar reference 16-lane spatial reconstruction and 8-bit row-output writer.

use super::{predict_mod8, predict_mod16, unzigzag};
use crate::adapt_color::AdaptWeights;
use crate::rans::NL;
use crate::{Channels, Error};

/// Scalar 16-lane 8-bit spatial reconstruction for all 10 modular-safe predictors.
pub(crate) fn unpredict_row_u8<const UNZIGZAG: bool>(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = [0u8; NL];
        for x in 0..lw {
            for l in 0..NL {
                let d = if UNZIGZAG {
                    unzigzag(u32::from(res[x][l]), 255) as u8
                } else {
                    res[x][l]
                };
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
            let p = predict_mod8(pred_id, w[l], n[l], nw[l], ne);
            let d = if UNZIGZAG {
                unzigzag(u32::from(res[x][l]), 255) as u8
            } else {
                res[x][l]
            };
            let c = p.wrapping_add(d);
            cur_pix[x][l] = c;
            w[l] = c;
            nw[l] = n[l];
        }
    }
}

/// Scalar 16-lane 16-bit spatial reconstruction for modular-safe predictors.
pub(crate) fn unpredict_row_u16<const UNZIGZAG: bool>(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u16; NL]],
    prev_pix: &[[u16; NL]],
    cur_pix: &mut [[u16; NL]],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = [0u16; NL];
        for x in 0..lw {
            for l in 0..NL {
                let d = if UNZIGZAG {
                    unzigzag(u32::from(res[x][l]), 0xFFFF) as u16
                } else {
                    res[x][l]
                };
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
            let p = predict_mod16(pred_id, w[l], n[l], nw[l], ne);
            let d = if UNZIGZAG {
                unzigzag(u32::from(res[x][l]), 0xFFFF) as u16
            } else {
                res[x][l]
            };
            let c = p.wrapping_add(d);
            cur_pix[x][l] = c;
            w[l] = c;
            nw[l] = n[l];
        }
    }
}

/// Scalar inverse color transform + de-interleave for 8-bit Gray/RGB/RGBA rows.
pub(crate) fn write_row_u8(
    channels: Channels,
    planes: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    active: usize,
    lw: usize,
    dst: &mut [u8],
) -> Result<(), Error> {
    match channels {
        Channels::Gray => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                for lx in 0..w_l {
                    dst[x0 + lx] = planes[0][lx][l];
                }
            }
        }
        Channels::Rgb => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                if let Some(aw) = adapt {
                    let wgr = i32::from(aw.gr[l]);
                    let wgb = i32::from(aw.gb[l]);
                    let wrb = i32::from(aw.rb[l]);
                    for lx in 0..w_l {
                        let g = planes[0][lx][l];
                        let rp = planes[1][lx][l];
                        let bp = planes[2][lx][l];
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
                        let g = planes[0][lx][l];
                        let r = planes[1][lx][l].wrapping_add(g);
                        let b = planes[2][lx][l].wrapping_add(g);
                        let p = (x0 + lx) * 3;
                        dst[p] = r;
                        dst[p + 1] = g;
                        dst[p + 2] = b;
                    }
                } else {
                    for lx in 0..w_l {
                        let p = (x0 + lx) * 3;
                        dst[p] = planes[1][lx][l];
                        dst[p + 1] = planes[0][lx][l];
                        dst[p + 2] = planes[2][lx][l];
                    }
                }
            }
        }
        Channels::Rgba => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                if let Some(aw) = adapt {
                    let wgr = i32::from(aw.gr[l]);
                    let wgb = i32::from(aw.gb[l]);
                    let wrb = i32::from(aw.rb[l]);
                    for lx in 0..w_l {
                        let g = planes[0][lx][l];
                        let rp = planes[1][lx][l];
                        let bp = planes[2][lx][l];
                        let a = planes[3][lx][l];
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
                        let g = planes[0][lx][l];
                        let r = planes[1][lx][l].wrapping_add(g);
                        let b = planes[2][lx][l].wrapping_add(g);
                        let a = planes[3][lx][l];
                        let p = (x0 + lx) * 4;
                        dst[p] = r;
                        dst[p + 1] = g;
                        dst[p + 2] = b;
                        dst[p + 3] = a;
                    }
                } else {
                    for lx in 0..w_l {
                        let p = (x0 + lx) * 4;
                        dst[p] = planes[1][lx][l];
                        dst[p + 1] = planes[0][lx][l];
                        dst[p + 2] = planes[2][lx][l];
                        dst[p + 3] = planes[3][lx][l];
                    }
                }
            }
        }
        _ => return Err(Error::Corrupt("unsupported 8-bit channel layout")),
    }
    Ok(())
}
