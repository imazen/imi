//! Pass-1 transform/quantization, optional lab post-pass-1 transforms, and
//! exact-block overlay selection.

use alloc::vec;
use alloc::vec::Vec;
use how_far::{ProgressExt, Pulse, Report, Stop};

use super::setup::{FrameSetup, RowFiller};
#[cfg(all(feature = "lab", feature = "std"))]
use crate::lossy::block_lab;
#[cfg(feature = "lab")]
use crate::lossy::lf_pred_lab;
use crate::lossy::{LossyConfig, NCH, StripeCoefs, dc_row, enc_simd, exact, lossy_group_cols};
use crate::{Error, ImageInfo};

/// Pass 1: transform + quantize every stripe, one block row at a time:
/// fill planar rows (linear light for XYB, code values for QYbr), color
/// convert, then DCT + quantize.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_pass1_stripes(
    pixels: &[u8],
    stride: usize,
    previous: Option<(&[u8], usize)>,
    cfg: &LossyConfig,
    setup: &FrameSetup,
    filler: &RowFiller<'_>,
    pulse: &dyn Pulse,
) -> Result<Vec<StripeCoefs>, Error> {
    let pulse = pulse.live();
    let g = &setup.g;
    crate::par::par_map(
        (0..g.stripes()).collect(),
        cfg.threads,
        |_, s| -> Result<_, Error> {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let (by0, by1) = g.rows(s);
            let nby = by1 - by0;
            let mut q = vec![0i32; nby * g.bw * NCH * 64];
            let mut nz = vec![0u64; nby * g.bw * NCH];
            let mut planes = vec![0.0f32; NCH * 8 * setup.pw];
            let mut extremes: Vec<(u64, bool)> = Vec::with_capacity(g.bw);
            let mut coefs = vec![0.0f32; g.bw * 64];
            // Block bypass mask (DC image channel 3): 0 = coded, 1 = keep
            // the reference block (inter frames).
            let mut bypass = vec![0u8; if setup.skip_on { nby * g.bw } else { 0 }];
            for r in 0..nby {
                pulse.check().map_err(|_| Error::Cancelled)?;
                filler.fill_block_row(by0 + r, &mut planes, &mut extremes);
                let qr = &mut q[r * g.bw * NCH * 64..][..g.bw * NCH * 64];
                let nr = &mut nz[r * g.bw * NCH..][..g.bw * NCH];
                for ch in 0..NCH {
                    enc_simd::fdct_row(
                        &planes[ch * 8 * setup.pw..][..8 * setup.pw],
                        setup.pw,
                        g.bw,
                        &setup.cm,
                        &mut coefs,
                    );
                    enc_simd::quant_row(
                        &coefs,
                        g.bw,
                        ch,
                        &setup.inv_steps[ch],
                        setup.round,
                        qr,
                        nr,
                    );
                    if setup.dc_fix {
                        let ext = (ch == 0 && setup.white_code.is_some()).then_some(&extremes[..]);
                        dc_row(&coefs, g.bw, ch, setup.inv_steps[ch][0], ext, qr, nr);
                    }
                }
                // Inter frames: blocks whose pixels equal the previous frame's
                // keep the decoder's canvas (coded "keep"; the DC stays for a
                // smooth DC image, the AC goes).
                if let Some((pp, ps)) = previous {
                    let y0 = (by0 + r) * 8;
                    let y1 = (y0 + 8).min(g.h);
                    for bx in 0..g.bw {
                        let (x0, x1) = (
                            bx * 8 * setup.nci * setup.bps,
                            ((bx * 8 + 8).min(g.w)) * setup.nci * setup.bps,
                        );
                        let same = (y0..y1).all(|y| {
                            pixels[y * stride + x0..y * stride + x1] == pp[y * ps + x0..y * ps + x1]
                        });
                        if same {
                            for ch in 0..NCH {
                                let o = (bx * NCH + ch) * 64;
                                qr[o + 1..o + 64].fill(0);
                                nr[bx * NCH + ch] = (qr[o] != 0) as u64;
                            }
                            bypass[r * g.bw + bx] = 1;
                        }
                    }
                }
                pulse.advance(1);
                pulse.check().map_err(|_| Error::Cancelled)?;
            }
            Ok(StripeCoefs {
                by0,
                nby,
                bw: g.bw,
                q,
                nz,
                bypass,
                modes: Vec::new(),
                splits: Vec::new(),
            })
        },
    )
    .into_iter()
    .collect::<Result<Vec<_>, Error>>()
}

/// Applies optional lab masked AC zeroing and LF prediction to pass-1 stripes.
pub(super) fn apply_lab_post_pass1(
    #[cfg_attr(not(feature = "lab"), allow(unused_mut))] mut stripes: Vec<StripeCoefs>,
    cfg: &LossyConfig,
    setup: &FrameSetup,
) -> Vec<StripeCoefs> {
    #[cfg(feature = "lab")]
    {
        #[cfg(feature = "std")]
        block_lab::zero_masked_ac(&mut stripes);
        if cfg.lf_pred != 0 {
            lf_pred_lab(
                &mut stripes,
                &setup.g,
                &setup.steps,
                cfg.lf_pred,
                (setup.sb * (8 / setup.sb).max(1)) as usize,
            );
        }
    }
    #[cfg(not(feature = "lab"))]
    {
        let _ = (cfg, setup);
    }
    stripes
}

/// Exact blocks (`exact.rs`): blocks whose estimated lossless bits are at
/// most the policy's ratio of their run-level AC bits (within its
/// decode-cost budget) drop their AC and are coded exactly in a nested
/// lossless image. Without a qualifying block nothing changes.
pub(super) fn select_exact_blocks(
    mut stripes: Vec<StripeCoefs>,
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    cfg: &LossyConfig,
    setup: &FrameSetup,
) -> Result<(Vec<StripeCoefs>, Option<exact::Encoded>), Error> {
    let eligible = !setup.skip_on;
    let exact = match exact::policy(cfg, info, eligible) {
        Some(pol) => {
            let bits = exact::estimate_bits(&stripes, cfg.threads);
            let mask = exact::select_mask(
                pixels,
                stride,
                setup.nci * setup.bps,
                setup.g.w,
                setup.g.h,
                &bits,
                &pol,
                cfg.threads,
            );
            if mask.contains(&true) {
                exact::mark(&mut stripes, &mask);
                Some(exact::encode(
                    pixels,
                    stride,
                    setup.nci * setup.bps,
                    &setup.g,
                    lossy_group_cols(cfg, setup.g.w),
                    &mask,
                    pol.stripe_rows,
                    cfg.effort,
                    cfg.threads,
                )?)
            } else {
                None
            }
        }
        None => None,
    };
    Ok((stripes, exact))
}
