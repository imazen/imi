//! Frame validation, quantization/color setup, lab AQ preparation, and
//! reusable row-plane filling for the whole-image lossy encoder.

use alloc::borrow::Cow;
#[cfg(feature = "lab")]
use alloc::vec;
use alloc::vec::Vec;

use crate::effort::{Effort, LossyEffortPlan};
use crate::lossy::{
    Geom, InputKind, LossyColor, LossyConfig, QParams, adaptive_mode, block_extremes, color,
    color_index, dc_nearest, dct, dering, dering_row, enc_simd, envelope, fill_color_row,
    fill_rgb8_direct_row, fill_rgb8_lut_row, finite, precision, qybr, trellis, xyb_power,
};
#[cfg(feature = "lab")]
use crate::lossy::{NCH, lab_dc_step};
use crate::{Error, ImageInfo};

/// Validated, precomputed parameters for encoding one lossy frame.
pub(super) struct FrameSetup {
    pub effort: Effort,
    pub plan: LossyEffortPlan,
    pub trellis: Option<(trellis::LossyTrellis, bool)>,
    pub skip_on: bool,
    pub kind: InputKind,
    pub nci: usize,
    pub bps: usize,
    pub ci: [usize; 3],
    pub color: LossyColor,
    pub xyb: bool,
    pub rb: usize,
    pub sb: u32,
    pub g: Geom,
    pub pw: usize,
    pub qp: QParams,
    pub steps: [[f32; 64]; 3],
    pub inv_steps: [[f32; 64]; 3],
    pub scale: [f32; 3],
    pub cm: [[f32; 8]; 8],
    pub round: f32,
    pub dering_on: bool,
    pub dc_fix: bool,
    pub white_code: Option<[u32; 3]>,
    pub dering_cap: f32,
    pub u8_lin: [f32; 256],
    pub lut16: Vec<f32>,
    pub input_precision: Option<precision::Input>,
}

/// Validates input geometry, sample precision, and lossy config, resolving
/// `QParams`, effort plan, trellis eligibility, color transform, and LUTs.
pub(super) fn prepare_frame<'a>(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    cfg: &'a LossyConfig,
    previous: Option<(&'a [u8], usize)>,
    pulse: &dyn how_far::Pulse,
) -> Result<(Cow<'a, LossyConfig>, FrameSetup, Option<(&'a [u8], usize)>), Error> {
    if info.channels.is_native_model() {
        return Err(Error::Unsupported("pixel model requires lossless coding"));
    }
    // LAB: this encode's switches, fixed now for every thread it uses.
    #[cfg(feature = "lab")]
    let cfg: Cow<'a, LossyConfig> = {
        let mut c = cfg.clone();
        c.lab = c.lab.pinned();
        Cow::Owned(c)
    };
    #[cfg(not(feature = "lab"))]
    let cfg: Cow<'a, LossyConfig> = Cow::Borrowed(cfg);

    #[cfg(feature = "lab")]
    crate::seeds::validate_id(cfg.seed_bank)?;
    info.validate_precision()?;
    let effort = Effort::new(cfg.effort)?;
    let cfg: Cow<'a, LossyConfig> = if cfg.decoder_memory_limit.is_some() {
        Cow::Owned(crate::decoder_memory::plan_lossy(info, &cfg)?.0)
    } else {
        cfg
    };

    if !cfg.quality.is_finite() || !cfg.round.is_finite() {
        return Err(Error::InvalidInput("invalid lossy numeric parameter"));
    }

    #[cfg(feature = "lab")]
    validate_lab_settings(info, &cfg, previous)?;

    // Centralized lossy effort policy (effort.rs).
    let plan = effort.lossy_plan(adaptive_mode(&cfg));
    // The AC trellis: (settings, set by the lab override). The effort's
    // trellis is narrowed to run-level XYB coding after pass 1. Lab RDOQ /
    // LF prediction modes encode without it.
    let trellis = {
        #[cfg(feature = "lab")]
        let set = match cfg.trellis {
            // min_quality is compared with the resolved quantizer scale below
            // (a quality target leaves `cfg.quality` as it was).
            Some(t) => (t.passes > 0).then_some((t, true)),
            None => trellis::for_effort_plan(plan).map(|t| (t, false)),
        };
        #[cfg(not(feature = "lab"))]
        let set = trellis::for_effort_plan(plan).map(|t| (t, false));
        #[cfg(feature = "lab")]
        let set = set.filter(|_| cfg.rdoq_lambda == 0.0 && cfg.lf_pred == 0);
        set
    };
    if cfg.small_transforms
        && (cfg.decode_speed != Some(crate::DecodeSpeed::Compact)
            || previous.is_some()
            || cfg.effort >= 9.0
            || trellis.is_some())
    {
        return Err(Error::Unsupported(
            "small transforms require Compact stills with effort below 9 and no trellis",
        ));
    }
    #[cfg(feature = "lab")]
    if cfg.small_transforms && (cfg.rdoq_lambda != 0.0 || cfg.lf_pred != 0) {
        return Err(Error::Unsupported(
            "production small transforms exclude lab RDOQ and LF prediction",
        ));
    }

    let skip_on = previous.is_some();
    let kind = InputKind::of(info).ok_or(Error::Unsupported(
        "lossy mode supports u8, u16, u32, f16 or f32 samples",
    ))?;
    if kind == InputKind::U32 && !cfg!(feature = "extended") {
        return Err(Error::Unsupported("32-bit samples (extended tier)"));
    }
    let nci = info.channels.count();
    let bps = info.sample.bytes();
    let ci = color_index(info.channels);

    let (color, qybr_params, xfer16) = xyb_power::resolve_encoder_color_and_transfer(
        info,
        kind,
        cfg.color,
        cfg.color_explicit,
        cfg.decode_speed,
        cfg.qybr_params,
    )?;
    if info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("empty image"));
    }
    let extent = info
        .checked_stride_len(stride)
        .ok_or(Error::InvalidInput("invalid image layout"))?;
    if pixels.len() < extent {
        return Err(Error::InvalidInput("pixel buffer too small"));
    }
    precision::validate_pixels(info, pixels, stride)?;
    let custom_color = precision::custom_color(info);
    // Code value -> linear light for full-precision 16-bit XYB.
    let lut16: Vec<f32> = if kind == InputKind::U16 && !custom_color {
        xyb_power::build_u16_lut(xfer16, || pulse.check().map_err(|_| Error::Cancelled))?
    } else {
        Vec::new()
    };
    let input_precision = if custom_color || kind == InputKind::U32 {
        Some(precision::Input::new_checked(info, color, || {
            pulse.check().map_err(|_| Error::Cancelled)
        })?)
    } else {
        None
    };

    let rb = info.row_bytes();
    let sb = cfg.stripe_rows_for(info.width);
    let g = Geom::new(info.width, info.height, sb);

    let quantizer_scale = cfg.scale_for(color, info.width, info.height);
    if !quantizer_scale.is_finite() {
        return Err(Error::InvalidInput("invalid lossy numeric parameter"));
    }
    let matrix = match cfg.matrix {
        m @ 0..=envelope::MAX_MATRIX => m,
        _ => {
            let preferred = color.preferred_encoder_matrix();
            if QParams::from_quality(quantizer_scale, color, preferred).valid() {
                preferred
            } else {
                0
            }
        }
    };
    // Both effort-selected and explicit lab trellis gates use the resolved scale.
    let trellis = trellis.filter(|(t, _)| quantizer_scale >= t.min_quality);
    let mut qp = QParams::from_quality(quantizer_scale, color, matrix);
    qp.qybr = qybr_params;
    if let Some(m) = cfg.channel_mul {
        qp.mul = m;
    }
    #[cfg(feature = "lab")]
    for (i, v) in lab_dc_step(&cfg).into_iter().enumerate() {
        if v != 0 {
            for c in if i == 0 { 0..1 } else { 1..3 } {
                qp.dc[c] = v;
            }
        }
    }
    qp.apply_ac_scale(cfg.ac_scale)?;
    if !qp.valid() {
        return Err(Error::InvalidInput("invalid quantization parameters"));
    }
    let steps = qp.steps();
    let scale = envelope::defaults(color, kind);
    let cm = dct::dct_matrix();
    let base_round = cfg.round.clamp(0.0, 0.5);
    let round = if cfg.freq_zero_bias {
        -base_round.max(0.40)
    } else {
        base_round
    };
    let inv_steps: [[f32; 64]; 3] = steps.map(|st| st.map(|v| 1.0 / v));
    let xyb = color.uses_linear_light();
    let u8_lin: [f32; 256] = if xyb && kind == InputKind::U8 {
        if let Some(t) = xfer16 {
            core::array::from_fn(|i| t.decode(i as f64 / 255.0) as f32)
        } else {
            core::array::from_fn(|i| color::SRGB8_TO_LINEAR[i] as f32)
        }
    } else {
        core::array::from_fn(|i| color::SRGB8_TO_LINEAR[i] as f32)
    };
    let pw = g.bw * 8;

    // Overshoot deringing on the luma plane (dering.rs): integer outputs
    // only (the decoder clamps them). `dering_white` holds each color
    // channel's maximum code; the cap is mozjpeg's: twice the DC step.
    let dering_on = dering::enabled(&cfg);
    let dc_fix = dc_nearest(&cfg);
    // Maximum code per color channel, for integer inputs (the decoder
    // clamps those): white and black blocks for deringing and DC rounding.
    let white_code: Option<[u32; 3]> =
        (matches!(kind, InputKind::U8 | InputKind::U16) && (dering_on || dc_fix)).then(|| {
            core::array::from_fn(|c| crate::mask_of(info.channel_bits(ci[c]).unwrap() as u32))
        });
    let dering_cap = 2.0 * steps[0][0];

    let setup = FrameSetup {
        effort,
        plan,
        trellis,
        skip_on,
        kind,
        nci,
        bps,
        ci,
        color,
        xyb,
        rb,
        sb,
        g,
        pw,
        qp,
        steps,
        inv_steps,
        scale,
        cm,
        round,
        dering_on,
        dc_fix,
        white_code,
        dering_cap,
        u8_lin,
        lut16,
        input_precision,
    };
    Ok((cfg, setup, previous))
}

#[cfg(feature = "lab")]
fn validate_lab_settings(
    info: &ImageInfo,
    cfg: &LossyConfig,
    previous: Option<(&[u8], usize)>,
) -> Result<(), Error> {
    if !cfg.rdoq_lambda.is_finite() || !(0.0..=4.0).contains(&cfg.rdoq_lambda) {
        return Err(Error::InvalidInput("invalid lab RDOQ lambda"));
    }
    if cfg.rdoq_policy > 4 {
        return Err(Error::InvalidInput("invalid lab RDOQ policy"));
    }
    if cfg.rdoq_policy != 0
        && cfg.rdoq_lambda != 0.0
        && (info.channels != crate::Channels::Rgb
            || info.cicp != crate::Cicp::SRGB
            || cfg.color != LossyColor::Xyb)
    {
        return Err(Error::Unsupported(
            "bounded lab RDOQ requires sRGB RGB8 XYB",
        ));
    }
    if cfg.rdoq_lambda != 0.0
        && (cfg.entropy != crate::lossy::LossyEntropy::RunLevel
            || cfg.decode_speed.is_some()
            || cfg.lf_pred != 0
            || previous.is_some()
            || info.sample != crate::SampleType::U8
            || info.has_custom_precision())
    {
        return Err(Error::Unsupported(
            "lab RDOQ requires run-level U8 stills without tiers or LF prediction",
        ));
    }
    if let Some(t) = &cfg.trellis
        && !t.valid()
    {
        return Err(Error::InvalidInput("invalid lab trellis settings"));
    }
    Ok(())
}

/// Reusable color-plane builder for block rows, shared across pass 1,
/// partition selection, trellis recomputation, and lab AQ fields.
pub(super) struct RowFiller<'a> {
    pixels: &'a [u8],
    stride: usize,
    setup: &'a FrameSetup,
}

impl<'a> RowFiller<'a> {
    pub(super) fn new(pixels: &'a [u8], stride: usize, setup: &'a FrameSetup) -> Self {
        Self {
            pixels,
            stride,
            setup,
        }
    }

    /// Planar color for the 8 pixel rows of block row `by` (linear light for
    /// XYB, code values for YCoCg; rows past the bottom repeat the last one),
    /// color converted, with overshoot deringing on the luma plane;
    /// `extremes` gets the row's white/black blocks (integer inputs).
    pub(super) fn fill_block_row(
        &self,
        by: usize,
        planes: &mut [f32],
        extremes: &mut Vec<(u64, bool)>,
    ) {
        let s = self.setup;
        for y in 0..8 {
            let sy = (by * 8 + y).min(s.g.h - 1);
            let row = &self.pixels[sy * self.stride..][..s.rb];
            match s.kind {
                InputKind::U8 if s.input_precision.is_some() => {
                    let input = s.input_precision.as_ref().unwrap();
                    fill_color_row::<1>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |c, b| {
                        input.read(c, b[0] as u32)
                    });
                }
                InputKind::U16 if s.input_precision.is_some() => {
                    let input = s.input_precision.as_ref().unwrap();
                    fill_color_row::<2>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |c, b| {
                        input.read(c, u16::from_ne_bytes(*b) as u32)
                    });
                }
                InputKind::U8 if s.xyb && s.ci == [0, 1, 2] && matches!(s.nci, 3 | 4) => {
                    fill_rgb8_lut_row(row, planes, s.pw, y, s.g.w, s.nci, &s.u8_lin)
                }
                InputKind::U8 if s.xyb => {
                    fill_color_row::<1>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        s.u8_lin[b[0] as usize]
                    })
                }
                InputKind::U8 if s.ci == [0, 1, 2] && matches!(s.nci, 3 | 4) => {
                    fill_rgb8_direct_row(row, planes, s.pw, y, s.g.w, s.nci)
                }
                InputKind::U8 => {
                    fill_color_row::<1>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        b[0] as f32
                    })
                }
                InputKind::U16 if !s.lut16.is_empty() => {
                    fill_color_row::<2>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        s.lut16[u16::from_ne_bytes(*b) as usize]
                    })
                }
                InputKind::U16 => {
                    fill_color_row::<2>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        u16::from_ne_bytes(*b) as f32
                    })
                }
                InputKind::U32 => {
                    let input = s.input_precision.as_ref().unwrap();
                    fill_color_row::<4>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |c, b| {
                        input.read(c, u32::from_ne_bytes(*b))
                    })
                }
                InputKind::F16 => {
                    fill_color_row::<2>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        finite(f32::from_bits(crate::mapping::f16_to_f32_bits(
                            u16::from_ne_bytes(*b),
                        )))
                    })
                }
                InputKind::F32 => {
                    fill_color_row::<4>(row, planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                        finite(f32::from_ne_bytes(*b))
                    })
                }
            }
        }
        let (p0, rest) = planes.split_at_mut(8 * s.pw);
        let (p1, p2) = rest.split_at_mut(8 * s.pw);
        if s.color == LossyColor::QYbr {
            let full = if s.kind == InputKind::U16 {
                65535.0
            } else {
                255.0
            };
            qybr::forward_rows(s.qp.qybr, full, s.scale, p0, p1, p2);
        } else {
            enc_simd::color_rows(
                s.scale,
                &color::OPSIN_F32,
                color::OPSIN_BIAS,
                color::CBRT_BIAS,
                p0,
                p1,
                p2,
            );
        }
        if let Some(white_code) = s.white_code {
            block_extremes(
                &s.g,
                self.pixels,
                self.stride,
                by * 8,
                s.nci,
                s.ci,
                s.kind,
                &white_code,
                extremes,
            );
            if s.dering_on {
                dering_row(p0, s.pw, extremes, s.dering_cap);
            }
        }
    }

    /// LAB: luma plane for block row `by` (U8 input), for jpegli's AQ field
    /// and trellis AQ coupling.
    #[cfg(feature = "lab")]
    pub(super) fn fill_luma_row(&self, by: usize, out: &mut [f32]) {
        let s = self.setup;
        let mut planes = vec![0.0f32; NCH * 8 * s.pw];
        for y in 0..8 {
            let row = &self.pixels[(by * 8 + y).min(s.g.h - 1) * self.stride..][..s.rb];
            if s.xyb {
                fill_color_row::<1>(row, &mut planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                    s.u8_lin[b[0] as usize]
                });
            } else {
                fill_color_row::<1>(row, &mut planes, s.pw, y, s.g.w, s.nci, s.ci, |_, b| {
                    b[0] as f32
                });
            }
        }
        let (p0, rest) = planes.split_at_mut(8 * s.pw);
        let (p1, p2) = rest.split_at_mut(8 * s.pw);
        if s.color == LossyColor::QYbr {
            qybr::forward_rows(s.qp.qybr, 255.0, s.scale, p0, p1, p2);
        } else {
            enc_simd::color_rows(
                s.scale,
                &color::OPSIN_F32,
                color::OPSIN_BIAS,
                color::CBRT_BIAS,
                p0,
                p1,
                p2,
            );
        }
        out.copy_from_slice(&planes[..8 * s.pw]);
    }
}

/// Computes optional lab trellis AQ coupling strengths.
pub(super) fn prepare_lab_aq(
    cfg: &LossyConfig,
    setup: &FrameSetup,
    filler: &RowFiller<'_>,
) -> Result<Vec<f32>, Error> {
    #[cfg(feature = "lab")]
    {
        let coupling = matches!(&setup.trellis, Some((t, _)) if t.aq_coupling != 0.0);
        if coupling && (setup.kind != InputKind::U8 || setup.input_precision.is_some()) {
            return Err(Error::Unsupported("lab trellis AQ coupling needs U8 input"));
        }
        let trellis_aq = if coupling {
            trellis::aq_strengths(
                setup.g.bw,
                setup.g.bh,
                setup.xyb,
                setup.steps[0][1],
                cfg.threads,
                |by, out| filler.fill_luma_row(by, out),
            )
        } else {
            Vec::new()
        };
        Ok(trellis_aq)
    }
    #[cfg(not(feature = "lab"))]
    {
        let _ = (cfg, setup, filler);
        Ok(Vec::new())
    }
}
