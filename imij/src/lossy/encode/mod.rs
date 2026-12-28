//! Whole-image lossy encoder pipeline: validation/setup, pass-1 color/DCT/quant,
//! exact-block selection, partition selection, AC trellis, DC/alpha nesting,
//! and V3 file assembly.

mod assemble;
mod nested;
mod pass1;
mod setup;
mod trellis_stage;

use alloc::vec::Vec;
use how_far::{Complete, PhaseSpec, ProgressExt, Pulse, Stages, Total};

use super::{
    Geom, LossyColor, LossyConfig, QParams, RowPlanes, StripeCoefs, exact, lossy_group_cols,
    partition, trellis,
};
#[cfg(feature = "lab")]
use super::{InputKind, envelope, lab_dc_step, xyb_power};
#[cfg(feature = "lab")]
use super::{NCH, coef};
#[cfg(feature = "lab")]
use crate::{Channels, SampleType};
use crate::{Error, ImageInfo, Metadata};

/// Test helper: the lossy coder without progress.
#[cfg(test)]
pub(crate) fn encode_lossy(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
) -> Result<Vec<u8>, Error> {
    encode_lossy_v4_with_progress(pixels, stride, info, meta, cfg, &how_far::NoPulse)
}

/// Emits a complete standalone V4 lossy image directly without V3 framing or
/// map re-decoding.
pub(crate) fn encode_lossy_v4_with_progress(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    encode_lossy_v4_inner(
        pixels,
        stride,
        info,
        meta,
        cfg,
        pulse,
        #[cfg(feature = "zenpsy")]
        None,
    )
}

#[cfg(feature = "zenpsy")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lossy_v4_with_patch_rdo<P: zenpsy_api::PreparePatchSession>(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    pulse: &dyn Pulse,
    prepared_ref: &zenpsy_api::PreparedReference<P>,
    patch_rdo: &super::patch_rdo::PatchRdoConfig,
) -> Result<Vec<u8>, Error> {
    let mut driver = super::patch_rdo::PreparedPatchDriver::new(prepared_ref, *patch_rdo);
    encode_lossy_v4_with_patch_driver(pixels, stride, info, meta, cfg, pulse, &mut driver)
}

#[cfg(feature = "zenpsy")]
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn encode_lossy_v4_with_patch_driver(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    pulse: &dyn Pulse,
    patch_driver: &mut dyn super::patch_rdo::PatchSessionFactory,
) -> Result<Vec<u8>, Error> {
    encode_lossy_v4_inner(pixels, stride, info, meta, cfg, pulse, Some(patch_driver))
}

#[allow(clippy::too_many_arguments)]
fn encode_lossy_v4_inner(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    pulse: &dyn Pulse,
    #[cfg(feature = "zenpsy")] patch_driver: Option<&mut dyn super::patch_rdo::PatchSessionFactory>,
) -> Result<Vec<u8>, Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    Stages::new(
        pulse,
        &[
            PhaseSpec::new("lossy payload", 1, Total::Unknown),
            PhaseSpec::new("unit index", 1, Total::Unknown),
            PhaseSpec::new("locator", 1, Total::Unknown),
            PhaseSpec::new("file checksum", 1, Total::Unknown),
        ],
    )
    .complete_with(|stages| {
        let target = assemble::AssemblyTarget::V4 { checksum: None };
        let out = stages.run(|p| {
            encode_lossy_frame_target(
                pixels,
                stride,
                info,
                meta,
                cfg,
                None,
                target,
                p,
                #[cfg(feature = "zenpsy")]
                patch_driver,
            )
        })?;
        stages.run(|p| {
            p.check().map_err(|_| Error::Cancelled)?;
            Ok(())
        })?;
        stages.run(|p| {
            p.check().map_err(|_| Error::Cancelled)?;
            Ok(())
        })?;
        if !cfg.checksum {
            stages.skip();
            pulse.check().map_err(|_| Error::Cancelled)?;
            return Ok(out);
        }
        stages.run(|p| {
            p.check().map_err(|_| Error::Cancelled)?;
            let out = crate::checksum::finish_file_with_provider_threads(
                out,
                Some(cfg.hash),
                cfg.hash_provider.as_ref().map(|p| p.as_dyn()),
                cfg.threads,
            )?;
            p.check().map_err(|_| Error::Cancelled)?;
            Ok(out)
        })
    })
}

/// Emits a nested V4 lossy frame or tile directly (no outer checksum).
pub(crate) fn encode_lossy_v4_frame(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    previous: Option<(&[u8], usize)>,
) -> Result<Vec<u8>, Error> {
    encode_lossy_v4_frame_with_progress(
        pixels,
        stride,
        info,
        meta,
        cfg,
        previous,
        &how_far::NoPulse,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lossy_v4_frame_with_progress(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    previous: Option<(&[u8], usize)>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let target = assemble::AssemblyTarget::V4 { checksum: None };
    encode_lossy_frame_target(
        pixels,
        stride,
        info,
        meta,
        cfg,
        previous,
        target,
        pulse,
        #[cfg(feature = "zenpsy")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_lossy_frame_target(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    previous: Option<(&[u8], usize)>,
    target: assemble::AssemblyTarget,
    pulse: &dyn Pulse,
    #[cfg(feature = "zenpsy")] patch_driver: Option<&mut dyn super::patch_rdo::PatchSessionFactory>,
) -> Result<Vec<u8>, Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    let (cfg, setup, previous) = setup::prepare_frame(pixels, stride, info, cfg, previous, pulse)?;
    let cfg: &LossyConfig = &cfg;
    let trellis_aq = {
        let filler = setup::RowFiller::new(pixels, stride, &setup);
        setup::prepare_lab_aq(cfg, &setup, &filler)?
    };
    Stages::new(
        pulse,
        &[
            PhaseSpec::new("transform rows", 1, Total::Unknown).units("block rows"),
            PhaseSpec::new("block refinement", 1, Total::Unknown),
            PhaseSpec::new("coefficient coding", 1, Total::Unknown).units("encoded units"),
        ],
    )
    .complete_with(|stages| {
        let stripes = stages.run(|pulse| {
            let filler = setup::RowFiller::new(pixels, stride, &setup);
            pass1::quantize_pass1_stripes(pixels, stride, previous, cfg, &setup, &filler, pulse)
        })?;
        let (stripes, exact, sb_on, open_lambda_map) = stages.run(|pulse| {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let stripes = pass1::apply_lab_post_pass1(stripes, cfg, &setup);
            let (stripes, exact) =
                pass1::select_exact_blocks(stripes, pixels, stride, info, cfg, &setup)?;
            pulse.check().map_err(|_| Error::Cancelled)?;
            let filler = setup::RowFiller::new(pixels, stride, &setup);
            let fill_row = |by: usize, planes: &mut [f32], extremes: &mut Vec<(u64, bool)>| {
                filler.fill_block_row(by, planes, extremes);
            };
            let trellis_xyb = setup.color.supports_trellis();
            let (stripes, sb_on, open_lambda_map) = partition::select_partitions(
                stripes,
                info,
                cfg,
                setup.effort,
                setup.plan,
                &setup.g,
                setup.pw,
                trellis_xyb,
                &setup.steps,
                setup.round,
                setup.skip_on,
                setup.trellis,
                &trellis_aq,
                &fill_row,
                pulse,
            )?;
            pulse.check().map_err(|_| Error::Cancelled)?;
            Ok((stripes, exact, sb_on, open_lambda_map))
        })?;
        let filler = setup::RowFiller::new(pixels, stride, &setup);
        let fill_block_row = |by: usize, planes: &mut [f32], extremes: &mut Vec<(u64, bool)>| {
            filler.fill_block_row(by, planes, extremes);
        };
        stages.run(|pulse| {
            finish_lossy_frame_target(
                info,
                meta,
                cfg,
                setup.effort,
                Some((pixels, stride)),
                Some(&fill_block_row),
                &setup.g,
                setup.sb,
                setup.color,
                setup.scale,
                setup.qp,
                setup.steps,
                setup.skip_on,
                exact,
                sb_on,
                setup.trellis,
                &trellis_aq,
                &open_lambda_map,
                setup.dc_fix.then_some(setup.white_code.is_some()),
                setup.round,
                stripes,
                target,
                pulse,
                #[cfg(feature = "zenpsy")]
                patch_driver,
            )
        })
    })
}

/// Everything after the stripes' quantized coefficients exist: the nested
/// DC image, the per-unit AC coding, the seed-table choice and the file
/// assembly. Shared by the pixel path (`encode_lossy_frame`, which passes
/// `pixels` and `rows`) and the lab coefficient path (`encode_lossy_coefs`,
/// both `None`): `rows` recomputes block-row planes for the stages that
/// still need pixels (the AC trellis, lab RDOQ), all of which a
/// coefficient-path `LossyConfig` keeps off.
#[allow(clippy::too_many_arguments)]
fn finish_lossy_frame_target(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    effort: crate::effort::Effort,
    pixels: Option<(&[u8], usize)>,
    rows: Option<RowPlanes<'_>>,
    g: &Geom,
    sb: u32,
    color: LossyColor,
    scale: [f32; 3],
    qp: QParams,
    steps: [[f32; 64]; 3],
    skip_on: bool,
    exact: Option<exact::Encoded>,
    sb_on: bool,
    trellis: Option<(trellis::LossyTrellis, bool)>,
    trellis_aq: &[f32],
    open_lambda_map: &[f32],
    rdoq_dc: Option<bool>,
    round: f32,
    stripes: Vec<StripeCoefs>,
    target: assemble::AssemblyTarget,
    pulse: &dyn Pulse,
    #[cfg(feature = "zenpsy")] patch_driver: Option<&mut dyn super::patch_rdo::PatchSessionFactory>,
) -> Result<Vec<u8>, Error> {
    #[cfg(not(feature = "zenpsy"))]
    let _ = round;
    pulse.check().map_err(|_| Error::Cancelled)?;
    #[cfg(feature = "lab")]
    crate::seeds::validate_id(cfg.seed_bank)?;
    let stop = pulse.live();
    let nested = how_far::WithStop::borrowed(&how_far::NoPulse, &stop);
    let xyb = color.supports_trellis();
    // Column groups: the DC image's groups cover the same blocks.
    let gcols = lossy_group_cols(cfg, g.w);
    let ng = if gcols == 0 { 1 } else { g.w.div_ceil(gcols) };

    pulse.check().map_err(|_| Error::Cancelled)?;
    let resolved = trellis_stage::resolve_trellis_mode(&stripes, cfg, g, xyb, trellis);

    let mut stripes = stripes;
    let plan = effort.lossy_plan(super::adaptive_mode(cfg));
    // Build the open-loop lambda map once when fixed-8x8 encodes did not build
    // it during partition selection, so both DC RDO and AC trellis share the
    // exact same multipliers as the bounded streaming path.
    let owned_open_lambda = if open_lambda_map.is_empty()
        && plan.lambda_aq_open != 0.0
        && resolved.trellis.is_some()
        && let Some(row_fn) = rows
    {
        super::adaptive_rdo::build_open_loop_lambda_map(
            row_fn,
            g.bw * 8,
            g.bw,
            g.bh,
            &steps,
            plan.lambda_aq_open,
            cfg.threads,
            pulse,
        )?
    } else {
        Vec::new()
    };
    let open_lambda_map = if open_lambda_map.is_empty() {
        owned_open_lambda.as_slice()
    } else {
        open_lambda_map
    };

    let dc_rdo_active = plan.dc_rdo && xyb && resolved.trellis.is_some() && rows.is_some();
    // Preserve pass-1 / merged DC values so closed-loop trellis feedback sees
    // the exact same pre-DC-RDO coefficients as bounded streaming (and so the
    // lab `set_trellis_huf_rate(false)` small-tier fallback can re-encode DC).
    let orig_dcs = if dc_rdo_active {
        let mut all = Vec::new();
        all.try_reserve_exact(stripes.len())
            .map_err(|_| Error::TooLarge)?;
        for sc in &stripes {
            let chunks = sc.q.as_chunks::<64>().0;
            let mut dcs = Vec::new();
            dcs.try_reserve_exact(chunks.len())
                .map_err(|_| Error::TooLarge)?;
            for b in chunks {
                dcs.push(b[0]);
            }
            all.push(dcs);
        }
        Some(all)
    } else {
        None
    };
    if dc_rdo_active && let Some(row_fn) = rows {
        let dc_rows = super::dc_stripe_rows(cfg, sb, info.width, info.height);
        super::adaptive_rdo::optimize_dc(
            &mut stripes,
            row_fn,
            g.bw * 8,
            g.bw,
            g.bh,
            dc_rows,
            gcols / 8,
            &steps,
            open_lambda_map,
            super::adaptive_rdo::DcRdoConfig::PRODUCTION,
            cfg.threads,
            pulse,
        )?;
    }

    #[cfg_attr(not(any(feature = "lab", feature = "zenpsy")), allow(unused_mut))]
    let mut dc = nested::encode_dc_image(
        &stripes,
        info,
        cfg,
        g,
        sb,
        gcols,
        skip_on,
        exact.is_some(),
        &nested,
        pulse,
    )?;
    #[cfg(feature = "zenpsy")]
    let rdo_dcs: Option<Vec<i32>> = if dc_rdo_active && patch_driver.is_some() {
        let mut all = alloc::vec![0i32; g.bw * g.bh * super::NCH];
        for sc in &stripes {
            for r in 0..sc.nby {
                for bx in 0..sc.bw {
                    let b = r * sc.bw + bx;
                    let dst_b = (sc.by0 + r) * g.bw + bx;
                    for ch in 0..super::NCH {
                        all[dst_b * super::NCH + ch] = sc.q[(b * super::NCH + ch) * 64];
                    }
                }
            }
        }
        Some(all)
    } else {
        None
    };
    if let Some(orig) = &orig_dcs {
        for (sc, dcs) in stripes.iter_mut().zip(orig.iter()) {
            for (i, (blk, &v)) in
                sc.q.as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(dcs.iter())
                    .enumerate()
            {
                blk[0] = v;
                sc.nz[i] = (sc.nz[i] & !1) | u64::from(v != 0);
            }
        }
    }
    #[cfg(feature = "lab")]
    let dc_orig_stripes =
        (dc_rdo_active && resolved.separate_tier_coefficients && !trellis::huf_rate(cfg))
            .then(|| stripes.clone());
    // Features the nested heads use (a 32-bit DC image's offset maps): the
    // file declares them (SPEC 2.8).
    let mut nested_features = crate::v1::head_features(&dc.dc_info, &dc.head);
    if let Some(e) = &dc.explicit {
        nested_features = nested_features.union(crate::v1::head_features(&dc.dc_info, &e.0));
    }

    let alpha = nested::encode_alpha_image(info, cfg, pixels, g, sb, gcols, &nested, pulse)?;
    if let Some((ai, ah, _, ae)) = &alpha {
        nested_features = nested_features.union(crate::v1::head_features(ai, ah));
        if let Some(e) = ae {
            nested_features = nested_features.union(crate::v1::head_features(ai, &e.0));
        }
    }

    pulse.check().map_err(|_| Error::Cancelled)?;

    // A small automatic-tier encode can compare two different reconstructions.
    // For a lab request with a different bank, preserve the mode the normal
    // complete-file comparison would select, including its explicit fallback.
    #[cfg(feature = "lab")]
    let reference_entropy =
        if resolved.separate_tier_coefficients && cfg.seed_bank != crate::seeds::DEFAULT_BANK {
            let mut reference = cfg.clone();
            reference.seed_bank = crate::seeds::DEFAULT_BANK;
            let file = finish_lossy_frame_target(
                info,
                meta,
                &reference,
                effort,
                pixels,
                rows,
                g,
                sb,
                color,
                scale,
                qp,
                steps,
                skip_on,
                exact.clone(),
                sb_on,
                resolved.trellis.map(|t| (t, false)),
                trellis_aq,
                open_lambda_map,
                rdoq_dc,
                round,
                stripes.clone(),
                target,
                &nested,
                #[cfg(feature = "zenpsy")]
                None,
            )?;
            Some(crate::seeds::lossy_entropy_seed(&file)?.0)
        } else {
            None
        };

    #[cfg_attr(not(feature = "zenpsy"), allow(unused_mut))]
    let (mut stripes, mut pass1) = trellis_stage::run_trellis_and_rdoq(
        stripes,
        info,
        cfg,
        effort,
        rows,
        g,
        gcols,
        ng,
        color,
        &steps,
        &resolved,
        trellis_aq,
        open_lambda_map,
        rdoq_dc,
        pulse,
    )?;
    pulse.check().map_err(|_| Error::Cancelled)?;

    #[cfg(feature = "zenpsy")]
    if let Some(driver) = patch_driver
        && let (Some((src_pixels, src_stride)), Some(row_fn)) = (pixels, rows)
    {
        let group_bw = if gcols == 0 { g.bw } else { gcols / 8 };
        // Sync DC-RDO values back into `stripes` so `PlaneReconstructor`
        // reconstructs the exact DCs stored in the nested DC image (`0.0` drift).
        if let Some(rdcs) = &rdo_dcs {
            for (ui, sc) in stripes.iter_mut().enumerate() {
                let bx0 = if ng == 1 { 0 } else { (ui % ng) * group_bw };
                for r in 0..sc.nby {
                    for bx in 0..sc.bw {
                        let b = r * sc.bw + bx;
                        let gb = (sc.by0 + r) * g.bw + bx0 + bx;
                        for ch in 0..super::NCH {
                            let bc = b * super::NCH + ch;
                            let v = rdcs[gb * super::NCH + ch];
                            sc.q[bc * 64] = v;
                            sc.nz[bc] = (sc.nz[bc] & !1) | u64::from(v != 0);
                        }
                    }
                }
            }
        }
        let entropy_for_rdo = match cfg.decode_speed {
            None => cfg.entropy,
            Some(speed) => {
                let st = resolved
                    .stats
                    .unwrap_or_else(|| super::side_stats(&stripes, g.bw, cfg.threads));
                let ratio = super::predicted_huf_ratio((g.w * g.h) as f64, &st);
                if super::huf_max_ratio(speed).is_some_and(|m| ratio <= m) {
                    super::LossyEntropy::SplitHuf
                } else {
                    super::LossyEntropy::RunLevel
                }
            }
        };
        let base_overhead_bytes = (dc.head.len()
            + dc.stripes.iter().map(Vec::len).sum::<usize>()
            + exact.as_ref().map_or(0, |e| {
                e.nested_head.len() + e.nested_stripes.iter().map(Vec::len).sum::<usize>()
            })
            + 256) as f64;
        let mut rdo_ctx = super::patch_rdo::PatchRdoCtx {
            info,
            meta,
            cfg,
            effort,
            pixels: src_pixels,
            stride: src_stride,
            rows: row_fn,
            g,
            ng,
            group_bw,
            color,
            qybr_params: qp.qybr,
            scale,
            steps: &steps,
            round,
            entropy: entropy_for_rdo,
            sb_on,
            base_overhead_bytes,
            pulse,
        };
        let outcome = driver.run(&mut rdo_ctx, &mut stripes)?;
        // Drop any unoptimized `pass1` copy so small-tier selection always codes
        // the patch-RDO-optimized `stripes`.
        pass1 = None;
        if outcome.dc_changed {
            dc = nested::encode_dc_image(
                &stripes,
                info,
                cfg,
                g,
                sb,
                gcols,
                skip_on,
                exact.is_some(),
                &nested,
                pulse,
            )?;
            nested_features = crate::v1::head_features(&dc.dc_info, &dc.head);
            if let Some(e) = &dc.explicit {
                nested_features =
                    nested_features.union(crate::v1::head_features(&dc.dc_info, &e.0));
            }
            if let Some((ai, ah, _, ae)) = &alpha {
                nested_features = nested_features.union(crate::v1::head_features(ai, ah));
                if let Some(e) = ae {
                    nested_features = nested_features.union(crate::v1::head_features(ai, &e.0));
                }
            }
        }
    }

    #[cfg(not(feature = "zenpsy"))]
    let pass1 = pass1;

    let (codings, pick, pick_explicit) = trellis_stage::select_ac_coding(
        &stripes,
        pass1.as_deref(),
        cfg,
        effort,
        g,
        &resolved,
        #[cfg(feature = "lab")]
        reference_entropy,
        pulse,
    )?;

    #[cfg(feature = "lab")]
    if let Some(orig_stripes) = dc_orig_stripes
        && codings[pick].entropy == super::LossyEntropy::SplitHuf
    {
        dc = nested::encode_dc_image(
            &orig_stripes,
            info,
            cfg,
            g,
            sb,
            gcols,
            skip_on,
            exact.is_some(),
            &nested,
            pulse,
        )?;
        nested_features = crate::v1::head_features(&dc.dc_info, &dc.head);
        if let Some(e) = &dc.explicit {
            nested_features = nested_features.union(crate::v1::head_features(&dc.dc_info, &e.0));
        }
        if let Some((ai, ah, _, ae)) = &alpha {
            nested_features = nested_features.union(crate::v1::head_features(ai, ah));
            if let Some(e) = ae {
                nested_features = nested_features.union(crate::v1::head_features(ai, &e.0));
            }
        }
    }

    let pmaps = assemble::build_partition_maps(&stripes, sb_on);
    // When small-image tier selection ran a separate split-Huffman trellis on
    // `pass1`, build its own partition maps from `pass1`'s AC support mask so
    // joint 4x4 split flags stay synchronized with the decoded AC coefficients.
    let alt_pmaps = pass1
        .as_deref()
        .map(|p| assemble::build_partition_maps(p, sb_on));
    let ctx = assemble::AssemblyCtx {
        info,
        meta,
        cfg,
        sb,
        gcols,
        ng,
        color,
        scale,
        qp,
        skip_on,
        fits16: dc.fits16,
        dc_rows: dc.dc_rows,
        exact: exact.as_ref(),
        stripes: &stripes,
        pmaps: &pmaps,
        alt_stripes: pass1.as_deref(),
        alt_pmaps: alt_pmaps.as_ref(),
        nested_features,
    };
    assemble::select_seeded_or_explicit(
        &ctx,
        &codings,
        pick,
        pick_explicit,
        &dc,
        alpha.as_ref(),
        target,
        pulse,
    )
}

/// LAB: assemble a lossy file from already-quantized coefficients — the
/// encoder's back half ([`finish_lossy_frame`]) with coefficients in place
/// of its forward DCT and quantizer output, for coefficient-import studies
/// (`imij::lab::encode_lossy_quantized`).
///
/// `q` covers the image's whole `ceil(w/8) x ceil(h/8)` block grid in
/// [`StripeCoefs`] layout: `q[(block * 3 + ch) * 64 + raster]` holds the
/// quantized coefficients with the quantized DC at index 0 (the nested DC
/// image is rebuilt from it). Each (block, channel)'s zigzag nonzero mask
/// is derived from `q` itself.
///
/// Every coefficient-reading or coefficient-modifying stage must be off or
/// it would silently not run; this is checked, not assumed: no AQ
/// (`aq_gamma`, `aq_map`, `aq_field`), subblock layouts, lab trellis
/// (`trellis` passes), RDOQ, LF prediction, exact blocks, forced
/// superblocks or a decoder-memory plan. The effort's trellis is never run
/// (it would re-decide AC); `effort` still drives the entropy-table search.
/// Color space and `qybr_params` follow the shared encoder color policy
/// (`xyb_power::resolve_encoder_color_and_transfer`).
#[cfg(feature = "lab")]
pub(crate) fn encode_lossy_coefs(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    q: &[i32],
) -> Result<Vec<u8>, Error> {
    encode_lossy_coefs_color(info, meta, cfg, q, cfg.color, cfg.color_explicit)
}

#[cfg(feature = "lab")]
pub(crate) fn encode_lossy_coefs_color(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    q: &[i32],
    req_color: LossyColor,
    color_explicit: bool,
) -> Result<Vec<u8>, Error> {
    let pinned_lab;
    let cfg = {
        let mut c = cfg.clone();
        c.lab = c.lab.pinned();
        pinned_lab = c;
        &pinned_lab
    };
    info.validate_precision()?;
    if info.sample != SampleType::U8
        || !matches!(info.channels, Channels::Rgb | Channels::Gray)
        || info.has_custom_precision()
    {
        return Err(Error::Unsupported(
            "coefficient input supports U8 RGB or Gray image infos",
        ));
    }
    let (color, qybr_params, _) = xyb_power::resolve_encoder_color_and_transfer(
        info,
        InputKind::U8,
        req_color,
        color_explicit,
        cfg.decode_speed,
        cfg.qybr_params,
    )?;
    let effort = crate::effort::Effort::new(cfg.effort)?;
    // The coefficient path has no pixels: every stage that recomputes or
    // edits coefficients must be off, or the file would not hold `q`.
    if cfg.exact_blocks.is_some_and(|k| k > 0.0)
        || cfg.decoder_memory_limit.is_some()
        || cfg.lf_pred != 0
        || cfg.rdoq_lambda != 0.0
        || cfg.trellis.is_some_and(|t| t.passes > 0)
        || cfg.lab.superblocks == Some(true)
    {
        return Err(Error::Unsupported(
            "coefficient input needs trellis, RDOQ, LF prediction, exact blocks, superblocks and decoder-memory plans off",
        ));
    }
    if info.width == 0 || info.height == 0 || info.checked_buffer_len().is_none() {
        return Err(Error::InvalidInput("coefficient image geometry"));
    }
    let count = (info.width as usize)
        .div_ceil(8)
        .checked_mul((info.height as usize).div_ceil(8))
        .and_then(|n| n.checked_mul(NCH * 64))
        .ok_or(Error::InvalidInput("coefficient grid is not representable"))?;
    if q.len() != count {
        return Err(Error::InvalidInput(
            "coefficient planes must cover the image's block grid",
        ));
    }
    if q.as_chunks::<64>()
        .0
        .iter()
        .any(|block| block[1..].iter().any(|v| v.unsigned_abs() >= 1 << 22))
    {
        return Err(Error::InvalidInput(
            "AC coefficient magnitude must be below 2^22",
        ));
    }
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
    let mut qp = QParams::from_quality(quantizer_scale, color, matrix);
    if let Some(m) = cfg.channel_mul {
        qp.mul = m;
    }
    if color == LossyColor::QYbr {
        qp.qybr = qybr_params;
    }
    for (i, v) in lab_dc_step(cfg).into_iter().enumerate() {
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
    finish_quantized_coefficients(info, meta, cfg, effort, &g, sb, color, qp, q)
}

/// Entropy/DC assembly shared by native coefficient import and the study
/// hook. It never transforms pixels or changes the supplied coefficients.
#[cfg(feature = "lab")]
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn finish_quantized_coefficients(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    effort: crate::effort::Effort,
    g: &Geom,
    sb: u32,
    color: LossyColor,
    qp: QParams,
    q: &[i32],
) -> Result<Vec<u8>, Error> {
    let steps = qp.steps();
    // The zigzag nonzero masks the entropy coders emit, from `q` (bit k:
    // zigzag coefficient k nonzero — `quant_row`'s contract).
    let nz: Vec<u64> = q
        .as_chunks::<64>()
        .0
        .iter()
        .map(|b| {
            coef::ZIGZAG
                .iter()
                .enumerate()
                .fold(0u64, |m, (k, &i)| m | u64::from(b[i as usize] != 0) << k)
        })
        .collect();
    let stripes: Vec<StripeCoefs> = (0..g.stripes())
        .map(|s| {
            let (by0, by1) = g.rows(s);
            StripeCoefs {
                by0,
                nby: by1 - by0,
                bw: g.bw,
                q: q[by0 * g.bw * NCH * 64..by1 * g.bw * NCH * 64].to_vec(),
                nz: nz[by0 * g.bw * NCH..by1 * g.bw * NCH].to_vec(),
                bypass: Vec::new(),
                modes: Vec::new(),
                splits: Vec::new(),
            }
        })
        .collect();
    finish_lossy_frame_target(
        info,
        meta,
        cfg,
        effort,
        None,
        None,
        g,
        sb,
        color,
        color.default_scales(),
        qp,
        steps,
        false,
        None,
        false,
        None,
        &[],
        &[],
        None,
        0.5,
        stripes,
        assemble::AssemblyTarget::V4 { checksum: None },
        &how_far::NoPulse,
        #[cfg(feature = "zenpsy")]
        None,
    )
}
