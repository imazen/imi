//! Unified Tier-1 V4 lossless candidate planner and selector.
//!
//! A mixed file prefixes baseline groups with zero. Every Zstd packet
//! already includes its selector, even when the file uses only Zstd.

use alloc::{vec, vec::Vec};
use how_far::Pulse;

use super::adaptive::cres::{self, CresConfig};
use super::adaptive::{
    self, TABLE_FLAG_ALLOW_CONST_SLOT, TABLE_FLAG_PER_SLOT_SELECT, nctx, nsum, write_model_select,
};
use super::baseline_packet;
use super::zstd_filter::{self, BaselineGroups, MAX_SHARED_BLOB_BYTES, ZstdFilterProfile};
use crate::adapt_color::DECOR_ADAPT_PIX;
use crate::rans::NL;
use crate::v1::{
    EncodeConfig, H_ADAPTIVE_MODELS, H_PALETTE, H_RECORDS, H_ZSTD_DICT, H_ZSTD_GROUPS, PAL_STRIPE,
};
use crate::{
    Channels, DecodeSpeed, DecoderMemoryLimit, Error, HashAlgorithm, ImageInfo, ImageRef, Metadata,
    SampleType, put_varint,
};

/// Adaptive rANS candidate family selected for a Tier-1 decode-speed tier.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RansPlan {
    Cres(CresConfig),
    Nctx { adaptive_color: bool },
}

fn check_cancel(pulse: &dyn Pulse) -> Result<(), Error> {
    pulse.check().map_err(|_| Error::Cancelled)
}

/// Conservative decoder working bytes for a candidate Tier-1 combination under
/// `limit.threads` workers.
#[allow(clippy::too_many_arguments)]
fn candidate_decoder_bytes(
    info: &ImageInfo,
    cfg: &EncodeConfig,
    rows: usize,
    columns: usize,
    has_base: bool,
    rans_cfg: Option<RansPlan>,
    has_zstd: bool,
    has_dict: bool,
    threads: usize,
) -> Option<u128> {
    let w = u128::from(info.width);
    let h = u128::from(info.height);
    let gw = if columns == 0 {
        w
    } else {
        (columns as u128).min(w)
    };
    let gh = (rows as u128).max(1).min(h);
    let units = h.div_ceil(gh) * w.div_ceil(gw);
    let workers = (threads.max(1) as u128).min(units);
    let bpp = info.bytes_per_pixel() as u128;

    let mut shared = 32 * units;
    let mut worker_state = 0u128;
    if has_base {
        let base_est = crate::decoder_memory::lossless_bytes_for(info, cfg, threads);
        shared = shared.checked_add(base_est)?;
    }
    match rans_cfg {
        Some(RansPlan::Cres(rcfg)) => {
            let model = cres::model_bytes(
                u128::from(rcfg.nctx),
                u128::from(rcfg.buckets),
                info.channels.count() as u128,
            );
            let (r_state, _) = cres::execution_cost(gw, gh, bpp).ok()?;
            shared = shared.checked_add(model)?;
            worker_state = worker_state.checked_add(r_state)?;
        }
        Some(RansPlan::Nctx { .. }) => {
            let (n_state, _) =
                nctx::execution_cost(gw, gh, info.channels.count(), info.sample.bytes()).ok()?;
            worker_state = worker_state.checked_add(n_state)?;
        }
        None => {}
    }
    if has_zstd {
        if has_dict {
            shared = shared.checked_add(MAX_SHARED_BLOB_BYTES as u128 + 128)?;
        }
        if zstd_filter::group_fits(gw as usize, gh as usize, info.bytes_per_pixel()) {
            let (z_state, _) = zstd_filter::execution_cost(gw, gh, bpp).ok()?;
            worker_state = worker_state.checked_add(z_state)?;
        }
    }
    let scheduling = if has_base {
        0
    } else {
        64 * h * w.div_ceil(gw) + 512 * units
    };
    shared.checked_add(workers.checked_mul(worker_state)?.checked_add(scheduling)?)
}

#[allow(clippy::too_many_arguments)]
fn fits_budget(
    limit: Option<DecoderMemoryLimit>,
    info: &ImageInfo,
    cfg: &EncodeConfig,
    rows: usize,
    columns: usize,
    has_base: bool,
    rans_cfg: Option<RansPlan>,
    has_zstd: bool,
    has_dict: bool,
) -> bool {
    let Some(limit) = limit else {
        return true;
    };
    candidate_decoder_bytes(
        info,
        cfg,
        rows,
        columns,
        has_base,
        rans_cfg,
        has_zstd,
        has_dict,
        limit.threads,
    )
    .is_some_and(|bytes| bytes <= u128::from(limit.max_bytes))
}

/// Lower `EncodeConfig` (`effort` + `decode_speed` + `allow_*` + eligibility guards)
/// into concrete Tier-1 parameters. Returns `(None, None, false)` when pure
/// Baseline V4 should run with zero Tier-1 overhead.
pub(crate) fn plan(
    info: &ImageInfo,
    cfg: &EncodeConfig,
    lanes: usize,
    columns: usize,
) -> (
    Option<RansPlan>,
    Option<(ZstdFilterProfile, i32, bool)>,
    bool,
) {
    if !cfg.allow_rans_v2 && !cfg.allow_zstd_groups {
        return (None, None, false);
    }
    if cfg.max_error != [0; 4] {
        return (None, None, false);
    }
    #[cfg(feature = "lab")]
    if cfg.seed_bank != 0 || cfg.guide.is_some() {
        return (None, None, false);
    }
    let effort = cfg.effort;
    let tier = match cfg.decode_speed {
        Some(speed) => speed,
        None => {
            if effort < 2.0 {
                DecodeSpeed::Fastest
            } else if effort < 5.0 {
                DecodeSpeed::Fast
            } else if effort < 8.5 {
                DecodeSpeed::Balanced
            } else {
                DecodeSpeed::Compact
            }
        }
    };

    let is_16bit = matches!(info.sample, SampleType::U16 | SampleType::F16);
    let (raw_rans, raw_zstd) = match tier {
        DecodeSpeed::Fastest => {
            let lvl = if effort < 0.5 {
                1
            } else if effort < 1.5 {
                2
            } else {
                3
            };
            (None, Some((ZstdFilterProfile::FastSimd, lvl, false)))
        }
        DecodeSpeed::Fast => {
            let lvl = if effort < 3.0 {
                4
            } else if effort < 4.0 {
                5
            } else {
                6
            };
            (
                Some(RansPlan::Nctx {
                    adaptive_color: false,
                }),
                Some((ZstdFilterProfile::FastSimd, lvl, false)),
            )
        }
        DecodeSpeed::Balanced => {
            let lvl = if effort < 6.0 {
                12
            } else if effort < 7.0 {
                13
            } else if effort < 8.0 {
                14
            } else {
                15
            };
            (
                Some(RansPlan::Nctx {
                    adaptive_color: true,
                }),
                Some((ZstdFilterProfile::Full, lvl, true)),
            )
        }
        DecodeSpeed::Compact => {
            let lvl = if effort < 9.0 {
                16
            } else if effort < 9.5 {
                17
            } else if effort < 10.0 {
                18
            } else {
                19
            };
            (
                Some(RansPlan::Cres(if is_16bit {
                    CresConfig::compact_u16()
                } else {
                    CresConfig::max_ratio_for(info.channels)
                })),
                Some((ZstdFilterProfile::Full, lvl, true)),
            )
        }
    };

    let rans_eligible = cfg.allow_rans_v2
        && matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::F16
        )
        && matches!(
            info.channels,
            Channels::Gray | Channels::Rgb | Channels::Rgba
        )
        && lanes == NL
        && columns == 0;
    let zstd_eligible =
        cfg.allow_zstd_groups && zstd_filter::supports_filter_format(info.channels, info.sample);

    let rans_cfg = if rans_eligible { raw_rans } else { None };
    let zstd_cfg = if zstd_eligible { raw_zstd } else { None };
    let allow_coarse = (zstd_cfg.is_some() || matches!(rans_cfg, Some(RansPlan::Nctx { .. })))
        && cfg.stripe_rows.is_none()
        && cfg.column_groups.is_none();
    (rans_cfg, zstd_cfg, allow_coarse)
}

/// Resolve `(zstd_level, allow_dict)` for `LosslessTuning::raw_bytes_only`
/// direct-Zstd encoding from `EncodeConfig` effort & decode speed.
pub(crate) fn raw_bytes_zstd_params(cfg: &EncodeConfig) -> (i32, bool) {
    let effort = cfg.effort;
    let tier = cfg.decode_speed.unwrap_or(if effort < 2.0 {
        DecodeSpeed::Fastest
    } else if effort < 5.0 {
        DecodeSpeed::Fast
    } else if effort < 8.5 {
        DecodeSpeed::Balanced
    } else {
        DecodeSpeed::Compact
    });
    match tier {
        DecodeSpeed::Fastest => {
            let lvl = if effort < 0.5 {
                1
            } else if effort < 1.5 {
                2
            } else {
                3
            };
            (lvl, true)
        }
        DecodeSpeed::Fast => {
            let lvl = if effort < 3.0 {
                3
            } else if effort < 4.0 {
                5
            } else {
                6
            };
            (lvl, true)
        }
        DecodeSpeed::Balanced => {
            let lvl = if effort < 6.0 {
                12
            } else if effort < 7.0 {
                13
            } else if effort < 8.0 {
                14
            } else {
                15
            };
            (lvl, true)
        }
        DecodeSpeed::Compact => {
            let lvl = if effort < 9.0 {
                16
            } else if effort < 9.5 {
                17
            } else if effort < 10.0 {
                18
            } else {
                19
            };
            (lvl, true)
        }
    }
}

/// Select the smallest compliant V4 lossless file across Baseline V4 and
/// configured Tier-1 coders (`AdaptiveModels`, `ZstdFilter`, `H_ZSTD_DICT`,
/// coarse Zstd), reusing the already-computed `baseline` groups.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_for_config(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    baseline: &BaselineGroups,
    reference: Option<(&[u8], usize)>,
    probe_mode: super::inter_delta::InterProbeMode,
    previews: &[Vec<u8>],
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (mut rans_cfg, mut zstd_cfg, mut allow_coarse) =
        plan(image.info, cfg, baseline.lanes, baseline.columns);
    if reference.is_some() {
        // ClusteredRes stays intra-only; Zstd groups are admitted on inter.
        rans_cfg = None;
    }
    let limit = cfg.decoder_memory_limit;
    if let Some(rcfg) = rans_cfg
        && !fits_budget(
            limit,
            image.info,
            cfg,
            baseline.rows,
            baseline.columns,
            false,
            Some(rcfg),
            false,
            false,
        )
    {
        rans_cfg = None;
    }
    if let Some((profile, level, allow_dict)) = zstd_cfg {
        let plain_fits = fits_budget(
            limit,
            image.info,
            cfg,
            baseline.rows,
            baseline.columns,
            false,
            None,
            true,
            false,
        );
        if !plain_fits {
            zstd_cfg = None;
            allow_coarse = false;
        } else if allow_dict
            && !fits_budget(
                limit,
                image.info,
                cfg,
                baseline.rows,
                baseline.columns,
                false,
                None,
                true,
                true,
            )
        {
            zstd_cfg = Some((profile, level, false));
        }
    }
    if rans_cfg.is_none() && zstd_cfg.is_none() {
        return baseline.emit(image.info, meta, previews, None, pulse);
    }
    select_from_baseline(
        image,
        meta,
        baseline,
        reference,
        probe_mode,
        rans_cfg,
        zstd_cfg,
        allow_coarse,
        cfg.threads.max(1),
        Some(cfg),
        previews,
        None,
        pulse,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_from_baseline(
    image: ImageRef<'_>,
    meta: &Metadata,
    baseline: &BaselineGroups,
    reference: Option<(&[u8], usize)>,
    probe_mode: super::inter_delta::InterProbeMode,
    rans_cfg: Option<RansPlan>,
    zstd_cfg: Option<(ZstdFilterProfile, i32, bool)>,
    allow_coarse: bool,
    threads: usize,
    budget_cfg: Option<&EncodeConfig>,
    previews: &[Vec<u8>],
    checksum: Option<HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let rans_cfg = if reference.is_some() { None } else { rans_cfg };
    check_cancel(pulse)?;
    let info = image.info;
    let bpp = info.bytes_per_pixel();
    let baseline_v4 = baseline.emit(info, meta, previews, checksum, pulse)?;
    if rans_cfg.is_none() && zstd_cfg.is_none() {
        return Ok(baseline_v4);
    }
    let limit = budget_cfg.and_then(|c| c.decoder_memory_limit);
    let check_budget = |rows: usize,
                        cols: usize,
                        has_base: bool,
                        rc: Option<RansPlan>,
                        has_z: bool,
                        dict: bool|
     -> bool {
        let Some(cfg) = budget_cfg else {
            return true;
        };
        fits_budget(limit, info, cfg, rows, cols, has_base, rc, has_z, dict)
    };

    let base_present = baseline.present;
    let head_tail = &baseline.head[baseline.body_start..];
    let imi_units = &baseline.units;
    let hs = baseline.rows;
    let gcols = baseline.columns;
    let total_groups = imi_units.len();

    let base_u8 = adaptive::extract_baseline_u8_head(info, &baseline.head);
    let const_alpha = adaptive::extract_const_alpha(info, &baseline.head);

    let cres_parts = match rans_cfg {
        Some(RansPlan::Cres(rcfg)) => {
            let enc = cres::encode_parts_rects(
                image,
                rcfg,
                &baseline.rects,
                const_alpha,
                threads,
                pulse,
            )?;
            Some((rcfg, enc))
        }
        _ => None,
    };

    let nctx_parts = match rans_cfg {
        Some(RansPlan::Nctx { adaptive_color }) => {
            let units: Option<Vec<Vec<u8>>> = if baseline.rects.iter().all(|&(_, _, w, h)| {
                nctx::execution_cost(
                    w as u128,
                    h as u128,
                    info.channels.count(),
                    info.sample.bytes(),
                )
                .is_ok()
            }) {
                Some(
                    crate::par::par_map(baseline.rects.clone(), threads, |_, (x, y, w, h)| {
                        check_cancel(pulse)?;
                        nctx::encode_group_with_const_slot(
                            &image.pixels[y * image.stride + x * bpp..],
                            image.stride,
                            (w, h),
                            info.channels,
                            info.sample,
                            adaptive_color,
                            true,
                            const_alpha,
                            pulse,
                        )
                    })
                    .into_iter()
                    .collect::<Result<Vec<_>, Error>>()?,
                )
            } else {
                None
            };
            units.map(|u| (adaptive_color, u))
        }
        _ => None,
    };

    let zstd_opts = match zstd_cfg {
        Some((filter, level, _)) => Some(
            crate::par::par_map(baseline.rects.clone(), threads, |id, (x, y, w, h)| {
                check_cancel(pulse)?;
                if !zstd_filter::group_fits(w, h, bpp) {
                    return Ok(None);
                }
                let mut rival = imi_units[id].len();
                if let Some((_, ref cres_enc)) = cres_parts {
                    rival = rival.min(cres_enc.pure_unit_len(id));
                }
                if let Some((_, ref nctx_units)) = nctx_parts {
                    rival = rival.min(nctx_units[id].len());
                }
                let prev = reference.map(|(p, ps)| (&p[y * ps + x * bpp..], ps));
                zstd_filter::select_group_candidate_rect_with_rival(
                    &image.pixels[y * image.stride + x * bpp..],
                    image.stride,
                    prev,
                    probe_mode,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    filter,
                    level,
                    Some(rival),
                    pulse,
                )
                .map(Some)
            })
            .into_iter()
            .collect::<Result<Vec<_>, Error>>()?,
        ),
        None => None,
    };

    let gain_permille = match rans_cfg {
        Some(RansPlan::Cres(c)) => c.rans_gain_permille,
        _ => 0,
    };
    let gain_scale = 1000u128 - u128::from(gain_permille);

    let maybe_attach_dict = |units: &mut [Vec<u8>],
                             ids: &[usize],
                             has_base: bool,
                             rc: Option<RansPlan>|
     -> Result<Option<Vec<u8>>, Error> {
        let Some((_, level, allow_dict)) = zstd_cfg else {
            return Ok(None);
        };
        if !allow_dict || ids.is_empty() || !check_budget(hs, gcols, has_base, rc, true, true) {
            return Ok(None);
        }
        let zopts = zstd_opts.as_ref().unwrap();
        let candidates: Vec<_> = ids
            .iter()
            .map(|&id| (id, &zopts[id].as_ref().unwrap().0))
            .collect();
        zstd_filter::attach_dictionary(units, &candidates, level, threads, pulse)
    };

    let mut best: Option<Vec<u8>> = None;
    let mut best_has_rans = false;
    let mut zstd_wins_best = 0usize;

    // 1. Unified Adaptive rANS (`P_NSUM_STD` + `P_CRES_*` in ONE AdaptiveModelTable,
    //    plus optional `H_ZSTD_GROUPS` method 2).
    let mut rans_wins = 0usize;
    if let Some((rcfg, ref cres_enc)) = cres_parts {
        const PICK_NSUM: u8 = 0;
        const PICK_CRES: u8 = 1;
        const PICK_ZSTD: u8 = 2;

        let mut imi_w = 0usize;
        let mut z_indices = Vec::new();
        let mut choice = vec![PICK_NSUM; total_groups];
        for id in 0..total_groups {
            check_cancel(pulse)?;
            let imi_len = imi_units[id].len();
            let rans_len = cres_enc.pure_unit_len(id);
            let zstd_len = zstd_opts
                .as_ref()
                .and_then(|opts| opts[id].as_ref())
                .map_or(usize::MAX, |(_, u)| u.len());
            let rans_beats_imi =
                rans_len < imi_len && (rans_len as u128) * 1000 <= (imi_len as u128) * gain_scale;
            if zstd_len <= rans_len + 1 && zstd_len <= imi_len + 1 {
                choice[id] = PICK_ZSTD;
                z_indices.push(id);
            } else if rans_beats_imi {
                choice[id] = PICK_CRES;
                rans_wins += 1;
            } else {
                choice[id] = PICK_NSUM;
                imi_w += 1;
            }
        }
        let z_w = z_indices.len();
        if imi_w > 0
            && rans_wins > 0
            && check_budget(hs, gcols, true, Some(RansPlan::Cres(rcfg)), z_w > 0, false)
            && let Some(ref bu8) = base_u8
        {
            let mut need_nsum = false;
            let mut need_pal = false;
            let mut need_records = false;
            let mut all_valid_base = true;
            for id in 0..total_groups {
                if choice[id] != PICK_NSUM {
                    continue;
                }
                match imi_units[id].first().copied() {
                    Some(d) if d <= DECOR_ADAPT_PIX => need_nsum = true,
                    Some(PAL_STRIPE) => need_pal = true,
                    Some(
                        crate::template::SHARED_DENSE
                        | crate::template::STRIPE
                        | crate::template::SHARED,
                    ) => need_records = true,
                    _ => {
                        all_valid_base = false;
                        break;
                    }
                }
            }
            if all_valid_base
                && (!need_pal || bu8.pal_model_bytes.is_some())
                && (!need_records || bu8.records_bytes.is_some())
            {
                let nb = cres_enc.bucket_count();
                let (model_count, per_slot, cres_offset) = if need_nsum {
                    (1 + nb, true, 1u8)
                } else {
                    (nb, nb > 1, 0u8)
                };
                let mut table_body = Vec::with_capacity(2048);
                table_body.push(if per_slot {
                    TABLE_FLAG_PER_SLOT_SELECT
                } else {
                    0
                });
                table_body.push(model_count as u8);
                let nsum_ok = !need_nsum
                    || nsum::write_nsum_model_def(&bu8.layout, &bu8.nsum_models, &mut table_body)
                        .is_ok();
                if nsum_ok
                    && cres_enc.write_model_defs(&mut table_body, pulse).is_ok()
                    && table_body.len() <= adaptive::MAX_ADAPTIVE_TABLE_BYTES
                {
                    let mut adaptive_blob = Vec::with_capacity(table_body.len() + 8);
                    put_varint(&mut adaptive_blob, table_body.len() as u64);
                    adaptive_blob.extend_from_slice(&table_body);

                    let multi = z_w > 0;
                    let ns = bu8.layout.slot_bits.len();
                    let mut units = Vec::with_capacity(total_groups);
                    let mut any_adapt = false;
                    let mut build_ok = true;
                    for id in 0..total_groups {
                        check_cancel(pulse)?;
                        match choice[id] {
                            PICK_NSUM => {
                                let (_, _, gw, gh) = baseline.rects[id];
                                let d = imi_units[id][0];
                                if d <= DECOR_ADAPT_PIX {
                                    if d == DECOR_ADAPT_PIX {
                                        any_adapt = true;
                                    }
                                    match nsum::repack_legacy_stripe_to_group(
                                        &imi_units[id],
                                        ns,
                                        gw,
                                        gh,
                                        baseline.lanes,
                                        model_count,
                                        per_slot,
                                        &[0; 4],
                                    ) {
                                        Ok(repacked) => {
                                            if multi {
                                                units.push(baseline_packet(&repacked));
                                            } else {
                                                units.push(repacked);
                                            }
                                        }
                                        Err(_) => {
                                            build_ok = false;
                                            break;
                                        }
                                    }
                                } else {
                                    let mut u = Vec::with_capacity(imi_units[id].len() + 4);
                                    write_model_select(model_count, per_slot, ns, &[0; 4], &mut u)?;
                                    u.extend_from_slice(&imi_units[id]);
                                    if multi {
                                        units.push(baseline_packet(&u));
                                    } else {
                                        units.push(u);
                                    }
                                }
                            }
                            PICK_CRES => {
                                if cres_enc.used_adapt[id] {
                                    any_adapt = true;
                                }
                                let u =
                                    cres_enc.group_unit(id, model_count, per_slot, cres_offset)?;
                                if multi {
                                    units.push(baseline_packet(&u));
                                } else {
                                    units.push(u);
                                }
                            }
                            _ => {
                                let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                                units.push(zu.clone());
                            }
                        }
                    }
                    if build_ok {
                        let shared_blob = maybe_attach_dict(
                            &mut units,
                            &z_indices,
                            true,
                            Some(RansPlan::Cres(rcfg)),
                        )?;
                        let mut present = H_ADAPTIVE_MODELS;
                        if need_pal {
                            present |= H_PALETTE;
                        }
                        if need_records {
                            present |= H_RECORDS;
                        }
                        if z_w > 0 {
                            present |= H_ZSTD_GROUPS;
                        }
                        if shared_blob.is_some() {
                            present |= H_ZSTD_DICT;
                        }
                        let head = adaptive::build_adaptive_u8_head(
                            info,
                            present,
                            NL as u8,
                            hs,
                            gcols,
                            bu8.const_alpha,
                            if need_pal {
                                bu8.pal_model_bytes.as_deref()
                            } else {
                                None
                            },
                            if need_records {
                                bu8.records_bytes.as_deref()
                            } else {
                                None
                            },
                            &adaptive_blob,
                            shared_blob.as_deref(),
                        );
                        let mut features = crate::v1::head_features(info, &head);
                        if any_adapt {
                            features = features.with(crate::Feature::AdaptiveColor);
                        }
                        let file = crate::v4::emit::encode_numeric_v4_file(
                            info, meta, &head, &units, features, previews, checksum, pulse,
                        )?;
                        if file.len() < baseline_v4.len()
                            && (file.len() as u128) * 1000
                                <= (baseline_v4.len() as u128) * gain_scale
                        {
                            best = Some(file);
                            best_has_rans = true;
                            zstd_wins_best = z_w;
                        }
                    }
                }
            }
        }

        // 2. Pure `P_CRES_*` Adaptive rANS (+ optional Zstd) omitting `P_NSUM_STD`.
        if rans_wins > 0 {
            let mut z_indices = Vec::new();
            let mut picks_zstd = vec![false; total_groups];
            for id in 0..total_groups {
                check_cancel(pulse)?;
                if let Some(opts) = &zstd_opts
                    && let Some((_, zu)) = &opts[id]
                    && zu.len() < cres_enc.pure_unit_len(id) + 1
                {
                    picks_zstd[id] = true;
                    z_indices.push(id);
                }
            }
            let z_wins = z_indices.len();
            if z_wins == total_groups {
                if check_budget(hs, gcols, false, None, true, false) {
                    let mut units: Vec<Vec<u8>> = (0..total_groups)
                        .map(|id| zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1.clone())
                        .collect();
                    let shared_blob = maybe_attach_dict(&mut units, &z_indices, false, None)?;
                    let candidate = zstd_filter::emit_compact(
                        info,
                        meta,
                        hs,
                        gcols,
                        &units,
                        shared_blob.as_deref(),
                        previews,
                        checksum,
                        pulse,
                    )?;
                    if candidate.len() < baseline_v4.len()
                        && best.as_ref().is_none_or(|cur| {
                            if best_has_rans {
                                cur.len() as u128 * 1000 > candidate.len() as u128 * gain_scale
                            } else {
                                candidate.len() < cur.len()
                            }
                        })
                    {
                        best = Some(candidate);
                        best_has_rans = false;
                        zstd_wins_best = z_wins;
                    }
                }
            } else if check_budget(
                hs,
                gcols,
                false,
                Some(RansPlan::Cres(rcfg)),
                z_wins > 0,
                false,
            ) {
                let multi = z_wins > 0;
                let nb = cres_enc.bucket_count();
                let per_slot = nb > 1;
                let adaptive_blob = cres_enc.encode_pure_table(pulse)?;
                let mut units = Vec::with_capacity(total_groups);
                let mut any_adapt = false;
                for id in 0..total_groups {
                    check_cancel(pulse)?;
                    if picks_zstd[id] {
                        let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                        units.push(zu.clone());
                    } else {
                        if cres_enc.used_adapt[id] {
                            any_adapt = true;
                        }
                        let u = cres_enc.group_unit(id, nb, per_slot, 0)?;
                        if multi {
                            units.push(baseline_packet(&u));
                        } else {
                            units.push(u);
                        }
                    }
                }
                let shared_blob =
                    maybe_attach_dict(&mut units, &z_indices, false, Some(RansPlan::Cres(rcfg)))?;
                let mut present = H_ADAPTIVE_MODELS;
                if z_wins > 0 {
                    present |= H_ZSTD_GROUPS;
                }
                if shared_blob.is_some() {
                    present |= H_ZSTD_DICT;
                }
                let head = adaptive::build_adaptive_identity_head(
                    info,
                    present,
                    NL as u8,
                    hs,
                    gcols,
                    const_alpha,
                    None,
                    None,
                    &adaptive_blob,
                    shared_blob.as_deref(),
                );
                let mut features = crate::v1::head_features(info, &head);
                if any_adapt {
                    features = features.with(crate::Feature::AdaptiveColor);
                }
                let candidate = crate::v4::emit::encode_numeric_v4_file(
                    info, meta, &head, &units, features, previews, checksum, pulse,
                )?;
                let beats_baseline = candidate.len() < baseline_v4.len()
                    && (candidate.len() as u128) * 1000 <= (baseline_v4.len() as u128) * gain_scale;
                if beats_baseline
                    && best
                        .as_ref()
                        .is_none_or(|current| candidate.len() < current.len())
                {
                    best = Some(candidate);
                    best_has_rans = true;
                    zstd_wins_best = z_wins;
                }
            }
        }
    }

    // 2b. NorthOnly (`P_NCTX_U8` / `P_NCTX_U16`) + optional `H_ZSTD_GROUPS` /
    //     `H_ZSTD_DICT` / Baseline hybrid (used by `DecodeSpeed::Balanced`).
    if let Some((adaptive_color, ref nctx_units)) = nctx_parts {
        let plan_nctx = RansPlan::Nctx { adaptive_color };
        let is_u8 = info.sample == SampleType::U8;

        // 2b-i. Hybrid Palette/Bilevel/Template + `P_NCTX_U8` (+ optional Zstd)
        // when some groups prefer fast special baseline stripes. Slow `P_NSUM_STD`
        // stripes are intentionally excluded here so `Balanced` stays on fast SIMD
        // NorthOnly decode rather than mixing in scalar neighbour-sum stripes.
        if is_u8 && let Some(ref bu8) = base_u8 {
            let nctx_maps_ok = match info.channels {
                Channels::Gray => {
                    bu8.layout.maps.len() == 1
                        && bu8.layout.slot_bits.len() == 1
                        && bu8.layout.maps[0].is_identity(8)
                        && bu8.layout.maps[0].bits == 8
                }
                Channels::Rgb => {
                    bu8.layout.maps.len() == 3
                        && bu8.layout.slot_bits.len() == 3
                        && bu8
                            .layout
                            .maps
                            .iter()
                            .all(|m| m.is_identity(8) && m.bits == 8)
                }
                Channels::Rgba => {
                    bu8.layout.maps.len() == 4
                        && bu8.layout.maps[..3]
                            .iter()
                            .all(|m| m.is_identity(8) && m.bits == 8)
                        && ((bu8.layout.slot_bits.len() == 4
                            && bu8.layout.maps[3].is_identity(8)
                            && bu8.layout.maps[3].bits == 8)
                            || (bu8.layout.slot_bits.len() == 3
                                && bu8.layout.maps[3].mode == crate::mapping::MapMode::Const
                                && bu8.layout.maps[3].bits == 0
                                && bu8.layout.maps[3].value <= 255))
                }
                _ => false,
            };
            if !nctx_maps_ok {
                // Skip hybrid when baseline remaps channels with non-identity maps.
            } else {
                const PICK_SPECIAL: u8 = 0;
                const PICK_NCTX: u8 = 1;
                const PICK_ZSTD: u8 = 2;

                let mut imi_w = 0usize;
                let mut nctx_w = 0usize;
                let mut z_indices = Vec::new();
                let mut choice = vec![PICK_NCTX; total_groups];
                for id in 0..total_groups {
                    check_cancel(pulse)?;
                    let imi_len = imi_units[id].len();
                    let nctx_len = nctx_units[id].len();
                    let zstd_len = zstd_opts
                        .as_ref()
                        .and_then(|opts| opts[id].as_ref())
                        .map_or(usize::MAX, |(_, u)| u.len());
                    let is_special = imi_units[id]
                        .first()
                        .copied()
                        .is_some_and(|d| d > DECOR_ADAPT_PIX);
                    let best_non_z = if is_special {
                        imi_len.min(nctx_len)
                    } else {
                        nctx_len
                    };
                    if zstd_len <= best_non_z + 1 {
                        choice[id] = PICK_ZSTD;
                        z_indices.push(id);
                    } else if is_special && imi_len < nctx_len {
                        choice[id] = PICK_SPECIAL;
                        imi_w += 1;
                    } else {
                        choice[id] = PICK_NCTX;
                        nctx_w += 1;
                    }
                }
                let z_w = z_indices.len();
                if imi_w > 0
                    && nctx_w > 0
                    && check_budget(hs, gcols, true, Some(plan_nctx), z_w > 0, false)
                {
                    let mut need_pal = false;
                    let mut need_records = false;
                    let mut all_valid_base = true;
                    for id in 0..total_groups {
                        if choice[id] != PICK_SPECIAL {
                            continue;
                        }
                        match imi_units[id].first().copied() {
                            Some(PAL_STRIPE) => need_pal = true,
                            Some(
                                crate::template::SHARED_DENSE
                                | crate::template::STRIPE
                                | crate::template::SHARED,
                            ) => need_records = true,
                            _ => {
                                all_valid_base = false;
                                break;
                            }
                        }
                    }
                    if all_valid_base
                        && (!need_pal || bu8.pal_model_bytes.is_some())
                        && (!need_records || bu8.records_bytes.is_some())
                    {
                        let mut table_body = Vec::with_capacity(10);
                        table_body.push(TABLE_FLAG_ALLOW_CONST_SLOT);
                        table_body.push(1);
                        nctx::write_nctx_model_def(true, &mut table_body);
                        let mut adaptive_blob = Vec::with_capacity(table_body.len() + 4);
                        put_varint(&mut adaptive_blob, table_body.len() as u64);
                        adaptive_blob.extend_from_slice(&table_body);

                        let multi = z_w > 0;
                        let mut units = Vec::with_capacity(total_groups);
                        let mut any_adapt = false;
                        for id in 0..total_groups {
                            check_cancel(pulse)?;
                            match choice[id] {
                                PICK_SPECIAL => {
                                    if multi {
                                        units.push(baseline_packet(&imi_units[id]));
                                    } else {
                                        units.push(imi_units[id].clone());
                                    }
                                }
                                PICK_NCTX => {
                                    if nctx_units[id].first() == Some(&DECOR_ADAPT_PIX) {
                                        any_adapt = true;
                                    }
                                    if multi {
                                        units.push(baseline_packet(&nctx_units[id]));
                                    } else {
                                        units.push(nctx_units[id].clone());
                                    }
                                }
                                _ => {
                                    let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                                    units.push(zu.clone());
                                }
                            }
                        }
                        let shared_blob =
                            maybe_attach_dict(&mut units, &z_indices, true, Some(plan_nctx))?;
                        let mut present = H_ADAPTIVE_MODELS;
                        if need_pal {
                            present |= H_PALETTE;
                        }
                        if need_records {
                            present |= H_RECORDS;
                        }
                        if z_w > 0 {
                            present |= H_ZSTD_GROUPS;
                        }
                        if shared_blob.is_some() {
                            present |= H_ZSTD_DICT;
                        }
                        let head = adaptive::build_adaptive_u8_head(
                            info,
                            present,
                            NL as u8,
                            hs,
                            gcols,
                            bu8.const_alpha,
                            if need_pal {
                                bu8.pal_model_bytes.as_deref()
                            } else {
                                None
                            },
                            if need_records {
                                bu8.records_bytes.as_deref()
                            } else {
                                None
                            },
                            &adaptive_blob,
                            shared_blob.as_deref(),
                        );
                        let mut features = crate::v1::head_features(info, &head);
                        if any_adapt {
                            features = features.with(crate::Feature::AdaptiveColor);
                        }
                        let file = crate::v4::emit::encode_numeric_v4_file(
                            info, meta, &head, &units, features, previews, checksum, pulse,
                        )?;
                        // NorthOnly decodes ~1.5-3.5x faster than NeighbourSumStd;
                        // accept within +3% of baseline on Balanced.
                        if (file.len() as u128) * 100 <= (baseline_v4.len() as u128) * 103
                            && best.as_ref().is_none_or(|cur| file.len() < cur.len())
                        {
                            best = Some(file);
                            best_has_rans = true;
                            zstd_wins_best = z_w;
                        }
                    }
                }
            }
        }

        // 2b-ii. Pure `P_NCTX_*` (+ optional `H_ZSTD_GROUPS` + `H_ZSTD_DICT`).
        let mut z_indices = Vec::new();
        let mut picks_zstd = vec![false; total_groups];
        for id in 0..total_groups {
            check_cancel(pulse)?;
            if let Some(opts) = &zstd_opts
                && let Some((_, zu)) = &opts[id]
                && zu.len() < nctx_units[id].len() + 1
            {
                picks_zstd[id] = true;
                z_indices.push(id);
            }
        }
        let z_wins = z_indices.len();
        if z_wins < total_groups
            && check_budget(hs, gcols, false, Some(plan_nctx), z_wins > 0, false)
        {
            let multi = z_wins > 0;
            let mut table_body = Vec::with_capacity(10);
            table_body.push(TABLE_FLAG_ALLOW_CONST_SLOT);
            table_body.push(1);
            nctx::write_nctx_model_def(is_u8, &mut table_body);
            let mut adaptive_blob = Vec::with_capacity(table_body.len() + 4);
            put_varint(&mut adaptive_blob, table_body.len() as u64);
            adaptive_blob.extend_from_slice(&table_body);

            let mut units = Vec::with_capacity(total_groups);
            let mut any_adapt = false;
            for id in 0..total_groups {
                check_cancel(pulse)?;
                if picks_zstd[id] {
                    let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                    units.push(zu.clone());
                } else {
                    if nctx_units[id].first() == Some(&DECOR_ADAPT_PIX) {
                        any_adapt = true;
                    }
                    if multi {
                        units.push(baseline_packet(&nctx_units[id]));
                    } else {
                        units.push(nctx_units[id].clone());
                    }
                }
            }
            let shared_blob = maybe_attach_dict(&mut units, &z_indices, false, Some(plan_nctx))?;
            let mut present = H_ADAPTIVE_MODELS;
            if z_wins > 0 {
                present |= H_ZSTD_GROUPS;
            }
            if shared_blob.is_some() {
                present |= H_ZSTD_DICT;
            }
            let head = adaptive::build_adaptive_identity_head(
                info,
                present,
                NL as u8,
                hs,
                gcols,
                const_alpha,
                None,
                None,
                &adaptive_blob,
                shared_blob.as_deref(),
            );
            let mut features = crate::v1::head_features(info, &head);
            if any_adapt {
                features = features.with(crate::Feature::AdaptiveColor);
            }
            let candidate = crate::v4::emit::encode_numeric_v4_file(
                info, meta, &head, &units, features, previews, checksum, pulse,
            )?;
            // NorthOnly decodes ~1.5-3.5x faster than NeighbourSumStd;
            // accept within +3% of baseline on Balanced.
            if (candidate.len() as u128) * 100 <= (baseline_v4.len() as u128) * 103
                && best.as_ref().is_none_or(|cur| candidate.len() < cur.len())
            {
                best = Some(candidate);
                best_has_rans = true;
                zstd_wins_best = z_wins;
            }
        }

        // 2b-iii. Coarse 128-row pure `P_NCTX` candidate on tall photos when
        // no Zstd group won (amortizes inline frequency tables over 128 rows).
        if allow_coarse && z_wins == 0 && hs < 128 && info.height as usize > hs {
            let mut ncfg = budget_cfg.cloned().unwrap_or_default();
            ncfg.threads = threads;
            ncfg.stripe_rows = None;
            ncfg.column_groups = None;
            ncfg.rans_nctx_adaptive_color = adaptive_color;
            if let Ok(coarse_nctx) =
                nctx::encode_direct_with_checksum(image, meta, &ncfg, previews, checksum, pulse)
                && (coarse_nctx.len() as u128) * 100 <= (baseline_v4.len() as u128) * 103
                && best
                    .as_ref()
                    .is_none_or(|cur| coarse_nctx.len() < cur.len())
            {
                best = Some(coarse_nctx);
                best_has_rans = true;
                zstd_wins_best = 0;
            }
        }
    }

    // 3. 2-way Legacy Baseline + Zstd (or pure compact Zstd if all groups pick Zstd).
    if let Some(ref zopts) = zstd_opts {
        let mut z_indices = Vec::new();
        let mut picks_zstd = vec![false; total_groups];
        let mut all_zstd_fit = true;
        let mut z_sum = 0usize;
        let mut imi_sum = 0usize;
        for id in 0..total_groups {
            check_cancel(pulse)?;
            imi_sum = imi_sum.saturating_add(imi_units[id].len());
            if let Some((_, zu)) = &zopts[id] {
                z_sum = z_sum.saturating_add(zu.len());
                if zu.len() < imi_units[id].len() + 1 {
                    picks_zstd[id] = true;
                    z_indices.push(id);
                }
            } else {
                all_zstd_fit = false;
            }
        }
        let z_wins = z_indices.len();
        let try_compact_all = all_zstd_fit
            && (z_wins == total_groups || z_sum < imi_sum.saturating_add(baseline.head.len()));
        if try_compact_all && check_budget(hs, gcols, false, None, true, false) {
            let all_ids: Vec<usize> = (0..total_groups).collect();
            let mut units: Vec<Vec<u8>> = (0..total_groups)
                .map(|id| zopts[id].as_ref().unwrap().1.clone())
                .collect();
            let shared_blob = maybe_attach_dict(&mut units, &all_ids, false, None)?;
            let candidate = zstd_filter::emit_compact(
                info,
                meta,
                hs,
                gcols,
                &units,
                shared_blob.as_deref(),
                previews,
                checksum,
                pulse,
            )?;
            if candidate.len() < baseline_v4.len()
                && best.as_ref().is_none_or(|current| {
                    if best_has_rans {
                        current.len() as u128 * 1000 > candidate.len() as u128 * gain_scale
                    } else {
                        candidate.len() < current.len()
                    }
                })
            {
                best = Some(candidate);
                best_has_rans = false;
                zstd_wins_best = total_groups;
            }
        }
        if z_wins > 0 && z_wins < total_groups && check_budget(hs, gcols, true, None, true, false) {
            let mut units = Vec::with_capacity(total_groups);
            let mut imi_only = Vec::new();
            for id in 0..total_groups {
                check_cancel(pulse)?;
                if picks_zstd[id] {
                    units.push(zopts[id].as_ref().unwrap().1.clone());
                } else {
                    imi_only.push(imi_units[id].clone());
                    units.push(baseline_packet(&imi_units[id]));
                }
            }
            let shared_blob = maybe_attach_dict(&mut units, &z_indices, true, None)?;
            let mut present = base_present | H_ZSTD_GROUPS;
            if shared_blob.is_some() {
                present |= H_ZSTD_DICT;
            }
            let mut head = Vec::with_capacity(
                baseline.head.len() + 2 + shared_blob.as_ref().map_or(0, Vec::len),
            );
            put_varint(&mut head, present);
            head.extend_from_slice(head_tail);
            if let Some(ref sb) = shared_blob {
                head.extend_from_slice(sb);
            }
            let features = crate::v1::head_features(info, &head)
                .union(crate::v1::stripes_features(info, &head, &imi_only));
            let candidate = crate::v4::emit::encode_numeric_v4_file(
                info, meta, &head, &units, features, previews, checksum, pulse,
            )?;
            let has_slow_nsum = imi_only
                .iter()
                .any(|u| u.first().copied().is_some_and(|d| d <= DECOR_ADAPT_PIX));
            if candidate.len() < baseline_v4.len()
                && best.as_ref().is_none_or(|current| {
                    if best_has_rans {
                        if matches!(rans_cfg, Some(RansPlan::Nctx { .. })) && has_slow_nsum {
                            (candidate.len() as u128) * 103 < (current.len() as u128) * 100
                        } else {
                            current.len() as u128 * 1000 > candidate.len() as u128 * gain_scale
                        }
                    } else {
                        candidate.len() < current.len()
                    }
                })
            {
                best = Some(candidate);
                best_has_rans = false;
                zstd_wins_best = z_wins;
            }
        }
    }

    // 4. Whole-image single / coarse direct-Zstd candidate (0-byte tag).
    let best_file = best.unwrap_or(baseline_v4);
    if allow_coarse && let Some((filter, level, allow_dict)) = zstd_cfg {
        let width = info.width as usize;
        let height = info.height as usize;
        let max_rows = zstd_filter::max_group_rows(width, bpp).min(512);
        let coarse_rows = if height <= max_rows {
            Some(height)
        } else if zstd_wins_best.saturating_mul(4) >= total_groups {
            let target = if width.saturating_mul(height) <= 4_194_304 {
                max_rows
            } else {
                (262_144 / width).max(1).min(max_rows)
            };
            Some(height.min(target))
        } else {
            None
        };
        if let Some(crows) = coarse_rows
            && !(crows == hs && gcols == 0)
            && check_budget(crows, 0, false, None, true, false)
        {
            let coarse_dict = allow_dict && check_budget(crows, 0, false, None, true, true);
            match zstd_filter::encode_direct(
                image,
                meta,
                crows as u32,
                threads,
                filter,
                level,
                coarse_dict,
                reference,
                previews,
                checksum,
                pulse,
            ) {
                Ok(coarse) => {
                    let beats = if best_has_rans {
                        best_file.len() as u128 * 1000 > coarse.len() as u128 * gain_scale
                    } else {
                        coarse.len() < best_file.len()
                    };
                    if beats {
                        return Ok(coarse);
                    }
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(_) => {}
            }
        }
    }
    Ok(best_file)
}
