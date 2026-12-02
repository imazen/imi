//! Unified Tier-1 V4 lossless candidate planner and selector.
//!
//! Coordinates Baseline V4 numeric coding, L1-tight 16-lane rANS V2 (`H_RANS_V2`),
//! and bounded single-segment Zstd filter groups (`H_ZSTD_GROUPS` / `H_ZSTD_DICT`)
//! under unified group-tag framing:
//! - Single-coder files (Baseline-only, pure compact rANS V2, pure compact Zstd): **0-byte tag**.
//! - Multi-coder hybrid files: **1-byte tag** (`0 = Baseline`, `1 = RansV2`, `2 = Zstd`, `3..=255` reserved).

use alloc::{vec, vec::Vec};
use how_far::Pulse;

use super::rans_v2::{self, RansV2Config};
use super::zstd_filter::{self, BaselineGroups, MAX_SHARED_BLOB_BYTES, ZstdFilterProfile};
use super::{GROUP_TAG_BASELINE, GROUP_TAG_RANS_V2, GROUP_TAG_ZSTD};
use crate::v1::{EncodeConfig, H_QUICK, H_RANS_V2, H_ZSTD_DICT, H_ZSTD_GROUPS};
use crate::{
    Channels, DecodeSpeed, DecoderMemoryLimit, Error, HashAlgorithm, ImageInfo, ImageRef, Metadata,
    SampleType, put_varint,
};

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
    rans_cfg: Option<RansV2Config>,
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
    if let Some(rcfg) = rans_cfg {
        let slots = info.channels.count() as u128;
        let table = (u128::from(rcfg.nctx) << rcfg.log_m) * 4;
        let model =
            slots * u128::from(rcfg.buckets) * (table + 2048) + u128::from(rcfg.nctx) * 1024 + 4096;
        let (r_state, _) = rans_v2::execution_cost(gw, gh, bpp).ok()?;
        shared = shared.checked_add(model)?;
        worker_state = worker_state.checked_add(r_state)?;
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
    rans_cfg: Option<RansV2Config>,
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
    Option<RansV2Config>,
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
                Some(RansV2Config::l1_compact()),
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
                Some(RansV2Config::balanced_for(info.channels)),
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
                Some(RansV2Config::max_ratio_for(info.channels)),
                Some((ZstdFilterProfile::Full, lvl, true)),
            )
        }
    };

    let rans_eligible = cfg.allow_rans_v2
        && info.sample == SampleType::U8
        && matches!(
            info.channels,
            Channels::Gray | Channels::Rgb | Channels::Rgba
        )
        && lanes == 16
        && columns == 0;
    let zstd_eligible =
        cfg.allow_zstd_groups && zstd_filter::supports_filter_format(info.channels, info.sample);

    let rans_cfg = if rans_eligible { raw_rans } else { None };
    let zstd_cfg = if zstd_eligible { raw_zstd } else { None };
    let allow_coarse =
        zstd_cfg.is_some() && cfg.stripe_rows.is_none() && cfg.column_groups.is_none();
    (rans_cfg, zstd_cfg, allow_coarse)
}

/// Select the smallest compliant V4 lossless file across Baseline V4 and
/// configured Tier-1 coders (`RansV2`, `ZstdFilter`, `H_ZSTD_DICT`, coarse Zstd),
/// reusing the already-computed `baseline` groups.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_for_config(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    baseline: &BaselineGroups,
    previews: &[Vec<u8>],
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (mut rans_cfg, mut zstd_cfg, mut allow_coarse) =
        plan(image.info, cfg, baseline.lanes, baseline.columns);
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
    rans_cfg: Option<RansV2Config>,
    zstd_cfg: Option<(ZstdFilterProfile, i32, bool)>,
    allow_coarse: bool,
    threads: usize,
    budget_cfg: Option<&EncodeConfig>,
    previews: &[Vec<u8>],
    checksum: Option<HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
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
                        rc: Option<RansV2Config>,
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

    let rans_parts = match rans_cfg {
        Some(rcfg) => {
            let (hdr, units) =
                rans_v2::encode_parts_rects(image, rcfg, &baseline.rects, threads, pulse)?;
            Some((rcfg, hdr, units))
        }
        None => None,
    };

    let zstd_opts = match zstd_cfg {
        Some((filter, level, _)) => Some(
            crate::par::par_map(baseline.rects.clone(), threads, |_, (x, y, w, h)| {
                check_cancel(pulse)?;
                if !zstd_filter::group_fits(w, h, bpp) {
                    return Ok(None);
                }
                zstd_filter::select_group_candidate_rect(
                    &image.pixels[y * image.stride + x * bpp..],
                    image.stride,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    filter,
                    level,
                    pulse,
                )
                .map(Some)
            })
            .into_iter()
            .collect::<Result<Vec<_>, Error>>()?,
        ),
        None => None,
    };

    let gain_permille = rans_cfg.map_or(0u16, |c| c.rans_gain_permille);
    let gain_scale = 1000u128 - u128::from(gain_permille);

    let maybe_attach_dict = |units: &mut [Vec<u8>],
                             ids: &[usize],
                             group_tag: Option<u8>,
                             has_base: bool,
                             rc: Option<RansV2Config>|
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
        zstd_filter::attach_dictionary(units, &candidates, level, threads, group_tag, pulse)
    };

    let mut best: Option<Vec<u8>> = None;
    let mut best_has_rans = false;
    let mut zstd_wins_best = 0usize;

    // 1. Multi-coder candidate involving rANS V2 (3-way Base+rANS+Zstd or 2-way Base+rANS).
    let mut rans_wins = 0usize;
    if let Some((rcfg, ref rans_hdr_blob, ref rans_units)) = rans_parts {
        let mut imi_w = 0usize;
        let mut z_indices = Vec::new();
        let mut choice = vec![GROUP_TAG_BASELINE; total_groups];
        for id in 0..total_groups {
            check_cancel(pulse)?;
            let imi_len = imi_units[id].len();
            let rans_len = rans_units[id].len();
            let zstd_len = zstd_opts
                .as_ref()
                .and_then(|opts| opts[id].as_ref())
                .map_or(usize::MAX, |(_, u)| u.len());
            let rans_beats_imi = (rans_len as u128) * 1000 <= (imi_len as u128) * gain_scale;
            if zstd_len <= rans_len && zstd_len <= imi_len {
                choice[id] = GROUP_TAG_ZSTD;
                z_indices.push(id);
            } else if rans_beats_imi {
                choice[id] = GROUP_TAG_RANS_V2;
                rans_wins += 1;
            } else {
                choice[id] = GROUP_TAG_BASELINE;
                imi_w += 1;
            }
        }
        let z_w = z_indices.len();
        if imi_w > 0 && rans_wins > 0 && check_budget(hs, gcols, true, Some(rcfg), z_w > 0, false) {
            let mut units = Vec::with_capacity(total_groups);
            let mut imi_only = Vec::new();
            for id in 0..total_groups {
                check_cancel(pulse)?;
                match choice[id] {
                    GROUP_TAG_BASELINE => {
                        imi_only.push(imi_units[id].clone());
                        units.push(zstd_filter::prefix_tag(GROUP_TAG_BASELINE, &imi_units[id]));
                    }
                    GROUP_TAG_RANS_V2 => {
                        units.push(zstd_filter::prefix_tag(GROUP_TAG_RANS_V2, &rans_units[id]));
                    }
                    _ => {
                        let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                        units.push(zstd_filter::prefix_tag(GROUP_TAG_ZSTD, zu));
                    }
                }
            }
            let shared_blob = maybe_attach_dict(
                &mut units,
                &z_indices,
                Some(GROUP_TAG_ZSTD),
                true,
                Some(rcfg),
            )?;
            let mut present = base_present | H_RANS_V2;
            if z_w > 0 {
                present |= H_ZSTD_GROUPS;
            }
            if shared_blob.is_some() {
                present |= H_ZSTD_DICT;
            }
            let mut head = Vec::with_capacity(
                baseline.head.len()
                    + 2
                    + rans_hdr_blob.len()
                    + shared_blob.as_ref().map_or(0, Vec::len),
            );
            put_varint(&mut head, present);
            head.extend_from_slice(head_tail);
            head.extend_from_slice(rans_hdr_blob);
            if let Some(ref sb) = shared_blob {
                head.extend_from_slice(sb);
            }
            let features =
                crate::v1::head_features(info, &head).union(crate::v1::stripes_features(&imi_only));
            let file = crate::v4::emit::encode_numeric_v4_file(
                info, meta, &head, &units, features, previews, checksum, pulse,
            )?;
            if file.len() < baseline_v4.len()
                && (file.len() as u128) * 1000 <= (baseline_v4.len() as u128) * gain_scale
            {
                best = Some(file);
                best_has_rans = true;
                zstd_wins_best = z_w;
            }
        }

        // 2. Compact rANS V2 (+ optional Zstd) omitting the unused baseline model.
        if rans_wins > 0 {
            let mut z_indices = Vec::new();
            let mut picks_zstd = vec![false; total_groups];
            for id in 0..total_groups {
                check_cancel(pulse)?;
                if let Some(opts) = &zstd_opts
                    && let Some((_, zu)) = &opts[id]
                    && zu.len() < rans_units[id].len()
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
                    let shared_blob = maybe_attach_dict(&mut units, &z_indices, None, false, None)?;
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
            } else if check_budget(hs, gcols, false, Some(rcfg), z_wins > 0, false) {
                let multi = z_wins > 0;
                let mut units = Vec::with_capacity(total_groups);
                for id in 0..total_groups {
                    check_cancel(pulse)?;
                    if picks_zstd[id] {
                        let zu = &zstd_opts.as_ref().unwrap()[id].as_ref().unwrap().1;
                        units.push(zstd_filter::prefix_tag(GROUP_TAG_ZSTD, zu));
                    } else if multi {
                        units.push(zstd_filter::prefix_tag(GROUP_TAG_RANS_V2, &rans_units[id]));
                    } else {
                        units.push(rans_units[id].clone());
                    }
                }
                let shared_blob = maybe_attach_dict(
                    &mut units,
                    &z_indices,
                    Some(GROUP_TAG_ZSTD),
                    false,
                    Some(rcfg),
                )?;
                let mut present = H_QUICK | H_RANS_V2;
                if z_wins > 0 {
                    present |= H_ZSTD_GROUPS;
                }
                if shared_blob.is_some() {
                    present |= H_ZSTD_DICT;
                }
                let mut head = Vec::with_capacity(
                    16 + rans_hdr_blob.len() + shared_blob.as_ref().map_or(0, Vec::len),
                );
                put_varint(&mut head, present);
                head.push(1);
                put_varint(&mut head, hs as u64);
                put_varint(&mut head, gcols as u64);
                head.extend_from_slice(rans_hdr_blob);
                if let Some(ref sb) = shared_blob {
                    head.extend_from_slice(sb);
                }
                let features = crate::v1::head_features(info, &head);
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

    // 3. 2-way Baseline + Zstd (or pure compact Zstd if all groups pick Zstd).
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
                if zu.len() < imi_units[id].len() {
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
            let shared_blob = maybe_attach_dict(&mut units, &all_ids, None, false, None)?;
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
                    units.push(zstd_filter::prefix_tag(
                        GROUP_TAG_ZSTD,
                        &zopts[id].as_ref().unwrap().1,
                    ));
                } else {
                    imi_only.push(imi_units[id].clone());
                    units.push(zstd_filter::prefix_tag(GROUP_TAG_BASELINE, &imi_units[id]));
                }
            }
            let shared_blob =
                maybe_attach_dict(&mut units, &z_indices, Some(GROUP_TAG_ZSTD), true, None)?;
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
            let features =
                crate::v1::head_features(info, &head).union(crate::v1::stripes_features(&imi_only));
            let candidate = crate::v4::emit::encode_numeric_v4_file(
                info, meta, &head, &units, features, previews, checksum, pulse,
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
