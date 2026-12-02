//! Experimental RGB8 LZ groups using IMI's V4 numeric file and group driver.
//! The private lab head bit selects this grammar. It has no stable wire ID.

#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
mod block2d;
mod entropy;
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
mod filter_simd;
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
mod filter_zstd;
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
pub(crate) use filter_zstd::FILTER_MODE;
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
pub use filter_zstd::ZstdFilter;
#[cfg(feature = "lab-zstd")]
mod study;
#[cfg(feature = "lab-zstd")]
pub use study::{LosslessLzProbe, LosslessLzProbeArm, LosslessLzProbeScratch};
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
mod zstd_group;
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
pub(crate) use zstd_group::{Scratch as FilterScratch, SharedZstdContext};
#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
pub(crate) const MAX_SHARED_CONTEXT_BYTES: usize = zstd_group::MAX_SHARED_DICT_BYTES + 2048;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use how_far::NoPulse;

use crate::bits::{BitReader, BitWriter};
use crate::predict::{self, P_MED, P_N, P_PAETH, P_W};
use crate::{ByteReader, Channels, Error, ImageRef, Metadata, SampleType, put_varint};

use entropy::{Histogram, Symbol, TABLES_PER_GROUP};

const LIMIT: usize = 1 << 18;
pub(crate) const FILTER_LIMIT: usize = 1 << 19;
const TILE: usize = 32;
const LOCAL: usize = 72;
const MODE: u8 = 3;
const CACHE_SIZE: usize = 64;
const UNUSED: u32 = u32::MAX;

const LITERAL: u8 = 0;
const MATCH: u8 = 1;
const CACHE: u8 = 2;
const LENGTH_TABLE: usize = 4;
const DISTANCE_TABLE: usize = 5;
const CACHE_TABLE: usize = 6;

const PALETTE: u8 = 1;
const COLOR_CACHE: u8 = 2;
const PREDICT: u8 = 4;
const GREEN: u8 = 8;
const CROSS: u8 = 16;
const SPATIAL: u8 = 32;
const ZSTD: u8 = 8;

/// Match distance representation for the experimental RGB8 encoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum LzDistance {
    /// Emit literals and, if enabled, color cache hits.
    #[default]
    Off,
    /// Code the backward distance in raster order.
    Linear,
    /// Assign the shortest symbols to nearby two-dimensional offsets.
    TwoDimensional,
}

/// Independent switches for the experimental V4 RGB8 LZ encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct LzOptions {
    pub distance: LzDistance,
    pub cache: bool,
    pub palette: bool,
    pub prediction: bool,
    pub subtract_green: bool,
    pub cross_color: bool,
    pub spatial_models: bool,
    pub ans: bool,
}

#[derive(Clone, Copy)]
enum Coder {
    Native {
        ans: bool,
    },
    #[cfg(feature = "lab-zstd")]
    Zstd {
        level: i32,
    },
}

impl Coder {
    fn tag(self) -> u8 {
        match self {
            Self::Native { ans } => u8::from(ans) << 2,
            #[cfg(feature = "lab-zstd")]
            Self::Zstd { .. } => ZSTD,
        }
    }
}

impl LzOptions {
    fn flags(self) -> u8 {
        (u8::from(self.palette) * PALETTE)
            | (u8::from(self.cache) * COLOR_CACHE)
            | (u8::from(self.prediction) * PREDICT)
            | (u8::from(self.subtract_green) * GREEN)
            | (u8::from(self.cross_color) * CROSS)
            | (u8::from(self.spatial_models) * SPATIAL)
    }
}

/// Write a complete V4 laboratory image. The ordinary V4 lossless reader
/// schedules the groups and decodes them when built with the lab feature.
pub fn encode_lossless_lz(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    options: LzOptions,
) -> Result<Vec<u8>, Error> {
    encode_file(
        image,
        meta,
        rows,
        threads,
        options,
        Coder::Native { ans: options.ans },
    )
}

/// Write a complete laboratory image with Zstd-compressed group symbol streams.
#[cfg(feature = "lab-zstd")]
pub fn encode_lossless_lz_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    options: LzOptions,
    level: i32,
) -> Result<Vec<u8>, Error> {
    encode_file(image, meta, rows, threads, options, Coder::Zstd { level })
}

#[cfg(feature = "lab-zstd")]
pub(crate) fn supports_filter_format(channels: Channels, sample: SampleType) -> bool {
    matches!(channels, Channels::Gray | Channels::Rgb | Channels::Rgba)
        && matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F16)
}

#[cfg(feature = "lab-zstd")]
pub(crate) fn encode_shared_context_blob_for_hybrid(
    palette: Option<&[[u8; 3]]>,
    dict_bytes: Option<&[u8]>,
    level: i32,
) -> Result<Vec<u8>, Error> {
    encode_shared_context_blob(palette, dict_bytes, level)
}

#[cfg(feature = "lab-zstd")]
pub(crate) fn find_global_palette(
    pixels: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) -> Option<filter_zstd::GlobalPalette> {
    filter_zstd::GlobalPalette::find(pixels, stride, width, height)
}

#[cfg(feature = "lab-zstd")]
pub(crate) fn unit_uses_global_palette(unit: &[u8]) -> bool {
    filter_zstd::uses_global_palette(unit)
}

#[cfg(feature = "lab-zstd")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_group_candidate_for_hybrid(
    pixels: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    filter: ZstdFilter,
    level: i32,
    global_pal: Option<&filter_zstd::GlobalPalette>,
) -> Result<(filter_zstd::Candidate, Vec<u8>), Error> {
    filter_zstd::select_group_candidate_rect(
        pixels, stride, width, height, channels, sample, filter, level, global_pal,
    )
}

#[cfg(feature = "lab-zstd")]
pub(crate) fn try_train_shared_dict_for_hybrid(
    candidates: &[&filter_zstd::Candidate],
    plain_units_bytes: usize,
    palette: Option<&[[u8; 3]]>,
    level: i32,
    threads: usize,
) -> Result<Option<(Vec<u8>, Vec<Vec<u8>>)>, Error> {
    try_train_shared_dict(candidates, plain_units_bytes, palette, level, threads)
}

#[cfg(feature = "lab-zstd")]
fn encode_shared_context_blob(
    palette: Option<&[[u8; 3]]>,
    dict_bytes: Option<&[u8]>,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let mut payload = Vec::new();
    SharedZstdContext::encode(&mut payload, palette, dict_bytes, level)?;
    let mut framed = Vec::with_capacity(payload.len() + 8);
    put_varint(&mut framed, payload.len() as u64);
    framed.extend_from_slice(&payload);
    Ok(framed)
}

#[cfg(feature = "lab-zstd")]
fn try_train_shared_dict(
    candidates: &[&filter_zstd::Candidate],
    plain_units_bytes: usize,
    palette: Option<&[[u8; 3]]>,
    level: i32,
    threads: usize,
) -> Result<Option<(Vec<u8>, Vec<Vec<u8>>)>, Error> {
    let mut non_empty: Vec<&[u8]> = Vec::new();
    let mut total_body = 0usize;
    for c in candidates {
        if c.body.len() >= 128 {
            non_empty.push(&c.body);
            total_body += c.body.len();
        }
    }
    if non_empty.len() < 4 || total_body < 8 * 1024 {
        return Ok(None);
    }

    // Collect up to 192 evenly spaced chunks (256..=2048 B each) across all
    // non-empty groups so ZDICT_trainFromBuffer sees representative patterns.
    let chunk_len = (total_body / 128).clamp(256, 2048);
    let max_samples = 192usize;
    let per_group = (max_samples / non_empty.len()).max(1);
    let mut samples: Vec<&[u8]> = Vec::with_capacity(max_samples);
    for &body in &non_empty {
        if samples.len() >= max_samples {
            break;
        }
        if body.len() <= chunk_len {
            samples.push(body);
            continue;
        }
        let max_off = body.len() - chunk_len;
        if per_group == 1 {
            samples.push(&body[..chunk_len]);
        } else {
            let step = (max_off / (per_group - 1)).max(1);
            for k in 0..per_group {
                if samples.len() >= max_samples {
                    break;
                }
                let off = (k * step).min(max_off);
                samples.push(&body[off..off + chunk_len]);
            }
        }
    }
    let dict_size = (total_body / 8).clamp(2048, 32 * 1024);
    let Some(dict) = zstd_group::train_dictionary(&samples, dict_size) else {
        return Ok(None);
    };

    // Re-compress all candidates with the shared dictionary in parallel.
    let workers = threads.max(1).min(candidates.len()).max(1);
    let chunk_sz = candidates.len().div_ceil(workers);
    let ranges: Vec<(usize, usize)> = (0..candidates.len())
        .step_by(chunk_sz)
        .map(|s| (s, (s + chunk_sz).min(candidates.len())))
        .collect();
    let dict_ref = dict.as_slice();
    let chunks = crate::par::par_map(ranges, threads, |_, (start, end)| {
        let mut comp = zstd_group::GroupCompressor::with_dictionary(level, dict_ref)?;
        let mut out = Vec::with_capacity(end - start);
        for c in &candidates[start..end] {
            out.push(c.emit_with(&mut comp)?);
        }
        Ok::<_, Error>(out)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let mut dict_units = Vec::with_capacity(candidates.len());
    let mut dict_units_bytes = 0usize;
    for mut chunk in chunks {
        for u in &chunk {
            dict_units_bytes += u.len();
        }
        dict_units.append(&mut chunk);
    }

    let base_shared_len = if let Some(pal) = palette {
        encode_shared_context_blob(Some(pal), None, level)?.len()
    } else {
        0
    };
    let dict_shared_len = encode_shared_context_blob(palette, Some(&dict), level)?.len();
    if dict_shared_len + dict_units_bytes + 64 <= base_shared_len + plain_units_bytes {
        Ok(Some((dict, dict_units)))
    } else {
        Ok(None)
    }
}

/// Write a complete laboratory image using direct reversible filters over
/// single-segment Zstd group frames (`FILTER_MODE = 4`).
///
/// Supports `Gray8`, `Rgb8`, `Rgba8`, and 16-bit `U16`/`F16` (`Gray`, `Rgb`, `Rgba`).
#[cfg(feature = "lab-zstd")]
pub fn encode_lossless_zstd_filter(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    filter: ZstdFilter,
    level: i32,
) -> Result<Vec<u8>, Error> {
    let info = image.info;
    if !supports_filter_format(info.channels, info.sample) {
        return Err(Error::InvalidInput(
            "direct-Zstd filter expects Gray/Rgb/Rgba in U8/U16/F16",
        ));
    }
    info.validate_precision()?;
    let width = info.width as usize;
    let height = info.height as usize;
    let rows = (rows as usize).min(height);
    let bpp = info.channels.count() * info.sample.bytes();
    execution_cost(width as u128, rows as u128, bpp as u128, true)?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("experimental LZ image layout"))?;
    if image.pixels.len() < extent {
        return Err(Error::InvalidInput("experimental LZ source extent"));
    }
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(height.div_ceil(rows))
        .map_err(|_| Error::TooLarge)?;
    jobs.extend((0..height).step_by(rows));
    let global_pal = if filter.uses_v3_shared()
        && jobs.len() > 1
        && info.channels == Channels::Rgb
        && info.sample == SampleType::U8
    {
        filter_zstd::GlobalPalette::find(image.pixels, image.stride, width, height)
    } else {
        None
    };
    let global_pal_ref = global_pal.as_ref();
    let pairs = crate::par::par_map(jobs, threads, |_, start| {
        let group_rows = rows.min(height - start);
        filter_zstd::select_group_candidate_rect(
            &image.pixels[start * image.stride..],
            image.stride,
            width,
            group_rows,
            info.channels,
            info.sample,
            filter,
            level,
            global_pal_ref,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    let used_pal = global_pal
        .as_ref()
        .filter(|_| {
            pairs
                .iter()
                .any(|(_, u)| filter_zstd::uses_global_palette(u))
        })
        .map(|p| p.colors.as_slice());

    let plain_bytes: usize = pairs.iter().map(|(_, u)| u.len()).sum();
    let (dict_bytes, units) = if filter.uses_v3_shared() {
        let cand_refs: Vec<&filter_zstd::Candidate> = pairs.iter().map(|(c, _)| c).collect();
        if let Some((dict, dict_units)) =
            try_train_shared_dict(&cand_refs, plain_bytes, used_pal, level, threads)?
        {
            (Some(dict), dict_units)
        } else {
            (None, pairs.into_iter().map(|(_, u)| u).collect())
        }
    } else {
        (None, pairs.into_iter().map(|(_, u)| u).collect())
    };

    let mut head = Vec::new();
    let mut present =
        crate::v1::H_QUICK | crate::v1::H_QUICK_LZ_LAB | crate::v1::H_QUICK_LZ_ZSTD_LAB;
    let shared_blob = if used_pal.is_some() || dict_bytes.is_some() {
        present |= crate::v1::H_ZSTD_DICT_LAB;
        Some(encode_shared_context_blob(
            used_pal,
            dict_bytes.as_deref(),
            level,
        )?)
    } else {
        None
    };
    put_varint(&mut head, present);
    head.push(1);
    put_varint(&mut head, rows as u64);
    put_varint(&mut head, 0);
    if let Some(blob) = shared_blob {
        head.extend_from_slice(&blob);
    }
    crate::v4::emit::encode_numeric_v4_file(
        info,
        meta,
        &head,
        &units,
        crate::quick::features(crate::QuickBitSmarts::Off),
        &[],
        None,
        &NoPulse,
    )
}

/// Write a complete hybrid V4 lossless image where each group independently
/// selects between ordinary IMI lossless coding and direct reversible Zstd
/// filtering (`FILTER_MODE = 4`).
///
/// `zstd_bias_permille` controls the size threshold for picking Zstd over IMI:
/// `1000` picks strictly smaller bytes; e.g. `1020` prefers Zstd whenever its
/// group payload is within +2% of the ordinary IMI group.
#[cfg(feature = "lab-zstd")]
#[allow(clippy::too_many_arguments)]
pub fn encode_lossless_hybrid_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    imi_cfg: &crate::ImiEncoderConfig,
    threads: usize,
    filter: ZstdFilter,
    level: i32,
    zstd_bias_permille: u32,
) -> Result<Vec<u8>, Error> {
    let imi_cfg = match imi_cfg.lower() {
        crate::config::Lowered::Lossless(c) => c,
        _ => {
            return Err(Error::InvalidInput(
                "hybrid Zstd V4 requires a lossless ImiEncoderConfig",
            ));
        }
    };
    let info = image.info;
    if !supports_filter_format(info.channels, info.sample) {
        return Err(Error::InvalidInput(
            "hybrid Zstd V4 expects Gray/Rgb/Rgba in U8/U16/F16",
        ));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("hybrid Zstd V4 image layout"))?;
    if image.pixels.len() < extent {
        return Err(Error::InvalidInput("hybrid Zstd V4 source extent"));
    }
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(image.pixels, image.stride, info, &imi_cfg)?;
    let mut r = ByteReader::new(&raw_head);
    let present = r.varint()?;
    if present & (crate::v1::H_QUICK | crate::v1::H_LAB_BANK) != 0 {
        return Err(Error::InvalidInput(
            "hybrid Zstd V4 requires standard non-quick lossless config",
        ));
    }
    let head_tail = &raw_head[r.pos..];
    let mut tr = ByteReader::new(head_tail);
    let _lanes = tr.u8()?;
    let hs = tr.var_usize()?;
    let gcols = tr.var_usize()?;
    let width = info.width as usize;
    let height = info.height as usize;
    let ngroups = if gcols == 0 { 1 } else { width.div_ceil(gcols) };
    let bpp = info.channels.count() * info.sample.bytes();
    let total_groups = imi_units.len();
    let global_pal = if filter.uses_v3_shared()
        && total_groups > 1
        && info.channels == Channels::Rgb
        && info.sample == SampleType::U8
    {
        filter_zstd::GlobalPalette::find(image.pixels, image.stride, width, height)
    } else {
        None
    };
    let global_pal_ref = global_pal.as_ref();
    let jobs: Vec<(usize, Vec<u8>)> = imi_units.into_iter().enumerate().collect();
    let bias = u64::from(zstd_bias_permille.max(1));
    let selected = crate::par::par_map(jobs, threads, |_, (id, imi_unit)| {
        let gx = id % ngroups;
        let gy = id / ngroups;
        let x0 = if gcols == 0 { 0 } else { gx * gcols };
        let gw = if gcols == 0 {
            width
        } else {
            gcols.min(width - x0)
        };
        let y0 = gy * hs;
        let gh = hs.min(height - y0);
        let imi_len = 1 + imi_unit.len();
        let zstd_pair = if gw * gh <= FILTER_LIMIT {
            Some(filter_zstd::select_group_candidate_rect(
                &image.pixels[y0 * image.stride + x0 * bpp..],
                image.stride,
                gw,
                gh,
                info.channels,
                info.sample,
                filter,
                level,
                global_pal_ref,
            )?)
        } else {
            None
        };
        if let Some((cand, zstd_unit)) = zstd_pair {
            if (zstd_unit.len() as u64) * 1000 <= (imi_len as u64) * bias {
                return Ok::<_, Error>((zstd_unit.clone(), false, Some((cand, zstd_unit))));
            }
            let mut tagged = Vec::with_capacity(imi_len);
            tagged.push(0u8);
            tagged.extend_from_slice(&imi_unit);
            return Ok((tagged, true, Some((cand, zstd_unit))));
        }
        let mut tagged = Vec::with_capacity(imi_len);
        tagged.push(0u8);
        tagged.extend_from_slice(&imi_unit);
        Ok((tagged, true, None))
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    let mut imi_only = Vec::new();
    let mut units = Vec::with_capacity(selected.len());
    let mut zstd_winner_indices = Vec::new();
    let mut zstd_winner_cands = Vec::new();
    let mut zstd_winner_bytes = 0usize;
    let mut all_zstd: Option<Vec<(filter_zstd::Candidate, Vec<u8>)>> =
        (gcols == 0).then(|| Vec::with_capacity(selected.len()));
    for (idx, (unit, is_imi, zstd_opt)) in selected.into_iter().enumerate() {
        if is_imi {
            imi_only.push(unit[1..].to_vec());
        } else {
            zstd_winner_indices.push(idx);
            zstd_winner_bytes += unit.len();
        }
        units.push(unit);
        match (is_imi, zstd_opt) {
            (false, Some((cand, zu))) => {
                if let Some(ref mut list) = all_zstd {
                    list.push((cand.clone(), zu));
                }
                zstd_winner_cands.push(cand);
            }
            (true, Some((cand, zu))) => {
                if let Some(ref mut list) = all_zstd {
                    list.push((cand, zu));
                }
            }
            (_, None) => {
                all_zstd = None;
            }
        }
    }

    let zstd_wins = zstd_winner_indices.len();
    let used_pal_hybrid = global_pal
        .as_ref()
        .filter(|_| units.iter().any(|u| filter_zstd::uses_global_palette(u)))
        .map(|p| p.colors.as_slice());

    let mut hybrid_dict: Option<Vec<u8>> = None;
    if filter.uses_v3_shared() && zstd_winner_cands.len() >= 4 {
        let cand_refs: Vec<&filter_zstd::Candidate> = zstd_winner_cands.iter().collect();
        if let Some((dict, dict_units)) = try_train_shared_dict(
            &cand_refs,
            zstd_winner_bytes,
            used_pal_hybrid,
            level,
            threads,
        )? {
            for (slot, new_u) in zstd_winner_indices.iter().zip(dict_units) {
                units[*slot] = new_u;
            }
            hybrid_dict = Some(dict);
        }
    }

    let mut hybrid_present = present | crate::v1::H_HYBRID_ZSTD_LAB;
    let hybrid_shared_blob = if used_pal_hybrid.is_some() || hybrid_dict.is_some() {
        hybrid_present |= crate::v1::H_ZSTD_DICT_LAB;
        Some(encode_shared_context_blob(
            used_pal_hybrid,
            hybrid_dict.as_deref(),
            level,
        )?)
    } else {
        None
    };
    let mut hybrid_head =
        Vec::with_capacity(raw_head.len() + 2 + hybrid_shared_blob.as_ref().map_or(0, Vec::len));
    put_varint(&mut hybrid_head, hybrid_present);
    hybrid_head.extend_from_slice(head_tail);
    if let Some(ref blob) = hybrid_shared_blob {
        hybrid_head.extend_from_slice(blob);
    }

    // Build best candidate between mixed hybrid and same-geometry compact pure-Zstd.
    let mut best_file = {
        let mut emit_compact = None;
        if let Some(zstd_pairs) = all_zstd {
            let used_pal_c = global_pal
                .as_ref()
                .filter(|_| {
                    zstd_pairs
                        .iter()
                        .any(|(_, u)| filter_zstd::uses_global_palette(u))
                })
                .map(|p| p.colors.as_slice());
            let plain_c_bytes: usize = zstd_pairs.iter().map(|(_, u)| u.len()).sum();
            let (dict_c, zstd_units) = if filter.uses_v3_shared() && zstd_pairs.len() >= 4 {
                let cand_refs: Vec<&filter_zstd::Candidate> =
                    zstd_pairs.iter().map(|(c, _)| c).collect();
                if let Some((dict, du)) =
                    try_train_shared_dict(&cand_refs, plain_c_bytes, used_pal_c, level, threads)?
                {
                    (Some(dict), du)
                } else {
                    (None, zstd_pairs.into_iter().map(|(_, u)| u).collect())
                }
            } else {
                (None, zstd_pairs.into_iter().map(|(_, u)| u).collect())
            };
            let mut compact_present =
                crate::v1::H_QUICK | crate::v1::H_QUICK_LZ_LAB | crate::v1::H_QUICK_LZ_ZSTD_LAB;
            let compact_shared = if used_pal_c.is_some() || dict_c.is_some() {
                compact_present |= crate::v1::H_ZSTD_DICT_LAB;
                Some(encode_shared_context_blob(
                    used_pal_c,
                    dict_c.as_deref(),
                    level,
                )?)
            } else {
                None
            };
            let mut compact_head = Vec::new();
            put_varint(&mut compact_head, compact_present);
            compact_head.push(1);
            put_varint(&mut compact_head, hs as u64);
            put_varint(&mut compact_head, 0);
            if let Some(ref blob) = compact_shared {
                compact_head.extend_from_slice(blob);
            }
            let hybrid_est = hybrid_head.len() + units.iter().map(Vec::len).sum::<usize>();
            let compact_est = compact_head.len() + zstd_units.iter().map(Vec::len).sum::<usize>();
            if (compact_est as u64) * 1000 <= (hybrid_est as u64) * bias {
                emit_compact = Some(crate::v4::emit::encode_numeric_v4_file(
                    info,
                    meta,
                    &compact_head,
                    &zstd_units,
                    crate::quick::features(crate::QuickBitSmarts::Off),
                    &[],
                    None,
                    &NoPulse,
                )?);
            }
        }
        if let Some(compact_file) = emit_compact {
            compact_file
        } else {
            let features = crate::v1::head_features(info, &raw_head)
                .union(crate::v1::stripes_features(&imi_only));
            crate::v4::emit::encode_numeric_v4_file(
                info,
                meta,
                &hybrid_head,
                &units,
                features,
                &[],
                None,
                &NoPulse,
            )?
        }
    };

    // Whole-image single-group fallback (when pixels <= FILTER_LIMIT) and
    // coarser direct-Zstd group fallback (when multi-group images benefit from
    // larger Zstd / Block2D / GlobalPalette windows than IMI's stripe height).
    let pixels = width.saturating_mul(height);
    if pixels <= FILTER_LIMIT && (height > hs || gcols != 0) {
        let single_file =
            encode_lossless_zstd_filter(image, meta, height as u32, threads, filter, level)?;
        if (single_file.len() as u64) * 1000 <= (best_file.len() as u64) * bias {
            best_file = single_file;
        }
    } else if filter.uses_v3_shared()
        && pixels > FILTER_LIMIT
        && (zstd_wins * 4 >= total_groups || global_pal.is_some())
    {
        let coarse_rows = if global_pal.is_some() || pixels <= 4_194_304 {
            (FILTER_LIMIT / width).max(1).min(height)
        } else {
            (262_144 / width)
                .max(1)
                .min(FILTER_LIMIT / width)
                .min(height)
        };
        if coarse_rows != hs || gcols != 0 {
            let coarse_file = encode_lossless_zstd_filter(
                image,
                meta,
                coarse_rows as u32,
                threads,
                filter,
                level,
            )?;
            if (coarse_file.len() as u64) * 1000 <= (best_file.len() as u64) * bias {
                best_file = coarse_file;
            }
        }
    }

    Ok(best_file)
}

fn encode_file(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    options: LzOptions,
    coder: Coder,
) -> Result<Vec<u8>, Error> {
    let info = image.info;
    if info.channels != Channels::Rgb || info.sample != SampleType::U8 {
        return Err(Error::InvalidInput("experimental LZ expects RGB8"));
    }
    info.validate_precision()?;
    let width = info.width as usize;
    let height = info.height as usize;
    let rows = (rows as usize).min(height);
    let zstd = coder.tag() == ZSTD;
    execution_cost(width as u128, rows as u128, 3, zstd)?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("experimental LZ image layout"))?;
    if image.pixels.len() < extent {
        return Err(Error::InvalidInput("experimental LZ source extent"));
    }
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(height.div_ceil(rows))
        .map_err(|_| Error::TooLarge)?;
    jobs.extend((0..height).step_by(rows));
    let units = crate::par::par_map(jobs, threads, |_, start| {
        let group_rows = rows.min(height - start);
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(group_rows * width)
            .map_err(|_| Error::TooLarge)?;
        for y in start..start + group_rows {
            let start = y * image.stride;
            pixels.extend(
                image.pixels[start..start + width * 3]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .copied()
                    .map(pack),
            );
        }
        encode_group_with(&pixels, width, options, coder)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let mut head = Vec::new();
    let mut present = crate::v1::H_QUICK | crate::v1::H_QUICK_LZ_LAB;
    if zstd {
        present |= crate::v1::H_QUICK_LZ_ZSTD_LAB;
    }
    put_varint(&mut head, present);
    head.push(1);
    put_varint(&mut head, rows as u64);
    put_varint(&mut head, 0);
    crate::v4::emit::encode_numeric_v4_file(
        info,
        meta,
        &head,
        &units,
        crate::quick::features(crate::QuickBitSmarts::Off),
        &[],
        None,
        &NoPulse,
    )
}

pub(crate) fn execution_cost(
    width: u128,
    rows: u128,
    bpp: u128,
    zstd: bool,
) -> Result<(u128, u128), Error> {
    let pixels = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let max_pixels = if zstd { FILTER_LIMIT } else { LIMIT } as u128;
    if pixels == 0 || pixels > max_pixels {
        return Err(Error::TooLarge);
    }
    let raw = pixels.checked_mul(bpp.max(3)).ok_or(Error::TooLarge)?;
    // Transformed u32 history (MODE=3) or decompressed planes + L1 ring buffer
    // (FILTER_MODE=4), plus fixed entropy scratch and strided output row.
    let mut bytes = 4 * pixels + 256 * 1024 + width * bpp * 2;
    let mut work = 32 * pixels + 64 * 1024 + 2 * rows;
    if zstd {
        // Expanded symbols/planes, decoder context, and the portable decoder's
        // ring, literals and sequence workspace. The packet caps the frame window.
        bytes += raw.max(4 * pixels) + 6 * 1024 * 1024;
        work += 12 * raw + 128 * 1024;
    }
    Ok((bytes, work))
}

pub(crate) fn filter_execution_cost(
    width: u128,
    rows: u128,
    bpp: u128,
) -> Result<(u128, u128), Error> {
    let pixels = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    if pixels == 0 || pixels > FILTER_LIMIT as u128 {
        return Err(Error::TooLarge);
    }
    let raw = pixels.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let bytes = raw + width * bpp * 2 + 6 * 1024 * 1024;
    let work = 12 * raw + 128 * 1024 + rows;
    Ok((bytes, work))
}

#[inline]
fn pack([r, g, b]: [u8; 3]) -> u32 {
    u32::from_le_bytes([r, g, b, 0])
}

#[inline]
fn unpack(c: u32) -> [u8; 3] {
    let [r, g, b, _] = c.to_le_bytes();
    [r, g, b]
}

#[derive(Clone, Copy, Default)]
struct Color {
    green: bool,
    // Fixed point (Q4), applied to green and to the transformed red.
    cross: [i8; 3],
}

#[inline]
fn mix(factor: i8, value: u8) -> u8 {
    ((i16::from(factor) * i16::from(value)) >> 4) as u8
}

impl Color {
    #[inline]
    fn forward(self, c: u32) -> u32 {
        let [mut r, g, mut b] = unpack(c);
        if self.green {
            r = r.wrapping_sub(g);
            b = b.wrapping_sub(g);
        }
        r = r.wrapping_sub(mix(self.cross[0], g));
        b = b
            .wrapping_sub(mix(self.cross[1], g))
            .wrapping_sub(mix(self.cross[2], r));
        pack([r, g, b])
    }

    #[inline]
    fn inverse(self, c: u32) -> [u8; 3] {
        let [r, g, b] = unpack(c);
        let mut b = b
            .wrapping_add(mix(self.cross[2], r))
            .wrapping_add(mix(self.cross[1], g));
        let mut r = r.wrapping_add(mix(self.cross[0], g));
        if self.green {
            r = r.wrapping_add(g);
            b = b.wrapping_add(g);
        }
        [r, g, b]
    }
}

fn color_model(pixels: &[u32], options: LzOptions) -> Color {
    let mut model = Color {
        green: options.subtract_green,
        cross: [0; 3],
    };
    if options.cross_color {
        for (parameter, channel) in [(0, 0), (1, 2), (2, 2)] {
            let mut best = (u64::MAX, 0);
            for factor in [0, -16, -8, -4, 4, 8, 16, 24, 32] {
                model.cross[parameter] = factor;
                let score = pixels
                    .windows(2)
                    .step_by(17)
                    .map(|pair| {
                        let a = unpack(model.forward(pair[0]))[channel];
                        let b = unpack(model.forward(pair[1]))[channel];
                        u64::from(a.wrapping_sub(b).cast_signed().unsigned_abs())
                    })
                    .sum();
                if score < best.0 {
                    best = (score, factor);
                }
            }
            model.cross[parameter] = best.1;
        }
    }
    model
}

fn make_palette(pixels: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut entries = BTreeMap::new();
    for &pixel in pixels {
        entries.entry(pixel).or_insert(0u32);
        if entries.len() > 256 {
            return None;
        }
    }
    let mut palette = Vec::with_capacity(entries.len());
    for (&color, index) in &mut entries {
        *index = palette.len() as u32;
        palette.push(color);
    }
    let indices = pixels.iter().map(|c| entries[c]).collect();
    Some((palette, indices))
}

#[derive(Clone, Copy)]
struct Cell {
    predictor: u8,
    table: usize,
}

#[inline]
fn cell(map: &[u8], x: usize, y: usize, columns: usize) -> Cell {
    let value = if map.is_empty() {
        0
    } else {
        map[(y / TILE) * columns + x / TILE]
    };
    Cell {
        predictor: value & 7,
        table: (value as usize >> 3) * TABLES_PER_GROUP,
    }
}

#[inline]
fn prediction(pixels: &[u32], i: usize, x: usize, y: usize, width: usize, mode: u8) -> [u8; 3] {
    if mode == 0 {
        return [0; 3];
    }
    if y == 0 {
        return if x == 0 {
            [0; 3]
        } else {
            unpack(pixels[i - 1])
        };
    }
    let n = unpack(pixels[i - width]);
    if x == 0 {
        return n;
    }
    let w = unpack(pixels[i - 1]);
    if mode == P_W + 1 {
        return w;
    }
    let nw = unpack(pixels[i - width - 1]);
    core::array::from_fn(|c| {
        predict::predict(mode - 1, w[c] as u32, n[c] as u32, nw[c] as u32, 0, 255) as u8
    })
}

fn cell_map(pixels: &[u32], width: usize, flags: u8, channels: usize) -> Vec<u8> {
    if flags & (PREDICT | SPATIAL) == 0 {
        return Vec::new();
    }
    let height = pixels.len() / width;
    let mut scores = Vec::with_capacity(width.div_ceil(TILE) * height.div_ceil(TILE));
    for sy in (0..height).step_by(TILE) {
        for sx in (0..width).step_by(TILE) {
            let modes = [P_W + 1, P_N + 1, P_MED + 1, P_PAETH + 1];
            let mut best = (u32::MAX, 0);
            let candidates = if flags & PREDICT == 0 {
                &[][..]
            } else {
                &modes[..]
            };
            for mode in core::iter::once(0).chain(candidates.iter().copied()) {
                let mut score = 0;
                for y in (sy..(sy + TILE).min(height)).step_by(2) {
                    for x in (sx..(sx + TILE).min(width)).step_by(2) {
                        let i = y * width + x;
                        let expected = prediction(pixels, i, x, y, width, mode);
                        for (a, b) in unpack(pixels[i]).into_iter().zip(expected).take(channels) {
                            let mag = a.wrapping_sub(b).cast_signed().unsigned_abs() as u32;
                            score += (1 + mag).ilog2();
                        }
                    }
                }
                if score < best.0 {
                    best = (score, mode);
                }
            }
            scores.push(best);
        }
    }
    let threshold = if flags & SPATIAL != 0 {
        let mut ordered: Vec<_> = scores.iter().map(|&(cost, _)| cost).collect();
        let middle = ordered.len() / 2;
        Some(*ordered.select_nth_unstable(middle).1)
    } else {
        None
    };
    scores
        .into_iter()
        .map(|(cost, mode)| mode | (u8::from(threshold.is_some_and(|limit| cost > limit)) << 3))
        .collect()
}

fn offsets(width: usize) -> [usize; LOCAL] {
    let mut distances = [0; LOCAL];
    let mut n = 0;
    for radius in 1..=8usize {
        for dy in 0..=radius {
            let dx = radius - dy;
            let center = dy * width;
            distances[n] = center + dx;
            n += 1;
            if dx != 0 && dy != 0 {
                distances[n] = center.saturating_sub(dx);
                n += 1;
            }
        }
    }
    debug_assert_eq!(n, LOCAL);
    distances
}

#[inline]
fn prefix(value: usize) -> (u8, u32, u32) {
    if value < 8 {
        return (value as u8, 0, 0);
    }
    let bits = value.ilog2() - 1;
    let top = (value >> bits) - 2;
    let token = 8 + 2 * (bits - 2) + top as u32;
    (token as u8, (value & ((1 << bits) - 1)) as u32, bits)
}

#[inline]
fn suffix(token: u8, extra: &mut BitReader<'_>) -> Result<usize, Error> {
    if token < 8 {
        return Ok(token as usize);
    }
    let tail = u32::from(token - 8);
    let bits = tail / 2 + 2;
    if bits > LIMIT.ilog2() {
        return Err(Error::Corrupt("experimental LZ prefix range"));
    }
    Ok((((2 + (tail & 1)) as usize) << bits) | extra.read_refill(bits) as usize)
}

#[inline]
fn color_hash(value: u32) -> usize {
    (value.wrapping_mul(0x1e35_a7bd) >> 26) as usize
}

#[inline]
fn hash_match(input: &[u32], offset: usize) -> usize {
    let h = input[offset] ^ input[offset + 1].rotate_left(9) ^ input[offset + 2].rotate_left(18);
    (h.wrapping_mul(0x9e37_79b1) >> 15) as usize
}

fn pixel_add(residual: [u8; 3], expected: [u8; 3]) -> u32 {
    pack(core::array::from_fn(|c| {
        residual[c].wrapping_add(expected[c])
    }))
}

struct Search {
    previous: Vec<u32>,
    near: Vec<u8>,
    width: usize,
}

impl Search {
    fn new(pixels: &[u32], width: usize, mode: LzDistance) -> Self {
        let mut previous = Vec::new();
        let mut near = Vec::new();
        if mode != LzDistance::Off {
            let mut heads = vec![UNUSED; 1 << 17];
            previous.resize(pixels.len().saturating_sub(2), UNUSED);
            for (i, link) in previous.iter_mut().enumerate() {
                let bucket = &mut heads[hash_match(pixels, i)];
                *link = core::mem::replace(bucket, i as u32);
            }
        }
        if mode == LzDistance::TwoDimensional {
            near.resize(8 * width + 9, u8::MAX);
            for (i, d) in offsets(width).into_iter().enumerate().rev() {
                near[d] = i as u8;
            }
        }
        Self {
            previous,
            near,
            width,
        }
    }

    #[inline]
    fn distance(&self, distance: usize) -> usize {
        if self.near.is_empty() {
            distance - 1
        } else if let Some(&code) = self.near.get(distance).filter(|&&v| v != u8::MAX) {
            code as usize
        } else {
            distance - 1 + LOCAL
        }
    }

    fn best(
        &self,
        pixels: &[u32],
        at: usize,
        table: usize,
        literal_price: f64,
        prices: &Prices,
    ) -> (usize, usize, f64) {
        let Some(&head) = self.previous.get(at) else {
            return (0, 0, 0.0);
        };
        let max = pixels.len() - at;
        let copy_price = prices.get(table, MATCH);
        let mut best = (0, 0, 0.0);
        let mut probe = |prev: usize| {
            let distance = at - prev;
            let n = common_prefix(&pixels[prev..][..max], &pixels[at..]);
            if n >= 3 {
                let code = self.distance(distance);
                let (l, _, le) = prefix(n - 3);
                let (d, _, de) = prefix(code);
                let gain = n as f64 * literal_price
                    - copy_price
                    - prices.get(table + LENGTH_TABLE, l)
                    - prices.get(table + DISTANCE_TABLE, d)
                    - f64::from(le + de);
                if gain > best.2 {
                    best = (n, code, gain);
                }
            }
            n == max
        };
        for d in [1, self.width.saturating_sub(1), self.width, self.width + 1] {
            if d != 0 && d <= at && probe(at - d) {
                return best;
            }
        }
        let mut link = head;
        for _ in 0..8 {
            if link == UNUSED || probe(link as usize) {
                break;
            }
            link = self.previous[link as usize];
        }
        best
    }
}

#[inline]
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    let chunk = a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0);
    let n = chunk.take_while(|(x, y)| x == y).count() * 8;
    n + a[n..]
        .iter()
        .zip(&b[n..])
        .take_while(|(x, y)| x == y)
        .count()
}

struct Prices {
    by_symbol: Vec<[f64; 256]>,
    by_literal: [f64; 2],
}

impl Prices {
    fn initial(indexed: bool) -> Self {
        Self {
            by_symbol: Vec::new(),
            by_literal: [if indexed { 5.0 } else { 12.0 }; 2],
        }
    }

    fn learned(hist: &[Histogram], channels: usize) -> Self {
        let by_symbol: Vec<[f64; 256]> = hist
            .iter()
            .map(|h| {
                let total = h.iter().sum::<u64>() as f64;
                h.map(|n| crate::mathx::log2((total + 64.0) / (n as f64 + 0.25)))
            })
            .collect();
        let mut by_literal = [0.; 2];
        for (group, h) in hist.as_chunks::<TABLES_PER_GROUP>().0.iter().enumerate() {
            let first = group * TABLES_PER_GROUP;
            let mut average = by_symbol[first][LITERAL as usize];
            for c in 1..=channels {
                let n = h[c].iter().sum::<u64>().max(1) as f64;
                average += h[c]
                    .iter()
                    .zip(&by_symbol[first + c])
                    .map(|(&count, &price)| count as f64 * price / n)
                    .sum::<f64>();
            }
            by_literal[group] = average.max(0.5);
        }
        Self {
            by_symbol,
            by_literal,
        }
    }

    #[inline]
    fn get(&self, table: usize, symbol: u8) -> f64 {
        self.by_symbol.get(table).map_or_else(
            || {
                if table.is_multiple_of(TABLES_PER_GROUP) {
                    2.0
                } else {
                    6.0
                }
            },
            |p| p[symbol as usize],
        )
    }
}

fn schedule(
    pixels: &[u32],
    width: usize,
    flags: u8,
    channels: usize,
    map: &[u8],
    search: &Search,
    prices: &Prices,
) -> (Vec<Symbol>, Vec<u8>) {
    let mut symbols = Vec::new();
    let mut extra = BitWriter::new();
    let mut cache = [UNUSED; CACHE_SIZE];
    let columns = width.div_ceil(TILE);
    let use_cache = flags & COLOR_CACHE != 0;
    let mut at = 0;
    while at < pixels.len() {
        let x = at % width;
        let y = at / width;
        let current = cell(map, x, y, columns);
        let table = current.table;
        let value = pixels[at];
        let hash = color_hash(value);
        let expected = prediction(pixels, at, x, y, width, current.predictor);
        let residual = unpack(value);
        let residual = core::array::from_fn::<_, 3, _>(|c| residual[c].wrapping_sub(expected[c]));
        let (len, code, _) = search.best(
            pixels,
            at,
            table,
            prices.by_literal[table / TABLES_PER_GROUP],
            prices,
        );
        let mut emit = |kind, value| {
            symbols.push(Symbol {
                table: table + kind,
                value,
            })
        };
        if len != 0 {
            emit(0, MATCH);
            let (length, l_bits, l_count) = prefix(len - 3);
            let (dist, d_bits, d_count) = prefix(code);
            emit(LENGTH_TABLE, length);
            emit(DISTANCE_TABLE, dist);
            extra.put(l_bits, l_count);
            extra.put(d_bits, d_count);
            if use_cache {
                for &p in &pixels[at..at + len] {
                    cache[color_hash(p)] = p;
                }
            }
            at += len;
        } else {
            let literal_cost = prices.get(table, LITERAL)
                + residual[..channels]
                    .iter()
                    .enumerate()
                    .map(|(c, &r)| prices.get(table + c + 1, r))
                    .sum::<f64>();
            let cache_cost = prices.get(table, CACHE) + prices.get(table + CACHE_TABLE, hash as u8);
            if use_cache && cache[hash] == value && cache_cost < literal_cost {
                emit(0, CACHE);
                emit(CACHE_TABLE, hash as u8);
            } else {
                emit(0, LITERAL);
                for (c, &r) in residual[..channels].iter().enumerate() {
                    emit(c + 1, r);
                }
                if use_cache {
                    cache[hash] = value;
                }
            }
            at += 1;
        }
    }
    (symbols, extra.finish())
}

fn entropy_candidate(
    head: &[u8],
    symbols: &[Symbol],
    extra: &[u8],
    hist: &[Histogram],
    coder: Coder,
) -> Result<Vec<u8>, Error> {
    let mut out = head.to_vec();
    put_varint(&mut out, extra.len() as u64);
    out.extend_from_slice(extra);
    match coder {
        Coder::Native { ans } => entropy::write(&mut out, symbols, hist, ans),
        #[cfg(feature = "lab-zstd")]
        Coder::Zstd { level } => {
            let literals = head[2] & 3 == 0 && head[1] & COLOR_CACHE == 0;
            zstd_group::write(&mut out, symbols, hist, literals, level)?;
        }
    }
    Ok(out)
}

struct GroupPlan {
    head: Vec<u8>,
    map: Vec<u8>,
    channels: usize,
    tables: usize,
}

fn group_plan(
    pixels: &[u32],
    width: usize,
    palette: &[u32],
    options: LzOptions,
    model: Color,
    coder: Coder,
) -> GroupPlan {
    let mut flags = options.flags();
    if palette.is_empty() {
        flags &= !PALETTE;
    } else {
        flags &= !(GREEN | CROSS);
    }
    let channels = if palette.is_empty() { 3 } else { 1 };
    let map = cell_map(pixels, width, flags, channels);
    let tables = TABLES_PER_GROUP * if options.spatial_models { 2 } else { 1 };
    let mut head = vec![MODE, flags, options.distance as u8 | coder.tag()];
    if flags & CROSS != 0 {
        head.extend(model.cross.map(i8::cast_unsigned));
    }
    if !palette.is_empty() {
        head.push((palette.len() - 1) as u8);
        for &pixel in palette {
            head.extend(unpack(pixel));
        }
    }
    head.extend_from_slice(&map);
    GroupPlan {
        head,
        map,
        channels,
        tables,
    }
}

fn encode_variant(
    pixels: &[u32],
    width: usize,
    palette: &[u32],
    options: LzOptions,
    model: Color,
    coder: Coder,
) -> Result<Vec<u8>, Error> {
    let GroupPlan {
        head,
        map,
        channels,
        tables,
    } = group_plan(pixels, width, palette, options, model, coder);
    let search = Search::new(pixels, width, options.distance);
    let flags = head[1];
    let initial_prices = Prices::initial(channels == 1);
    let (symbols, extra) = schedule(
        pixels,
        width,
        flags,
        channels,
        &map,
        &search,
        &initial_prices,
    );
    let hist = entropy::counts(&symbols, tables);
    let mut out = entropy_candidate(&head, &symbols, &extra, &hist, coder)?;
    if flags & COLOR_CACHE != 0 || options.distance != LzDistance::Off {
        let prices = Prices::learned(&hist, channels);
        let (syms, extra) = schedule(pixels, width, flags, channels, &map, &search, &prices);
        let hist = entropy::counts(&syms, tables);
        let candidate = entropy_candidate(&head, &syms, &extra, &hist, coder)?;
        if candidate.len() < out.len() {
            out = candidate;
        }
    }
    Ok(out)
}

#[cfg(test)]
fn encode_group(pixels: &[u32], width: usize, options: LzOptions) -> Result<Vec<u8>, Error> {
    encode_group_with(pixels, width, options, Coder::Native { ans: options.ans })
}

fn encode_group_with(
    pixels: &[u32],
    width: usize,
    options: LzOptions,
    coder: Coder,
) -> Result<Vec<u8>, Error> {
    let model = color_model(pixels, options);
    let transformed;
    let input = if options.subtract_green || options.cross_color {
        transformed = pixels.iter().map(|&p| model.forward(p)).collect::<Vec<_>>();
        transformed.as_slice()
    } else {
        pixels
    };
    let mut compressed = encode_variant(input, width, &[], options, model, coder)?;
    if options.palette
        && let Some((palette, indices)) = make_palette(pixels)
    {
        let candidate =
            encode_variant(&indices, width, &palette, options, Color::default(), coder)?;
        if candidate.len() < compressed.len() {
            compressed = candidate;
        }
    }
    Ok(compressed)
}

#[derive(Default)]
pub(crate) struct Scratch {
    history: Vec<u32>,
    #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
    zstd: zstd_group::Scratch,
}

enum Reader<'a> {
    Native(entropy::Reader<'a>),
    #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
    Zstd(zstd_group::Reader<'a>),
    #[cfg(feature = "lab-zstd")]
    Replay(core::slice::Iter<'a, Symbol>),
}

impl Reader<'_> {
    fn read(&mut self, table: usize) -> Result<u8, Error> {
        match self {
            Self::Native(r) => r.read(table),
            #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
            Self::Zstd(r) => r.read(table),
            #[cfg(feature = "lab-zstd")]
            Self::Replay(r) => r
                .next()
                .filter(|symbol| symbol.table == table)
                .map(|symbol| symbol.value)
                .ok_or(Error::Corrupt("experimental LZ replay symbol")),
        }
    }

    fn finish(&mut self) -> Result<(), Error> {
        match self {
            Self::Native(r) => r.finish(),
            #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
            Self::Zstd(r) => r.finish(),
            #[cfg(feature = "lab-zstd")]
            Self::Replay(r) if r.len() == 0 => Ok(()),
            #[cfg(feature = "lab-zstd")]
            Self::Replay(_) => Err(Error::Corrupt("experimental LZ replay extent")),
        }
    }
}

struct Group<'a> {
    width: usize,
    height: usize,
    flags: u8,
    distance: LzDistance,
    palette: [u32; 256],
    palette_len: usize,
    model: Color,
    cells: &'a [u8],
    extra: BitReader<'a>,
    extra_len: usize,
    coder: Reader<'a>,
    literals: bool,
}

impl<'a> Group<'a> {
    fn new(
        width: usize,
        height: usize,
        bytes: &'a [u8],
        zstd: bool,
        #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
        scratch: &'a mut zstd_group::Scratch,
    ) -> Result<Self, Error> {
        Self::new_with_reader(width, height, bytes, zstd, |r, tables, ans| {
            if zstd {
                #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
                return Ok(Reader::Zstd(scratch.read(r, tables, width * height)?));
                #[cfg(not(any(feature = "lab-zstd", feature = "lab-zenzstd")))]
                return Err(Error::Unsupported("experimental LZ Zstd groups"));
            }
            Ok(Reader::Native(entropy::Reader::new(r, tables, ans)?))
        })
    }

    fn new_with_reader(
        width: usize,
        height: usize,
        bytes: &'a [u8],
        zstd: bool,
        read: impl FnOnce(&mut ByteReader<'a>, usize, bool) -> Result<Reader<'a>, Error>,
    ) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        if r.u8()? != MODE {
            return Err(Error::Corrupt("experimental LZ group mode"));
        }
        let flags = r.u8()?;
        let coding = r.u8()?;
        if flags & !63 != 0
            || coding & !15 != 0
            || (coding & ZSTD != 0) != zstd
            || zstd && coding & 4 != 0
            || flags & PALETTE != 0 && flags & (GREEN | CROSS) != 0
        {
            return Err(Error::Corrupt("experimental LZ group options"));
        }
        let distance = match coding & 3 {
            0 => LzDistance::Off,
            1 => LzDistance::Linear,
            2 => LzDistance::TwoDimensional,
            _ => return Err(Error::Corrupt("experimental LZ distance mode")),
        };
        let mut model = Color {
            green: flags & GREEN != 0,
            cross: [0; 3],
        };
        if flags & CROSS != 0 {
            model.cross = r.bytes(3)?.as_chunks::<3>().0[0].map(u8::cast_signed);
        }
        let mut palette = [0; 256];
        let mut palette_len = 0;
        if flags & PALETTE != 0 {
            palette_len = r.u8()? as usize + 1;
            for (color, values) in palette
                .iter_mut()
                .zip(r.bytes(3 * palette_len)?.as_chunks::<3>().0)
            {
                *color = pack(*values);
            }
        }
        let cells = if flags & (PREDICT | SPATIAL) == 0 {
            &[][..]
        } else {
            let cells = r.bytes(width.div_ceil(TILE) * height.div_ceil(TILE))?;
            let max_predictor = if flags & PREDICT == 0 {
                0
            } else {
                predict::NUM_PREDICTORS
            };
            let max_group = u8::from(flags & SPATIAL != 0);
            if cells
                .iter()
                .any(|&c| c & 7 > max_predictor || c >> 3 > max_group)
            {
                return Err(Error::Corrupt("experimental LZ spatial map"));
            }
            cells
        };
        let extra_len = r.var_usize()?;
        let extra = BitReader::new(r.bytes(extra_len)?);
        let tables = TABLES_PER_GROUP * if flags & SPATIAL != 0 { 2 } else { 1 };
        let coder = read(&mut r, tables, coding & 4 != 0)?;
        if r.remaining() != 0 {
            return Err(Error::Corrupt("experimental LZ group trailing bytes"));
        }
        Ok(Self {
            width,
            height,
            flags,
            distance,
            palette,
            palette_len,
            model,
            cells,
            extra,
            extra_len,
            coder,
            literals: zstd && distance == LzDistance::Off && flags & COLOR_CACHE == 0,
        })
    }

    fn reconstruct(
        mut self,
        output: &mut [u8],
        stride: usize,
        history: &mut Vec<u32>,
        mut check_row: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let end = self.width * self.height;
        #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
        if self.literals
            && self.cells.is_empty()
            && self.palette_len == 0
            && let Reader::Zstd(coder) = &mut self.coder
        {
            let red = coder.take_plane(1, end)?;
            let green = coder.take_plane(2, end)?;
            let blue = coder.take_plane(3, end)?;
            coder.finish()?;
            entropy::finish_bits(&mut self.extra, self.extra_len)?;
            let width = self.width;
            let row_bytes = width * 3;
            for y in 0..self.height {
                check_row()?;
                let start = y * width;
                let colors = red[start..start + width]
                    .iter()
                    .zip(&green[start..start + width])
                    .zip(&blue[start..start + width]);
                let pixels = output[y * stride..][..row_bytes].as_chunks_mut::<3>().0;
                if self.flags & CROSS != 0 {
                    for (dst, ((&r, &g), &b)) in pixels.iter_mut().zip(colors) {
                        *dst = self.model.inverse(pack([r, g, b]));
                    }
                } else if self.flags & GREEN != 0 {
                    for (dst, ((&r, &g), &b)) in pixels.iter_mut().zip(colors) {
                        *dst = [r.wrapping_add(g), g, b.wrapping_add(g)];
                    }
                } else {
                    for (dst, ((&r, &g), &b)) in pixels.iter_mut().zip(colors) {
                        *dst = [r, g, b];
                    }
                }
            }
            return Ok(());
        }
        history.clear();
        history
            .try_reserve_exact(end)
            .map_err(|_| Error::TooLarge)?;
        let mut cache = [UNUSED; CACHE_SIZE];
        let use_cache = self.flags & COLOR_CACHE != 0;
        let columns = self.width.div_ceil(TILE);
        let local = if self.distance == LzDistance::TwoDimensional {
            offsets(self.width)
        } else {
            [0; LOCAL]
        };
        let mut until_check = 0;
        while history.len() < end {
            let at = history.len();
            if at >= until_check {
                check_row()?;
                until_check = at + self.width;
            }
            let (x, y) = if self.cells.is_empty() {
                (0, 0)
            } else {
                (at % self.width, at / self.width)
            };
            let current = cell(self.cells, x, y, columns);
            let table = current.table;
            let token = if self.literals {
                LITERAL
            } else {
                self.coder.read(table)?
            };
            match token {
                LITERAL => {
                    let mut residual = [0; 3];
                    let channels = if self.palette_len == 0 { 3 } else { 1 };
                    for (c, r) in residual[..channels].iter_mut().enumerate() {
                        *r = self.coder.read(table + c + 1)?;
                    }
                    let expected = prediction(history, at, x, y, self.width, current.predictor);
                    let value = pixel_add(residual, expected);
                    if self.palette_len != 0 && value as usize >= self.palette_len {
                        return Err(Error::Corrupt("experimental LZ palette index"));
                    }
                    history.push(value);
                    if use_cache {
                        cache[color_hash(value)] = value;
                    }
                }
                CACHE if use_cache => {
                    let code = self.coder.read(table + CACHE_TABLE)? as usize;
                    let value = cache
                        .get(code)
                        .copied()
                        .filter(|&v| v != UNUSED)
                        .ok_or(Error::Corrupt("experimental LZ cache reference"))?;
                    history.push(value);
                }
                MATCH if self.distance != LzDistance::Off => {
                    let len = suffix(self.coder.read(table + LENGTH_TABLE)?, &mut self.extra)? + 3;
                    let code = suffix(self.coder.read(table + DISTANCE_TABLE)?, &mut self.extra)?;
                    let distance = if self.distance == LzDistance::Linear {
                        code + 1
                    } else if code < LOCAL {
                        local[code]
                    } else {
                        code - LOCAL + 1
                    };
                    if distance == 0 || distance > at || len > end - at || self.extra.overrun() {
                        return Err(Error::Corrupt("experimental LZ match extent"));
                    }
                    let src = at - distance;
                    let take = len.min(distance);
                    history.extend_from_within(src..src + take);
                    let mut copied = take;
                    while copied < len {
                        let next = copied.min(len - copied);
                        history.extend_from_within(at..at + next);
                        copied += next;
                    }
                    if use_cache {
                        for &value in &history[at + len - take..at + len] {
                            cache[color_hash(value)] = value;
                        }
                    }
                }
                _ => return Err(Error::Corrupt("experimental LZ token")),
            }
        }
        self.coder.finish()?;
        entropy::finish_bits(&mut self.extra, self.extra_len)?;
        let row = self.width * 3;
        for (y, colors) in history.chunks_exact(self.width).enumerate() {
            check_row()?;
            let line = &mut output[y * stride..][..row];
            let target = line.as_chunks_mut::<3>().0;
            if self.palette_len != 0 {
                for (dst, &index) in target.iter_mut().zip(colors) {
                    *dst = unpack(self.palette[index as usize]);
                }
            } else if self.flags & (GREEN | CROSS) == 0 {
                for (dst, &color) in target.iter_mut().zip(colors) {
                    *dst = unpack(color);
                }
            } else if self.flags & CROSS == 0 {
                for (dst, &color) in target.iter_mut().zip(colors) {
                    let [r, g, b] = unpack(color);
                    *dst = [r.wrapping_add(g), g, b.wrapping_add(g)];
                }
            } else {
                for (dst, &color) in target.iter_mut().zip(colors) {
                    *dst = self.model.inverse(color);
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_filter_group(
    (width, height): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    shared: Option<&SharedZstdContext>,
    check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if width.saturating_mul(height) > FILTER_LIMIT {
        return Err(Error::TooLarge);
    }
    filter_zstd::decode(
        (width, height),
        channels,
        sample,
        bytes,
        output,
        stride,
        scratch,
        shared,
        check_row,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    (width, height): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    zstd: bool,
    scratch: &mut Scratch,
    #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))] shared: Option<&SharedZstdContext>,
    check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
    if zstd && bytes.first() == Some(&filter_zstd::FILTER_MODE) {
        return filter_zstd::decode(
            (width, height),
            channels,
            sample,
            bytes,
            output,
            stride,
            &mut scratch.zstd,
            shared,
            check_row,
        );
    }
    if channels != Channels::Rgb || sample != SampleType::U8 || width * height > LIMIT {
        return Err(Error::Corrupt("experimental LZ mode 3 requires RGB8"));
    }
    Group::new(
        width,
        height,
        bytes,
        zstd,
        #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
        &mut scratch.zstd,
    )?
    .reconstruct(output, stride, &mut scratch.history, check_row)
}

#[cfg(test)]
mod tests;
