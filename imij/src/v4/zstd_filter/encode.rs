use super::*;
#[cfg(any(feature = "lab", test))]
use crate::v1::EncodeConfig;
use crate::v1::{H_LAB_BANK, H_QUICK, H_ZSTD_DICT, H_ZSTD_GROUPS};
#[cfg(any(feature = "lab", test))]
use crate::v4::{GROUP_TAG_BASELINE, GROUP_TAG_ZSTD};

type GroupRect = (usize, usize, usize, usize);

pub(crate) fn prefix_tag(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + body.len());
    out.push(tag);
    out.extend_from_slice(body);
    out
}

pub(crate) struct BaselineGroups {
    pub(crate) present: u64,
    pub(crate) head: Vec<u8>,
    pub(crate) body_start: usize,
    pub(crate) lanes: usize,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) units: Vec<Vec<u8>>,
    pub(crate) rects: Vec<GroupRect>,
}

impl BaselineGroups {
    pub(crate) fn from_parts(
        info: &crate::ImageInfo,
        head: Vec<u8>,
        units: Vec<Vec<u8>>,
    ) -> Result<Self, Error> {
        let mut reader = ByteReader::new(&head);
        let present = reader.varint()?;
        if present & (H_QUICK | H_LAB_BANK) != 0 {
            return Err(Error::InvalidInput(
                "hybrid Zstd requires an ordinary lossless base",
            ));
        }
        let body_start = reader.pos;
        let lanes = reader.u8()? as usize;
        let rows = reader.var_usize()?;
        let columns = reader.var_usize()?;
        let width = info.width as usize;
        let height = info.height as usize;
        let group_width = if columns == 0 { width } else { columns };
        let groups_across = width.div_ceil(group_width);
        let rects = (0..units.len())
            .map(|id| {
                let x = (id % groups_across) * group_width;
                let y = (id / groups_across) * rows;
                (x, y, group_width.min(width - x), rows.min(height - y))
            })
            .collect();
        Ok(Self {
            present,
            head,
            body_start,
            lanes,
            rows,
            columns,
            units,
            rects,
        })
    }

    #[cfg(any(feature = "lab", test))]
    pub(crate) fn new(
        image: ImageRef<'_>,
        config: &EncodeConfig,
        pulse: &dyn Pulse,
    ) -> Result<Self, Error> {
        let (head, units) = crate::v1::encode_v4_parts_for_hybrid(
            image.pixels,
            image.stride,
            image.info,
            config,
            pulse,
        )?;
        Self::from_parts(image.info, head, units)
    }

    pub(crate) fn features(&self, info: &crate::ImageInfo, units: &[Vec<u8>]) -> crate::Features {
        crate::v1::head_features(info, &self.head)
            .union(crate::v1::stripes_features(info, &self.head, units))
    }

    pub(crate) fn emit(
        &self,
        info: &crate::ImageInfo,
        meta: &Metadata,
        previews: &[Vec<u8>],
        checksum: Option<crate::HashAlgorithm>,
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, Error> {
        super::super::emit::encode_numeric_v4_file(
            info,
            meta,
            &self.head,
            &self.units,
            self.features(info, &self.units),
            previews,
            checksum,
            pulse,
        )
    }
}

/// Train and attach a shared formatted RFC 8878 Zstd dictionary when it saves
/// at least 64 net bytes over plain per-group Zstd frames.
///
/// `group_tag`: `None` for pure compact Zstd (0-byte tag), or
/// `Some(GROUP_TAG_ZSTD)` for multi-coder hybrid containers (1-byte tag).
pub(crate) fn attach_dictionary(
    units: &mut [Vec<u8>],
    candidates: &[(usize, &Candidate)],
    level: i32,
    threads: usize,
    group_tag: Option<u8>,
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    let non_empty: Vec<&[u8]> = candidates
        .iter()
        .map(|(_, c)| c.body.as_slice())
        .filter(|data| data.len() >= 128)
        .collect();
    let total: usize = non_empty.iter().map(|data| data.len()).sum();
    if non_empty.len() < 4 || total < 8 * 1024 {
        return Ok(None);
    }

    // Keep the same bounded, distributed sample budget as the ablation.
    let chunk_len = (total / 128).clamp(256, 2048);
    let per_group = (192 / non_empty.len()).max(1);
    let mut samples = Vec::with_capacity(192);
    for data in non_empty {
        check_cancel(pulse)?;
        let len = data.len().min(chunk_len);
        let step = ((data.len() - len) / per_group.saturating_sub(1).max(1)).max(1);
        for i in 0..per_group.min(192 - samples.len()) {
            let start = (i * step).min(data.len() - len);
            samples.push(&data[start..start + len]);
        }
        if samples.len() == 192 {
            break;
        }
    }
    let Some(dictionary) = dict::train_dictionary(&samples, (total / 8).clamp(2048, 32 * 1024))
    else {
        check_cancel(pulse)?;
        return Ok(None);
    };
    check_cancel(pulse)?;
    let framed = SharedZstdContext::encode_dict_field(&dictionary)?;
    let chunk = candidates.len().div_ceil(threads.max(1)).max(1);
    let jobs: Vec<_> = candidates.chunks(chunk).collect();
    let packets = crate::par::par_map(jobs, threads, |_, group| {
        let mut compressor = dict::GroupCompressor::with_dictionary(level, &dictionary)?;
        group
            .iter()
            .map(|(id, candidate)| {
                check_cancel(pulse)?;
                let pkt = candidate.emit_with(&mut compressor)?;
                let pkt = match group_tag {
                    Some(tag) => prefix_tag(tag, &pkt),
                    None => pkt,
                };
                Ok((*id, pkt))
            })
            .collect::<Result<Vec<_>, Error>>()
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let plain: usize = candidates.iter().map(|(id, _)| units[*id].len()).sum();
    let compressed: usize = packets
        .iter()
        .flatten()
        .map(|(_, packet)| packet.len())
        .sum();
    let dictionary_cost = framed.len();
    if compressed + dictionary_cost + 64 > plain {
        return Ok(None);
    }
    for (id, packet) in packets.into_iter().flatten() {
        units[id] = packet;
    }
    Ok(Some(framed))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_compact(
    info: &crate::ImageInfo,
    meta: &Metadata,
    rows: usize,
    columns: usize,
    units: &[Vec<u8>],
    dictionary: Option<&[u8]>,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let mut head = Vec::new();
    let present = H_QUICK | H_ZSTD_GROUPS | if dictionary.is_some() { H_ZSTD_DICT } else { 0 };
    put_varint(&mut head, present);
    head.push(1);
    put_varint(&mut head, rows as u64);
    put_varint(&mut head, columns as u64);
    if let Some(dictionary) = dictionary {
        head.extend_from_slice(dictionary);
    }
    let features = crate::v1::head_features(info, &head);
    super::super::emit::encode_numeric_v4_file(
        info, meta, &head, units, features, previews, checksum, pulse,
    )
}

fn validate_source(image: ImageRef<'_>) -> Result<(), Error> {
    let info = image.info;
    if !supports_filter_format(info.channels, info.sample) || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput(
            "V4 Zstd expects nonempty Gray/Scalar/RGB/RGBA U8/U16/F16",
        ));
    }
    info.validate_precision()?;
    check_extent(
        info.width as usize,
        info.height as usize,
        info.bytes_per_pixel(),
        image.stride,
        image.pixels.len(),
    )
}

/// Write a V4 image using bounded independent Zstd filter groups.
#[cfg(any(feature = "lab", test))]
pub fn encode_lossless_zstd_filter(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    profile: ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    encode_direct(
        image,
        meta,
        rows,
        threads,
        profile,
        level,
        true,
        None,
        &[],
        None,
        pulse,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_direct(
    image: ImageRef<'_>,
    meta: &Metadata,
    rows: u32,
    threads: usize,
    profile: ZstdFilterProfile,
    level: i32,
    allow_dict: bool,
    reference: Option<(&[u8], usize)>,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    check_cancel(pulse)?;
    validate_source(image)?;
    if rows == 0 {
        return Err(Error::InvalidInput("V4 Zstd group height is zero"));
    }
    let width = image.info.width as usize;
    let height = image.info.height as usize;
    let bpp = image.info.bytes_per_pixel();
    if let Some((prev, prev_stride)) = reference {
        check_extent(width, height, bpp, prev_stride, prev.len())?;
    }
    let rows = (rows as usize).min(height).min(max_group_rows(width, bpp));
    if !group_fits(width, rows, bpp) {
        return Err(Error::TooLarge);
    }
    let jobs: Vec<_> = (0..height).step_by(rows).collect();
    let pairs = crate::par::par_map(jobs, threads, |_, start| {
        let prev = reference.map(|(p, ps)| (&p[start * ps..], ps));
        select_group_candidate_rect(
            &image.pixels[start * image.stride..],
            image.stride,
            prev,
            width,
            rows.min(height - start),
            image.info.channels,
            image.info.sample,
            profile,
            level,
            pulse,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let (candidates, mut units): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let dictionary = if allow_dict {
        let indexed: Vec<_> = candidates.iter().enumerate().collect();
        attach_dictionary(&mut units, &indexed, level, threads, None, pulse)?
    } else {
        None
    };
    emit_compact(
        image.info,
        meta,
        rows,
        0,
        &units,
        dictionary.as_deref(),
        previews,
        checksum,
        pulse,
    )
}

/// Compare the complete row-group hybrid with its untagged baseline.
#[cfg(any(feature = "lab", test))]
#[allow(clippy::too_many_arguments)]
pub fn encode_lossless_hybrid_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    imi_cfg: &crate::ImiEncoderConfig,
    threads: usize,
    profile: ZstdFilterProfile,
    level: i32,
    zstd_bias_permille: u32,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    check_cancel(pulse)?;
    validate_source(image)?;
    let crate::config::Lowered::Lossless(config) = imi_cfg.lower() else {
        return Err(Error::InvalidInput(
            "hybrid Zstd requires a lossless encoder",
        ));
    };
    let checksum = config.checksum.then_some(config.hash);
    let baseline = BaselineGroups::new(image, &config, pulse)?;
    let baseline_v4 = baseline.emit(image.info, meta, &[], checksum, pulse)?;
    let bpp = image.info.bytes_per_pixel();
    let bias = u128::from(zstd_bias_permille.max(1));
    let selected = crate::par::par_map(baseline.rects.clone(), threads, |id, (x, y, w, h)| {
        check_cancel(pulse)?;
        if !group_fits(w, h, bpp) {
            return Ok(None);
        }
        let (candidate, unit) = select_group_candidate_rect(
            &image.pixels[y * image.stride + x * bpp..],
            image.stride,
            None,
            w,
            h,
            image.info.channels,
            image.info.sample,
            profile,
            level,
            pulse,
        )?;
        Ok(
            ((unit.len() as u128) * 1000 <= (baseline.units[id].len() as u128) * bias)
                .then_some((candidate, unit)),
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, Error>>()?;
    let zstd_wins = selected.iter().filter(|s| s.is_some()).count();
    let best = if zstd_wins == 0 {
        baseline_v4
    } else if zstd_wins == selected.len() {
        let mut candidates = Vec::with_capacity(selected.len());
        let mut units = Vec::with_capacity(selected.len());
        for (id, item) in selected.into_iter().enumerate() {
            let (candidate, unit) = item.unwrap();
            candidates.push((id, candidate));
            units.push(unit);
        }
        let indexed: Vec<_> = candidates.iter().map(|(id, c)| (*id, c)).collect();
        let dictionary = attach_dictionary(&mut units, &indexed, level, threads, None, pulse)?;
        let compact = emit_compact(
            image.info,
            meta,
            baseline.rows,
            baseline.columns,
            &units,
            dictionary.as_deref(),
            &[],
            checksum,
            pulse,
        )?;
        if compact.len() < baseline_v4.len() {
            compact
        } else {
            baseline_v4
        }
    } else {
        let mut candidates = Vec::new();
        let mut imi_units = Vec::new();
        let mut units = Vec::with_capacity(selected.len());
        for (id, item) in selected.into_iter().enumerate() {
            check_cancel(pulse)?;
            if let Some((candidate, unit)) = item {
                candidates.push((id, candidate));
                units.push(prefix_tag(GROUP_TAG_ZSTD, &unit));
            } else {
                let unit = &baseline.units[id];
                imi_units.push(unit.clone());
                units.push(prefix_tag(GROUP_TAG_BASELINE, unit));
            }
        }
        let indexed: Vec<_> = candidates.iter().map(|(id, c)| (*id, c)).collect();
        let dictionary = attach_dictionary(
            &mut units,
            &indexed,
            level,
            threads,
            Some(GROUP_TAG_ZSTD),
            pulse,
        )?;
        let mut head = Vec::new();
        let present =
            baseline.present | H_ZSTD_GROUPS | if dictionary.is_some() { H_ZSTD_DICT } else { 0 };
        put_varint(&mut head, present);
        head.extend_from_slice(&baseline.head[baseline.body_start..]);
        if let Some(dictionary) = &dictionary {
            head.extend_from_slice(dictionary);
        }
        let features = crate::v1::head_features(image.info, &head)
            .union(crate::v1::stripes_features(image.info, &head, &imi_units));
        let hybrid_file = super::super::emit::encode_numeric_v4_file(
            image.info,
            meta,
            &head,
            &units,
            features,
            &[],
            checksum,
            pulse,
        )?;
        if hybrid_file.len() < baseline_v4.len() {
            hybrid_file
        } else {
            baseline_v4
        }
    };
    Ok(encode_coarse(
        image,
        meta,
        &baseline,
        zstd_wins,
        threads,
        profile,
        level,
        true,
        &[],
        checksum,
        pulse,
    )?
    .filter(|file| file.len() < best.len())
    .unwrap_or(best))
}

#[cfg(any(feature = "lab", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_coarse(
    image: ImageRef<'_>,
    meta: &Metadata,
    baseline: &BaselineGroups,
    zstd_wins: usize,
    threads: usize,
    profile: ZstdFilterProfile,
    level: i32,
    allow_dict: bool,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Option<Vec<u8>>, Error> {
    let width = image.info.width as usize;
    let height = image.info.height as usize;
    let bpp = image.info.bytes_per_pixel();
    if !group_fits(width, 1, bpp) {
        return Ok(None);
    }
    let max_rows = max_group_rows(width, bpp).min(512);
    let rows = if height <= max_rows {
        height
    } else if zstd_wins.saturating_mul(4) >= baseline.units.len() {
        let target = if width.saturating_mul(height) <= 4_194_304 {
            max_rows
        } else {
            (262_144 / width).max(1).min(max_rows)
        };
        height.min(target)
    } else {
        return Ok(None);
    };
    if rows == baseline.rows && baseline.columns == 0 {
        return Ok(None);
    }
    encode_direct(
        image,
        meta,
        rows as u32,
        threads,
        profile,
        level,
        allow_dict,
        None,
        previews,
        checksum,
        pulse,
    )
    .map(Some)
}
