use super::*;
use palette::*;
use rowmix::*;

#[derive(Clone)]
pub(crate) struct Candidate {
    pub(super) header: Vec<u8>,
    pub(super) body: Vec<u8>,
}

impl Candidate {
    pub(super) fn emit_with(&self, comp: &mut dict::GroupCompressor) -> Result<Vec<u8>, Error> {
        if self.body.is_empty() {
            return Ok(self.header.clone());
        }
        let mut out = Vec::with_capacity(self.header.len() + self.body.len() / 2 + 64);
        out.extend_from_slice(&self.header);
        comp.compress(&mut out, &self.body)?;
        Ok(out)
    }

    pub(super) fn emit(&self, level: i32) -> Result<Vec<u8>, Error> {
        if self.body.is_empty() {
            return Ok(self.header.clone());
        }
        let mut comp = dict::GroupCompressor::new(level);
        self.emit_with(&mut comp)
    }
}

fn select_best_candidate(
    mut candidates: Vec<Candidate>,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<(Candidate, Vec<u8>), Error> {
    let mut screen = dict::GroupCompressor::new(level.min(1));
    let mut best = None;
    for (index, candidate) in candidates.iter().enumerate() {
        check_cancel(pulse)?;
        if candidate.body.len() > MAX_ZSTD_GROUP_RAW_BYTES {
            continue;
        }
        let compressed = if candidate.body.is_empty() {
            0
        } else {
            screen.compressed_len(&candidate.body)?
        };
        let len = candidate.header.len() + compressed;
        if best.is_none_or(|(_, best_len)| len < best_len) {
            best = Some((index, len));
        }
    }
    let (index, _) = best.ok_or(Error::TooLarge)?;
    let winner = candidates.swap_remove(index);
    check_cancel(pulse)?;
    let packet = winner.emit(level)?;
    check_cancel(pulse)?;
    Ok((winner, packet))
}

#[allow(clippy::too_many_arguments)]
fn append_inter_candidates(
    candidates: &mut Vec<Candidate>,
    pixels: &[u8],
    stride: usize,
    reference: Option<(&[u8], usize)>,
    probe_mode: super::super::inter_delta::InterProbeMode,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let Some((prev, prev_stride)) = reference else {
        return Ok(());
    };
    let probe = super::super::inter_delta::probe_inter_group(
        pixels,
        stride,
        prev,
        prev_stride,
        width,
        height,
        channels,
        sample,
        probe_mode,
    );
    if !probe.any() {
        return Ok(());
    }
    let mut skipped_all = false;
    if probe.try_span8 && super::super::inter_delta::supports_temp_span8(channels, sample) {
        let mut body = Vec::new();
        let coded_rows = super::super::inter_delta::forward_temp_span8(
            pixels,
            stride,
            prev,
            prev_stride,
            width,
            height,
            channels,
            sample,
            false,
            &mut body,
            pulse,
        )?;
        if body.len() <= MAX_ZSTD_GROUP_RAW_BYTES {
            candidates.push(Candidate {
                header: vec![KIND_TEMP_SPAN8_UP],
                body,
            });
        }
        if coded_rows == 0 {
            skipped_all = true;
        } else {
            let mut body = Vec::new();
            super::super::inter_delta::forward_temp_span8(
                pixels,
                stride,
                prev,
                prev_stride,
                width,
                height,
                channels,
                sample,
                true,
                &mut body,
                pulse,
            )?;
            if body.len() <= MAX_ZSTD_GROUP_RAW_BYTES {
                candidates.push(Candidate {
                    header: vec![KIND_TEMP_SPAN8_DELTA],
                    body,
                });
            }
        }
    }
    if !skipped_all && probe.try_temp_sub {
        let bpp = channels.count() * sample.bytes();
        let mut body = Vec::new();
        super::super::inter_delta::forward_temp_sub(
            pixels,
            stride,
            prev,
            prev_stride,
            width,
            height,
            bpp,
            &mut body,
            pulse,
        )?;
        if body.len() <= MAX_ZSTD_GROUP_RAW_BYTES {
            candidates.push(Candidate {
                header: vec![KIND_TEMP_SUB],
                body,
            });
        }
        if super::super::inter_delta::supports_temp_sub_sg_planar(channels, sample) {
            let mut body = Vec::new();
            super::super::inter_delta::forward_temp_sub_sg_planar(
                pixels,
                stride,
                prev,
                prev_stride,
                width,
                height,
                channels,
                &mut body,
                pulse,
            )?;
            if body.len() <= MAX_ZSTD_GROUP_RAW_BYTES {
                candidates.push(Candidate {
                    header: vec![KIND_TEMP_SUB_SG_PLANAR],
                    body,
                });
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn select_group_rgb8(
    pixels: &[u32],
    raw_pixels: &[u8],
    raw_stride: usize,
    reference: Option<(&[u8], usize)>,
    probe_mode: super::super::inter_delta::InterProbeMode,
    width: usize,
    channels: Channels,
    sample: SampleType,
    profile: ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<(Candidate, Vec<u8>), Error> {
    let height = pixels.len() / width;
    let mut candidates = Vec::with_capacity(18);
    if let Some((palette, indices)) = make_palette_first_seen(pixels) {
        let packed = build_palette_packed(&palette, &indices, width, height);
        if palette.len() == 1 {
            let packet = packed.emit(level)?;
            return Ok((packed, packet));
        }
        candidates.push(packed);
        if profile == ZstdFilterProfile::Full {
            candidates.push(build_palette_row_mix(&palette, &indices, width, height));
        }
    }

    check_cancel(pulse)?;
    let (r, g, b) = split_rgb_planes(pixels);
    candidates.push(build_three_planes_raw(KIND_RAW_PLANES, &r, &g, &b));
    let (g, dr, db) = split_sg_planes(pixels);
    candidates.push(build_three_planes_sub(
        KIND_SG_SUB_PLANES,
        &g,
        &dr,
        &db,
        width,
        height,
    ));
    candidates.push(build_three_planes_rowmix(
        vec![KIND_SG_ROWMIX_PLANES],
        &g,
        &dr,
        &db,
        width,
        height,
    ));
    for sg in [false, true] {
        check_cancel(pulse)?;
        candidates.push(build_packed_rgb_none(pixels, width, height, sg));
        candidates.push(build_packed_rgb_up(pixels, width, height, sg));
        candidates.push(build_packed_rgb_rowmix(pixels, width, height, sg));
    }

    if profile == ZstdFilterProfile::Full {
        check_cancel(pulse)?;
        candidates.push(build_three_planes_rowmix6(&g, &dr, &db, width, height));
        for sg in [false, true] {
            check_cancel(pulse)?;
            candidates.push(build_packed_rgb_rowmix6(pixels, width, height, sg));
        }
    }
    append_inter_candidates(
        &mut candidates,
        raw_pixels,
        raw_stride,
        reference,
        probe_mode,
        width,
        height,
        channels,
        sample,
        pulse,
    )?;
    select_best_candidate(candidates, level, pulse)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_group_candidate_rect(
    pixels: &[u8],
    stride: usize,
    reference: Option<(&[u8], usize)>,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    profile: ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<(Candidate, Vec<u8>), Error> {
    select_group_candidate_rect_with_mode(
        pixels,
        stride,
        reference,
        super::super::inter_delta::InterProbeMode::Video,
        width,
        height,
        channels,
        sample,
        profile,
        level,
        pulse,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_group_candidate_rect_with_mode(
    pixels: &[u8],
    stride: usize,
    reference: Option<(&[u8], usize)>,
    probe_mode: super::super::inter_delta::InterProbeMode,
    width: usize,
    height: usize,
    channels: Channels,
    sample: SampleType,
    profile: ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<(Candidate, Vec<u8>), Error> {
    check_cancel(pulse)?;
    let bpp = channels.count() * sample.bytes();
    if !group_fits(width, height, bpp) {
        return Err(Error::TooLarge);
    }
    check_extent(width, height, bpp, stride, pixels.len())?;
    if let Some((prev, prev_stride)) = reference {
        check_extent(width, height, bpp, prev_stride, prev.len())?;
    }

    if !supports_filter_format(channels, sample) {
        return Err(Error::InvalidInput("unsupported direct-Zstd pixel format"));
    }
    let nch = channels.count();
    if nch == 3 && is_1b_sample(sample) {
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(width * height)
            .map_err(|_| Error::TooLarge)?;
        for y in 0..height {
            check_cancel(pulse)?;
            let row = &pixels[y * stride..][..width * 3];
            for &[r, g, b] in row.as_chunks::<3>().0 {
                packed.push(u32::from_le_bytes([r, g, b, 0]));
            }
        }
        select_group_rgb8(
            &packed, pixels, stride, reference, probe_mode, width, channels, sample, profile,
            level, pulse,
        )
    } else if nch == 1 && is_1b_sample(sample) {
        let mut raw = Vec::with_capacity(width * height);
        for y in 0..height {
            check_cancel(pulse)?;
            raw.extend_from_slice(&pixels[y * stride..][..width]);
        }
        let c_raw = Candidate {
            header: vec![KIND_GRAY8, GRAY_SUB_RAW],
            body: raw,
        };
        if profile == ZstdFilterProfile::RawBytes && reference.is_none() {
            let packet = c_raw.emit(level)?;
            return Ok((c_raw, packet));
        }
        let c_mix = build_gray8_rowmix(pixels, width, height, stride);
        let mut cands = vec![c_raw, c_mix];
        append_inter_candidates(
            &mut cands, pixels, stride, reference, probe_mode, width, height, channels, sample,
            pulse,
        )?;
        select_best_candidate(cands, level, pulse)
    } else if nch == 4 && is_1b_sample(sample) {
        let mut all_opaque = channels.has_alpha() && sample == SampleType::U8;
        if all_opaque {
            'check: for y in 0..height {
                check_cancel(pulse)?;
                let row = &pixels[y * stride..][..width * 4];
                for &px in row.as_chunks::<4>().0 {
                    if px[3] != 255 {
                        all_opaque = false;
                        break 'check;
                    }
                }
            }
        }
        if all_opaque {
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(width * height)
                .map_err(|_| Error::TooLarge)?;
            for y in 0..height {
                check_cancel(pulse)?;
                let row = &pixels[y * stride..][..width * 4];
                for &[r, g, b, _] in row.as_chunks::<4>().0 {
                    packed.push(u32::from_le_bytes([r, g, b, 0]));
                }
            }
            let (mut rgb_cand, rgb_unit) = select_group_rgb8(
                &packed,
                pixels,
                stride,
                None,
                probe_mode,
                width,
                Channels::Rgb,
                SampleType::U8,
                profile,
                level,
                pulse,
            )?;
            let mut header = Vec::with_capacity(2 + rgb_cand.header.len());
            header.push(KIND_RGBA8);
            header.push(RGBA_SUB_OPAQUE_RGB);
            header.extend_from_slice(&rgb_cand.header);
            rgb_cand.header = header;
            let mut out = Vec::with_capacity(2 + rgb_unit.len());
            out.push(KIND_RGBA8);
            out.push(RGBA_SUB_OPAQUE_RGB);
            out.extend_from_slice(&rgb_unit);
            if reference.is_none() {
                return Ok((rgb_cand, out));
            }
            let mut cands = vec![rgb_cand];
            append_inter_candidates(
                &mut cands, pixels, stride, reference, probe_mode, width, height, channels, sample,
                pulse,
            )?;
            if cands.len() == 1 {
                return Ok((cands.pop().unwrap(), out));
            }
            return select_best_candidate(cands, level, pulse);
        }
        let mut cands = Vec::with_capacity(6);
        if let Some((palette, indices)) = make_rgba_palette(pixels, width, height, stride) {
            let mut header = Vec::with_capacity(3 + palette.len() * 4);
            header.push(KIND_RGBA8);
            header.push(RGBA_SUB_PALETTE);
            header.push((palette.len() - 1) as u8);
            for &c in &palette {
                header.extend_from_slice(&c);
            }
            if palette.len() == 1 {
                let pkt = header.clone();
                return Ok((
                    Candidate {
                        header,
                        body: Vec::new(),
                    },
                    pkt,
                ));
            }
            let body = build_palette_row_mix_body(&indices, width, height);
            cands.push(Candidate { header, body });
        }
        let n = width * height;
        let mut pr = Vec::with_capacity(n);
        let mut pg = Vec::with_capacity(n);
        let mut pb = Vec::with_capacity(n);
        let mut pdr = Vec::with_capacity(n);
        let mut pdb = Vec::with_capacity(n);
        let mut pa = Vec::with_capacity(n);
        let mut packed_raw = Vec::with_capacity(n * 4);
        let mut packed_sg = Vec::with_capacity(n * 4);
        for y in 0..height {
            check_cancel(pulse)?;
            let row = &pixels[y * stride..][..width * 4];
            for &[r, g, b, a] in row.as_chunks::<4>().0 {
                let dr = r.wrapping_sub(g);
                let db = b.wrapping_sub(g);
                pr.push(r);
                pg.push(g);
                pb.push(b);
                pdr.push(dr);
                pdb.push(db);
                pa.push(a);
                packed_raw.extend_from_slice(&[r, g, b, a]);
                packed_sg.extend_from_slice(&[dr, g, db, a]);
            }
        }
        if channels != Channels::Rgba {
            cands.push(build_four_planes_rowmix(
                vec![KIND_RGBA8, RGBA_SUB_4PLANE_ROWMIX, 0],
                &pr,
                &pg,
                &pb,
                &pa,
                width,
                height,
            ));
        }
        cands.push(build_four_planes_rowmix(
            vec![KIND_RGBA8, RGBA_SUB_4PLANE_ROWMIX, 1],
            &pg,
            &pdr,
            &pdb,
            &pa,
            width,
            height,
        ));
        cands.push(build_packed_bytes_rowmix(
            vec![KIND_RGBA8, RGBA_SUB_PACKED_ROWMIX, 0],
            &packed_raw,
            width,
            height,
            4,
        ));
        cands.push(build_packed_bytes_rowmix(
            vec![KIND_RGBA8, RGBA_SUB_PACKED_ROWMIX, 1],
            &packed_sg,
            width,
            height,
            4,
        ));
        append_inter_candidates(
            &mut cands, pixels, stride, reference, probe_mode, width, height, channels, sample,
            pulse,
        )?;
        select_best_candidate(cands, level, pulse)
    } else if is_2b_sample(sample) {
        let c_raw = build_wide16_split(pixels, width, height, stride, nch, false);
        let mut cands = Vec::with_capacity(3);
        cands.push(c_raw);
        if nch >= 3 {
            cands.push(build_wide16_split(pixels, width, height, stride, nch, true));
        }
        append_inter_candidates(
            &mut cands, pixels, stride, reference, probe_mode, width, height, channels, sample,
            pulse,
        )?;
        if cands.len() > 1 {
            select_best_candidate(cands, level, pulse)
        } else {
            check_cancel(pulse)?;
            let c_raw = cands.pop().unwrap();
            let pkt = c_raw.emit(level)?;
            Ok((c_raw, pkt))
        }
    } else {
        let mut cands =
            build_generic_split_candidates(pixels, width, height, stride, channels, sample, pulse)?;
        append_inter_candidates(
            &mut cands, pixels, stride, reference, probe_mode, width, height, channels, sample,
            pulse,
        )?;
        select_best_candidate(cands, level, pulse)
    }
}
