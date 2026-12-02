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

pub(super) fn build_block2d_candidate(
    pixels: &[u32],
    width: usize,
    height: usize,
) -> Option<Candidate> {
    let body = block2d::build_block2d_body(pixels, width, height)?;
    let mut header = vec![FILTER_MODE, KIND_BLOCK2D];
    put_varint(&mut header, body.len() as u64);
    Some(Candidate { header, body })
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

fn select_group_rgb8(
    pixels: &[u32],
    width: usize,
    profile: ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<(Candidate, Vec<u8>), Error> {
    let height = pixels.len() / width;
    let mut candidates = Vec::with_capacity(14);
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
        vec![FILTER_MODE, KIND_SG_ROWMIX_PLANES],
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
        check_cancel(pulse)?;
        if let Some(candidate) = build_block2d_candidate(pixels, width, height) {
            candidates.push(candidate);
        }
    }
    select_best_candidate(candidates, level, pulse)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_group_candidate_rect(
    pixels: &[u8],
    stride: usize,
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

    match (channels, sample) {
        (Channels::Rgb, SampleType::U8) => {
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
            select_group_rgb8(&packed, width, profile, level, pulse)
        }
        (Channels::Gray, SampleType::U8) => {
            let mut raw = Vec::with_capacity(width * height);
            for y in 0..height {
                check_cancel(pulse)?;
                raw.extend_from_slice(&pixels[y * stride..][..width]);
            }
            let c_raw = Candidate {
                header: vec![FILTER_MODE, KIND_GRAY8, GRAY_SUB_RAW],
                body: raw,
            };
            let c_mix = build_gray8_rowmix(pixels, width, height, stride);
            select_best_candidate(vec![c_raw, c_mix], level, pulse)
        }
        (Channels::Rgba, SampleType::U8) => {
            let mut all_opaque = true;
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
                let (mut rgb_cand, rgb_unit) =
                    select_group_rgb8(&packed, width, profile, level, pulse)?;
                let mut header = Vec::with_capacity(2 + rgb_cand.header.len());
                header.push(FILTER_MODE);
                header.push(KIND_RGBA8);
                header.push(RGBA_SUB_OPAQUE_RGB);
                header.extend_from_slice(&rgb_cand.header[1..]);
                rgb_cand.header = header;
                let mut out = Vec::with_capacity(2 + rgb_unit.len());
                out.push(FILTER_MODE);
                out.push(KIND_RGBA8);
                out.push(RGBA_SUB_OPAQUE_RGB);
                out.extend_from_slice(&rgb_unit[1..]);
                return Ok((rgb_cand, out));
            }
            let mut cands = Vec::with_capacity(5);
            if let Some((palette, indices)) = make_rgba_palette(pixels, width, height, stride) {
                let mut header = Vec::with_capacity(4 + palette.len() * 4);
                header.push(FILTER_MODE);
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
            let mut pg = Vec::with_capacity(n);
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
                    pg.push(g);
                    pdr.push(dr);
                    pdb.push(db);
                    pa.push(a);
                    packed_raw.extend_from_slice(&[r, g, b, a]);
                    packed_sg.extend_from_slice(&[dr, g, db, a]);
                }
            }
            cands.push(build_four_planes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8, RGBA_SUB_4PLANE_ROWMIX, 1],
                &pg,
                &pdr,
                &pdb,
                &pa,
                width,
                height,
            ));
            cands.push(build_packed_bytes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8, RGBA_SUB_PACKED_ROWMIX, 0],
                &packed_raw,
                width,
                height,
                4,
            ));
            cands.push(build_packed_bytes_rowmix(
                vec![FILTER_MODE, KIND_RGBA8, RGBA_SUB_PACKED_ROWMIX, 1],
                &packed_sg,
                width,
                height,
                4,
            ));
            select_best_candidate(cands, level, pulse)
        }
        (
            ch @ (Channels::Gray | Channels::Rgb | Channels::Rgba),
            SampleType::U16 | SampleType::F16,
        ) => {
            let nch = ch.count();
            let c_raw = build_wide16_split(pixels, width, height, stride, nch, false);
            if nch >= 3 {
                let c_sg = build_wide16_split(pixels, width, height, stride, nch, true);
                select_best_candidate(vec![c_raw, c_sg], level, pulse)
            } else {
                check_cancel(pulse)?;
                let pkt = c_raw.emit(level)?;
                Ok((c_raw, pkt))
            }
        }
        _ => Err(Error::InvalidInput("unsupported direct-Zstd pixel format")),
    }
}
