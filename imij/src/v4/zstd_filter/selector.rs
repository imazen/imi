use super::*;

use rowmix::*;

#[derive(Clone)]
pub(crate) struct Candidate {
    pub(super) filter: u8,
    pub(super) body: Vec<u8>,
}

impl Candidate {
    pub(super) fn emit_with_pulse(
        &self,
        comp: &mut dict::GroupCompressor,
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(1 + self.body.len() / 2 + 64);
        out.push(super::super::group_header(super::super::ZSTD, self.filter));
        comp.compress_with_pulse(&mut out, &self.body, pulse)?;
        Ok(out)
    }

    #[cfg(test)]
    pub(super) fn emit(&self, level: i32) -> Result<Vec<u8>, Error> {
        let mut comp = dict::GroupCompressor::new(level);
        self.emit_with_pulse(&mut comp, &how_far::NoPulse)
    }

    pub(super) fn emit_pulse(&self, level: i32, pulse: &dyn Pulse) -> Result<Vec<u8>, Error> {
        let mut comp = dict::GroupCompressor::new(level);
        self.emit_with_pulse(&mut comp, pulse)
    }
}

#[allow(clippy::too_many_arguments)]
fn append_inter_candidates(
    consider: &mut impl FnMut(Candidate) -> Result<(), Error>,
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
            consider(Candidate {
                filter: FILTER_TEMP_SPAN8_UP,
                body,
            })?;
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
                consider(Candidate {
                    filter: FILTER_TEMP_SPAN8_DELTA,
                    body,
                })?;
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
            consider(Candidate {
                filter: FILTER_TEMP_SUB,
                body,
            })?;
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
                consider(Candidate {
                    filter: FILTER_TEMP_SUB_SG_PLANAR,
                    body,
                })?;
            }
        }
    }
    Ok(())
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
    // Keep only the winning body while traversing the registry.
    let mut screen = dict::GroupCompressor::new(level.min(1));
    let mut best = None;
    let mut consider = |candidate: Candidate| -> Result<(), Error> {
        check_cancel(pulse)?;
        if candidate.body.len() <= MAX_ZSTD_GROUP_RAW_BYTES {
            let len = screen.compressed_len_with_pulse(&candidate.body, pulse)?;
            if best.as_ref().is_none_or(|&(_, best_len)| len < best_len) {
                best = Some((candidate, len));
            }
        }
        Ok(())
    };
    let full = profile == ZstdFilterProfile::Full;
    // The wire admits the same transforms with every compressor. Screening
    // is encoder policy. RawBytes must never turn into a spatial predictor.
    for spec in registry::FILTERS {
        if spec.inter_only || !spec.admits(channels, sample) {
            continue;
        }
        if profile == ZstdFilterProfile::RawBytes && spec.id != FILTER_RAW {
            continue;
        }
        if !full
            && !matches!(
                spec.id,
                FILTER_RAW
                    | FILTER_ROWMIX_SG
                    | FILTER_PALETTE
                    | FILTER_RAW_PLANES
                    | FILTER_OPAQUE_RGBA_RGB
                    | FILTER_PALETTE_ROWMIX
                    | FILTER_BYTE_PLANES_SMART
                    | SG_SUB
                    | SG_PLANES
                    | BYTE_PLANES
                    | MIX_PLANES
            )
        {
            continue;
        }
        check_cancel(pulse)?;
        let mut body = Vec::new();
        if spec.id == FILTER_BYTE_PLANES_SMART && !full {
            if super::super::fast_lz::smart_planes::try_forward_smart_planes(
                pixels, stride, width, height, channels, sample, &mut body, pulse,
            )? {
                consider(Candidate {
                    filter: spec.id,
                    body,
                })?;
            }
            continue;
        }
        match spec.forward(
            pixels, stride, width, height, channels, sample, &mut body, pulse,
        ) {
            Ok(()) => consider(Candidate {
                filter: spec.id,
                body,
            })?,
            Err(Error::InvalidInput(_))
                if matches!(
                    spec.id,
                    FILTER_PALETTE | FILTER_PALETTE_ROWMIX | FILTER_OPAQUE_RGBA_RGB
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    if channels.count() == 3 && sample.bytes() == 1 && profile != ZstdFilterProfile::RawBytes {
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(width * height)
            .map_err(|_| Error::TooLarge)?;
        for y in 0..height {
            check_cancel(pulse)?;
            for &[r, g, b] in pixels[y * stride..][..width * 3].as_chunks::<3>().0 {
                packed.push(u32::from_le_bytes([r, g, b, 0]));
            }
        }
        consider(build_packed_rgb_sg_none(&packed, width, height))?;
        consider(build_packed_rgb_sg_up(&packed, width, height))?;
    }
    append_inter_candidates(
        &mut consider,
        pixels,
        stride,
        reference,
        probe_mode,
        width,
        height,
        channels,
        sample,
        pulse,
    )?;
    let (winner, _) = best.ok_or(Error::TooLarge)?;
    check_cancel(pulse)?;
    let packet = winner.emit_pulse(level, pulse)?;
    check_cancel(pulse)?;
    Ok((winner, packet))
}
