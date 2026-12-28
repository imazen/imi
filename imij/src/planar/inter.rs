//! Planar inter-frame encoding and decoding (`aNIM`, `fRAM`, `FRAME_REFERENCE`, `pSUM`, §3.6).

#[cfg(feature = "encode")]
use alloc::vec;
use alloc::vec::Vec;

use super::{
    PlanarImage, PlanarInfo, PlaneMode, check_planar_limits, decode_subplane_into,
    parse_planar_data,
};
#[cfg(feature = "encode")]
use super::{PlaneBuffer, PlaneSlice, encode_planar_data, encode_subplane};
use crate::decode_resources::{DecodePolicy, DecodeSession};
#[cfg(feature = "encode")]
use crate::parse::chunks::ANIM;
use crate::parse::header::Features;
use crate::{Coding, Digest, Error, FrameDuration, FrameKind, Limits};
#[cfg(feature = "encode")]
use crate::{FrameConfig, HashAlgorithm, ImiEncoderConfig, Metadata, put_varint};
#[cfg(feature = "encode")]
use how_far::Pulse;

const F_PREVIOUS: u64 = 1;
const F_EMPTY: u64 = 2;
#[cfg(feature = "encode")]
const F_RECORDS: u64 = 4;

/// Header metadata for one frame/item in a planar animation or unified sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanarFrameHeader {
    pub index: usize,
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub height: u32,
    pub duration: FrameDuration,
    pub uses_previous: bool,
    /// `None` for an empty repeat frame (`F_PREVIOUS | F_EMPTY`).
    pub coding: Option<Coding>,
    pub reference_index: Option<usize>,
    pub reference_hash: Option<Digest>,
}

/// Validate a dependent planar `fRAM` nested [`PlanarInfo`] against the canvas [`PlanarInfo`]
/// at display rectangle `(x0, y0, nested.width(), nested.height())` per §3.6.1.
///
/// Returns per-plane canvas destination rectangles `(plane_x0, plane_y0, plane_w, plane_h)`.
pub fn validate_planar_subrect(
    canvas: &PlanarInfo,
    nested: &PlanarInfo,
    x0: u32,
    y0: u32,
) -> Result<Vec<(u32, u32, u32, u32)>, Error> {
    let w = u64::from(canvas.width());
    let h = u64::from(canvas.height());
    let rw = u64::from(nested.width());
    let rh = u64::from(nested.height());
    let x0_u64 = u64::from(x0);
    let y0_u64 = u64::from(y0);
    if x0_u64.checked_add(rw).is_none_or(|e| e > w) || y0_u64.checked_add(rh).is_none_or(|e| e > h)
    {
        return Err(Error::Corrupt("planar frame outside canvas"));
    }
    // 1. Plane spec equality (excluding per-plane coding which may vary per frame).
    if canvas.plane_count() != nested.plane_count()
        || canvas.chroma_siting() != nested.chroma_siting()
        || canvas
            .planes()
            .iter()
            .zip(nested.planes())
            .any(|(a, b)| !a.same_layout(*b))
    {
        return Err(Error::Corrupt("planar frame layout differs from canvas"));
    }
    let cox = u64::from(canvas.crop_origin().0);
    let coy = u64::from(canvas.crop_origin().1);
    // 2. Grid alignment across every plane's subsampling divisors.
    for p in canvas.planes() {
        let hx = u64::from(p.hx());
        let vy = u64::from(p.vy());
        if x0 > 0 && (cox + x0_u64) % hx != 0 {
            return Err(Error::Corrupt("unaligned planar frame rectangle"));
        }
        if y0 > 0 && (coy + y0_u64) % vy != 0 {
            return Err(Error::Corrupt("unaligned planar frame rectangle"));
        }
        if x0_u64 + rw < w && (cox + x0_u64 + rw) % hx != 0 {
            return Err(Error::Corrupt("unaligned planar frame rectangle"));
        }
        if y0_u64 + rh < h && (coy + y0_u64 + rh) % vy != 0 {
            return Err(Error::Corrupt("unaligned planar frame rectangle"));
        }
    }
    // 3. Nested crop_origin canonical rule.
    let expected_ox = if x0 == 0 { canvas.crop_origin().0 } else { 0 };
    let expected_oy = if y0 == 0 { canvas.crop_origin().1 } else { 0 };
    if nested.crop_origin() != (expected_ox, expected_oy) {
        return Err(Error::Corrupt("planar frame crop_origin mismatch"));
    }
    let nox = u64::from(expected_ox);
    let noy = u64::from(expected_oy);
    // 4. Exact canvas destination rectangles for every plane k.
    let mut rects = Vec::new();
    rects
        .try_reserve_exact(canvas.plane_count())
        .map_err(|_| Error::TooLarge)?;
    for (k, p) in canvas.planes().iter().enumerate() {
        let hx = u64::from(p.hx());
        let vy = u64::from(p.vy());
        let (cw, ch) = canvas.plane_dimensions(k)?;
        let px0 = (cox + x0_u64) / hx - (cox / hx);
        let py0 = (coy + y0_u64) / vy - (coy / vy);
        let pw = (nox + rw).div_ceil(hx) - (nox / hx);
        let ph = (noy + rh).div_ceil(vy) - (noy / vy);
        if px0 + pw > u64::from(cw) || py0 + ph > u64::from(ch) {
            return Err(Error::Corrupt(
                "planar frame destination exceeds canvas plane",
            ));
        }
        rects.push((px0 as u32, py0 as u32, pw as u32, ph as u32));
    }
    Ok(rects)
}

#[cfg(feature = "encode")]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[cfg(feature = "encode")]
fn lcm_u64(a: u64, b: u64) -> Result<u64, Error> {
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b).ok_or(Error::TooLarge)
}

#[cfg(feature = "encode")]
fn changed_plane_bbox(
    cur: PlaneSlice<'_>,
    prev: &PlaneBuffer,
    pw: u32,
    ph: u32,
    sample_bytes: usize,
) -> Option<(u32, u32, u32, u32)> {
    let mut x0 = pw;
    let mut y0 = ph;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    for y in 0..ph {
        let crow = &cur.data()
            [y as usize * cur.stride()..y as usize * cur.stride() + pw as usize * sample_bytes];
        let prow = &prev.data()
            [y as usize * prev.stride()..y as usize * prev.stride() + pw as usize * sample_bytes];
        if crow == prow {
            continue;
        }
        y0 = y0.min(y);
        y1 = y + 1;
        for x in 0..pw {
            let o = x as usize * sample_bytes;
            if crow[o..o + sample_bytes] != prow[o..o + sample_bytes] {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
            }
        }
    }
    (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
}

#[cfg(feature = "encode")]
fn plane_supports_inter(
    spec: super::PlaneSpec,
    plane_coding: Coding,
    cfg: &ImiEncoderConfig,
) -> bool {
    match (plane_coding, cfg.lower()) {
        (Coding::Lossless, crate::config::Lowered::Lossless(c)) => {
            spec.sample().bytes() <= 4 && c.max_error[0] == 0
        }
        (Coding::Lossless, crate::config::Lowered::Lossy(_)) => spec.sample().bytes() <= 4,
        (Coding::Lossy, _) => spec.sample().bytes() <= 2,
    }
}

#[cfg(feature = "encode")]
fn is_near_lossless(plane_coding: Coding, cfg: &ImiEncoderConfig) -> bool {
    matches!(
        (plane_coding, cfg.lower()),
        (Coding::Lossless, crate::config::Lowered::Lossless(c)) if c.max_error[0] != 0
    )
}

#[cfg(feature = "encode")]
fn extract_rect_slice(
    src: PlaneSlice<'_>,
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    sample_bytes: usize,
) -> Result<Vec<u8>, Error> {
    let row = (pw as usize)
        .checked_mul(sample_bytes)
        .ok_or(Error::TooLarge)?;
    let total = row.checked_mul(ph as usize).ok_or(Error::TooLarge)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    for y in 0..ph as usize {
        let off = (py0 as usize + y) * src.stride() + px0 as usize * sample_bytes;
        buf.extend_from_slice(&src.data()[off..off + row]);
    }
    Ok(buf)
}

#[cfg(feature = "encode")]
fn write_rect_into_plane(
    dst: &mut PlaneBuffer,
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    src: &[u8],
    src_stride: usize,
    sample_bytes: usize,
) {
    let row = pw as usize * sample_bytes;
    for y in 0..ph as usize {
        let dst_off = (py0 as usize + y) * dst.stride() + px0 as usize * sample_bytes;
        let src_off = y * src_stride;
        dst.data_mut()[dst_off..dst_off + row].copy_from_slice(&src[src_off..src_off + row]);
    }
}

#[cfg(feature = "encode")]
fn decode_subplane_for_encoder(
    sub_info: &crate::ImageInfo,
    plane_coding: Coding,
    plane_lossy_color: Option<crate::LossyColor>,
    declared: Features,
    payload: &[u8],
    inter: bool,
    ref_rect: Option<&[u8]>,
) -> Result<Vec<u8>, Error> {
    let row = sub_info.row_bytes();
    let total = sub_info.checked_buffer_len().ok_or(Error::TooLarge)?;
    let mut buf = if let Some(r) = ref_rect {
        r.to_vec()
    } else {
        vec![0u8; total]
    };
    let session = DecodeSession::new(DecodePolicy::default().with_output_limits(Limits::NONE));
    let _inp = session.v4_precharged()?;
    decode_subplane_into(
        sub_info.clone(),
        plane_coding,
        plane_lossy_color,
        declared,
        payload,
        &mut buf,
        row,
        inter,
        &session,
    )?;
    Ok(buf)
}

/// Encode a nested planar file with explicit `data_flags` and per-plane payloads.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn assemble_planar_nested_file(
    nested_info: &PlanarInfo,
    meta: &Metadata,
    outer_coding: Coding,
    outer_lossy_color: Option<crate::LossyColor>,
    speed: crate::DecodeSpeed,
    features: Features,
    data_flags: u8,
    modes: &[PlaneMode],
    payloads: &[Vec<u8>],
) -> Result<Vec<u8>, Error> {
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let data = encode_planar_data(data_flags, modes, &refs)?;
    let mut out = Vec::new();
    crate::container::write_planar_head(
        &mut out,
        nested_info,
        meta,
        outer_coding,
        outer_lossy_color,
        speed,
        features,
    )?;
    crate::container::put_data(&mut out, &data);
    Ok(out)
}

#[cfg(feature = "encode")]
fn make_frame_payload(x0: u32, y0: u32, d: FrameDuration, present: u64, file: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(file.len() + 16);
    put_varint(&mut p, u64::from(x0));
    put_varint(&mut p, u64::from(y0));
    put_varint(&mut p, d.num);
    put_varint(&mut p, u64::from(d.den));
    put_varint(&mut p, present);
    p.extend_from_slice(file);
    p
}

/// Planar animation encoder (`aNIM` kind 1) with subsampled changed-rect alignment,
/// per-plane `Skip` / `Intra` / `Inter` mode selection, and lossless/lossy coder reuse (§3.6.3).
#[cfg(feature = "encode")]
pub struct PlanarFrameEncoder {
    canvas_info: PlanarInfo,
    meta: Metadata,
    config: FrameConfig,
    plane_configs: Vec<ImiEncoderConfig>,
    first: Option<(Vec<u8>, FrameDuration)>,
    frames: Vec<Vec<u8>>,
    prev_canvas: Option<PlanarImage>,
    since_key: u32,
}

#[cfg(feature = "encode")]
impl PlanarFrameEncoder {
    /// Create a planar animation encoder using one `ImiEncoderConfig` across all planes.
    pub fn new(info: PlanarInfo, meta: Metadata, config: FrameConfig) -> Result<Self, Error> {
        let plane_configs = vec![config.coding.clone(); info.plane_count()];
        Self::with_plane_configs(info, meta, config, plane_configs)
    }

    /// Create a planar animation encoder with explicit per-plane `ImiEncoderConfig`s
    /// (e.g. lossy `Y`/`Cb`/`Cr` paired with lossless `Alpha`).
    pub fn with_plane_configs(
        info: PlanarInfo,
        meta: Metadata,
        config: FrameConfig,
        plane_configs: Vec<ImiEncoderConfig>,
    ) -> Result<Self, Error> {
        let (resolved_info, _, _) = info.resolve_encoding(&plane_configs)?;
        Ok(Self {
            canvas_info: resolved_info,
            meta,
            config,
            plane_configs,
            first: None,
            frames: Vec::new(),
            prev_canvas: None,
            since_key: 0,
        })
    }

    /// Push one animation frame onto the planar animation.
    pub fn push_frame(
        &mut self,
        planes: &[PlaneSlice<'_>],
        duration: FrameDuration,
    ) -> Result<(), Error> {
        self.push_frame_with_progress(planes, duration, &how_far::NoPulse)
    }

    /// Push one animation frame with cooperative cancellation via `how-far`.
    pub fn push_frame_with_progress(
        &mut self,
        planes: &[PlaneSlice<'_>],
        duration: FrameDuration,
        pulse: &dyn Pulse,
    ) -> Result<(), Error> {
        pulse.check().map_err(|_| Error::Cancelled)?;
        if duration.den == 0 {
            return Err(Error::InvalidInput("zero duration denominator"));
        }
        let n = self.canvas_info.plane_count();
        if planes.len() != n {
            return Err(Error::InvalidInput("planar frame plane count mismatch"));
        }
        for i in 0..n {
            let (pw, ph) = self.canvas_info.plane_dimensions(i)?;
            let row = self.canvas_info.plane_row_bytes(i)?;
            let extent = planes[i]
                .stride()
                .checked_mul(ph as usize - 1)
                .and_then(|v| v.checked_add(row))
                .ok_or(Error::TooLarge)?;
            if planes[i].stride() < row || planes[i].data().len() < extent {
                return Err(Error::InvalidInput("planar frame plane stride/extent"));
            }
            let _ = pw;
        }
        let (resolved_canvas, outer_coding, outer_lossy_color) =
            self.canvas_info.resolve_encoding(&self.plane_configs)?;
        let speed = self.plane_configs[0].decode_speed().unwrap_or_default();

        // Frame 0: always full-canvas intra.
        if self.first.is_none() {
            let (file, recon) = self.encode_full_intra(
                &resolved_canvas,
                planes,
                outer_coding,
                outer_lossy_color,
                speed,
                &self.meta,
            )?;
            self.first = Some((file, duration));
            self.prev_canvas = Some(recon);
            self.since_key = 0;
            return Ok(());
        }

        let prev = self.prev_canvas.as_ref().unwrap();
        let key_due = self.config.keyframe_interval != 0
            && self.since_key.saturating_add(1) >= self.config.keyframe_interval;

        // 1. Per-plane changed bounding boxes.
        let mut changed_boxes: Vec<Option<(u32, u32, u32, u32)>> = Vec::with_capacity(n);
        for k in 0..n {
            let (pw, ph) = self.canvas_info.plane_dimensions(k)?;
            let sb = self.canvas_info.planes()[k].sample().bytes();
            changed_boxes.push(changed_plane_bbox(planes[k], &prev.planes[k], pw, ph, sb));
        }

        // All planes unchanged and not keyframe due -> F_PREVIOUS | F_EMPTY (0 nested bytes).
        if self.config.inter && !key_due && changed_boxes.iter().all(Option::is_none) {
            self.frames.push(make_frame_payload(
                0,
                0,
                duration,
                F_PREVIOUS | F_EMPTY,
                &[],
            ));
            self.since_key = self.since_key.saturating_add(1);
            return Ok(());
        }

        let none_meta = Metadata::default();
        if !self.config.inter || key_due {
            let (file, recon) = self.encode_full_intra(
                &resolved_canvas,
                planes,
                outer_coding,
                outer_lossy_color,
                speed,
                &none_meta,
            )?;
            self.frames
                .push(make_frame_payload(0, 0, duration, 0, &file));
            self.prev_canvas = Some(recon);
            self.since_key = 0;
            return Ok(());
        }

        // 2. Map changed plane boxes to display coordinates and snap to LCM(hx), LCM(vy).
        let w = u64::from(self.canvas_info.width());
        let h = u64::from(self.canvas_info.height());
        let cox = u64::from(self.canvas_info.crop_origin().0);
        let coy = u64::from(self.canvas_info.crop_origin().1);
        let mut ux0 = w;
        let mut uy0 = h;
        let mut ux1 = 0u64;
        let mut uy1 = 0u64;
        let mut grid_x = 1u64;
        let mut grid_y = 1u64;
        for (k, p) in self.canvas_info.planes().iter().enumerate() {
            let hx = u64::from(p.hx());
            let vy = u64::from(p.vy());
            grid_x = lcm_u64(grid_x, hx)?;
            grid_y = lcm_u64(grid_y, vy)?;
            if let Some((px0, py0, px1, py1)) = changed_boxes[k] {
                let cx0 = cox / hx;
                let cy0 = coy / vy;
                let dx0 = (cx0 + u64::from(px0)) * hx;
                let dx1 = (cx0 + u64::from(px1)) * hx;
                let dy0 = (cy0 + u64::from(py0)) * vy;
                let dy1 = (cy0 + u64::from(py1)) * vy;
                ux0 = ux0.min(dx0.saturating_sub(cox));
                ux1 = ux1.max(dx1.saturating_sub(cox).min(w));
                uy0 = uy0.min(dy0.saturating_sub(coy));
                uy1 = uy1.max(dy1.saturating_sub(coy).min(h));
            }
        }
        let abs_x0 = ((cox + ux0) / grid_x * grid_x).max(cox);
        let abs_x1 = ((cox + ux1).div_ceil(grid_x) * grid_x).min(cox + w);
        let abs_y0 = ((coy + uy0) / grid_y * grid_y).max(coy);
        let abs_y1 = ((coy + uy1).div_ceil(grid_y) * grid_y).min(coy + h);
        let x0 = (abs_x0 - cox) as u32;
        let y0 = (abs_y0 - coy) as u32;
        let rw = (abs_x1 - abs_x0) as u32;
        let rh = (abs_y1 - abs_y0) as u32;

        // 3. Build nested PlanarInfo with canonical nested crop_origin.
        let nested_ox = if x0 == 0 {
            self.canvas_info.crop_origin().0
        } else {
            0
        };
        let nested_oy = if y0 == 0 {
            self.canvas_info.crop_origin().1
        } else {
            0
        };
        let mut nested_info = PlanarInfo::new(rw, rh, resolved_canvas.planes().to_vec())
            .with_crop_origin(nested_ox, nested_oy)
            .with_chroma_siting(resolved_canvas.chroma_siting())
            .with_cicp(resolved_canvas.cicp())
            .with_alpha_mode(resolved_canvas.alpha_mode());
        if let Some(pc) = resolved_canvas.parametric_cicp() {
            nested_info = nested_info.with_parametric_cicp(*pc);
        }
        let dst_rects = validate_planar_subrect(&resolved_canvas, &nested_info, x0, y0)?;

        // 4. Per-plane mode selection: Skip / Intra / Inter.
        let mut modes = Vec::with_capacity(n);
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut features = nested_info.required_sample_features(outer_coding);
        let mut updated_rects: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);

        for k in 0..n {
            pulse.check().map_err(|_| Error::Cancelled)?;
            if changed_boxes[k].is_none() {
                modes.push(PlaneMode::Skip);
                payloads.push(Vec::new());
                updated_rects.push(None);
                continue;
            }
            let (px0, py0, pw, ph) = dst_rects[k];
            let spec = resolved_canvas.planes()[k];
            let sb = spec.sample().bytes();
            let (pc, plc) =
                resolved_canvas.effective_plane_mode(k, outer_coding, outer_lossy_color);
            let sub_info = nested_info.sub_plane_info(k, pw, ph, pc, plc);
            let cur_rect = extract_rect_slice(planes[k], px0, py0, pw, ph, sb)?;
            let row = pw as usize * sb;

            let (mut best_bytes, mut best_feats) = encode_subplane(
                &sub_info,
                pc,
                plc,
                PlaneSlice::packed(&cur_rect, row),
                None,
                &self.plane_configs[k],
                crate::v4::DirectoryPlacement::None,
            )?;
            let mut best_mode = PlaneMode::Intra;

            let prev_rect = extract_rect_slice(prev.planes[k].as_slice(), px0, py0, pw, ph, sb)?;
            if !is_near_lossless(pc, &self.plane_configs[k])
                && plane_supports_inter(spec, pc, &self.plane_configs[k])
                && let Ok((inter_bytes, inter_feats)) = encode_subplane(
                    &sub_info,
                    pc,
                    plc,
                    PlaneSlice::packed(&cur_rect, row),
                    Some(PlaneSlice::packed(&prev_rect, row)),
                    &self.plane_configs[k],
                    crate::v4::DirectoryPlacement::None,
                )
                && inter_bytes.len() < best_bytes.len()
            {
                best_bytes = inter_bytes;
                best_feats = inter_feats;
                best_mode = PlaneMode::Inter;
            }

            let recon_rect =
                if pc == Coding::Lossless && !is_near_lossless(pc, &self.plane_configs[k]) {
                    cur_rect
                } else {
                    decode_subplane_for_encoder(
                        &sub_info,
                        pc,
                        plc,
                        best_feats,
                        &best_bytes,
                        best_mode == PlaneMode::Inter,
                        (best_mode == PlaneMode::Inter).then_some(prev_rect.as_slice()),
                    )?
                };
            features = features.union(best_feats);
            modes.push(best_mode);
            payloads.push(best_bytes);
            updated_rects.push(Some(recon_rect));
        }

        let dep_file = assemble_planar_nested_file(
            &nested_info,
            &none_meta,
            outer_coding,
            outer_lossy_color,
            speed,
            features,
            1, // data_flags = 0x01 (per-plane mode map)
            &modes,
            &payloads,
        )?;
        let dep_fram = make_frame_payload(x0, y0, duration, F_PREVIOUS, &dep_file);

        // 5. If large changed area (2 * area >= W * H), compare against full-canvas intra.
        let area = u64::from(rw) * u64::from(rh);
        if area.saturating_mul(2) >= w * h {
            let (intra_file, intra_recon) = self.encode_full_intra(
                &resolved_canvas,
                planes,
                outer_coding,
                outer_lossy_color,
                speed,
                &none_meta,
            )?;
            let intra_fram = make_frame_payload(0, 0, duration, 0, &intra_file);
            if intra_fram.len() <= dep_fram.len() {
                self.frames.push(intra_fram);
                self.prev_canvas = Some(intra_recon);
                self.since_key = 0;
                return Ok(());
            }
        }

        // Apply updated rectangles onto prev_canvas.
        let canvas_mut = self.prev_canvas.as_mut().unwrap();
        for (k, maybe_rect) in updated_rects.into_iter().enumerate() {
            if let Some(rect_bytes) = maybe_rect {
                let (px0, py0, pw, ph) = dst_rects[k];
                let sb = self.canvas_info.planes()[k].sample().bytes();
                write_rect_into_plane(
                    &mut canvas_mut.planes[k],
                    px0,
                    py0,
                    pw,
                    ph,
                    &rect_bytes,
                    pw as usize * sb,
                    sb,
                );
            }
        }
        self.frames.push(dep_fram);
        self.since_key = self.since_key.saturating_add(1);
        Ok(())
    }

    fn encode_full_intra(
        &self,
        canvas: &PlanarInfo,
        planes: &[PlaneSlice<'_>],
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
        speed: crate::DecodeSpeed,
        meta: &Metadata,
    ) -> Result<(Vec<u8>, PlanarImage), Error> {
        let n = canvas.plane_count();
        let mut features = canvas.required_sample_features(outer_coding);
        let mut payloads = Vec::with_capacity(n);
        let mut recon = PlanarImage::zeroed(canvas.clone())?;
        for k in 0..n {
            let (pw, ph) = canvas.plane_dimensions(k)?;
            let (pc, plc) = canvas.effective_plane_mode(k, outer_coding, outer_lossy_color);
            let sub_info = canvas.sub_plane_info(k, pw, ph, pc, plc);
            let (bytes, sub_feats) = encode_subplane(
                &sub_info,
                pc,
                plc,
                planes[k],
                None,
                &self.plane_configs[k],
                crate::v4::DirectoryPlacement::None,
            )?;
            if pc == Coding::Lossless && !is_near_lossless(pc, &self.plane_configs[k]) {
                let row = recon.planes[k].stride;
                for y in 0..ph as usize {
                    let s = y * planes[k].stride();
                    let d = y * row;
                    recon.planes[k].data[d..d + row].copy_from_slice(&planes[k].data()[s..s + row]);
                }
            } else {
                let dec = decode_subplane_for_encoder(
                    &sub_info, pc, plc, sub_feats, &bytes, false, None,
                )?;
                recon.planes[k].data = dec;
            }
            features = features.union(sub_feats);
            payloads.push(bytes);
        }
        let file = assemble_planar_nested_file(
            canvas,
            meta,
            outer_coding,
            outer_lossy_color,
            speed,
            features,
            0, // data_flags = 0x00 (all Intra)
            &[],
            &payloads,
        )?;
        Ok((file, recon))
    }

    /// Finish encoding the planar animation (`aNIM` v1, flags = 1).
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        let (first, duration) = self.first.ok_or(Error::InvalidInput("no frames"))?;
        if self.frames.is_empty() {
            return crate::checksum::finish_file_with_provider(
                first,
                self.config
                    .coding
                    .checksum()
                    .then_some(self.config.coding.hash_algorithm()),
                self.config.coding.hash_provider(),
            );
        }
        let mut control = vec![1u8]; // aNIM v1
        put_varint(&mut control, u64::from(self.config.loop_count));
        put_varint(&mut control, (self.frames.len() + 1) as u64);
        put_varint(&mut control, duration.num);
        put_varint(&mut control, u64::from(duration.den));
        control.push(1); // flags bit 0 = Animation
        crate::v4::emit::finish_sequence(
            first,
            self.frames,
            &[(ANIM, control.as_slice())],
            Features::EMPTY,
            self.config.coding.checksum_algorithm(),
            self.config.coding.hash_provider(),
            &how_far::NoPulse,
        )
    }
}

/// Planar unified sequence encoder (`aNIM` kind 4, `Feature::SequenceItems`) with
/// `FRAME_REFERENCE` and canonical planar `pSUM` (`IMI/v1/pSUM/pl\0\0`) (§3.6.4).
#[cfg(feature = "encode")]
pub struct PlanarSequenceEncoder {
    kind: crate::SequenceKind,
    config: FrameConfig,
    first: Option<(Vec<u8>, FrameDuration)>,
    items: Vec<Vec<u8>>,
    identities: Vec<(PlanarInfo, Digest)>,
    since_key: u32,
}

#[cfg(feature = "encode")]
impl PlanarSequenceEncoder {
    pub fn new(kind: crate::SequenceKind, config: FrameConfig) -> Self {
        Self {
            kind,
            config,
            first: None,
            items: Vec::new(),
            identities: Vec::new(),
            since_key: 0,
        }
    }

    /// Encode one planar sequence item, optionally predicting from an earlier reconstructed
    /// item (`reference = Some((ordinal, &ref_image))`) verified against its canonical planar digest.
    pub fn push(
        &mut self,
        info: &PlanarInfo,
        planes: &[PlaneSlice<'_>],
        meta: Option<&Metadata>,
        duration: FrameDuration,
        reference: Option<(usize, &PlanarImage)>,
        plane_configs: Option<&[ImiEncoderConfig]>,
    ) -> Result<PlanarImage, Error> {
        if duration.den == 0 {
            return Err(Error::InvalidInput("zero duration denominator"));
        }
        let n = info.plane_count();
        if planes.len() != n {
            return Err(Error::InvalidInput("planar item plane count mismatch"));
        }
        if self.kind == crate::SequenceKind::Animation
            && self.identities.first().is_some_and(|(first_info, _)| {
                first_info.width() != info.width()
                    || first_info.height() != info.height()
                    || first_info.crop_origin() != info.crop_origin()
                    || first_info.chroma_siting() != info.chroma_siting()
                    || first_info.plane_count() != info.plane_count()
                    || first_info
                        .planes()
                        .iter()
                        .zip(info.planes())
                        .any(|(a, b)| !a.same_layout(*b))
            })
        {
            return Err(Error::InvalidInput(
                "planar animation canvas layout changes",
            ));
        }
        let default_cfgs = vec![self.config.coding.clone(); n];
        let cfgs = plane_configs.unwrap_or(&default_cfgs);
        if cfgs.len() != n {
            return Err(Error::InvalidInput("planar item config count mismatch"));
        }
        let (resolved_info, outer_coding, outer_lossy_color) = info.resolve_encoding(cfgs)?;
        let default_meta = Metadata::default();
        let meta = meta.unwrap_or(&default_meta);
        let speed = cfgs[0].decode_speed().unwrap_or_default();

        // Verify offered reference against canonical planar digest.
        let mut candidate: Option<(usize, &PlanarImage, Digest)> = None;
        if let Some((ref_idx, ref_img)) = reference {
            let (ref_info, ref_hash) = self
                .identities
                .get(ref_idx)
                .ok_or(Error::InvalidInput("reference is not an earlier item"))?;
            validate_planar_subrect(ref_info, &resolved_info, 0, 0)?;
            let ref_slices = ref_img.plane_slices();
            let got = crate::pixelsum::digest_planar_with_provider(
                ref_hash.algorithm(),
                ref_info,
                ref_idx as u64,
                &ref_slices,
                self.config.coding.hash_provider(),
            )?;
            if got != *ref_hash {
                return Err(Error::InvalidInput(
                    "planar reference raster does not match encoded image",
                ));
            }
            candidate = Some((ref_idx, ref_img, *ref_hash));
        }

        // Encode independent intra version first.
        let mut intra_features = resolved_info.required_sample_features(outer_coding);
        let mut intra_payloads = Vec::with_capacity(n);
        let mut intra_recon = PlanarImage::zeroed(resolved_info.clone())?;
        for k in 0..n {
            let (pw, ph) = resolved_info.plane_dimensions(k)?;
            let (pc, plc) = resolved_info.effective_plane_mode(k, outer_coding, outer_lossy_color);
            let sub_info = resolved_info.sub_plane_info(k, pw, ph, pc, plc);
            let (bytes, sub_feats) = encode_subplane(
                &sub_info,
                pc,
                plc,
                planes[k],
                None,
                &cfgs[k],
                crate::v4::DirectoryPlacement::None,
            )?;
            if pc == Coding::Lossless && !is_near_lossless(pc, &cfgs[k]) {
                let row = intra_recon.planes[k].stride;
                for y in 0..ph as usize {
                    let s = y * planes[k].stride();
                    let d = y * row;
                    intra_recon.planes[k].data[d..d + row]
                        .copy_from_slice(&planes[k].data()[s..s + row]);
                }
            } else {
                intra_recon.planes[k].data = decode_subplane_for_encoder(
                    &sub_info, pc, plc, sub_feats, &bytes, false, None,
                )?;
            }
            intra_features = intra_features.union(sub_feats);
            intra_payloads.push(bytes);
        }
        let mut best_file = assemble_planar_nested_file(
            &resolved_info,
            meta,
            outer_coding,
            outer_lossy_color,
            speed,
            intra_features,
            0,
            &[],
            &intra_payloads,
        )?;
        let mut best_recon = intra_recon;
        let mut chosen_ref: Option<(usize, Digest)> = None;

        let key_due = self.config.keyframe_interval != 0
            && self.since_key.saturating_add(1) >= self.config.keyframe_interval;
        if self.config.inter
            && !key_due
            && let Some((ref_idx, ref_img, ref_hash)) = candidate
        {
            let mut modes = Vec::with_capacity(n);
            let mut payloads = Vec::with_capacity(n);
            let mut dep_features = resolved_info.required_sample_features(outer_coding);
            let mut dep_recon = ref_img.clone();
            for k in 0..n {
                let (pw, ph) = resolved_info.plane_dimensions(k)?;
                let spec = resolved_info.planes()[k];
                let sb = spec.sample().bytes();
                let (pc, plc) =
                    resolved_info.effective_plane_mode(k, outer_coding, outer_lossy_color);
                if changed_plane_bbox(planes[k], &ref_img.planes[k], pw, ph, sb).is_none() {
                    modes.push(PlaneMode::Skip);
                    payloads.push(Vec::new());
                    continue;
                }
                let sub_info = resolved_info.sub_plane_info(k, pw, ph, pc, plc);
                let mut plane_bytes = intra_payloads[k].clone();
                let mut plane_feats = intra_features;
                let mut plane_mode = PlaneMode::Intra;
                if !is_near_lossless(pc, &cfgs[k])
                    && plane_supports_inter(spec, pc, &cfgs[k])
                    && let Ok((inter_bytes, inter_feats)) = encode_subplane(
                        &sub_info,
                        pc,
                        plc,
                        planes[k],
                        Some(ref_img.planes[k].as_slice()),
                        &cfgs[k],
                        crate::v4::DirectoryPlacement::None,
                    )
                    && inter_bytes.len() < plane_bytes.len()
                {
                    plane_bytes = inter_bytes;
                    plane_feats = inter_feats;
                    plane_mode = PlaneMode::Inter;
                }
                if pc == Coding::Lossless && !is_near_lossless(pc, &cfgs[k]) {
                    let row = dep_recon.planes[k].stride;
                    for y in 0..ph as usize {
                        let s = y * planes[k].stride();
                        let d = y * row;
                        dep_recon.planes[k].data[d..d + row]
                            .copy_from_slice(&planes[k].data()[s..s + row]);
                    }
                } else {
                    dep_recon.planes[k].data = decode_subplane_for_encoder(
                        &sub_info,
                        pc,
                        plc,
                        plane_feats,
                        &plane_bytes,
                        plane_mode == PlaneMode::Inter,
                        (plane_mode == PlaneMode::Inter).then_some(ref_img.planes[k].data()),
                    )?;
                }
                dep_features = dep_features.union(plane_feats);
                modes.push(plane_mode);
                payloads.push(plane_bytes);
            }
            let dep_file = assemble_planar_nested_file(
                &resolved_info,
                meta,
                outer_coding,
                outer_lossy_color,
                speed,
                dep_features,
                1,
                &modes,
                &payloads,
            )?;
            // Accept dependent encoding whenever it beats intra (or saves bytes via Skip/Inter).
            if dep_file.len().saturating_add(24) < best_file.len()
                || modes.contains(&PlaneMode::Skip)
            {
                best_file = dep_file;
                best_recon = dep_recon;
                chosen_ref = Some((ref_idx, ref_hash));
            }
        }

        let ordinal = self.identities.len();
        let algo = self.config.coding.hash_algorithm();
        let recon_slices = best_recon.plane_slices();
        let digest = crate::pixelsum::digest_planar_with_provider(
            algo,
            &resolved_info,
            ordinal as u64,
            &recon_slices,
            self.config.coding.hash_provider(),
        )?;
        if ordinal == 0 {
            self.first = Some((best_file, duration));
        } else {
            let fram = if let Some((ref_idx, ref_hash)) = chosen_ref {
                let mut val = Vec::new();
                put_varint(&mut val, ref_idx as u64);
                val.push(ref_hash.algorithm().wire());
                val.extend_from_slice(ref_hash.as_bytes());
                let mut recs = Vec::new();
                crate::parse::records::put_record(
                    &mut recs,
                    crate::registry::FRAME_REFERENCE,
                    &val,
                );
                let mut out = make_frame_payload(0, 0, duration, F_RECORDS, &[]);
                put_varint(&mut out, recs.len() as u64);
                out.extend_from_slice(&recs);
                out.extend_from_slice(&best_file);
                out
            } else {
                make_frame_payload(0, 0, duration, 0, &best_file)
            };
            self.items.push(fram);
        }
        self.identities.push((resolved_info, digest));
        self.since_key = if chosen_ref.is_some() {
            self.since_key.saturating_add(1)
        } else {
            0
        };
        Ok(best_recon)
    }

    /// Finish encoding the unified planar sequence (`aNIM` v1).
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        let (first, duration) = self.first.ok_or(Error::InvalidInput("no frames"))?;
        let mut control = vec![1u8]; // aNIM v1
        put_varint(&mut control, u64::from(self.config.loop_count));
        put_varint(&mut control, self.identities.len() as u64);
        put_varint(&mut control, duration.num);
        put_varint(&mut control, u64::from(duration.den));
        control.push(u8::from(self.kind == crate::SequenceKind::Animation));
        crate::v4::emit::finish_sequence(
            first,
            self.items,
            &[(ANIM, control.as_slice())],
            Features::EMPTY,
            self.config.coding.checksum_algorithm(),
            self.config.coding.hash_provider(),
            &how_far::NoPulse,
        )
    }

    /// Finish encoding the unified planar sequence and attach a canonical planar `pSUM` chunk.
    pub fn finish_with_psum(self, algo: HashAlgorithm) -> Result<Vec<u8>, Error> {
        let provider = self.config.coding.shared_hash_provider();
        let file = self.finish()?;
        crate::pixelsum::add_planar_pixel_checksum_with_provider(file, algo, provider.as_deref())
    }
}

/// Decoder for still planar files, planar animations, and planar sequences
/// (`aNIM` v1) with `FRAME_REFERENCE` and canonical planar `pSUM` verification.
pub struct PlanarFrameDecoder<'a> {
    data: &'a [u8],
    canvas: PlanarInfo,
    outer_coding: Coding,
    outer_lossy_color: Option<crate::LossyColor>,
    outer_declared: Features,
    kind: FrameKind,
    loop_count: u32,
    first_duration: FrameDuration,
    frames: Vec<&'a [u8]>,
    primary_data: &'a [u8],
    pixelsum: crate::pixelsum::Table<'a>,
    pixel_status: crate::PixelChecksumStatus,
    limits: Limits,
    hash_provider: Option<alloc::sync::Arc<dyn crate::HashProvider>>,
    pos: usize,
    cur: Option<PlanarFrameHeader>,
    cur_nested: Option<&'a [u8]>,
}

impl<'a> PlanarFrameDecoder<'a> {
    /// Open a planar file, animation, or sequence with [`Limits::DEFAULT`].
    pub fn new(data: &'a [u8]) -> Result<Self, Error> {
        Self::with_limits(data, Limits::DEFAULT)
    }

    /// Open a planar file, animation, or sequence under explicit [`Limits`].
    pub fn with_limits(data: &'a [u8], limits: Limits) -> Result<Self, Error> {
        let session = DecodeSession::new(DecodePolicy::default().with_output_limits(limits));
        session.admit_input(data)?;
        let _inp = session.v4_precharged()?;
        let file = crate::v4::file::parse_file(data, &session)?;
        let canvas = file
            .header
            .planar
            .as_ref()
            .ok_or(Error::InvalidInput("file is not a planar image"))?
            .clone();
        check_planar_limits(&canvas, &limits)?;
        let (kind, loop_count, expected_count, first_duration) =
            crate::frames::sequence_control(&file)?;
        if expected_count != file.frames.len() as u64 + 1 {
            return Err(Error::Corrupt("planar frame count mismatch"));
        }
        // Validate every nested fRAM header upfront (features covered by outer header).
        for (idx, fram) in file.frames.iter().enumerate() {
            let ctrl = crate::frames::frame_control(fram, file.header.version)?;
            if ctrl.reference.is_some()
                && (ctrl.x0 != 0 || ctrl.y0 != 0 || ctrl.present & (F_PREVIOUS | F_EMPTY) != 0)
            {
                return Err(Error::Corrupt(
                    "conflicting planar frame reference controls",
                ));
            }
            if ctrl.present & F_EMPTY != 0 {
                if !ctrl.nested.is_empty()
                    || (ctrl.present & F_PREVIOUS == 0)
                    || kind != FrameKind::Animation
                {
                    return Err(Error::Corrupt("invalid empty planar frame"));
                }
                continue;
            }
            let mut r = crate::ByteReader::new(ctrl.nested);
            let hp = crate::parse::header::read_header_v4(&mut r, u64::MAX)?;
            if !file.declared.covers(hp.declared) {
                return Err(Error::Corrupt(
                    "frame needs a feature the file does not declare",
                ));
            }
            let nested_planar = hp
                .header
                .planar
                .as_ref()
                .ok_or(Error::Corrupt("planar sequence contains non-planar frame"))?;
            if let Some((ref_idx, _)) = ctrl.reference {
                if ref_idx >= (idx + 1) as u64 {
                    return Err(Error::Corrupt("invalid planar FRAME_REFERENCE ordinal"));
                }
                validate_planar_subrect(&canvas, nested_planar, ctrl.x0, ctrl.y0)?;
            } else if ctrl.present & F_PREVIOUS != 0 || kind == FrameKind::Animation {
                validate_planar_subrect(&canvas, nested_planar, ctrl.x0, ctrl.y0)?;
            }
        }
        let pixel_status = file.pixelsum.status();
        Ok(Self {
            data,
            canvas,
            outer_coding: file.header.coding,
            outer_lossy_color: file.header.lossy_color,
            outer_declared: file.declared,
            kind,
            loop_count,
            first_duration,
            frames: file.frames,
            primary_data: file.data,
            pixelsum: file.pixelsum,
            pixel_status,
            limits,
            hash_provider: None,
            pos: 0,
            cur: None,
            cur_nested: None,
        })
    }

    #[must_use]
    pub fn canvas_info(&self) -> &PlanarInfo {
        &self.canvas
    }

    #[must_use]
    pub fn kind(&self) -> FrameKind {
        self.kind
    }

    #[must_use]
    pub fn is_unified(&self) -> bool {
        self.kind != FrameKind::Still
    }

    #[must_use]
    pub fn loop_count(&self) -> u32 {
        self.loop_count
    }

    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len() + 1
    }

    #[must_use]
    pub fn pixel_checksum_status(&self) -> crate::PixelChecksumStatus {
        self.pixel_status
    }

    /// Attach an external [`crate::HashProvider`] for DI-only planar `pSUM`
    /// and `FRAME_REFERENCE` digests (`SHA-256`, `SHA-384`, `SHA-512`).
    #[must_use]
    pub fn with_hash_provider(
        mut self,
        provider: alloc::sync::Arc<dyn crate::HashProvider>,
    ) -> Self {
        self.pixel_status = self.pixelsum.status_with_provider(Some(&*provider));
        self.hash_provider = Some(provider);
        self
    }

    /// Advance to the next frame/item, returning its header or `None` at end.
    pub fn next_frame(&mut self) -> Result<Option<PlanarFrameHeader>, Error> {
        let idx = self.pos;
        if idx >= self.frame_count() {
            self.cur = None;
            self.cur_nested = None;
            return Ok(None);
        }
        self.pos += 1;
        if idx == 0 {
            let hdr = PlanarFrameHeader {
                index: 0,
                x0: 0,
                y0: 0,
                width: self.canvas.width(),
                height: self.canvas.height(),
                duration: self.first_duration,
                uses_previous: false,
                coding: Some(self.outer_coding),
                reference_index: None,
                reference_hash: None,
            };
            self.cur = Some(hdr);
            self.cur_nested = None;
            return Ok(Some(hdr));
        }
        let ctrl = crate::frames::frame_control(self.frames[idx - 1], 4)?;
        if ctrl.present & F_EMPTY != 0 {
            let hdr = PlanarFrameHeader {
                index: idx,
                x0: 0,
                y0: 0,
                width: 0,
                height: 0,
                duration: ctrl.duration,
                uses_previous: true,
                coding: None,
                reference_index: None,
                reference_hash: None,
            };
            self.cur = Some(hdr);
            self.cur_nested = None;
            return Ok(Some(hdr));
        }
        let mut r = crate::ByteReader::new(ctrl.nested);
        let hp = crate::parse::header::read_header_v4(&mut r, u64::MAX)?;
        let nested_planar = hp
            .header
            .planar
            .as_ref()
            .ok_or(Error::Corrupt("planar sequence contains non-planar frame"))?;
        let (ref_idx, ref_hash) = match ctrl.reference {
            Some((i, h)) => (Some(i as usize), Some(h)),
            None => (None, None),
        };
        let uses_previous =
            (ctrl.present & F_PREVIOUS != 0) || ref_idx.is_some_and(|r| r + 1 == idx);
        let hdr = PlanarFrameHeader {
            index: idx,
            x0: ctrl.x0,
            y0: ctrl.y0,
            width: nested_planar.width(),
            height: nested_planar.height(),
            duration: ctrl.duration,
            uses_previous,
            coding: Some(hp.header.coding),
            reference_index: ref_idx,
            reference_hash: ref_hash,
        };
        self.cur = Some(hdr);
        self.cur_nested = Some(ctrl.nested);
        Ok(Some(hdr))
    }

    /// Decode the current frame into `canvas` (compositing in-place on dependent frames)
    /// and verify canonical planar `pSUM` when present.
    pub fn decode_into(&mut self, canvas: &mut PlanarImage) -> Result<(), Error> {
        self.decode_into_with_reference(canvas, None)
    }

    /// Decode the current frame into `canvas`, using an explicit `reference` image when
    /// the frame declares a non-immediate `FRAME_REFERENCE` (unified `aNIM` kind 4).
    pub fn decode_into_with_reference(
        &mut self,
        canvas: &mut PlanarImage,
        reference: Option<&PlanarImage>,
    ) -> Result<(), Error> {
        let provider = self.hash_provider.clone();
        self.decode_into_with_reference_and_provider(canvas, reference, provider.as_deref())
    }

    pub(crate) fn decode_into_with_reference_and_provider(
        &mut self,
        canvas: &mut PlanarImage,
        reference: Option<&PlanarImage>,
        provider: Option<&dyn crate::HashProvider>,
    ) -> Result<(), Error> {
        let hdr = self
            .cur
            .ok_or(Error::InvalidInput("no current planar frame"))?;
        if !canvas.info().same_buffer_layout(&self.canvas) {
            return Err(Error::InvalidInput("planar canvas layout mismatch"));
        }
        let session = DecodeSession::new(DecodePolicy::default().with_output_limits(self.limits));
        let _ = self.data.len();

        if hdr.index == 0 {
            let parsed = parse_planar_data(self.primary_data, self.canvas.plane_count(), false)?;
            for k in 0..self.canvas.plane_count() {
                let (pw, ph) = self.canvas.plane_dimensions(k)?;
                let (pc, plc) =
                    self.canvas
                        .effective_plane_mode(k, self.outer_coding, self.outer_lossy_color);
                let sub_info = self.canvas.sub_plane_info(k, pw, ph, pc, plc);
                let stride = canvas.planes[k].stride;
                let _inp = session.v4_precharged()?;
                decode_subplane_into(
                    sub_info,
                    pc,
                    plc,
                    self.outer_declared,
                    parsed.payloads[k],
                    &mut canvas.planes[k].data,
                    stride,
                    false,
                    &session,
                )?;
            }
        } else if hdr.coding.is_none() {
            // F_PREVIOUS | F_EMPTY: canvas stays unchanged.
        } else {
            let nested_bytes = self
                .cur_nested
                .ok_or(Error::Corrupt("missing planar frame bytes"))?;
            let _inp = session.v4_precharged()?;
            let nested_file = crate::v4::file::parse_file(nested_bytes, &session)?;
            let nested_planar = nested_file
                .header
                .planar
                .as_ref()
                .ok_or(Error::Corrupt("planar sequence contains non-planar frame"))?;
            let inter = hdr.uses_previous || hdr.reference_index.is_some();

            // If FRAME_REFERENCE is declared, validate layout, verify reference
            // raster digest, and seed canvas.
            if let (Some(ref_idx), Some(ref_hash)) = (hdr.reference_index, hdr.reference_hash) {
                if let Some(explicit_ref) = reference
                    && (!explicit_ref.info().same_buffer_layout(&self.canvas)
                        || explicit_ref.planes.len() != canvas.planes.len()
                        || explicit_ref
                            .planes
                            .iter()
                            .zip(&canvas.planes)
                            .any(|(a, b)| a.data.len() != b.data.len()))
                {
                    return Err(Error::InvalidInput("planar reference layout mismatch"));
                }
                let ref_img = reference.unwrap_or(canvas);
                let ref_slices = ref_img.plane_slices();
                let got = crate::pixelsum::digest_planar_with_provider(
                    ref_hash.algorithm(),
                    ref_img.info(),
                    ref_idx as u64,
                    &ref_slices,
                    provider,
                )?;
                if got != ref_hash {
                    return Err(Error::Corrupt("planar FRAME_REFERENCE digest mismatch"));
                }
                if let Some(explicit_ref) = reference {
                    for k in 0..canvas.planes.len() {
                        canvas.planes[k]
                            .data
                            .copy_from_slice(&explicit_ref.planes[k].data);
                    }
                }
            }

            let dst_rects = validate_planar_subrect(&self.canvas, nested_planar, hdr.x0, hdr.y0)?;
            let parsed = parse_planar_data(nested_file.data, nested_planar.plane_count(), inter)?;
            for k in 0..nested_planar.plane_count() {
                if parsed.modes[k] == PlaneMode::Skip {
                    continue;
                }
                let (px0, py0, pw, ph) = dst_rects[k];
                let (pc, plc) = nested_planar.effective_plane_mode(
                    k,
                    nested_file.header.coding,
                    nested_file.header.lossy_color,
                );
                let sub_info = nested_planar.sub_plane_info(k, pw, ph, pc, plc);
                let sb = nested_planar.planes()[k].sample().bytes();
                let stride = canvas.planes[k].stride;
                let offset = py0 as usize * stride + px0 as usize * sb;
                decode_subplane_into(
                    sub_info,
                    pc,
                    plc,
                    nested_file.declared,
                    parsed.payloads[k],
                    &mut canvas.planes[k].data[offset..],
                    stride,
                    parsed.modes[k] == PlaneMode::Inter,
                    &session,
                )?;
            }
        }

        // Verify canonical planar pSUM for this frame ordinal when present.
        if matches!(self.pixelsum, crate::pixelsum::Table::Known(..)) {
            let slices = canvas.plane_slices();
            if self.pixelsum.verify_planar_checked_with_provider(
                hdr.index,
                &self.canvas,
                &slices,
                1,
                provider,
                || Ok(()),
            )? {
                self.pixel_status = crate::PixelChecksumStatus::Verified;
            }
        }
        Ok(())
    }
}
