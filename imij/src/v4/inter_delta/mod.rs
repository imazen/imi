//! Shared in-place inter-frame temporal-delta transforms for V4 Tag 1 (Zstd)
//! and Tag 2 (Fast LZ) dependent frames.
//!
//! All four transforms operate directly in place on `output` (which already
//! holds the previous frame's reference pixels for the group rectangle) with
//! zero row scratch, zero unsafe code (`#![forbid(unsafe_code)]`), and
//! `#![no_std]` + `alloc` compatibility:
//!
//! 1. `TempSub` (T2 = 23, T1 = 11): byte-wise wrapping temporal subtract across
//!    all admitted `Channels × SampleType` formats.
//! 2. `TempSubSgPlanar` (T2 = 24, T1 = 12): temporal subtract + planar
//!    SubGreen `[dG][dR-dG][dB-dG]([dA])` for `RGB8` / `RGBA8`.
//! 3. `TempSpan8Up` (T2 = 25, T1 = 13): whole-row and 8-pixel-span temporal
//!    skip + solid + `COPY_UP1` + literal for `Gray8` / `Scalar U8` / `RGB8` /
//!    `RGBA8` (`ch ∈ {1, 3, 4}`).
//! 4. `TempSpan8Delta` (T2 = 26, T1 = 14): whole-row and 8-pixel-span temporal
//!    skip + solid + byte-wise `DELTA_PREV` + literal for `Gray8` / `Scalar U8`
//!    / `RGB8` / `RGBA8` (`ch ∈ {1, 3, 4}`).

#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use crate::{Channels, Error, SampleType};

mod simd;
mod span8;
#[cfg(all(test, feature = "encode"))]
mod tests;

#[cfg(feature = "encode")]
use self::simd::sub_into;
use self::simd::{add_inplace, sg_planar_add_rgb8, sg_planar_add_rgba8};
#[cfg(feature = "encode")]
pub(crate) use self::span8::forward_temp_span8;
pub(crate) use self::span8::{inverse_temp_span8, temp_span8_expanded_len, temp_span8_len_cap};

pub(super) const BAD_INTER: Error = Error::Corrupt("V4 inter-frame delta filter");

pub(super) const OP_KEEP_PREV: u8 = 0;
pub(super) const OP_SOLID: u8 = 1;
/// `OP_COPY_UP1` for `TempSpan8Up` (`USE_DELTA == false`), or
/// `OP_DELTA_PREV` for `TempSpan8Delta` (`USE_DELTA == true`).
pub(super) const OP_UP_OR_DELTA: u8 = 2;
pub(super) const OP_LITERAL: u8 = 3;

/// Whether `(channels, sample)` is admitted by `TempSubSgPlanar` (T2 = 24, T1 = 12):
/// any 3- or 4-channel 1-byte sample format (`U8`, plus `I8` under `extended`).
pub(crate) const fn supports_temp_sub_sg_planar(channels: Channels, sample: SampleType) -> bool {
    matches!(channels.count(), 3 | 4) && super::zstd_filter::is_1b_sample(sample)
}

/// Whether `(channels, sample)` is admitted by `TempSpan8Up` / `TempSpan8Delta`
/// (T2 = 25..=26, T1 = 13..=14): any admitted `CH_ALL × S_FAST_LZ` format with
/// `bpp = channels.count() * sample.bytes() ∈ {1, 2, 3, 4}`.
pub(crate) const fn supports_temp_span8(channels: Channels, sample: SampleType) -> bool {
    let sample_ok = match sample {
        SampleType::U8 | SampleType::U16 | SampleType::F16 => true,
        #[cfg(feature = "extended")]
        SampleType::I8 | SampleType::I16 | SampleType::U32 | SampleType::I32 | SampleType::F32 => {
            true
        }
        _ => false,
    };
    let bpp = channels.count() * sample.bytes();
    sample_ok && bpp >= 1 && bpp <= 4
}

// =============================================================================
// O(1) Sampled Inter Content-Gating Probe (Encoder)
// =============================================================================

/// Selects the temporal-vs-spatial SAD gating threshold in [`probe_inter_group`].
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum InterProbeMode {
    /// Video / animation consecutive frames (`FrameEncoder`): strict `0.75`
    /// temporal-vs-spatial SAD ratio (zero camera encode regression).
    #[default]
    Video,
    /// Caller-supplied explicit reference (`SequenceEncoder`): relaxed `1.15`
    /// threshold so distorted candidate-vs-reference pairs still probe inter
    /// and keep inter strictly when smaller.
    ExplicitReference,
}

/// Result of an O(1) sampled temporal correlation probe on one group or canvas.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct InterProbe {
    /// At least 12.5% of sampled 8-pixel spans match `prev` bit-for-bit.
    pub(crate) try_span8: bool,
    /// Mean absolute temporal byte difference is `< 0.85 *` spatial horizontal
    /// byte difference (or `try_span8` on a format without `TempSpan8` support).
    pub(crate) try_temp_sub: bool,
    /// Exact count of sampled spans that matched `prev` bit-for-bit.
    pub(crate) exact_spans: usize,
    /// Total sampled spans examined.
    pub(crate) sampled_spans: usize,
}

#[cfg(feature = "encode")]
impl InterProbe {
    #[inline]
    pub(crate) const fn any(self) -> bool {
        self.try_span8 || self.try_temp_sub
    }
}

/// O(1) sampled temporal correlation probe over up to 8 evenly spaced rows ×
/// up to 16 evenly spaced 8-pixel spans (`<= 128` spans = `<= 1,024` pixels).
///
/// Rejects moving/noisy camera frames in `< 1 µs` so camera encode overhead
/// stays `< 2%` while admitting static/UI/screen/low-noise inter regions.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_inter_group(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    mode: InterProbeMode,
) -> InterProbe {
    if width == 0 || rows == 0 {
        return InterProbe::default();
    }
    let bpp = channels.count() * sample.bytes();
    let row_bytes = width * bpp;
    let sp_cnt = width.div_ceil(8);
    let sample_rows = rows.min(8);
    let sample_spans = sp_cnt.min(16);

    let mut exact_spans = 0usize;
    let mut total_spans = 0usize;
    let mut temporal_sad = 0u64;
    let mut spatial_sad = 0u64;

    for sr in 0..sample_rows {
        let y = (sr * rows) / sample_rows;
        let cur_row = &cur[y * cur_stride..][..row_bytes];
        let prev_row = &prev[y * prev_stride..][..row_bytes];
        let up_row = (y > 0).then(|| &cur[(y - 1) * cur_stride..][..row_bytes]);
        for ss in 0..sample_spans {
            let sx = (ss * sp_cnt) / sample_spans;
            let x = sx * 8;
            let sw = 8.min(width - x);
            let off = x * bpp;
            let len = sw * bpp;
            let c_span = &cur_row[off..off + len];
            let p_span = &prev_row[off..off + len];
            total_spans += 1;
            let same = c_span == p_span;
            if same {
                exact_spans += 1;
            }
            if x > 0 {
                let left = &cur_row[off - bpp..off - bpp + len];
                if let Some(up_full) = up_row {
                    let up = &up_full[off..off + len];
                    if same {
                        for ((&c, &l), &u) in c_span.iter().zip(left).zip(up) {
                            spatial_sad += u64::from(c.abs_diff(l).min(c.abs_diff(u)));
                        }
                    } else {
                        for (((&c, &p), &l), &u) in c_span.iter().zip(p_span).zip(left).zip(up) {
                            temporal_sad += u64::from(c.abs_diff(p));
                            spatial_sad += u64::from(c.abs_diff(l).min(c.abs_diff(u)));
                        }
                    }
                } else if same {
                    for (&c, &l) in c_span.iter().zip(left) {
                        spatial_sad += u64::from(c.abs_diff(l));
                    }
                } else {
                    for ((&c, &p), &l) in c_span.iter().zip(p_span).zip(left) {
                        temporal_sad += u64::from(c.abs_diff(p));
                        spatial_sad += u64::from(c.abs_diff(l));
                    }
                }
            } else if len > bpp {
                let left = &c_span[..len - bpp];
                let c_tail = &c_span[bpp..];
                let p_tail = &p_span[bpp..];
                if let Some(up_full) = up_row {
                    let up = &up_full[off + bpp..off + len];
                    if same {
                        for ((&c, &l), &u) in c_tail.iter().zip(left).zip(up) {
                            spatial_sad += u64::from(c.abs_diff(l).min(c.abs_diff(u)));
                        }
                    } else {
                        for (((&c, &p), &l), &u) in c_tail.iter().zip(p_tail).zip(left).zip(up) {
                            temporal_sad += u64::from(c.abs_diff(p));
                            spatial_sad += u64::from(c.abs_diff(l).min(c.abs_diff(u)));
                        }
                    }
                } else if same {
                    for (&c, &l) in c_tail.iter().zip(left) {
                        spatial_sad += u64::from(c.abs_diff(l));
                    }
                } else {
                    for ((&c, &p), &l) in c_tail.iter().zip(p_tail).zip(left) {
                        temporal_sad += u64::from(c.abs_diff(p));
                        spatial_sad += u64::from(c.abs_diff(l));
                    }
                }
            } else if let Some(up_full) = up_row {
                let up = &up_full[off..off + len];
                if same {
                    for (&c, &u) in c_span.iter().zip(up) {
                        spatial_sad += u64::from(c.abs_diff(u));
                    }
                } else {
                    for ((&c, &p), &u) in c_span.iter().zip(p_span).zip(up) {
                        temporal_sad += u64::from(c.abs_diff(p));
                        spatial_sad += u64::from(c.abs_diff(u));
                    }
                }
            } else if !same {
                // 1×1 single-pixel changed group: no spatial neighbor.
                temporal_sad += 1;
                spatial_sad += 2;
            }
        }
    }

    // Admit TempSpan8 when >= 12.5% of sampled spans match `prev` bit-for-bit,
    // rejecting noisy camera stripes whose only exact matches are clipped
    // specular/black pixels (`exact < 35%` AND temporal diff >= 2x 2D spatial).
    let exact_12_5 = exact_spans.saturating_mul(8) >= total_spans;
    let exact_35 = exact_spans.saturating_mul(100) >= total_spans.saturating_mul(35);
    let exact_ok = exact_12_5
        && (exact_35 || temporal_sad.saturating_mul(100) < spatial_sad.saturating_mul(200));
    let sad_limit = match mode {
        InterProbeMode::Video => 75,
        InterProbeMode::ExplicitReference => 115,
    };
    let sad_ok = temporal_sad.saturating_mul(100) < spatial_sad.saturating_mul(sad_limit);
    let can_span8 = supports_temp_span8(channels, sample);
    InterProbe {
        try_span8: can_span8 && exact_ok,
        try_temp_sub: sad_ok || (exact_ok && !can_span8),
        exact_spans,
        sampled_spans: total_spans,
    }
}

/// Fast full-frame probe across up to 8 horizontal bands so full-canvas moving
/// camera frames skip redundant double encoding in `FrameEncoder`.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_inter_frame(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    mode: InterProbeMode,
) -> bool {
    if width == 0 || rows == 0 {
        return false;
    }
    let band_h = 128usize.min(rows);
    let bands = rows.div_ceil(band_h);
    let sample_bands = bands.min(8);
    for sb in 0..sample_bands {
        let b = (sb * bands) / sample_bands;
        let y = b * band_h;
        let h = band_h.min(rows - y);
        let probe = probe_inter_group(
            &cur[y * cur_stride..],
            cur_stride,
            &prev[y * prev_stride..],
            prev_stride,
            width,
            h,
            channels,
            sample,
            mode,
        );
        if probe.any() {
            return true;
        }
    }
    false
}

// =============================================================================
// 1. TempSub (Tag 2 = 23, Tag 1 = 11) — All Channels × SampleType
// =============================================================================

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_temp_sub(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    bpp: usize,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let row_bytes = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let total = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.resize(total, 0);
    for y in 0..rows {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let c = &cur[y * cur_stride..][..row_bytes];
        let p = &prev[y * prev_stride..][..row_bytes];
        let d = &mut out[y * row_bytes..][..row_bytes];
        sub_into(c, p, d);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_temp_sub(
    raw: &[u8],
    width: usize,
    rows: usize,
    bpp: usize,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let row_bytes = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let expected = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    if raw.len() != expected {
        return Err(BAD_INTER);
    }
    for y in 0..rows {
        check_row()?;
        let dst = &mut output[y * stride..][..row_bytes];
        let delta = &raw[y * row_bytes..][..row_bytes];
        add_inplace(dst, delta);
    }
    Ok(())
}

// =============================================================================
// 2. TempSubSgPlanar (Tag 2 = 24, Tag 1 = 12) — RGB8 / RGBA8
// =============================================================================

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_temp_sub_sg_planar(
    cur: &[u8],
    cur_stride: usize,
    prev: &[u8],
    prev_stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let ch = match channels.count() {
        3 => 3usize,
        4 => 4usize,
        _ => {
            return Err(Error::InvalidInput(
                "TempSubSgPlanar expects 3- or 4-channel 1-byte format",
            ));
        }
    };
    let n = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let total = n.checked_mul(ch).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < total {
        *out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    }
    out.resize(total, 0);
    let row_bytes = width * ch;
    if ch == 3 {
        let (pg, rest) = out.split_at_mut(n);
        let (pdr, pdb) = rest.split_at_mut(n);
        for y in 0..rows {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let c_row = &cur[y * cur_stride..][..row_bytes];
            let p_row = &prev[y * prev_stride..][..row_bytes];
            let off = y * width;
            let go = &mut pg[off..off + width];
            let dro = &mut pdr[off..off + width];
            let dbo = &mut pdb[off..off + width];
            for (x, (&c, &p)) in c_row
                .as_chunks::<3>()
                .0
                .iter()
                .zip(p_row.as_chunks::<3>().0)
                .enumerate()
            {
                let dr = c[0].wrapping_sub(p[0]);
                let dg = c[1].wrapping_sub(p[1]);
                let db = c[2].wrapping_sub(p[2]);
                go[x] = dg;
                dro[x] = dr.wrapping_sub(dg);
                dbo[x] = db.wrapping_sub(dg);
            }
        }
    } else {
        let (pg, r1) = out.split_at_mut(n);
        let (pdr, r2) = r1.split_at_mut(n);
        let (pdb, pa) = r2.split_at_mut(n);
        for y in 0..rows {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let c_row = &cur[y * cur_stride..][..row_bytes];
            let p_row = &prev[y * prev_stride..][..row_bytes];
            let off = y * width;
            let go = &mut pg[off..off + width];
            let dro = &mut pdr[off..off + width];
            let dbo = &mut pdb[off..off + width];
            let ao = &mut pa[off..off + width];
            for (x, (&c, &p)) in c_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(p_row.as_chunks::<4>().0)
                .enumerate()
            {
                let dr = c[0].wrapping_sub(p[0]);
                let dg = c[1].wrapping_sub(p[1]);
                let db = c[2].wrapping_sub(p[2]);
                let da = c[3].wrapping_sub(p[3]);
                go[x] = dg;
                dro[x] = dr.wrapping_sub(dg);
                dbo[x] = db.wrapping_sub(dg);
                ao[x] = da;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_temp_sub_sg_planar(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let ch = match channels.count() {
        3 => 3usize,
        4 => 4usize,
        _ => return Err(BAD_INTER),
    };
    let n = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let expected = n.checked_mul(ch).ok_or(Error::TooLarge)?;
    if raw.len() != expected {
        return Err(BAD_INTER);
    }
    let row_bytes = width * ch;
    if ch == 3 {
        let (pg, rest) = raw.split_at(n);
        let (pdr, pdb) = rest.split_at(n);
        for y in 0..rows {
            check_row()?;
            let off = y * width;
            sg_planar_add_rgb8(
                &mut output[y * stride..][..row_bytes],
                &pg[off..off + width],
                &pdr[off..off + width],
                &pdb[off..off + width],
            );
        }
    } else {
        let (pg, r1) = raw.split_at(n);
        let (pdr, r2) = r1.split_at(n);
        let (pdb, pa) = r2.split_at(n);
        for y in 0..rows {
            check_row()?;
            let off = y * width;
            sg_planar_add_rgba8(
                &mut output[y * stride..][..row_bytes],
                &pg[off..off + width],
                &pdr[off..off + width],
                &pdb[off..off + width],
                &pa[off..off + width],
            );
        }
    }
    Ok(())
}
