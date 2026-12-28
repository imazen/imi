//! Zero-drift local `PlaneReconstructor` for perceptual `PatchSession` RDO.
//!
//! Calls `imij`'s exact normative inverse-transform and color-conversion
//! routines (`superblock::recon_merged`, `superblock::recon8`,
//! `decode::recon::color_chunk_row`) on any aligned `16×16` parent group
//! (`2×2` 8×8 parents: `16×16`, `16×8`, `8×16`, `8×8`, `4×4` small transforms,
//! and exact/bypass blocks), copying lossless alpha directly from source
//! pixels.
//!
//! Deringing (`dering.rs`) is encoder-only (pre-DCT white-overshoot shaping
//! inside an 8×8 block), and IMI lossy is always 4:4:4 with zero cross-block
//! decoder post-filtering, so `DECODER_HALO_PX == 0` and every `16×16` parent
//! group reconstructs bit-identically (`0.0` drift) to full `imij::decode`.

use alloc::vec;
use alloc::vec::Vec;

use crate::lossy::decode::recon::color_chunk_row;
use crate::lossy::reconstruction::Reconstruction;
use crate::lossy::superblock::{self, ROLE_8X16, ROLE_16X8, ROLE_16X16, Shape};
use crate::lossy::{
    InputKind, LossyColor, LossyEntropy, NCH, StripeCoefs, dct, precision, qybr, simd, small,
    transfer, xyb_power,
};
use crate::{Channels, Error, ImageInfo, SampleType};

/// Spatial halo in pixels introduced by the decoder around a reconstructed
/// `16×16` parent group (`0`: IMI lossy is 4:4:4 with no cross-block decoder
/// post-filter; encoder deringing acts strictly pre-DCT inside each 8×8 block).
pub(in crate::lossy) const DECODER_HALO_PX: usize = 0;

/// Bit-exact local reconstructor matching the V4 lossy decoder pixel-for-pixel.
pub(in crate::lossy) struct PlaneReconstructor<'a> {
    info: ImageInfo,
    kind: InputKind,
    wide: bool,
    color: LossyColor,
    qybr: qybr::QYbrParams,
    inv_scale: [f32; 3],
    dq: [[f32; 64]; 3],
    small_dq: [[f32; 64]; 3],
    sb_tables: superblock::Tables,
    xfer16: Option<(Vec<f32>, f32)>,
    mode: LossyEntropy,
    rgba8: bool,
    src_pixels: &'a [u8],
    src_stride: usize,
    bpp: usize,
    lin_scratch: Vec<f32>,
}

impl<'a> PlaneReconstructor<'a> {
    /// Builds a reconstructor from validated encoder parameters so its color
    /// and dequantization tables match `v4::setup::parameters` identically.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lossy) fn new(
        info: &ImageInfo,
        color: LossyColor,
        qybr_params: qybr::QYbrParams,
        scale: [f32; 3],
        steps: &[[f32; 64]; 3],
        mode: LossyEntropy,
        src_pixels: &'a [u8],
        src_stride: usize,
    ) -> Result<Self, Error> {
        let kind = InputKind::of(info).ok_or(Error::Unsupported(
            "patch RDO reconstructor requires supported lossy sample type",
        ))?;
        let wide = kind == InputKind::U16;
        let inv_scale = scale.map(|s| 1.0 / s);
        let dq = steps.map(|s| dct::dequant_factors(&s));
        let small_dq = steps.map(|s| small::dequant4(&s));
        let sb_tables = superblock::Tables::new(steps);

        let xfer = transfer::Transfer::from_info(info);
        let table_free_xyb =
            xyb_power::supports(info, color) || xfer.is_some_and(|t| !t.uses_table());
        let xfer16 = if table_free_xyb {
            None
        } else {
            match (kind, color, xfer) {
                (InputKind::U8 | InputKind::U16 | InputKind::U32, LossyColor::Xyb, Some(t)) => {
                    Some((t.try_table_checked(|| Ok(()))?, t.linear_max_f32()))
                }
                _ => None,
            }
        };

        let rgba8 = info.channels == Channels::Rgba
            && kind == InputKind::U8
            && !precision::custom_color(info);
        let bpp = info.bytes_per_pixel();
        let linear_int = color == LossyColor::Xyb
            && !xyb_power::supports(info, color)
            && info.cicp.transfer_characteristics == 8
            && info
                .parametric_cicp()
                .is_none_or(|p| p.custom_gamma().is_none())
            && matches!(info.sample, SampleType::U8 | SampleType::U16);
        let float_out = matches!(info.sample, SampleType::F16 | SampleType::F32)
            || xfer16.is_some()
            || linear_int;
        let lin_scratch = if float_out {
            vec![0.0f32; 16 * 3]
        } else {
            Vec::new()
        };

        Ok(Self {
            info: info.clone(),
            kind,
            wide,
            color,
            qybr: qybr_params,
            inv_scale,
            dq,
            small_dq,
            sb_tables,
            xfer16,
            mode,
            rgba8,
            src_pixels,
            src_stride,
            bpp,
            lin_scratch,
        })
    }

    #[inline]
    pub(in crate::lossy) fn bpp(&self) -> usize {
        self.bpp
    }

    #[inline]
    pub(in crate::lossy) fn width(&self) -> usize {
        self.info.width as usize
    }

    #[inline]
    pub(in crate::lossy) fn height(&self) -> usize {
        self.info.height as usize
    }

    fn recon_params(&self) -> Reconstruction<'_> {
        Reconstruction {
            info: &self.info,
            color: self.color,
            qybr: self.qybr,
            inv_scale: self.inv_scale,
            dq: &self.dq,
            xfer16: &self.xfer16,
            clear_q: false,
            rgba8: self.rgba8,
            mode: self.mode,
        }
    }

    /// Reconstructs one aligned `2×2` parent group at unit-local block origin
    /// `(r, bx)` (with global block origin `(sc.by0 + r, unit_bx0 + bx)`),
    /// writing the clipped pixel rectangle `(x0..x0+rect_w, y0..y0+rect_h)`
    /// tightly packed (`stride = rect_w * bpp`) into `dst`.
    ///
    /// Returns `(x0, y0, rect_w, rect_h)` in image pixel coordinates.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lossy) fn reconstruct_parent_group(
        &mut self,
        sc: &StripeCoefs,
        unit_bx0: usize,
        r: usize,
        bx: usize,
        dst: &mut [u8],
    ) -> (usize, usize, usize, usize) {
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        let x0 = (unit_bx0 + bx) * 8;
        let y0 = (sc.by0 + r) * 8;
        let rows_b = (sc.nby - r).min(2);
        let cols_b = (sc.bw - bx).min(2);
        let rect_w = (cols_b * 8).min(w.saturating_sub(x0));
        let rect_h = (rows_b * 8).min(h.saturating_sub(y0));
        let row_bytes = rect_w * self.bpp;
        debug_assert!(dst.len() >= rect_h * row_bytes);

        // Stack-local 2x2 parent coefficient copy so `recon_merged` never
        // mutates `sc.q` and probes make zero heap allocations.
        let mut q2 = [0i32; 4 * NCH * 64];
        let mut eob2 = [0u8; 4 * NCH];
        let mut roles2 = [0u8; 4];
        let mut splits2 = [0u8; 4];
        let mut bypass2 = [0u8; 4];

        let has_modes = !sc.modes.is_empty();
        let has_splits = !sc.splits.is_empty();
        let has_bypass = !sc.bypass.is_empty();

        for py in 0..rows_b {
            for px in 0..cols_b {
                let p = py * 2 + px;
                let b = (r + py) * sc.bw + (bx + px);
                if has_bypass {
                    bypass2[p] = sc.bypass[b];
                }
                if has_modes {
                    roles2[p] = sc.modes[b];
                }
                if has_splits {
                    splits2[p] = sc.splits[b];
                }
                if bypass2[p] != 0 {
                    continue;
                }
                for ch in 0..NCH {
                    let src_bc = b * NCH + ch;
                    let dst_bc = p * NCH + ch;
                    let src_q = &sc.q[src_bc * 64..][..64];
                    q2[dst_bc * 64..][..64].copy_from_slice(src_q);
                    let ac_nz = sc.nz[src_bc] & !1;
                    let last = if ac_nz == 0 {
                        0u32
                    } else {
                        63 - ac_nz.leading_zeros()
                    };
                    eob2[dst_bc] = match self.mode {
                        LossyEntropy::RunLevel => last as u8,
                        LossyEntropy::SplitHuf | LossyEntropy::TernaryHuf => last.div_ceil(4) as u8,
                    };
                }
            }
        }

        // Plane scratch: two 8-row bands of width 16 (3 channels x 8 rows x 16 cols).
        const PS: usize = 16;
        let mut top = [0.0f32; NCH * 8 * PS];
        let mut bot = [0.0f32; NCH * 8 * PS];
        let mut done = [false; 4];

        // 1. Reconstruct any merged superblocks inside this 2x2 group.
        if rows_b == 2 && cols_b == 2 && roles2[0] == ROLE_16X16 {
            let mut bands = superblock::kernel::Bands {
                top: &mut top,
                bot: &mut bot,
                stride: PS,
                off: 0,
            };
            superblock::recon_merged(
                &self.sb_tables,
                self.mode,
                Shape::S16x16,
                &mut q2,
                &eob2,
                (0, 0, 2),
                &mut bands,
                true,
            );
            done = [true; 4];
        } else {
            // Check 16x8 merges (top row and/or bottom row).
            if cols_b == 2 {
                if roles2[0] == ROLE_16X8 {
                    let mut dummy = [0.0f32; 0];
                    let mut bands = superblock::kernel::Bands {
                        top: &mut top,
                        bot: &mut dummy,
                        stride: PS,
                        off: 0,
                    };
                    superblock::recon_merged(
                        &self.sb_tables,
                        self.mode,
                        Shape::S16x8,
                        &mut q2,
                        &eob2,
                        (0, 0, 2),
                        &mut bands,
                        true,
                    );
                    done[0] = true;
                    done[1] = true;
                }
                if rows_b == 2 && roles2[2] == ROLE_16X8 {
                    let mut dummy = [0.0f32; 0];
                    let mut bands = superblock::kernel::Bands {
                        top: &mut bot,
                        bot: &mut dummy,
                        stride: PS,
                        off: 0,
                    };
                    superblock::recon_merged(
                        &self.sb_tables,
                        self.mode,
                        Shape::S16x8,
                        &mut q2,
                        &eob2,
                        (1, 0, 2),
                        &mut bands,
                        true,
                    );
                    done[2] = true;
                    done[3] = true;
                }
            }
            // Check 8x16 merges (left column and/or right column).
            if rows_b == 2 {
                for px in 0..cols_b {
                    if !done[px] && roles2[px] == ROLE_8X16 {
                        let mut bands = superblock::kernel::Bands {
                            top: &mut top,
                            bot: &mut bot,
                            stride: PS,
                            off: px * 8,
                        };
                        superblock::recon_merged(
                            &self.sb_tables,
                            self.mode,
                            Shape::S8x16,
                            &mut q2,
                            &eob2,
                            (0, px, 2),
                            &mut bands,
                            true,
                        );
                        done[px] = true;
                        done[2 + px] = true;
                    }
                }
            }
        }

        // 2. Reconstruct remaining unmerged 8x8 / 4x4 parents.
        let p_recon = self.recon_params();
        let small_ctx = simd::Small {
            split: if has_splits { &splits2 } else { &[] },
            dq: &self.small_dq,
            int: false,
        };
        for py in 0..rows_b {
            let band = if py == 0 { &mut top } else { &mut bot };
            for px in 0..cols_b {
                let p = py * 2 + px;
                if done[p] || bypass2[p] != 0 {
                    continue;
                }
                superblock::recon8(
                    &p_recon,
                    &mut q2,
                    &eob2,
                    py,
                    2,
                    (px, px + 1),
                    band,
                    px * 8,
                    PS,
                    true,
                    small_ctx,
                );
            }
        }

        // 3. Color-convert visible rows through the exact decoder color path.
        let kind = self.kind;
        let wide = self.wide;
        let xyb16 = self.xfer16.as_ref();
        let p_recon = Reconstruction {
            info: &self.info,
            color: self.color,
            qybr: self.qybr,
            inv_scale: self.inv_scale,
            dq: &self.dq,
            xfer16: &self.xfer16,
            clear_q: false,
            rgba8: self.rgba8,
            mode: self.mode,
        };
        let mut lin = core::mem::take(&mut self.lin_scratch);
        for y in 0..rect_h {
            let (band, by) = if y < 8 { (&top, y) } else { (&bot, y - 8) };
            let p0 = &band[by * PS..][..PS];
            let p1 = &band[(8 + by) * PS..][..PS];
            let p2 = &band[(16 + by) * PS..][..PS];
            let dst_row = &mut dst[y * row_bytes..][..row_bytes];
            color_chunk_row(
                &p_recon, kind, wide, xyb16, true, p0, p1, p2, &mut lin, dst_row, rect_w,
            );
        }
        self.lin_scratch = lin;

        // 4. Copy exact/bypass parents verbatim from source pixels.
        let bpp = self.bpp;
        for py in 0..rows_b {
            for px in 0..cols_b {
                let p = py * 2 + px;
                if bypass2[p] == 0 {
                    continue;
                }
                let ly0 = py * 8;
                let lx0 = px * 8;
                let ly1 = (ly0 + 8).min(rect_h);
                let lx1 = (lx0 + 8).min(rect_w);
                if ly0 >= ly1 || lx0 >= lx1 {
                    continue;
                }
                let span = (lx1 - lx0) * bpp;
                for y in ly0..ly1 {
                    let src_off = (y0 + y) * self.src_stride + (x0 + lx0) * bpp;
                    let dst_off = y * row_bytes + lx0 * bpp;
                    dst[dst_off..dst_off + span]
                        .copy_from_slice(&self.src_pixels[src_off..src_off + span]);
                }
            }
        }

        // 5. Restore lossless alpha channel bytes verbatim from source pixels
        //    (lossy color reconstruction outputs opaque alpha).
        if self.info.channels.has_alpha() {
            let bps = self.info.sample.bytes();
            let alpha_off = bpp - bps;
            for y in 0..rect_h {
                let src_row = &self.src_pixels[(y0 + y) * self.src_stride + x0 * bpp..];
                let dst_row = &mut dst[y * row_bytes..][..row_bytes];
                for x in 0..rect_w {
                    let o = x * bpp + alpha_off;
                    dst_row[o..o + bps].copy_from_slice(&src_row[o..o + bps]);
                }
            }
        }

        (x0, y0, rect_w, rect_h)
    }

    /// Reconstructs all coding units (`stripes`, stripe-major over `ng` column
    /// groups of width `group_bw` blocks) into a tightly packed full-frame
    /// buffer (`w * h * bpp` bytes).
    pub(in crate::lossy) fn reconstruct_full_frame(
        &mut self,
        stripes: &[StripeCoefs],
        ng: usize,
        group_bw: usize,
    ) -> Result<Vec<u8>, Error> {
        let w = self.width();
        let h = self.height();
        let stride = w.checked_mul(self.bpp).ok_or(Error::TooLarge)?;
        let total = h.checked_mul(stride).ok_or(Error::TooLarge)?;
        let mut frame = Vec::new();
        frame
            .try_reserve_exact(total)
            .map_err(|_| Error::TooLarge)?;
        frame.resize(total, 0);

        let max_patch = 16 * 16 * self.bpp;
        let mut patch = vec![0u8; max_patch];
        let bpp = self.bpp;

        for (ui, sc) in stripes.iter().enumerate() {
            let cg = ui % ng;
            let unit_bx0 = cg * group_bw;
            for r in (0..sc.nby).step_by(2) {
                for bx in (0..sc.bw).step_by(2) {
                    let (x0, y0, rw, rh) =
                        self.reconstruct_parent_group(sc, unit_bx0, r, bx, &mut patch);
                    let rb = rw * bpp;
                    for y in 0..rh {
                        let dst_off = (y0 + y) * stride + x0 * bpp;
                        frame[dst_off..dst_off + rb].copy_from_slice(&patch[y * rb..(y + 1) * rb]);
                    }
                }
            }
        }
        Ok(frame)
    }
}
