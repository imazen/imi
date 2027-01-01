//! Generic perceptual `PatchSession` rate-distortion optimization for IMI
//! lossy encoding (`feature = "zenpsy"`).
//!
//! Decoupled from all concrete metric crates: callers inject any
//! [`zenpsy_api::PreparePatchSession`] reference via
//! [`crate::ImiEncoderConfig::encode_samples_with_patch_rdo`]. Every probe
//! reconstructs the exact enclosing `16×16` parent group (`16×16`/`16×8`/
//! `8×16` superblocks, `8×8` blocks, `4×4` small transforms, exact/bypass
//! blocks, and lossless alpha) with `0.0` drift against full `imij` decode.
//!
//! All changes stay strictly inside the V4 bitstream format: zero wire
//! changes and zero decode overhead.

mod recon;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use how_far::Pulse;
#[cfg(not(feature = "std"))]
use num_traits::Float as _;
use zenpixels::{PixelFormat, PixelRect, PixelView};
use zenpsy_api::{
    Direction, EvalOpts, EvaluationRef, FrameView, PatchDecision, PreparePatchSession,
    PreparedReference, StageDecision,
};

use super::superblock::select::coder::{Coder, Refs, nonzero, unit_bits_m};
use super::superblock::select::transform::{Enc as SbEnc, new_spectra};
use super::superblock::{ROLE_8X16, ROLE_16X8, ROLE_16X16, Shape};
use super::trellis::{
    Cands, LossyTrellis, lane_neighbors, support, trellis_unit_rl, trellis_unit_sh, trellis_unit_th,
};
use super::{
    Geom, LossyColor, LossyConfig, LossyEntropy, NCH, RowPlanes, StripeCoefs, dct, qybr, small,
};
use crate::{Error, ImageInfo, Metadata};

#[inline]
fn fdct8x8(c: &[[f32; 8]; 8], x: &[f32; 64]) -> [f32; 64] {
    let mut t = [0.0f32; 64];
    for r in 0..8 {
        for j in 0..8 {
            let mut s = 0.0f32;
            for k in 0..8 {
                s += x[r * 8 + k] * c[j][k];
            }
            t[r * 8 + j] = s;
        }
    }
    let mut out = [0.0f32; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0f32;
            for k in 0..8 {
                s += c[i][k] * t[k * 8 + j];
            }
            out[i * 8 + j] = s;
        }
    }
    out
}

pub(in crate::lossy) use recon::{DECODER_HALO_PX, PlaneReconstructor};

/// Symmetric geometric trellis-lambda multipliers interleaved coarser/finer so
/// small probe budgets explore both bit-shedding and detail-restoring moves.
const LAMBDA_LADDER: [f64; 6] = [0.55, 1.65, 0.32, 2.80, 0.78, 5.00];

/// Configuration for perceptual [`zenpsy_api::PatchSession`] rate-distortion
/// optimization on IMI lossy encodes.
///
/// Construct with [`PatchRdoConfig::new`] and adjust with builder methods.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PatchRdoConfig {
    lambda: Option<f64>,
    passes: u8,
    optimize_chroma: bool,
    optimize_partitions: bool,
    optimize_dc: bool,
    max_probes_per_block: u8,
    min_gain: f64,
    max_block_error_ratio: f64,
    score_key: Option<&'static str>,
    align_16x16: bool,
}

impl Default for PatchRdoConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchRdoConfig {
    /// Balanced defaults: auto-calibrated `lambda`, 1 coordinate-descent pass,
    /// luma + chroma, partition RDO enabled when superblocks are active,
    /// `6` probes per block, `1.30×` per-block quantization-SSE anti-gaming
    /// cap on bit-shedding moves, and `16×16` parent-group probe alignment.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lambda: None,
            passes: 1,
            optimize_chroma: true,
            optimize_partitions: false,
            optimize_dc: false,
            max_probes_per_block: 6,
            min_gain: 0.0,
            max_block_error_ratio: 1.20,
            score_key: None,
            align_16x16: true,
        }
    }

    /// Explicit Lagrangian slope `lambda = d(score_gain) / d(ln(bytes))`.
    /// Must be finite and non-negative. When unset (`None`), auto-calibrates
    /// from the metric's baseline score and direction.
    #[must_use]
    pub const fn with_lambda(mut self, lambda: f64) -> Self {
        self.lambda = Some(lambda);
        self
    }

    /// Number of coordinate-descent passes across the frame (default `1`,
    /// clamped to `1..=4`).
    #[must_use]
    pub const fn with_passes(mut self, passes: u8) -> Self {
        self.passes = passes;
        self
    }

    /// Whether to optimize chroma planes in addition to luma (default `true`).
    #[must_use]
    pub const fn with_optimize_chroma(mut self, enabled: bool) -> Self {
        self.optimize_chroma = enabled;
        self
    }

    /// Whether to re-evaluate `16×16` superblock-vs-solo partitions against the
    /// perceptual session when superblocks are active (default `true`).
    #[must_use]
    pub const fn with_optimize_partitions(mut self, enabled: bool) -> Self {
        self.optimize_partitions = enabled;
        self
    }

    /// Whether to probe a ground-truth-directed `DC ± 1` step on unmerged
    /// blocks (default `false`).
    #[must_use]
    pub const fn with_optimize_dc(mut self, enabled: bool) -> Self {
        self.optimize_dc = enabled;
        self
    }

    /// Maximum unique trellis candidates probed per block-channel (default `6`,
    /// clamped to `1..=12`).
    #[must_use]
    pub const fn with_max_probes_per_block(mut self, max_probes: u8) -> Self {
        self.max_probes_per_block = max_probes;
        self
    }

    /// Minimum Lagrangian utility gain required to commit a move (default `0.0`).
    #[must_use]
    pub const fn with_min_gain(mut self, min_gain: f64) -> Self {
        self.min_gain = min_gain;
        self
    }

    /// Per-block worst-case quantization-SSE multiplier cap for bit-shedding
    /// moves (default `1.30`; must be `>= 1.0`, or `f64::INFINITY` to disable).
    /// Prevents single-block over-blurring in metric blind spots.
    #[must_use]
    pub const fn with_max_block_error_ratio(mut self, ratio: f64) -> Self {
        self.max_block_error_ratio = ratio;
        self
    }

    /// Specific score key to optimize on multi-score evaluations (default
    /// `None` uses the metric's primary score).
    #[must_use]
    pub const fn with_score_key(mut self, key: &'static str) -> Self {
        self.score_key = Some(key);
        self
    }

    /// Whether to align every probe rectangle to its enclosing `16×16`
    /// superblock parent group (default `true`).
    #[must_use]
    pub const fn with_align_16x16(mut self, aligned: bool) -> Self {
        self.align_16x16 = aligned;
        self
    }

    pub const fn lambda(&self) -> Option<f64> {
        self.lambda
    }
    pub const fn passes(&self) -> u8 {
        self.passes
    }
    pub const fn optimize_chroma(&self) -> bool {
        self.optimize_chroma
    }
    pub const fn optimize_partitions(&self) -> bool {
        self.optimize_partitions
    }
    pub const fn optimize_dc(&self) -> bool {
        self.optimize_dc
    }
    pub const fn max_probes_per_block(&self) -> u8 {
        self.max_probes_per_block
    }
    pub const fn min_gain(&self) -> f64 {
        self.min_gain
    }
    pub const fn max_block_error_ratio(&self) -> f64 {
        self.max_block_error_ratio
    }
    pub const fn score_key(&self) -> Option<&'static str> {
        self.score_key
    }
    pub const fn align_16x16(&self) -> bool {
        self.align_16x16
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        if let Some(l) = self.lambda
            && (!l.is_finite() || l < 0.0)
        {
            return Err(Error::InvalidInput(
                "PatchRdoConfig lambda must be finite and >= 0",
            ));
        }
        if self.passes == 0 {
            return Err(Error::InvalidInput("PatchRdoConfig passes must be >= 1"));
        }
        if self.max_probes_per_block == 0 {
            return Err(Error::InvalidInput(
                "PatchRdoConfig max_probes_per_block must be >= 1",
            ));
        }
        if !self.min_gain.is_finite() || self.min_gain < 0.0 {
            return Err(Error::InvalidInput(
                "PatchRdoConfig min_gain must be finite and >= 0",
            ));
        }
        if self.max_block_error_ratio.is_nan() || self.max_block_error_ratio < 1.0 {
            return Err(Error::InvalidInput(
                "PatchRdoConfig max_block_error_ratio must be >= 1.0",
            ));
        }
        Ok(())
    }
}

/// Summary counters returned by a completed patch-RDO run.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::lossy) struct PatchRdoOutcome {
    pub(in crate::lossy) dc_changed: bool,
    pub(in crate::lossy) commits: usize,
    pub(in crate::lossy) probes: usize,
}

/// Type-erased bridge so `encode_lossy_frame_target` stays non-generic over `P`.
pub(in crate::lossy) trait PatchSessionFactory {
    fn run(
        &mut self,
        ctx: &mut PatchRdoCtx<'_>,
        stripes: &mut [StripeCoefs],
    ) -> Result<PatchRdoOutcome, Error>;
}

/// Encoder context borrowed by [`PatchSessionFactory::run`].
pub(in crate::lossy) struct PatchRdoCtx<'a> {
    pub(in crate::lossy) info: &'a ImageInfo,
    pub(in crate::lossy) meta: &'a Metadata,
    pub(in crate::lossy) cfg: &'a LossyConfig,
    pub(in crate::lossy) effort: crate::effort::Effort,
    pub(in crate::lossy) pixels: &'a [u8],
    pub(in crate::lossy) stride: usize,
    pub(in crate::lossy) rows: RowPlanes<'a>,
    pub(in crate::lossy) g: &'a Geom,
    pub(in crate::lossy) ng: usize,
    pub(in crate::lossy) group_bw: usize,
    pub(in crate::lossy) color: LossyColor,
    pub(in crate::lossy) qybr_params: qybr::QYbrParams,
    pub(in crate::lossy) scale: [f32; 3],
    pub(in crate::lossy) steps: &'a [[f32; 64]; 3],
    pub(in crate::lossy) round: f32,
    pub(in crate::lossy) entropy: LossyEntropy,
    pub(in crate::lossy) sb_on: bool,
    pub(in crate::lossy) base_overhead_bytes: f64,
    pub(in crate::lossy) pulse: &'a dyn Pulse,
}

/// Concrete [`PatchSessionFactory`] borrowing a caller-prepared reference.
pub(in crate::lossy) struct PreparedPatchDriver<'a, P: PreparePatchSession> {
    prepared_ref: &'a PreparedReference<P>,
    config: PatchRdoConfig,
}

impl<'a, P: PreparePatchSession> PreparedPatchDriver<'a, P> {
    pub(in crate::lossy) fn new(
        prepared_ref: &'a PreparedReference<P>,
        config: PatchRdoConfig,
    ) -> Self {
        Self {
            prepared_ref,
            config,
        }
    }
}

impl<P: PreparePatchSession> PatchSessionFactory for PreparedPatchDriver<'_, P> {
    fn run(
        &mut self,
        ctx: &mut PatchRdoCtx<'_>,
        stripes: &mut [StripeCoefs],
    ) -> Result<PatchRdoOutcome, Error> {
        optimize_stripes(self.prepared_ref, &self.config, ctx, stripes)
    }
}

fn read_score(eval: &EvaluationRef<'_>, key: Option<&str>) -> Result<(f64, Direction), Error> {
    let score = match key {
        Some(k) => eval
            .score(k)
            .ok_or(Error::InvalidInput("PatchRdoConfig score_key not found"))?,
        None => eval.primary_score().ok_or(Error::InvalidInput(
            "zenpsy evaluation had no primary score",
        ))?,
    };
    if !score.value.is_finite() {
        return Err(Error::InvalidInput("zenpsy score was non-finite"));
    }
    if score.spec.direction() == Direction::Unordered {
        return Err(Error::InvalidInput(
            "zenpsy score direction is Unordered and cannot drive RDO",
        ));
    }
    Ok((score.value, score.spec.direction()))
}

#[inline]
fn score_gain(direction: Direction, cur: f64, probe: f64) -> f64 {
    match direction {
        Direction::Higher => probe - cur,
        Direction::Lower => cur - probe,
        _ => 0.0,
    }
}

fn default_lambda(direction: Direction, cur_score: f64) -> f64 {
    match direction {
        // Lower-is-better JND / distance scale (e.g. Butteraugli or JND metrics).
        Direction::Lower => (0.35 * cur_score.abs().max(0.20)).clamp(0.08, 4.0),
        // Higher-is-better 0..100 scale (e.g. fast-ssim2, zensim).
        Direction::Higher => {
            let gap = (100.0 - cur_score).max(2.0);
            (24.0 * (gap / 15.0).powf(0.45)).clamp(8.0, 45.0)
        }
        _ => 1.0,
    }
}

/// Perturb luma AC coefficients of `stripes` along the encoder's trellis family at
/// multiplier `lmul` (`< 1.0` = coarser / fewer bits, `> 1.0` = finer / more bits).
#[allow(clippy::too_many_arguments)]
fn build_trellis_pilot_stripes(
    ctx: &mut PatchRdoCtx<'_>,
    stripes: &[StripeCoefs],
    coder: &Coder,
    trellis_set: &LossyTrellis,
    cm: &[[f32; 8]; 8],
    sb_enc: Option<&SbEnc>,
    lmul: f64,
) -> (Vec<StripeCoefs>, bool) {
    let mut pilot_stripes = stripes.to_vec();
    let pw = ctx.g.bw * 8;
    let mut row_planes = [vec![0.0f32; NCH * 8 * pw], vec![0.0f32; NCH * 8 * pw]];
    let mut row_ext: [Vec<(u64, bool)>; 2] = [Vec::new(), Vec::new()];
    let mut sb_spectra = new_spectra();
    let mut tcands = Box::<Cands>::default();
    let mut any_changed = false;

    for (ui, sc) in pilot_stripes.iter_mut().enumerate() {
        let cg = ui % ctx.ng;
        let unit_bx0 = cg * ctx.group_bw;
        let has_modes = !sc.modes.is_empty();
        let has_splits = !sc.splits.is_empty();
        let has_bypass = !sc.bypass.is_empty();

        for r in (0..sc.nby).step_by(2) {
            let rr = (sc.nby - r).min(2);
            for py in 0..rr {
                (ctx.rows)(sc.by0 + r + py, &mut row_planes[py], &mut row_ext[py]);
            }
            for bx in (0..sc.bw).step_by(2) {
                let cc = (sc.bw - bx).min(2);
                let mut spectra_ready = false;
                for py in 0..rr {
                    for px in 0..cc {
                        let b = (r + py) * sc.bw + (bx + px);
                        if has_bypass && sc.bypass[b] != 0 {
                            continue;
                        }
                        let role = if has_modes { sc.modes[b] } else { 0 };
                        let split_mask = if has_splits { sc.splits[b] } else { 0 };
                        let gbx = unit_bx0 + bx + px;

                        if role != 0 && !spectra_ready {
                            if let Some(enc) = sb_enc {
                                enc.spectra_at(
                                    &row_planes,
                                    pw,
                                    rr,
                                    cc,
                                    unit_bx0 + bx,
                                    &mut sb_spectra,
                                );
                                spectra_ready = true;
                            } else {
                                continue;
                            }
                        }

                        let ch = 0usize;
                        let is_split4 = role == 0 && (split_mask >> ch) & 1 != 0;
                        let bc = b * NCH + ch;
                        let (dct_c, unit_steps): ([f32; 64], [f32; 64]) = if role == 0 {
                            let mut src_blk = [0.0f32; 64];
                            for y in 0..8 {
                                let off = (ch * 8 + y) * pw + gbx * 8;
                                src_blk[y * 8..y * 8 + 8]
                                    .copy_from_slice(&row_planes[py][off..off + 8]);
                            }
                            if is_split4 {
                                (small::forward(&src_blk), small::steps4(&ctx.steps[ch]))
                            } else {
                                (fdct8x8(cm, &src_blk), ctx.steps[ch])
                            }
                        } else {
                            let enc = sb_enc.unwrap();
                            let (shape, py0, px0, p_idx) = match role {
                                ROLE_16X16 => (Shape::S16x16, 0, 0, py * 2 + px),
                                ROLE_16X8 => (Shape::S16x8, py, 0, px),
                                ROLE_8X16 => (Shape::S8x16, 0, px, py),
                                _ => continue,
                            };
                            let sp = sb_spectra[ch].get(shape, py0, px0);
                            let gather = &enc.gather[shape as usize];
                            let st_tbl = &enc.steps[ch][shape as usize];
                            let mut u_src = [0.0f32; 64];
                            let mut u_st = [1.0f32; 64];
                            u_st[0] = ctx.steps[ch][0];
                            for z in 1..64 {
                                let k = gather[p_idx * 64 + z] as usize;
                                if k != 0 {
                                    u_src[z] = sp[k];
                                    u_st[z] = st_tbl[k];
                                }
                            }
                            (u_src, u_st)
                        };

                        let dc = sc.q[bc * 64];
                        let refs = block_refs(sc, b, ch);
                        let mut cq = [0i32; 64];
                        cq[0] = dc;
                        let mut cnz = u64::from(dc != 0);
                        match coder {
                            Coder::RunLevel(pr) => {
                                trellis_unit_rl(
                                    &dct_c,
                                    &unit_steps,
                                    ch,
                                    refs.eob,
                                    pr,
                                    trellis_set,
                                    None,
                                    lmul,
                                    &mut tcands,
                                    &mut cq,
                                    &mut cnz,
                                );
                            }
                            Coder::SplitHuf(hp) => {
                                trellis_unit_sh(
                                    &dct_c,
                                    &unit_steps,
                                    ch,
                                    refs.count,
                                    hp,
                                    trellis_set,
                                    None,
                                    lmul,
                                    &mut cq,
                                    &mut cnz,
                                );
                            }
                            Coder::TernaryHuf(tp) => {
                                trellis_unit_th(
                                    &dct_c,
                                    &unit_steps,
                                    ch,
                                    refs.count,
                                    tp,
                                    trellis_set,
                                    None,
                                    lmul,
                                    &mut cq,
                                    &mut cnz,
                                );
                            }
                        }
                        if cq[..] != sc.q[bc * 64..][..64] {
                            sc.q[bc * 64..][..64].copy_from_slice(&cq);
                            sc.nz[bc] = cnz;
                            any_changed = true;
                        }
                    }
                }
            }
        }
    }

    (pilot_stripes, any_changed)
}

/// Empirically measure the local rate-distortion slope `lambda = d(score_gain) / d(ln(bytes))`
/// using a centered two-sided trellis bracket (`coarse = 0.35×` vs `fine = 2.80×`).
///
/// Comparing two points on the same trellis curve is immune to pass-1 quantization quirks
/// and strictly invariant to positive affine rescalings of the metric (`k×` scaled metric
/// produces `k×` scaled `lambda`). Returns `None` on flat/degenerate frames so the caller
/// can fall back cleanly.
#[allow(clippy::too_many_arguments)]
fn calibrate_lambda_from_pilot<S: zenpsy_api::PatchSession>(
    session: &mut zenpsy_api::PreparedPatchSession<S>,
    recon: &mut PlaneReconstructor<'_>,
    ctx: &mut PatchRdoCtx<'_>,
    stripes: &[StripeCoefs],
    coder: &Coder,
    trellis_set: &LossyTrellis,
    cm: &[[f32; 8]; 8],
    sb_enc: Option<&SbEnc>,
    format: &PixelFormat,
    baseline_view: &FrameView<'_>,
    eval_opts: EvalOpts<'_>,
    score_key: Option<&str>,
    direction: Direction,
    _cur_score: f64,
    _cur_bytes: f64,
) -> Result<Option<f64>, Error> {
    let (coarse_stripes, c_changed) =
        build_trellis_pilot_stripes(ctx, stripes, coder, trellis_set, cm, sb_enc, 0.35);
    let (fine_stripes, f_changed) =
        build_trellis_pilot_stripes(ctx, stripes, coder, trellis_set, cm, sb_enc, 2.80);
    if !c_changed && !f_changed {
        return Ok(None);
    }

    let coarse_bytes =
        (ctx.base_overhead_bytes + total_ac_bits(&coarse_stripes, coder) / 8.0).max(1.0);
    let fine_bytes = (ctx.base_overhead_bytes + total_ac_bits(&fine_stripes, coder) / 8.0).max(1.0);
    let d_ln_bytes = (fine_bytes / coarse_bytes).ln();
    if !(d_ln_bytes > 1e-4 && d_ln_bytes.is_finite()) {
        return Ok(None);
    }

    let w = ctx.info.width;
    let h = ctx.info.height;
    let frame_stride = (w as usize)
        .checked_mul(recon.bpp())
        .ok_or(Error::TooLarge)?;

    let coarse_frame = recon.reconstruct_full_frame(&coarse_stripes, ctx.ng, ctx.group_bw)?;
    let coarse_view = make_frame_view(&coarse_frame, w, h, frame_stride, format.clone())?;
    let coarse_eval = session
        .reset_candidate(&coarse_view, eval_opts)
        .map_err(|_| Error::InvalidInput("zenpsy coarse pilot reset_candidate failed"))?;
    let (coarse_score, _) = read_score(&EvaluationRef::new(&coarse_eval), score_key)?;

    let fine_frame = recon.reconstruct_full_frame(&fine_stripes, ctx.ng, ctx.group_bw)?;
    let fine_view = make_frame_view(&fine_frame, w, h, frame_stride, format.clone())?;
    let fine_eval = session
        .reset_candidate(&fine_view, eval_opts)
        .map_err(|_| Error::InvalidInput("zenpsy fine pilot reset_candidate failed"))?;
    let (fine_score, _) = read_score(&EvaluationRef::new(&fine_eval), score_key)?;

    // Immediately restore the exact baseline candidate state.
    session
        .reset_candidate(baseline_view, eval_opts)
        .map_err(|_| Error::InvalidInput("zenpsy baseline restore failed"))?;

    let d_score = score_gain(direction, coarse_score, fine_score);
    if d_score > 1e-9 && d_score.is_finite() {
        let lam = d_score / d_ln_bytes;
        if lam.is_finite() && lam > 0.0 {
            return Ok(Some(lam));
        }
    }
    Ok(None)
}

fn block_q_sse(src: &[f32; 64], q: &[i32; 64], steps: &[f32; 64]) -> f64 {
    let mut sse = 0.0f64;
    for i in 1..64 {
        let e = src[i] as f64 - (q[i] as f64) * (steps[i] as f64);
        sse += e * e;
    }
    sse
}

fn quantize_plain_ac(src: &[f32; 64], steps: &[f32; 64], round: f32, dc: i32) -> ([i32; 64], u64) {
    let mut q = [0i32; 64];
    q[0] = dc;
    let freq_zb = round < 0.0;
    let base_r = round.abs();
    for i in 1..64 {
        let rv = if freq_zb {
            let (r, c) = (i / 8, i % 8);
            let f = ((r + c) as f32 / 14.0).clamp(0.0, 1.0);
            0.46 - 0.13 * f
        } else {
            base_r
        };
        let v = src[i];
        let a = (v.abs() / steps[i] + rv).min(4_194_303.0) as i32;
        q[i] = if v < 0.0 { -a } else { a };
    }
    let nz = nonzero(&q) | u64::from(dc != 0);
    (q, nz)
}

fn block_refs(sc: &StripeCoefs, b: usize, ch: usize) -> Refs {
    if ch == 0 {
        let (prev_rl, _) = lane_neighbors(b, sc.bw, sc.nby);
        let eob = prev_rl.map_or(0, |p| support(sc.nz[p * NCH] & !1));
        let count = if b == 0 {
            0
        } else {
            support(sc.nz[(b - 1) * NCH] & !1).div_ceil(4)
        };
        Refs { eob, count }
    } else {
        Refs::of_mask(sc.nz[b * NCH] & !1)
    }
}

fn total_ac_bits(stripes: &[StripeCoefs], coder: &Coder) -> f64 {
    let mut bits = 0.0f64;
    for sc in stripes {
        let nb = sc.nby * sc.bw;
        for b in 0..nb {
            if sc.bypass.get(b) == Some(&1) {
                continue;
            }
            for ch in 0..NCH {
                let bc = b * NCH + ch;
                let q: &[i32; 64] = sc.q[bc * 64..][..64].try_into().unwrap();
                let r = block_refs(sc, b, ch);
                bits += unit_bits_m(coder, ch, q, sc.nz[bc] & !1, r);
            }
        }
    }
    bits
}

/// Exact bit cost of block `b`'s channel `ch` plus any direct neighbor context
/// effects when `ch == 0` (the two chroma channels of `b` and the next block in
/// the lane / raster order).
fn local_channel_bits(sc: &StripeCoefs, coder: &Coder, b: usize, ch: usize) -> f64 {
    let bc = b * NCH + ch;
    let q: &[i32; 64] = sc.q[bc * 64..][..64].try_into().unwrap();
    let mut bits = unit_bits_m(coder, ch, q, sc.nz[bc] & !1, block_refs(sc, b, ch));
    if ch == 0 {
        let c_refs = Refs::of_mask(sc.nz[bc] & !1);
        for c in 1..NCH {
            let cbc = b * NCH + c;
            let cq: &[i32; 64] = sc.q[cbc * 64..][..64].try_into().unwrap();
            bits += unit_bits_m(coder, c, cq, sc.nz[cbc] & !1, c_refs);
        }
        match coder {
            Coder::RunLevel(_) => {
                let (_, next) = lane_neighbors(b, sc.bw, sc.nby);
                if let Some(nb) = next
                    && sc.bypass.get(nb) != Some(&1)
                {
                    let nbc = nb * NCH;
                    let nq: &[i32; 64] = sc.q[nbc * 64..][..64].try_into().unwrap();
                    bits += unit_bits_m(coder, 0, nq, sc.nz[nbc] & !1, block_refs(sc, nb, 0));
                }
            }
            Coder::SplitHuf(_) | Coder::TernaryHuf(_) => {
                let nb = b + 1;
                if nb < sc.nby * sc.bw && sc.bypass.get(nb) != Some(&1) {
                    let nbc = nb * NCH;
                    let nq: &[i32; 64] = sc.q[nbc * 64..][..64].try_into().unwrap();
                    bits += unit_bits_m(coder, 0, nq, sc.nz[nbc] & !1, block_refs(sc, nb, 0));
                }
            }
        }
    }
    bits
}

fn make_frame_view<'a>(
    buf: &'a [u8],
    w: u32,
    h: u32,
    stride: usize,
    format: PixelFormat,
) -> Result<FrameView<'a>, Error> {
    let pv = PixelView::new(buf, w, h, stride, format)
        .map_err(|_| Error::InvalidInput("zenpsy PixelView layout mismatch"))?;
    Ok(FrameView::from(pv))
}

fn optimize_stripes<P: PreparePatchSession>(
    prepared_ref: &PreparedReference<P>,
    config: &PatchRdoConfig,
    ctx: &mut PatchRdoCtx<'_>,
    stripes: &mut [StripeCoefs],
) -> Result<PatchRdoOutcome, Error> {
    config.validate()?;
    ctx.pulse.check().map_err(|_| Error::Cancelled)?;

    let format = crate::codec::pixel_format_for(ctx.info, ctx.meta)?;
    let mut recon = PlaneReconstructor::new(
        ctx.info,
        ctx.color,
        ctx.qybr_params,
        ctx.scale,
        ctx.steps,
        ctx.entropy,
        ctx.pixels,
        ctx.stride,
    )?;

    let w = ctx.info.width;
    let h = ctx.info.height;
    let bpp = recon.bpp();
    let frame_stride = (w as usize).checked_mul(bpp).ok_or(Error::TooLarge)?;
    let baseline = recon.reconstruct_full_frame(stripes, ctx.ng, ctx.group_bw)?;
    let baseline_view = make_frame_view(&baseline, w, h, frame_stride, format.clone())?;

    let eval_opts = EvalOpts::default();
    let mut session = prepared_ref
        .prepare_patch_session(&baseline_view, eval_opts)
        .map_err(|_| Error::InvalidInput("zenpsy prepare_patch_session failed"))?;

    let mut cur_score = 0.0f64;
    let mut direction = Direction::Higher;
    session
        .with_current(&mut |eval| {
            if let Ok((v, d)) = read_score(eval, config.score_key) {
                cur_score = v;
                direction = d;
            }
            Ok(())
        })
        .map_err(|_| Error::InvalidInput("zenpsy with_current failed"))?;

    // Re-validate initial score cleanly.
    if !cur_score.is_finite() || direction == Direction::Unordered {
        return Err(Error::InvalidInput(
            "zenpsy initial score invalid or unordered",
        ));
    }

    let passes = config.passes.clamp(1, 4);
    let max_probes = config.max_probes_per_block.clamp(1, 12) as usize;
    let coder = Coder::of_stripes(stripes, 0, ctx.cfg, ctx.effort, ctx.entropy);
    let mut cur_bytes = (ctx.base_overhead_bytes + total_ac_bits(stripes, &coder) / 8.0).max(64.0);

    let trellis_set = LossyTrellis::default();
    let cm = dct::dct_matrix();
    let sb_enc = ctx.sb_on.then(|| Box::new(SbEnc::new(ctx.steps)));
    let lambda = match config.lambda {
        Some(l) => l,
        None => calibrate_lambda_from_pilot(
            &mut session,
            &mut recon,
            ctx,
            stripes,
            &coder,
            &trellis_set,
            &cm,
            sb_enc.as_deref(),
            &format,
            &baseline_view,
            eval_opts,
            config.score_key,
            direction,
            cur_score,
            cur_bytes,
        )?
        .unwrap_or_else(|| default_lambda(direction, cur_score)),
    };
    let mut sb_spectra = new_spectra();
    let pw = ctx.g.bw * 8;
    let mut row_planes = [vec![0.0f32; NCH * 8 * pw], vec![0.0f32; NCH * 8 * pw]];
    let mut row_ext: [Vec<(u64, bool)>; 2] = [Vec::new(), Vec::new()];
    let mut patch_buf = vec![0u8; 16 * 16 * bpp];
    let mut best_patch_buf = vec![0u8; 16 * 16 * bpp];
    let mut tcands = Box::<Cands>::default();
    let mut outcome = PatchRdoOutcome::default();

    let nch_opt = if config.optimize_chroma { NCH } else { 1 };
    let _ = DECODER_HALO_PX;

    for _pass in 0..passes {
        for (ui, sc) in stripes.iter_mut().enumerate() {
            let cg = ui % ctx.ng;
            let unit_bx0 = cg * ctx.group_bw;
            let has_modes = !sc.modes.is_empty();
            let has_splits = !sc.splits.is_empty();
            let has_bypass = !sc.bypass.is_empty();

            for r in (0..sc.nby).step_by(2) {
                ctx.pulse.check().map_err(|_| Error::Cancelled)?;
                let rr = (sc.nby - r).min(2);
                for py in 0..rr {
                    (ctx.rows)(sc.by0 + r + py, &mut row_planes[py], &mut row_ext[py]);
                }

                for bx in (0..sc.bw).step_by(2) {
                    let cc = (sc.bw - bx).min(2);

                    // Stage 1: Partition RDO on merged 16x16 / 16x8 / 8x16 parent groups
                    // (try unmerging to solo 8x8 blocks if perceptual utility strictly improves).
                    if ctx.sb_on && config.optimize_partitions && has_modes {
                        let mut any_merged = false;
                        let mut any_bypass = false;
                        for py in 0..rr {
                            for px in 0..cc {
                                let b = (r + py) * sc.bw + (bx + px);
                                if has_bypass && sc.bypass[b] != 0 {
                                    any_bypass = true;
                                }
                                if sc.modes[b] != 0 {
                                    any_merged = true;
                                }
                            }
                        }
                        if any_merged && !any_bypass {
                            // Snapshot current merged group state.
                            let mut saved_modes = [0u8; 4];
                            let mut saved_splits = [0u8; 4];
                            let mut saved_q = [[[0i32; 64]; NCH]; 4];
                            let mut saved_nz = [[0u64; NCH]; 4];
                            let mut old_bits = 0.0f64;

                            for py in 0..rr {
                                for px in 0..cc {
                                    let p = py * 2 + px;
                                    let b = (r + py) * sc.bw + (bx + px);
                                    saved_modes[p] = sc.modes[b];
                                    if has_splits {
                                        saved_splits[p] = sc.splits[b];
                                    }
                                    for ch in 0..NCH {
                                        let bc = b * NCH + ch;
                                        saved_q[p][ch].copy_from_slice(&sc.q[bc * 64..][..64]);
                                        saved_nz[p][ch] = sc.nz[bc];
                                        old_bits += unit_bits_m(
                                            &coder,
                                            ch,
                                            &saved_q[p][ch],
                                            saved_nz[p][ch] & !1,
                                            block_refs(sc, b, ch),
                                        );
                                    }
                                }
                            }

                            // Construct solo 8x8 candidate for this 2x2 parent group.
                            let mut new_bits = 0.0f64;
                            for py in 0..rr {
                                for px in 0..cc {
                                    let b = (r + py) * sc.bw + (bx + px);
                                    let gbx = unit_bx0 + bx + px;
                                    sc.modes[b] = 0;
                                    if has_splits {
                                        sc.splits[b] = 0;
                                    }
                                    for ch in 0..NCH {
                                        let bc = b * NCH + ch;
                                        let mut src_blk = [0.0f32; 64];
                                        for y in 0..8 {
                                            let off = (ch * 8 + y) * pw + gbx * 8;
                                            src_blk[y * 8..y * 8 + 8]
                                                .copy_from_slice(&row_planes[py][off..off + 8]);
                                        }
                                        let dct_c = fdct8x8(&cm, &src_blk);
                                        let dc = (dct_c[0] / ctx.steps[ch][0]).round() as i32;
                                        let (mut q8, mut nz8) = quantize_plain_ac(
                                            &dct_c,
                                            &ctx.steps[ch],
                                            ctx.round,
                                            dc,
                                        );
                                        let refs = block_refs(sc, b, ch);
                                        match &coder {
                                            Coder::RunLevel(pr) => {
                                                trellis_unit_rl(
                                                    &dct_c,
                                                    &ctx.steps[ch],
                                                    ch,
                                                    refs.eob,
                                                    pr,
                                                    &trellis_set,
                                                    None,
                                                    1.0,
                                                    &mut tcands,
                                                    &mut q8,
                                                    &mut nz8,
                                                );
                                            }
                                            Coder::SplitHuf(hp) => {
                                                trellis_unit_sh(
                                                    &dct_c,
                                                    &ctx.steps[ch],
                                                    ch,
                                                    refs.count,
                                                    hp,
                                                    &trellis_set,
                                                    None,
                                                    1.0,
                                                    &mut q8,
                                                    &mut nz8,
                                                );
                                            }
                                            Coder::TernaryHuf(tp) => {
                                                trellis_unit_th(
                                                    &dct_c,
                                                    &ctx.steps[ch],
                                                    ch,
                                                    refs.count,
                                                    tp,
                                                    &trellis_set,
                                                    None,
                                                    1.0,
                                                    &mut q8,
                                                    &mut nz8,
                                                );
                                            }
                                        }
                                        sc.q[bc * 64..][..64].copy_from_slice(&q8);
                                        sc.nz[bc] = nz8;
                                        new_bits += unit_bits_m(
                                            &coder,
                                            ch,
                                            &q8,
                                            nz8 & !1,
                                            block_refs(sc, b, ch),
                                        );
                                    }
                                }
                            }
                            // Unmerging saves ~2.75 map bits vs a merged symbol.
                            let d_bytes = (new_bits - old_bits - 2.75) / 8.0;
                            let (x0, y0, rw, rh) =
                                recon.reconstruct_parent_group(sc, unit_bx0, r, bx, &mut patch_buf);
                            let rect = PixelRect::new(x0 as u32, y0 as u32, rw as u32, rh as u32);
                            let rb = rw * bpp;
                            let pview = make_frame_view(
                                &patch_buf[..rh * rb],
                                rw as u32,
                                rh as u32,
                                rb,
                                format.clone(),
                            )?;
                            outcome.probes += 1;
                            let mut probe_score = cur_score;
                            let next_bytes = (cur_bytes + d_bytes).max(1.0);
                            let rate_pen = lambda * (next_bytes / cur_bytes).ln();
                            let decision = session
                                .try_patch(rect, &pview, eval_opts, &mut |eval| {
                                    if let Ok((v, _)) = read_score(eval, config.score_key) {
                                        probe_score = v;
                                    }
                                    let d_score = score_gain(direction, cur_score, probe_score);
                                    if d_score - rate_pen > config.min_gain {
                                        Ok(PatchDecision::Commit)
                                    } else {
                                        Ok(PatchDecision::Rollback)
                                    }
                                })
                                .map_err(|_| Error::InvalidInput("zenpsy try_patch failed"))?;
                            if decision == PatchDecision::Commit {
                                cur_score = probe_score;
                                cur_bytes = next_bytes;
                                outcome.dc_changed = true;
                                outcome.commits += 1;
                            } else {
                                // Rollback merged group state.
                                for py in 0..rr {
                                    for px in 0..cc {
                                        let p = py * 2 + px;
                                        let b = (r + py) * sc.bw + (bx + px);
                                        sc.modes[b] = saved_modes[p];
                                        if has_splits {
                                            sc.splits[b] = saved_splits[p];
                                        }
                                        for ch in 0..NCH {
                                            let bc = b * NCH + ch;
                                            sc.q[bc * 64..][..64].copy_from_slice(&saved_q[p][ch]);
                                            sc.nz[bc] = saved_nz[p][ch];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Stage 2: Per-unit trellis-frontier coordinate descent on EVERY
                    // coded parent inside this 16x16 parent group — both unmerged 8x8
                    // blocks AND merged 16x16 / 16x8 / 8x16 superblock quadrant units!
                    let mut spectra_ready = false;
                    for py in 0..rr {
                        for px in 0..cc {
                            let b = (r + py) * sc.bw + (bx + px);
                            if has_bypass && sc.bypass[b] != 0 {
                                continue;
                            }
                            let role = if has_modes { sc.modes[b] } else { 0 };
                            let split_mask = if has_splits { sc.splits[b] } else { 0 };
                            let gbx = unit_bx0 + bx + px;

                            if role != 0 && !spectra_ready {
                                if let Some(enc) = sb_enc.as_deref() {
                                    enc.spectra_at(
                                        &row_planes,
                                        pw,
                                        rr,
                                        cc,
                                        unit_bx0 + bx,
                                        &mut sb_spectra,
                                    );
                                    spectra_ready = true;
                                } else {
                                    continue;
                                }
                            }

                            for ch in 0..nch_opt {
                                let is_split4 = role == 0 && (split_mask >> ch) & 1 != 0;
                                let bc = b * NCH + ch;
                                let (dct_c, unit_steps): ([f32; 64], [f32; 64]) = if role == 0 {
                                    let mut src_blk = [0.0f32; 64];
                                    for y in 0..8 {
                                        let off = (ch * 8 + y) * pw + gbx * 8;
                                        src_blk[y * 8..y * 8 + 8]
                                            .copy_from_slice(&row_planes[py][off..off + 8]);
                                    }
                                    if is_split4 {
                                        (small::forward(&src_blk), small::steps4(&ctx.steps[ch]))
                                    } else {
                                        (fdct8x8(&cm, &src_blk), ctx.steps[ch])
                                    }
                                } else {
                                    let enc = sb_enc.as_deref().unwrap();
                                    let (shape, py0, px0, p_idx) = match role {
                                        ROLE_16X16 => (Shape::S16x16, 0, 0, py * 2 + px),
                                        ROLE_16X8 => (Shape::S16x8, py, 0, px),
                                        ROLE_8X16 => (Shape::S8x16, 0, px, py),
                                        _ => continue,
                                    };
                                    let sp = sb_spectra[ch].get(shape, py0, px0);
                                    let gather = &enc.gather[shape as usize];
                                    let st_tbl = &enc.steps[ch][shape as usize];
                                    let mut u_src = [0.0f32; 64];
                                    let mut u_st = [1.0f32; 64];
                                    u_st[0] = ctx.steps[ch][0];
                                    for z in 1..64 {
                                        let k = gather[p_idx * 64 + z] as usize;
                                        if k != 0 {
                                            u_src[z] = sp[k];
                                            u_st[z] = st_tbl[k];
                                        }
                                    }
                                    (u_src, u_st)
                                };

                                let mut base_q = [0i32; 64];
                                base_q.copy_from_slice(&sc.q[bc * 64..][..64]);
                                let base_nz = sc.nz[bc];
                                let base_bits = local_channel_bits(sc, &coder, b, ch);
                                let base_sse = block_q_sse(&dct_c, &base_q, &unit_steps);
                                let refs = block_refs(sc, b, ch);

                                // Build unique candidate frontier (plain round + lambda ladder + optional DC±1).
                                let mut cands: Vec<([i32; 64], u64, bool)> =
                                    Vec::with_capacity(max_probes + 2);
                                let (plain_q, plain_nz) =
                                    quantize_plain_ac(&dct_c, &unit_steps, ctx.round, base_q[0]);
                                if plain_q != base_q {
                                    cands.push((plain_q, plain_nz, false));
                                }
                                for &lmul in &LAMBDA_LADDER {
                                    if cands.len() >= max_probes {
                                        break;
                                    }
                                    let mut cq = [0i32; 64];
                                    cq[0] = base_q[0];
                                    let mut cnz = u64::from(base_q[0] != 0);
                                    match &coder {
                                        Coder::RunLevel(pr) => {
                                            trellis_unit_rl(
                                                &dct_c,
                                                &unit_steps,
                                                ch,
                                                refs.eob,
                                                pr,
                                                &trellis_set,
                                                None,
                                                lmul,
                                                &mut tcands,
                                                &mut cq,
                                                &mut cnz,
                                            );
                                        }
                                        Coder::SplitHuf(hp) => {
                                            trellis_unit_sh(
                                                &dct_c,
                                                &unit_steps,
                                                ch,
                                                refs.count,
                                                hp,
                                                &trellis_set,
                                                None,
                                                lmul,
                                                &mut cq,
                                                &mut cnz,
                                            );
                                        }
                                        Coder::TernaryHuf(tp) => {
                                            trellis_unit_th(
                                                &dct_c,
                                                &unit_steps,
                                                ch,
                                                refs.count,
                                                tp,
                                                &trellis_set,
                                                None,
                                                lmul,
                                                &mut cq,
                                                &mut cnz,
                                            );
                                        }
                                    }
                                    if cq != base_q && !cands.iter().any(|(q, _, _)| *q == cq) {
                                        cands.push((cq, cnz, false));
                                    }
                                }
                                if role == 0 && config.optimize_dc && cands.len() < max_probes {
                                    let ideal_dc = (dct_c[0] / unit_steps[0]).round() as i32;
                                    if ideal_dc != base_q[0] {
                                        let mut dc_q = base_q;
                                        dc_q[0] = base_q[0] + (ideal_dc - base_q[0]).signum();
                                        let dc_nz = (base_nz & !1) | u64::from(dc_q[0] != 0);
                                        cands.push((dc_q, dc_nz, true));
                                    }
                                }

                                if cands.is_empty() {
                                    continue;
                                }

                                let mut best_util = config.min_gain;
                                let mut best_idx: Option<usize> = None;
                                let mut best_score = cur_score;
                                let mut best_next_bytes = cur_bytes;
                                let mut best_rect = PixelRect::new(0, 0, 1, 1);
                                let mut best_patch_len = 0usize;
                                let use_staged = session.as_staged_mut().is_some();
                                if let Some(staged) = session.as_staged_mut() {
                                    staged.discard_staged();
                                }

                                for (ci, (cq, cnz, _dc_mod)) in cands.iter().enumerate() {
                                    sc.q[bc * 64..][..64].copy_from_slice(cq);
                                    sc.nz[bc] = *cnz;
                                    let cand_bits = local_channel_bits(sc, &coder, b, ch);
                                    let d_bits = cand_bits - base_bits;

                                    // Anti-Goodharting guard: cap worst-case quantization SSE
                                    // growth on bit-shedding candidates.
                                    if d_bits < 0.0 && config.max_block_error_ratio.is_finite() {
                                        let cand_sse = block_q_sse(&dct_c, cq, &unit_steps);
                                        if base_sse > 1e-6
                                            && cand_sse > base_sse * config.max_block_error_ratio
                                        {
                                            continue;
                                        }
                                    }

                                    let (x0, y0, rw, rh) = recon.reconstruct_parent_group(
                                        sc,
                                        unit_bx0,
                                        r,
                                        bx,
                                        &mut patch_buf,
                                    );
                                    let rb = rw * bpp;
                                    let rect = if config.align_16x16 || role != 0 {
                                        PixelRect::new(x0 as u32, y0 as u32, rw as u32, rh as u32)
                                    } else {
                                        let bx_x0 = x0 + px * 8;
                                        let by_y0 = y0 + py * 8;
                                        let bw_px = 8.min((x0 + rw).saturating_sub(bx_x0));
                                        let bh_px = 8.min((y0 + rh).saturating_sub(by_y0));
                                        // Pack 8x8 sub-rect into front of patch_buf.
                                        let sub_rb = bw_px * bpp;
                                        for sy in 0..bh_px {
                                            let src_o = (py * 8 + sy) * rb + px * 8 * bpp;
                                            let dst_o = sy * sub_rb;
                                            patch_buf.copy_within(src_o..src_o + sub_rb, dst_o);
                                        }
                                        PixelRect::new(
                                            bx_x0 as u32,
                                            by_y0 as u32,
                                            bw_px as u32,
                                            bh_px as u32,
                                        )
                                    };
                                    let p_rb = rect.width as usize * bpp;
                                    let p_len = rect.height as usize * p_rb;
                                    let pview = make_frame_view(
                                        &patch_buf[..p_len],
                                        rect.width,
                                        rect.height,
                                        p_rb,
                                        format.clone(),
                                    )?;

                                    outcome.probes += 1;
                                    let next_bytes = (cur_bytes + d_bits / 8.0).max(1.0);
                                    let rate_pen = lambda * (next_bytes / cur_bytes).ln();
                                    let mut probe_score = cur_score;

                                    if let Some(staged) = session.as_staged_mut() {
                                        let decision = staged
                                            .stage_patch(rect, &pview, eval_opts, &mut |eval| {
                                                if let Ok((v, _)) =
                                                    read_score(eval, config.score_key)
                                                {
                                                    probe_score = v;
                                                }
                                                let d_score =
                                                    score_gain(direction, cur_score, probe_score);
                                                let util = d_score - rate_pen;
                                                if util > best_util {
                                                    best_util = util;
                                                    Ok(StageDecision::KeepAsBest)
                                                } else {
                                                    Ok(StageDecision::Discard)
                                                }
                                            })
                                            .map_err(|_| {
                                                Error::InvalidInput("zenpsy stage_patch failed")
                                            })?;
                                        if decision == StageDecision::KeepAsBest {
                                            best_idx = Some(ci);
                                            best_score = probe_score;
                                            best_next_bytes = next_bytes;
                                        }
                                    } else {
                                        session
                                            .with_probe_patch(
                                                rect,
                                                &pview,
                                                eval_opts,
                                                &mut |eval| {
                                                    if let Ok((v, _)) =
                                                        read_score(eval, config.score_key)
                                                    {
                                                        probe_score = v;
                                                    }
                                                    Ok(())
                                                },
                                            )
                                            .map_err(|_| {
                                                Error::InvalidInput("zenpsy probe_patch failed")
                                            })?;

                                        let d_score = score_gain(direction, cur_score, probe_score);
                                        let util = d_score - rate_pen;
                                        if util > best_util {
                                            best_util = util;
                                            best_idx = Some(ci);
                                            best_score = probe_score;
                                            best_next_bytes = next_bytes;
                                            best_rect = rect;
                                            best_patch_len = p_len;
                                            best_patch_buf[..p_len]
                                                .copy_from_slice(&patch_buf[..p_len]);
                                        }
                                    }
                                }

                                if let Some(ci) = best_idx {
                                    let (cq, cnz, dc_mod) = &cands[ci];
                                    sc.q[bc * 64..][..64].copy_from_slice(cq);
                                    sc.nz[bc] = *cnz;
                                    if use_staged {
                                        if let Some(staged) = session.as_staged_mut() {
                                            staged.commit_staged().map_err(|_| {
                                                Error::InvalidInput("zenpsy commit_staged failed")
                                            })?;
                                        }
                                    } else {
                                        let p_rb = best_rect.width as usize * bpp;
                                        let pview = make_frame_view(
                                            &best_patch_buf[..best_patch_len],
                                            best_rect.width,
                                            best_rect.height,
                                            p_rb,
                                            format.clone(),
                                        )?;
                                        session.apply_patch(best_rect, &pview, eval_opts).map_err(
                                            |_| Error::InvalidInput("zenpsy apply_patch failed"),
                                        )?;
                                    }
                                    cur_score = best_score;
                                    cur_bytes = best_next_bytes;
                                    if *dc_mod {
                                        outcome.dc_changed = true;
                                    }
                                    outcome.commits += 1;
                                } else {
                                    if let Some(staged) = session.as_staged_mut() {
                                        staged.discard_staged();
                                    }
                                    sc.q[bc * 64..][..64].copy_from_slice(&base_q);
                                    sc.nz[bc] = base_nz;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(outcome)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{Channels, DecodeSpeed, ImageRef, ImiEncoderConfig, LossyTuning, SampleType};

    struct MseMetric;
    struct MsePrepared {
        w: u32,
        ref_rgb: Vec<u8>,
    }
    struct MseEval(f64);
    static MSE_SPEC: zenpsy_api::ScoreSpec =
        zenpsy_api::ScoreSpec::new("mse", zenpsy_api::Direction::Lower).with_perfect(0.0);

    impl zenpsy_api::Evaluation for MseEval {
        fn scores(&self) -> impl Iterator<Item = zenpsy_api::Score<'_>> {
            core::iter::once(zenpsy_api::Score::new(&MSE_SPEC, self.0))
        }
    }

    fn copy_pv_bytes(pv: &PixelView<'_>) -> Vec<u8> {
        let mut out = Vec::with_capacity(pv.height() as usize * pv.row_bytes());
        for y in 0..pv.height() {
            out.extend_from_slice(pv.row(y));
        }
        out
    }

    struct MseSession<'a> {
        prep: &'a MsePrepared,
        cur: Vec<u8>,
        sse: f64,
    }

    impl MseSession<'_> {
        fn mse(&self) -> f64 {
            self.sse / (self.cur.len().max(1) as f64)
        }
        fn delta_sse(&self, rect: PixelRect, patch: &[u8]) -> f64 {
            let w = self.prep.w as usize;
            let rw = rect.width as usize;
            let rh = rect.height as usize;
            let mut d = 0.0f64;
            for y in 0..rh {
                let iy = rect.y as usize + y;
                let row_off = (iy * w + rect.x as usize) * 3;
                let p_off = y * rw * 3;
                for k in 0..rw * 3 {
                    let r = self.prep.ref_rgb[row_off + k] as f64;
                    let old_e = self.cur[row_off + k] as f64 - r;
                    let new_e = patch[p_off + k] as f64 - r;
                    d += new_e * new_e - old_e * old_e;
                }
            }
            d
        }
    }

    impl zenpsy_api::WarmReference for MsePrepared {
        type Output = MseEval;
        fn evaluate(
            &mut self,
            candidate: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Output> {
            let FrameView::Packed(pv) = candidate else {
                unreachable!()
            };
            let bytes = copy_pv_bytes(pv);
            let mut sse = 0.0f64;
            for (a, b) in self.ref_rgb.iter().zip(bytes.iter()) {
                let e = *b as f64 - *a as f64;
                sse += e * e;
            }
            Ok(MseEval(sse / (self.ref_rgb.len().max(1) as f64)))
        }
    }

    impl PreparePatchSession for MsePrepared {
        type Session<'a>
            = MseSession<'a>
        where
            Self: 'a;

        fn warm_patch_session<'a>(
            &'a self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Session<'a>> {
            let FrameView::Packed(pv) = baseline else {
                unreachable!()
            };
            let cur = copy_pv_bytes(pv);
            let mut sse = 0.0f64;
            for (a, b) in self.ref_rgb.iter().zip(cur.iter()) {
                let e = *b as f64 - *a as f64;
                sse += e * e;
            }
            Ok(MseSession {
                prep: self,
                cur,
                sse,
            })
        }
    }

    impl zenpsy_api::PatchSession for MseSession<'_> {
        type Output = MseEval;

        fn with_current(
            &self,
            consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> zenpsy_api::MetricResult<()>,
        ) -> zenpsy_api::MetricResult<()> {
            let e = MseEval(self.mse());
            consumer(&EvaluationRef::new(&e))
        }

        fn reset_candidate(
            &mut self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Output> {
            let FrameView::Packed(pv) = baseline else {
                unreachable!()
            };
            self.cur = copy_pv_bytes(pv);
            self.sse = self
                .prep
                .ref_rgb
                .iter()
                .zip(self.cur.iter())
                .map(|(&a, &b)| {
                    let e = b as f64 - a as f64;
                    e * e
                })
                .sum();
            Ok(MseEval(self.mse()))
        }

        fn probe_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Output> {
            let FrameView::Packed(pv) = patch else {
                unreachable!()
            };
            let bytes = copy_pv_bytes(pv);
            let d = self.delta_sse(region, &bytes);
            Ok(MseEval((self.sse + d) / (self.cur.len().max(1) as f64)))
        }

        fn apply_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Output> {
            let FrameView::Packed(pv) = patch else {
                unreachable!()
            };
            let pbytes = copy_pv_bytes(pv);
            let d = self.delta_sse(region, &pbytes);
            self.sse += d;
            let w = self.prep.w as usize;
            let rw = region.width as usize;
            let rh = region.height as usize;
            for y in 0..rh {
                let iy = region.y as usize + y;
                let row_off = (iy * w + region.x as usize) * 3;
                let p_off = y * rw * 3;
                self.cur[row_off..row_off + rw * 3].copy_from_slice(&pbytes[p_off..p_off + rw * 3]);
            }
            Ok(MseEval(self.mse()))
        }
    }

    impl zenpsy_api::Metric for MseMetric {
        type Output = MseEval;
        fn id(&self) -> zenpsy_api::MetricId {
            zenpsy_api::MetricId::new(
                "test.mse",
                zenpsy_api::Implementation::new("mock", "0.1", 0),
            )
        }
        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Output> {
            let mut prep = zenpsy_api::PrepareReference::warm_reference(self, reference, opts)?;
            zenpsy_api::WarmReference::evaluate(&mut prep, candidate, opts)
        }
    }

    impl zenpsy_api::PrepareReference for MseMetric {
        type Prepared = MsePrepared;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> zenpsy_api::MetricResult<Self::Prepared> {
            let FrameView::Packed(pv) = reference else {
                unreachable!()
            };
            Ok(MsePrepared {
                w: pv.width(),
                ref_rgb: copy_pv_bytes(pv),
            })
        }
    }

    #[test]
    fn patch_rdo_end_to_end_balanced_and_compact_roundtrip_and_optimize() {
        let (w, h) = (128u32, 128u32);
        let rgb = synthetic_rgb8(w, h);
        let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
        let pv = PixelView::new(&rgb, w, h, info.row_bytes(), PixelFormat::RGB8_SRGB).unwrap();
        let prep =
            zenpsy_api::prepare_reference(&MseMetric, &FrameView::from(pv), EvalOpts::default())
                .unwrap();
        let meta = Metadata::default();
        let img = ImageRef::packed(&rgb, &info);
        let rdo = PatchRdoConfig::new().with_lambda(2.0).with_passes(1);

        for speed in [DecodeSpeed::Balanced, DecodeSpeed::Compact] {
            let cfg = ImiEncoderConfig::lossy(60.0)
                .with_effort(7.5)
                .with_decode_speed(Some(speed));
            let base = cfg.encode_samples(img, &meta).unwrap();
            let opt = cfg
                .encode_samples_with_patch_rdo(img, &meta, &prep, &rdo)
                .unwrap();
            let mut dec_base = vec![0u8; rgb.len()];
            let mut dec_opt = vec![0u8; rgb.len()];
            crate::decode_into(&base, &mut dec_base, info.row_bytes()).unwrap();
            crate::decode_into(&opt, &mut dec_opt, info.row_bytes()).unwrap();
            assert_ne!(
                opt, base,
                "{speed:?}: patch RDO should modify at least one block"
            );
        }
    }

    fn synthetic_rgb8(w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 3) as usize;
                let edge = if ((x / 17) ^ (y / 13)) & 1 == 0 {
                    255u8
                } else {
                    18u8
                };
                let grad = ((x * 255 / w.max(1)) as u8).saturating_add((y * 97 / h.max(1)) as u8);
                // Mix flat white edges (triggers deringing + exact blocks) and smooth gradients (superblocks).
                if y < h / 3 {
                    out[off] = edge;
                    out[off + 1] = edge;
                    out[off + 2] = edge;
                } else if y < 2 * h / 3 {
                    out[off] = grad;
                    out[off + 1] = grad.wrapping_mul(3).wrapping_add(17);
                    out[off + 2] = 255 - grad;
                } else {
                    out[off] = ((x * 13 + y * 7) % 256) as u8;
                    out[off + 1] = ((x * 5 + y * 19) % 256) as u8;
                    out[off + 2] = ((x * 23 + y * 11) % 256) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn plane_reconstructor_zero_drift_across_8x8_sb_4x4_dering_exact_rgba_and_hdr16() {
        // Test odd dimensions (67x53) + 128x128 (superblocks enabled >= 128px!).
        let w = 131u32;
        let h = 129u32;
        let rgb = synthetic_rgb8(w, h);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            rgba[i * 4..i * 4 + 3].copy_from_slice(&rgb[i * 3..i * 3 + 3]);
            rgba[i * 4 + 3] = ((i * 37) % 256) as u8;
        }
        let mut hdr16 = Vec::with_capacity((w * h * 6) as usize);
        for &b in &rgb {
            let v = (b as u16) * 257;
            hdr16.extend_from_slice(&v.to_le_bytes());
        }

        let cases: Vec<(&str, ImageInfo, &[u8], ImiEncoderConfig)> = vec![
            (
                "8x8-XYB-RGB8-dering",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Balanced)),
            ),
            (
                "8x8-QYbr-RGB8",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(5.0)
                    .with_decode_speed(Some(DecodeSpeed::Fastest)),
            ),
            (
                "8x8-XYB-RGBA8",
                ImageInfo::new(w, h, Channels::Rgba, SampleType::U8),
                &rgba,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Balanced)),
            ),
            (
                "Compact-e7.5-SB-4x4-exact-dering",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Compact))
                    .with_lossy_tuning(LossyTuning::default().with_small_transforms(true)),
            ),
            (
                "Compact-e9.0-SB-4x4-trellis-dc-rdo",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(9.0)
                    .with_decode_speed(Some(DecodeSpeed::Compact)),
            ),
            (
                "HDR16-PQ-XYB",
                {
                    let mut inf = ImageInfo::new(w, h, Channels::Rgb, SampleType::U16);
                    inf.cicp = crate::Cicp::BT2100_PQ;
                    inf
                },
                &hdr16,
                ImiEncoderConfig::lossy(70.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Balanced)),
            ),
            (
                "HDR16-HLG-XYB-Compact",
                {
                    let mut inf = ImageInfo::new(w, h, Channels::Rgb, SampleType::U16);
                    inf.cicp = crate::Cicp::BT2100_HLG;
                    inf
                },
                &hdr16,
                ImiEncoderConfig::lossy(70.0)
                    .with_effort(9.0)
                    .with_decode_speed(Some(DecodeSpeed::Compact)),
            ),
            (
                "SDR16-sRGB-XYB-Compact",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U16),
                &hdr16,
                ImiEncoderConfig::lossy(70.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Compact)),
            ),
            (
                "DisplayP3-U8-XYB-Compact",
                {
                    let mut inf = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
                    inf.cicp = crate::Cicp {
                        color_primaries: 12,
                        transfer_characteristics: 13,
                        matrix_coefficients: 0,
                        full_range: true,
                    };
                    inf
                },
                &rgb,
                ImiEncoderConfig::lossy(65.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Compact))
                    .with_lossy_tuning(LossyTuning::default().with_small_transforms(true)),
            ),
            (
                "DisplayP3-U16-XYB-Compact",
                {
                    let mut inf = ImageInfo::new(w, h, Channels::Rgb, SampleType::U16);
                    inf.cicp = crate::Cicp {
                        color_primaries: 12,
                        transfer_characteristics: 13,
                        matrix_coefficients: 0,
                        full_range: true,
                    };
                    inf
                },
                &hdr16,
                ImiEncoderConfig::lossy(70.0)
                    .with_effort(9.0)
                    .with_decode_speed(Some(DecodeSpeed::Compact)),
            ),
            (
                "DisplayP3-PQ16-XYB-Compact",
                {
                    let mut inf = ImageInfo::new(w, h, Channels::Rgb, SampleType::U16);
                    inf.cicp = crate::Cicp {
                        color_primaries: 12,
                        transfer_characteristics: 16,
                        matrix_coefficients: 0,
                        full_range: true,
                    };
                    inf
                },
                &hdr16,
                ImiEncoderConfig::lossy(70.0)
                    .with_effort(9.0)
                    .with_decode_speed(Some(DecodeSpeed::Compact)),
            ),
            (
                "RGB8-QYbr-TernaryHuf-8x8",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(60.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Fastest))
                    .with_lossy_tuning(
                        LossyTuning::default().with_entropy(LossyEntropy::TernaryHuf),
                    ),
            ),
            (
                "RGB8-XYB-TernaryHuf-SB-4x4",
                ImageInfo::new(w, h, Channels::Rgb, SampleType::U8),
                &rgb,
                ImiEncoderConfig::lossy(60.0)
                    .with_effort(7.5)
                    .with_decode_speed(Some(DecodeSpeed::Compact))
                    .with_lossy_tuning(
                        LossyTuning::default()
                            .with_entropy(LossyEntropy::TernaryHuf)
                            .with_small_transforms(true),
                    ),
            ),
        ];

        for (name, info, src, cfg) in cases {
            let stride = info.row_bytes();
            let meta = Metadata::default();
            let mut captured = Vec::new();
            struct CaptureRecon<'a> {
                out: &'a mut Vec<u8>,
            }
            impl PatchSessionFactory for CaptureRecon<'_> {
                fn run(
                    &mut self,
                    ctx: &mut PatchRdoCtx<'_>,
                    stripes: &mut [StripeCoefs],
                ) -> Result<PatchRdoOutcome, Error> {
                    let mut recon = PlaneReconstructor::new(
                        ctx.info,
                        ctx.color,
                        ctx.qybr_params,
                        ctx.scale,
                        ctx.steps,
                        ctx.entropy,
                        ctx.pixels,
                        ctx.stride,
                    )?;
                    *self.out = recon.reconstruct_full_frame(stripes, ctx.ng, ctx.group_bw)?;
                    Ok(PatchRdoOutcome::default())
                }
            }
            let lossy_cfg = cfg.to_lossy_config_for_test();
            let mut driver = CaptureRecon { out: &mut captured };
            let encoded = crate::lossy::encode::encode_lossy_v4_with_patch_driver(
                src,
                stride,
                &info,
                &meta,
                &lossy_cfg,
                &how_far::NoPulse,
                &mut driver,
            )
            .unwrap_or_else(|e| panic!("encode failed for {name}: {e:?}"));
            let mut decoded = vec![0u8; src.len()];
            crate::decode_into(&encoded, &mut decoded, stride)
                .unwrap_or_else(|e| panic!("decode failed for {name}: {e:?}"));
            assert_eq!(
                captured.len(),
                decoded.len(),
                "{name}: frame byte length mismatch"
            );
            let max_diff = captured
                .iter()
                .zip(decoded.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert_eq!(
                max_diff, 0,
                "{name}: PlaneReconstructor drifted from full imij::decode (max_diff={max_diff})"
            );
        }
    }

    #[test]
    fn calibrated_lambda_is_scale_invariant_and_staged_matches_bit_exact() {
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering};
        use zenpsy_api::{Metric, PrepareReference, StagedPatchSession};

        struct ScaledMseMetric {
            scale: f64,
            staged: bool,
            apply_calls: Arc<AtomicUsize>,
            commit_staged_calls: Arc<AtomicUsize>,
        }
        struct ScaledMsePrepared {
            w: u32,
            ref_rgb: Vec<u8>,
            scale: f64,
            staged: bool,
            apply_calls: Arc<AtomicUsize>,
            commit_staged_calls: Arc<AtomicUsize>,
        }
        struct ScaledMseSession<'a> {
            prep: &'a ScaledMsePrepared,
            cur: Vec<u8>,
            sse: f64,
            staged_patch: Option<(PixelRect, Vec<u8>, f64)>,
        }
        impl ScaledMseSession<'_> {
            fn score(&self) -> f64 {
                self.prep.scale * (self.sse / (self.cur.len().max(1) as f64))
            }
            fn delta_sse(&self, rect: PixelRect, patch: &[u8]) -> f64 {
                let w = self.prep.w as usize;
                let rw = rect.width as usize;
                let rh = rect.height as usize;
                let mut d = 0.0f64;
                for y in 0..rh {
                    let iy = rect.y as usize + y;
                    let row_off = (iy * w + rect.x as usize) * 3;
                    let p_off = y * rw * 3;
                    for k in 0..rw * 3 {
                        let r = self.prep.ref_rgb[row_off + k] as f64;
                        let old_e = self.cur[row_off + k] as f64 - r;
                        let new_e = patch[p_off + k] as f64 - r;
                        d += new_e * new_e - old_e * old_e;
                    }
                }
                d
            }
            fn write_patch(&mut self, rect: PixelRect, patch: &[u8], new_sse: f64) {
                let w = self.prep.w as usize;
                let rw = rect.width as usize;
                let rh = rect.height as usize;
                for y in 0..rh {
                    let iy = rect.y as usize + y;
                    let row_off = (iy * w + rect.x as usize) * 3;
                    let p_off = y * rw * 3;
                    self.cur[row_off..row_off + rw * 3]
                        .copy_from_slice(&patch[p_off..p_off + rw * 3]);
                }
                self.sse = new_sse;
            }
        }
        impl Metric for ScaledMseMetric {
            type Output = MseEval;
            fn id(&self) -> zenpsy_api::MetricId {
                zenpsy_api::MetricId::new("scaled-mse", zenpsy_api::implementation!(1))
            }
            fn score_specs(&self) -> &[zenpsy_api::ScoreSpec] {
                core::slice::from_ref(&MSE_SPEC)
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Output> {
                let mut p = self.warm_reference(r, opts)?;
                zenpsy_api::WarmReference::evaluate(&mut p, c, opts)
            }
        }
        impl PrepareReference for ScaledMseMetric {
            type Prepared = ScaledMsePrepared;
            fn warm_reference(
                &self,
                reference: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Prepared> {
                let FrameView::Packed(pv) = reference else {
                    unreachable!()
                };
                Ok(ScaledMsePrepared {
                    w: pv.width(),
                    ref_rgb: copy_pv_bytes(pv),
                    scale: self.scale,
                    staged: self.staged,
                    apply_calls: Arc::clone(&self.apply_calls),
                    commit_staged_calls: Arc::clone(&self.commit_staged_calls),
                })
            }
        }
        impl zenpsy_api::WarmReference for ScaledMsePrepared {
            type Output = MseEval;
            fn evaluate(
                &mut self,
                candidate: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Output> {
                let FrameView::Packed(pv) = candidate else {
                    unreachable!()
                };
                let bytes = copy_pv_bytes(pv);
                let sse: f64 = self
                    .ref_rgb
                    .iter()
                    .zip(bytes.iter())
                    .map(|(&a, &b)| {
                        let e = b as f64 - a as f64;
                        e * e
                    })
                    .sum();
                Ok(MseEval(
                    self.scale * sse / (self.ref_rgb.len().max(1) as f64),
                ))
            }
        }
        impl PreparePatchSession for ScaledMsePrepared {
            type Session<'a>
                = ScaledMseSession<'a>
            where
                Self: 'a;
            fn warm_patch_session<'a>(
                &'a self,
                baseline: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Session<'a>> {
                let FrameView::Packed(pv) = baseline else {
                    unreachable!()
                };
                let cur = copy_pv_bytes(pv);
                let sse: f64 = self
                    .ref_rgb
                    .iter()
                    .zip(cur.iter())
                    .map(|(&a, &b)| {
                        let e = b as f64 - a as f64;
                        e * e
                    })
                    .sum();
                Ok(ScaledMseSession {
                    prep: self,
                    cur,
                    sse,
                    staged_patch: None,
                })
            }
        }
        impl zenpsy_api::PatchSession for ScaledMseSession<'_> {
            type Output = MseEval;
            fn with_current(
                &self,
                consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> zenpsy_api::MetricResult<()>,
            ) -> zenpsy_api::MetricResult<()> {
                let e = MseEval(self.score());
                consumer(&EvaluationRef::new(&e))
            }
            fn reset_candidate(
                &mut self,
                baseline: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Output> {
                self.staged_patch = None;
                let FrameView::Packed(pv) = baseline else {
                    unreachable!()
                };
                self.cur = copy_pv_bytes(pv);
                self.sse = self
                    .prep
                    .ref_rgb
                    .iter()
                    .zip(self.cur.iter())
                    .map(|(&a, &b)| {
                        let e = b as f64 - a as f64;
                        e * e
                    })
                    .sum();
                Ok(MseEval(self.score()))
            }
            fn probe_patch(
                &mut self,
                rect: PixelRect,
                patch: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Output> {
                let FrameView::Packed(pv) = patch else {
                    unreachable!()
                };
                let bytes = copy_pv_bytes(pv);
                let new_sse = self.sse + self.delta_sse(rect, &bytes);
                Ok(MseEval(
                    self.prep.scale * new_sse / (self.cur.len().max(1) as f64),
                ))
            }
            fn apply_patch(
                &mut self,
                rect: PixelRect,
                patch: &FrameView<'_>,
                _opts: EvalOpts<'_>,
            ) -> zenpsy_api::MetricResult<Self::Output> {
                self.staged_patch = None;
                self.prep.apply_calls.fetch_add(1, Ordering::Relaxed);
                let FrameView::Packed(pv) = patch else {
                    unreachable!()
                };
                let bytes = copy_pv_bytes(pv);
                let new_sse = self.sse + self.delta_sse(rect, &bytes);
                self.write_patch(rect, &bytes, new_sse);
                Ok(MseEval(self.score()))
            }
            fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
                self.prep.staged.then_some(self)
            }
            fn as_staged_mut(
                &mut self,
            ) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
                self.prep.staged.then_some(self)
            }
        }
        impl StagedPatchSession for ScaledMseSession<'_> {
            fn has_staged(&self) -> bool {
                self.staged_patch.is_some()
            }
            fn stage_patch(
                &mut self,
                rect: PixelRect,
                patch: &FrameView<'_>,
                _opts: EvalOpts<'_>,
                decide: &mut dyn FnMut(
                    &EvaluationRef<'_>,
                ) -> zenpsy_api::MetricResult<StageDecision>,
            ) -> zenpsy_api::MetricResult<StageDecision> {
                let FrameView::Packed(pv) = patch else {
                    unreachable!()
                };
                let bytes = copy_pv_bytes(pv);
                let new_sse = self.sse + self.delta_sse(rect, &bytes);
                let eval = MseEval(self.prep.scale * new_sse / (self.cur.len().max(1) as f64));
                let decision = decide(&EvaluationRef::new(&eval))?;
                if decision == StageDecision::KeepAsBest {
                    self.staged_patch = Some((rect, bytes, new_sse));
                }
                Ok(decision)
            }
            fn commit_staged(&mut self) -> zenpsy_api::MetricResult<()> {
                let (rect, bytes, new_sse) = self.staged_patch.take().expect("staged");
                self.prep
                    .commit_staged_calls
                    .fetch_add(1, Ordering::Relaxed);
                self.write_patch(rect, &bytes, new_sse);
                Ok(())
            }
            fn discard_staged(&mut self) {
                self.staged_patch = None;
            }
        }

        let (w, h) = (64u32, 48u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let o = (y * w as usize + x) * 3;
                rgb[o] = ((x * 5 + y * 3 + ((x ^ y) & 15) * 7) % 256) as u8;
                rgb[o + 1] = ((x * 3 + y * 7 + ((x & y) * 11)) % 256) as u8;
                rgb[o + 2] = ((x * 9 + y * 2 + ((x | y) * 5)) % 256) as u8;
            }
        }
        let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
        let img_ref = ImageRef::packed(&rgb, &info);
        let meta = Metadata::default();
        let fv = make_frame_view(&rgb, w, h, (w * 3) as usize, PixelFormat::RGB8_SRGB).unwrap();
        let cfg = ImiEncoderConfig::lossy(60.0).with_effort(7.5);
        let pcfg = PatchRdoConfig::new();

        let staged_apply_calls = Arc::new(AtomicUsize::new(0));
        let staged_commit_calls = Arc::new(AtomicUsize::new(0));
        let p_1x = zenpsy_api::prepare_reference(
            &ScaledMseMetric {
                scale: 1.0,
                staged: false,
                apply_calls: Arc::new(AtomicUsize::new(0)),
                commit_staged_calls: Arc::new(AtomicUsize::new(0)),
            },
            &fv,
            EvalOpts::default(),
        )
        .unwrap();
        let p_16x = zenpsy_api::prepare_reference(
            &ScaledMseMetric {
                scale: 16.0,
                staged: false,
                apply_calls: Arc::new(AtomicUsize::new(0)),
                commit_staged_calls: Arc::new(AtomicUsize::new(0)),
            },
            &fv,
            EvalOpts::default(),
        )
        .unwrap();
        let p_staged = zenpsy_api::prepare_reference(
            &ScaledMseMetric {
                scale: 1.0,
                staged: true,
                apply_calls: Arc::clone(&staged_apply_calls),
                commit_staged_calls: Arc::clone(&staged_commit_calls),
            },
            &fv,
            EvalOpts::default(),
        )
        .unwrap();

        let out_1x = cfg
            .encode_samples_with_patch_rdo(img_ref, &meta, &p_1x, &pcfg)
            .unwrap();
        let out_16x = cfg
            .encode_samples_with_patch_rdo(img_ref, &meta, &p_16x, &pcfg)
            .unwrap();
        let out_staged = cfg
            .encode_samples_with_patch_rdo(img_ref, &meta, &p_staged, &pcfg)
            .unwrap();

        assert_eq!(
            out_1x, out_16x,
            "empirically calibrated PatchRdo must be bit-identical under exact 16x metric rescaling"
        );
        assert_eq!(
            out_1x, out_staged,
            "StagedPatchSession path must match non-staged PatchSession bit-for-bit"
        );
        assert_eq!(
            staged_apply_calls.load(Ordering::Relaxed),
            0,
            "StagedPatchSession must avoid redundant apply_patch calls"
        );
        assert!(
            staged_commit_calls.load(Ordering::Relaxed) > 0,
            "StagedPatchSession must commit winning staged candidates"
        );
    }
}
