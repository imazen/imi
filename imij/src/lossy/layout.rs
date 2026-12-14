//! Channel geometry and borrowed per-parent transform selectors.
#[cfg(feature = "encode")]
use super::NCH;
#[cfg(feature = "encode")]
use super::ZIGZAG;
use super::subblock::Layout;

/// Largest transform within an 8×8 parent, after optional subsampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LossyTransform {
    #[default]
    Dct8,
    Dct4,
    Dct2,
    /// Encoder chooses 8×8 or 4×4 per parent/channel using a bounded
    /// quantization-error and coefficient-bit estimate. No subsampling search.
    Adaptive4,
}

/// Sampling of a transformed color plane; alpha is always stored losslessly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChannelSampling {
    #[default]
    Full,
    HalfHorizontal,
    HalfVertical,
    HalfBoth,
}

/// Geometry of one coded color plane. XYB order is Y, X, B−Y; YCoCg order
/// is Y, Co, Cg. Subsampling uses centered box samples and parent-local
/// triangle reconstruction. It can introduce seams; it is explicitly opt-in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LossyChannelLayout {
    transform: LossyTransform,
    sampling: ChannelSampling,
}
impl LossyChannelLayout {
    pub const fn new(transform: LossyTransform, sampling: ChannelSampling) -> Self {
        Self {
            transform,
            sampling,
        }
    }
    pub const fn transform(self) -> LossyTransform {
        self.transform
    }
    pub const fn sampling(self) -> ChannelSampling {
        self.sampling
    }
    #[cfg(feature = "encode")]
    pub(super) fn adaptive(self) -> bool {
        self.transform == LossyTransform::Adaptive4
    }
    pub(super) fn layout(self, split: bool) -> Layout {
        let (sx, sy) = match self.sampling {
            ChannelSampling::Full => (0, 0),
            ChannelSampling::HalfHorizontal => (1, 0),
            ChannelSampling::HalfVertical => (0, 1),
            ChannelSampling::HalfBoth => (1, 1),
        };
        let log_block = match self.transform {
            LossyTransform::Dct8 => 3,
            LossyTransform::Dct4 => 2,
            LossyTransform::Dct2 => 1,
            LossyTransform::Adaptive4 => {
                if split {
                    2
                } else {
                    3
                }
            }
        };
        Layout { sx, sy, log_block }
    }
}

#[cfg(feature = "encode")]
pub(super) fn adaptive_mask(layouts: &[LossyChannelLayout; NCH]) -> u8 {
    layouts
        .iter()
        .enumerate()
        .fold(0, |m, (c, l)| m | ((l.adaptive() as u8) << c))
}

/// A selector map borrows the record. No image-sized map or decode allocation.
#[derive(Clone, Copy)]
pub(super) enum ModeMap<'a> {
    Constant(u8),
    #[allow(dead_code)]
    _Marker(core::marker::PhantomData<&'a ()>),
}
impl ModeMap<'_> {
    pub(super) fn get(self, _b: usize) -> u8 {
        match self {
            Self::Constant(v) => v,
            Self::_Marker(_) => 0,
        }
    }
}

/// Transform/quantize one nondefault channel of a block row. Existing full8
/// coefficients are supplied only when needed by the base/adaptive candidate.
/// The source is eight planar rows with explicit float-sample stride.
#[cfg(feature = "encode")]
pub(super) fn encode_row(
    source: &[f32],
    stride: usize,
    bw: usize,
    channel: usize,
    config: LossyChannelLayout,
    steps: &[[f32; 64]; 2],
    normalizer: f32,
    full8: &[f32],
    aq_row: &[f32],
    round: f32,
    dc_round: f32,
    q: &mut [i32],
    nz: &mut [u64],
    modes: &mut [u8],
) {
    let base = config.layout(false);
    for bx in 0..bw {
        let pixels = core::array::from_fn(|i| source[(i / 8) * stride + bx * 8 + i % 8]);
        let c0 = if base == Layout::FULL8 {
            full8[bx * 64..bx * 64 + 64].try_into().unwrap()
        } else {
            base.forward(&pixels)
        };
        let aq = aq_row.get(bx).copied().unwrap_or(1.0);
        let q0 = quantize(&c0, &steps[0], aq, round, dc_round);
        let mut chosen = q0;
        if config.adaptive() && base != config.layout(true) {
            let c1 = config.layout(true).forward(&pixels);
            let q1 = quantize(&c1, &steps[1], aq, round, dc_round);
            if cost(&c1, &q1, &steps[1], aq, normalizer * aq)
                < cost(&c0, &q0, &steps[0], aq, normalizer * aq)
            {
                chosen = q1;
                modes[bx] |= 1 << channel;
            }
        }
        q[(bx * NCH + channel) * 64..][..64].copy_from_slice(&chosen);
        nz[bx * NCH + channel] = ZIGZAG
            .iter()
            .enumerate()
            .fold(0, |m, (k, &i)| m | ((chosen[i as usize] != 0) as u64) << k);
    }
}

/// `dc_round`: the DC's rounding offset (0.5, nearest, unless a lab encode
/// turns nearest DC rounding off).
#[cfg(feature = "encode")]
pub(super) fn quantize(
    c: &[f32; 64],
    steps: &[f32; 64],
    aq: f32,
    round: f32,
    dc_round: f32,
) -> [i32; 64] {
    core::array::from_fn(|i| {
        let s = steps[i] * if i == 0 { 1.0 } else { aq };
        // The block mean rounds to nearest (no dead zone; see `dc_row`).
        let r = if i == 0 { dc_round } else { round };
        let v = (c[i].abs() / s + r).min(4_194_303.0) as i32;
        if c[i] < 0.0 { -v } else { v }
    })
}

/// Orthonormal coefficient SSE with the SAME channel normalization for both
/// candidates; equal to sampled-plane SSE up to transform rounding.
/// Encoder-only rate proxy. Include a selector bit, DC, signs, magnitude and
/// runs; actual global entropy-table coupling is evaluated by corpus RD tests.
#[cfg(feature = "encode")]
pub(super) fn cost(
    c: &[f32; 64],
    q: &[i32; 64],
    steps: &[f32; 64],
    aq: f32,
    normalizer: f32,
) -> f64 {
    let mut error = 0.0f64;
    let mut bits = 1u32;
    let mut run = 0u32;
    for &i in &ZIGZAG {
        let i = i as usize;
        let step = steps[i] * if i == 0 { 1.0 } else { aq };
        let residual = ((c[i] - q[i] as f32 * step) / normalizer) as f64;
        error += residual * residual;
        if q[i] == 0 {
            run += 1;
        } else {
            bits +=
                2 + (32 - q[i].unsigned_abs().leading_zeros()) + (32 - (run + 1).leading_zeros());
            run = 0;
        }
    }
    error + 0.08 * bits as f64
}
