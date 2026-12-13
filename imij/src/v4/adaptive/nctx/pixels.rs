use super::*;

#[cfg(all(
    feature = "encode",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const W: u8 = 0;
#[cfg(all(
    feature = "encode",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const N: u8 = 1;
#[cfg(all(
    feature = "encode",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const AVG: u8 = 2;
#[cfg(all(
    feature = "encode",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const MED: u8 = 3;
#[cfg(feature = "encode")]
pub(super) const CLAMPED: u8 = 4;

/// Maps local selector index (`0..=4`) to the canonical [`crate::predict`] /
/// `PredSet::Nctx5` wire ID (`0, 1, 2, 3, 7`).
#[cfg(feature = "encode")]
#[inline(always)]
pub(super) const fn to_predict_id(id: u8) -> u8 {
    if id == CLAMPED {
        crate::predict::P_MOD_CLAMPED_GRAD
    } else {
        id
    }
}

pub(super) trait Sample: bytemuck::Pod + Default + Eq {
    const WIDE: bool;
    const THRESHOLDS: [u16; 3];

    fn from_u16(v: u16) -> Self;
    #[cfg(feature = "encode")]
    fn to_u16(self) -> u16;
    fn add(self, other: Self) -> Self;
    #[cfg(feature = "encode")]
    fn sub(self, other: Self) -> Self;
    fn activity(self) -> u16;
    #[cfg(feature = "encode")]
    fn predict(id: u8, w: Self, n: Self, nw: Self, ne: Self) -> Self;
    fn write(self, dst: &mut [u8]);
    #[cfg(feature = "encode")]
    fn read(src: &[u8]) -> Self;
    #[cfg(feature = "encode")]
    fn encode_delta(self) -> Self;
}

impl Sample for u8 {
    const WIDE: bool = false;
    const THRESHOLDS: [u16; 3] = [0, 6, 24];

    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v as Self
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn to_u16(self) -> u16 {
        u16::from(self)
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    #[inline(always)]
    fn activity(self) -> u16 {
        u16::from((self as i8).unsigned_abs())
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn predict(id: u8, w: Self, n: Self, nw: Self, ne: Self) -> Self {
        crate::predict::predict_mod8(to_predict_id(id), w, n, nw, ne)
    }
    #[inline(always)]
    fn write(self, dst: &mut [u8]) {
        dst[0] = self;
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn read(src: &[u8]) -> Self {
        src[0]
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn encode_delta(self) -> Self {
        self
    }
}

impl Sample for u16 {
    const WIDE: bool = true;
    const THRESHOLDS: [u16; 3] = [16, 128, 1024];

    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    #[inline(always)]
    fn activity(self) -> u16 {
        self
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn predict(id: u8, w: Self, n: Self, nw: Self, ne: Self) -> Self {
        crate::predict::predict_mod16(to_predict_id(id), w, n, nw, ne)
    }
    #[inline(always)]
    fn write(self, dst: &mut [u8]) {
        dst[..2].copy_from_slice(&self.to_ne_bytes());
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn read(src: &[u8]) -> Self {
        Self::from_ne_bytes(src.first_chunk().copied().unwrap())
    }
    #[cfg(feature = "encode")]
    #[inline(always)]
    fn encode_delta(self) -> Self {
        (self << 1) ^ (((self as i16) >> 15) as Self)
    }
}

pub(super) fn contexts<T: Sample>(north: &[[T; LANES]], dst: &mut [[u16; LANES]]) {
    let [t0, t1, t2] = T::THRESHOLDS;
    for (x, dst) in dst.iter_mut().enumerate() {
        let left = north[x.saturating_sub(1)];
        let center = north[x];
        let right = north[(x + 1).min(north.len() - 1)];
        for lane in 0..LANES {
            let act = u32::from(left[lane].activity())
                + 2 * u32::from(center[lane].activity())
                + u32::from(right[lane].activity());
            let ctx = u16::from(act > u32::from(t0))
                + u16::from(act > u32::from(t1))
                + u16::from(act > u32::from(t2));
            dst[lane] = ctx << SCALE_BITS;
        }
    }
}
