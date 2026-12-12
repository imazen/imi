use super::*;

pub(super) const W: u8 = 0;
pub(super) const N: u8 = 1;
pub(super) const AVG: u8 = 2;
pub(super) const MED: u8 = 3;
pub(super) const CLAMPED: u8 = 4;

pub(super) trait Sample: bytemuck::Pod + Default + Eq {
    const WIDE: bool;
    const THRESHOLDS: [u16; 3];

    fn from_u16(v: u16) -> Self;
    fn to_u16(self) -> u16;
    fn add(self, other: Self) -> Self;
    #[cfg(feature = "encode")]
    fn sub(self, other: Self) -> Self;
    fn activity(self) -> u16;
    fn to_delta(self) -> Self;
    fn predict(id: u8, w: Self, n: Self, nw: Self, ne: Self) -> Self;
    fn write(self, dst: &mut [u8]);
    #[cfg(feature = "encode")]
    fn read(src: &[u8]) -> Self;
    #[cfg(feature = "encode")]
    fn encode_delta(self) -> Self;
}

macro_rules! sample {
    ($ty:ty, $signed:ty, $wide:literal, $thresholds:expr) => {
        impl Sample for $ty {
            const WIDE: bool = $wide;
            const THRESHOLDS: [u16; 3] = $thresholds;

            #[inline(always)]
            fn from_u16(v: u16) -> Self {
                v as Self
            }
            #[inline(always)]
            fn to_u16(self) -> u16 {
                u16::from(self)
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            #[cfg(feature = "encode")]
            fn sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn activity(self) -> u16 {
                if $wide {
                    self.to_u16()
                } else {
                    u16::from((self as i8).unsigned_abs())
                }
            }
            #[inline(always)]
            fn to_delta(self) -> Self {
                if $wide {
                    (self >> 1) ^ Self::wrapping_sub(0, self & 1)
                } else {
                    self
                }
            }
            #[inline(always)]
            fn predict(id: u8, w: Self, n: Self, nw: Self, ne: Self) -> Self {
                match id {
                    W => w,
                    N => n,
                    AVG => ((u32::from(w) + u32::from(n)) >> 1) as Self,
                    MED => w.wrapping_add(n).wrapping_sub(nw.clamp(w.min(n), w.max(n))),
                    CLAMPED => {
                        let dn = n.wrapping_sub(w) as $signed;
                        let dnw = nw.wrapping_sub(w) as $signed;
                        let dne = ne.wrapping_sub(w) as $signed;
                        let lo = dn.min(dne).min(0);
                        let hi = dn.max(dne).max(0);
                        w.wrapping_add(dn.saturating_sub(dnw).clamp(lo, hi) as Self)
                    }
                    _ => unreachable!(),
                }
            }
            #[inline(always)]
            fn write(self, dst: &mut [u8]) {
                dst[..core::mem::size_of::<Self>()].copy_from_slice(&self.to_ne_bytes());
            }
            #[cfg(feature = "encode")]
            #[inline(always)]
            fn read(src: &[u8]) -> Self {
                Self::from_ne_bytes(src.first_chunk().copied().unwrap())
            }
            #[cfg(feature = "encode")]
            #[inline(always)]
            fn encode_delta(self) -> Self {
                if $wide {
                    (self << 1) ^ (((self as $signed) >> (Self::BITS - 1)) as Self)
                } else {
                    self
                }
            }
        }
    };
}

sample!(u8, i8, false, [0, 6, 24]);
sample!(u16, i16, true, [16, 128, 1024]);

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

pub(super) fn reconstruct<T: Sample>(
    id: u8,
    first: bool,
    widths: &[usize; LANES],
    residual: &[[T; LANES]],
    north: &[[T; LANES]],
    dst: &mut [[T; LANES]],
) {
    let mut west = if first {
        [T::default(); LANES]
    } else {
        north[0]
    };
    let mut nw = west;
    for (x, (dst, &res)) in dst.iter_mut().zip(residual).enumerate() {
        let n = north[x];
        let ne = north[(x + 1).min(north.len() - 1)];
        for lane in 0..LANES {
            if x < widths[lane] {
                let east = if x + 1 < widths[lane] {
                    ne[lane]
                } else {
                    n[lane]
                };
                dst[lane] =
                    T::predict(id, west[lane], n[lane], nw[lane], east).add(res[lane].to_delta());
            } else {
                dst[lane] = T::default();
            }
        }
        west = *dst;
        nw = n;
    }
}
