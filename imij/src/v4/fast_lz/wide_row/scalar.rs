//! Scalar reference and tail fallback for fused wide-word row inverses.

use super::{unordered_masks32, unordered_masks64, unzigzag32, unzigzag64};
use crate::SampleType;

/// Zero-cost row parameters for the scalar tail/fallback wide-word row inverse.
#[derive(Clone, Copy)]
pub(super) struct ScalarRowParams<W> {
    pub(super) sample: SampleType,
    pub(super) ch: usize,
    pub(super) prefix: bool,
    pub(super) has_north: bool,
    pub(super) from: usize,
    pub(super) acc: [W; 4],
}

impl<W: Copy + Default> ScalarRowParams<W> {
    #[inline]
    pub(super) fn noprefix(sample: SampleType, has_north: bool, from: usize) -> Self {
        Self {
            sample,
            ch: 1,
            prefix: false,
            has_north,
            from,
            acc: [W::default(); 4],
        }
    }

    #[inline]
    pub(super) fn prefix(
        sample: SampleType,
        ch: usize,
        has_north: bool,
        from: usize,
        acc: [W; 4],
    ) -> Self {
        Self {
            sample,
            ch,
            prefix: true,
            has_north,
            from,
            acc,
        }
    }
}

#[inline]
pub(super) fn unordered32(v: u32, sample: SampleType) -> u32 {
    let (fmask, xmask) = unordered_masks32(sample);
    let s = ((v as i32) >> 31) as u32;
    v ^ ((!s & fmask) ^ xmask)
}

#[inline]
pub(super) fn unordered64(v: u64, sample: SampleType) -> u64 {
    let (fmask, xmask) = unordered_masks64(sample);
    let s = ((v as i64) >> 63) as u64;
    v ^ ((!s & fmask) ^ xmask)
}

pub(super) fn inverse_row32_scalar(
    p: [&[u8]; 4],
    mut prev: Option<&mut [u32]>,
    dst: &mut [u8],
    params: ScalarRowParams<u32>,
) {
    let n = p[0].len();
    let ScalarRowParams {
        sample,
        ch,
        prefix,
        has_north,
        from,
        mut acc,
    } = params;
    debug_assert!(!prefix || from.is_multiple_of(ch));
    let mut c = 0usize;
    for i in from..n {
        let z = u32::from_le_bytes([p[0][i], p[1][i], p[2][i], p[3][i]]);
        let d = unzigzag32(z);
        let mut v = if prefix {
            acc[c] = acc[c].wrapping_add(d);
            acc[c]
        } else {
            d
        };
        if let Some(prev) = prev.as_deref_mut() {
            if has_north {
                v = v.wrapping_add(prev[i]);
            }
            prev[i] = v;
        }
        let u = unordered32(v, sample);
        let off = i * 4;
        dst[off..off + 4].copy_from_slice(&u.to_ne_bytes());
        c += 1;
        if c == ch {
            c = 0;
        }
    }
}

pub(super) fn inverse_row64_scalar(
    p: [&[u8]; 8],
    mut prev: Option<&mut [u64]>,
    dst: &mut [u8],
    params: ScalarRowParams<u64>,
) {
    let n = p[0].len();
    let ScalarRowParams {
        sample,
        ch,
        prefix,
        has_north,
        from,
        mut acc,
    } = params;
    debug_assert!(!prefix || from.is_multiple_of(ch));
    let mut c = 0usize;
    for i in from..n {
        let z = u64::from_le_bytes([
            p[0][i], p[1][i], p[2][i], p[3][i], p[4][i], p[5][i], p[6][i], p[7][i],
        ]);
        let d = unzigzag64(z);
        let mut v = if prefix {
            acc[c] = acc[c].wrapping_add(d);
            acc[c]
        } else {
            d
        };
        if let Some(prev) = prev.as_deref_mut() {
            if has_north {
                v = v.wrapping_add(prev[i]);
            }
            prev[i] = v;
        }
        let u = unordered64(v, sample);
        let off = i * 8;
        dst[off..off + 8].copy_from_slice(&u.to_ne_bytes());
        c += 1;
        if c == ch {
            c = 0;
        }
    }
}
