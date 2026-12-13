//! Narrowed, fused wide-word row inverses.
//!
//! Each kernel unshuffles the byte-shuffled residual stream directly into
//! channel-interleaved SIMD registers, applies unzigzag, optional west-prefix
//! and north prediction, updates `prev` in interleaved order, unorders the
//! word bits branchlessly, and writes packed little-endian pixels straight to
//! `dst` — eliminating intermediate residual arrays and scalar interleaving.
//!
//! Monomorphs per ISA and word width are limited to five: one channel-agnostic
//! non-prefix kernel (`PRED_NONE`, `PRED_N`) and four `<const CH>` prefix
//! kernels (`CH ∈ {1, 2, 3, 4}` for `PRED_W`, `PRED_GRAD`, and ordered-W).

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "wasm32"
))]
use archmage::prelude::*;

use crate::SampleType;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod scalar;
#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;

use scalar::{
    ScalarRowParams, inverse_row32_scalar, inverse_row64_scalar, unordered32, unordered64,
};

#[inline]
const fn has_prefix(mode: u8) -> bool {
    mode & 1 != 0
}

#[inline]
const fn has_north(mode: u8) -> bool {
    mode & 2 != 0
}

#[inline]
const fn unzigzag32(z: u32) -> u32 {
    (z >> 1) ^ 0u32.wrapping_sub(z & 1)
}

#[inline]
const fn unzigzag64(z: u64) -> u64 {
    (z >> 1) ^ 0u64.wrapping_sub(z & 1)
}

#[inline]
const fn unordered_masks32(sample: SampleType) -> (u32, u32) {
    match sample {
        SampleType::U32 => (0, 0),
        SampleType::I32 => (0, 0x8000_0000),
        SampleType::F32 => (0x7fff_ffff, 0x8000_0000),
        _ => unreachable!(),
    }
}

#[inline]
const fn unordered_masks64(sample: SampleType) -> (u64, u64) {
    match sample {
        SampleType::U64 => (0, 0),
        SampleType::I64 => (0, 0x8000_0000_0000_0000),
        SampleType::F64 => (0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000),
        _ => unreachable!(),
    }
}

// =============================================================================
// Dispatch
// =============================================================================

fn inverse_row32_noprefix(
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row32_noprefix_v3(t, p, prev, dst, sample, has_north);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row32_noprefix_neon(t, p, prev, dst, sample, has_north);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row32_noprefix_wasm(t, p, prev, dst, sample, has_north);
    }
    inverse_row32_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, 0),
    );
}

fn inverse_row32_prefix<const CH: usize>(
    p: [&[u8]; 4],
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row32_prefix_v3::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row32_prefix_neon::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row32_prefix_wasm::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    inverse_row32_scalar(
        p,
        prev,
        dst,
        ScalarRowParams::prefix(sample, CH, has_north, 0, acc0),
    );
}

fn inverse_row64_noprefix(
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row64_noprefix_v3(t, p, prev, dst, sample, has_north);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row64_noprefix_neon(t, p, prev, dst, sample, has_north);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row64_noprefix_wasm(t, p, prev, dst, sample, has_north);
    }
    inverse_row64_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, 0),
    );
}

fn inverse_row64_prefix<const CH: usize>(
    p: [&[u8]; 8],
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u64; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row64_prefix_v3::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row64_prefix_neon::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row64_prefix_wasm::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    inverse_row64_scalar(
        p,
        prev,
        dst,
        ScalarRowParams::prefix(sample, CH, has_north, 0, acc0),
    );
}

/// Fused planar per-row inverse for 32-bit byte-shuffled words.
pub(crate) fn planar_row32<const CH: usize>(
    mode: u8,
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
) {
    if has_prefix(mode) {
        inverse_row32_prefix::<CH>(p, Some(prev), dst, sample, has_north(mode), [0; 4]);
    } else {
        inverse_row32_noprefix(p, prev, dst, sample, has_north(mode));
    }
}

/// Fused planar per-row inverse for 64-bit byte-shuffled words.
pub(crate) fn planar_row64<const CH: usize>(
    mode: u8,
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
) {
    if has_prefix(mode) {
        inverse_row64_prefix::<CH>(p, Some(prev), dst, sample, has_north(mode), [0; 4]);
    } else {
        inverse_row64_noprefix(p, prev, dst, sample, has_north(mode));
    }
}

/// Fused ordered-W row inverse for 32-bit byte-shuffled words.
/// Column 0 predicts from north (zero on the first row) using only `[u32; 4]`;
/// remaining columns run the west-prefix kernel with no row-scratch writes.
pub(crate) fn ordered_row32<const CH: usize>(
    p: [&[u8]; 4],
    col0_prev: &mut [u32; 4],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let n = p[0].len();
    if n < CH {
        return;
    }
    let mut acc = [0u32; 4];
    for c in 0..CH {
        let z = u32::from_le_bytes([p[0][c], p[1][c], p[2][c], p[3][c]]);
        let pred = if first_row { 0 } else { col0_prev[c] };
        let v = pred.wrapping_add(unzigzag32(z));
        col0_prev[c] = v;
        acc[c] = v;
        let u = unordered32(v, sample);
        dst[c * 4..c * 4 + 4].copy_from_slice(&u.to_le_bytes());
    }
    if n == CH {
        return;
    }
    let p_tail: [&[u8]; 4] = core::array::from_fn(|k| &p[k][CH..]);
    inverse_row32_prefix::<CH>(p_tail, None, &mut dst[CH * 4..], sample, false, acc);
}

/// Fused ordered-W row inverse for 64-bit byte-shuffled words.
pub(crate) fn ordered_row64<const CH: usize>(
    p: [&[u8]; 8],
    col0_prev: &mut [u64; 4],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let n = p[0].len();
    if n < CH {
        return;
    }
    let mut acc = [0u64; 4];
    for c in 0..CH {
        let z = u64::from_le_bytes([
            p[0][c], p[1][c], p[2][c], p[3][c], p[4][c], p[5][c], p[6][c], p[7][c],
        ]);
        let pred = if first_row { 0 } else { col0_prev[c] };
        let v = pred.wrapping_add(unzigzag64(z));
        col0_prev[c] = v;
        acc[c] = v;
        let u = unordered64(v, sample);
        dst[c * 8..c * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
    if n == CH {
        return;
    }
    let p_tail: [&[u8]; 8] = core::array::from_fn(|k| &p[k][CH..]);
    inverse_row64_prefix::<CH>(p_tail, None, &mut dst[CH * 8..], sample, false, acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    const WIDTHS: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 127, 128, 129,
        255, 1000,
    ];

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn planes32(p: &[Vec<u8>; 4]) -> [&[u8]; 4] {
        core::array::from_fn(|k| p[k].as_slice())
    }

    fn planes64(p: &[Vec<u8>; 8]) -> [&[u8]; 8] {
        core::array::from_fn(|k| p[k].as_slice())
    }

    fn gen_planes<const B: usize>(n: usize, s: &mut u64) -> [Vec<u8>; B] {
        core::array::from_fn(|_| (0..n).map(|_| (rng(s) >> 24) as u8).collect())
    }

    struct PlanarCase32 {
        planes: [Vec<u8>; 4],
        prev0: Vec<u32>,
        want_prev: Vec<u32>,
        want_dst: Vec<u8>,
        sample: SampleType,
    }

    struct PlanarCase64 {
        planes: [Vec<u8>; 8],
        prev0: Vec<u64>,
        want_prev: Vec<u64>,
        want_dst: Vec<u8>,
        sample: SampleType,
    }

    struct OrderedCase32 {
        planes: [Vec<u8>; 4],
        col0_in: [u32; 4],
        want_col0: [u32; 4],
        want_dst: Vec<u8>,
        first_row: bool,
        sample: SampleType,
    }

    struct OrderedCase64 {
        planes: [Vec<u8>; 8],
        col0_in: [u64; 4],
        want_col0: [u64; 4],
        want_dst: Vec<u8>,
        first_row: bool,
        sample: SampleType,
    }

    fn make_planar32<const CH: usize>(
        mode: u8,
        sample: SampleType,
        seed: u64,
    ) -> Vec<PlanarCase32> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let n = width * CH;
                let planes = gen_planes::<4>(n, &mut s);
                let prev0: Vec<u32> = (0..n).map(|_| rng(&mut s) as u32).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; n * 4];
                inverse_row32_scalar(
                    planes32(&planes),
                    Some(&mut want_prev),
                    &mut want_dst,
                    ScalarRowParams {
                        sample,
                        ch: CH,
                        prefix: has_prefix(mode),
                        has_north: has_north(mode),
                        from: 0,
                        acc: [0; 4],
                    },
                );
                PlanarCase32 {
                    planes,
                    prev0,
                    want_prev,
                    want_dst,
                    sample,
                }
            })
            .collect()
    }

    fn make_planar64<const CH: usize>(
        mode: u8,
        sample: SampleType,
        seed: u64,
    ) -> Vec<PlanarCase64> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let n = width * CH;
                let planes = gen_planes::<8>(n, &mut s);
                let prev0: Vec<u64> = (0..n).map(|_| rng(&mut s)).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; n * 8];
                inverse_row64_scalar(
                    planes64(&planes),
                    Some(&mut want_prev),
                    &mut want_dst,
                    ScalarRowParams {
                        sample,
                        ch: CH,
                        prefix: has_prefix(mode),
                        has_north: has_north(mode),
                        from: 0,
                        acc: [0; 4],
                    },
                );
                PlanarCase64 {
                    planes,
                    prev0,
                    want_prev,
                    want_dst,
                    sample,
                }
            })
            .collect()
    }

    fn ordered_ref32<const CH: usize>(
        p: [&[u8]; 4],
        col0: &mut [u32; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let mut acc = [0u32; 4];
        for c in 0..CH {
            let z = u32::from_le_bytes([p[0][c], p[1][c], p[2][c], p[3][c]]);
            let pred = if first_row { 0 } else { col0[c] };
            let v = pred.wrapping_add(unzigzag32(z));
            col0[c] = v;
            acc[c] = v;
            dst[c * 4..c * 4 + 4].copy_from_slice(&unordered32(v, sample).to_le_bytes());
        }
        let n = p[0].len();
        if n > CH {
            let p_tail: [&[u8]; 4] = core::array::from_fn(|k| &p[k][CH..]);
            inverse_row32_scalar(
                p_tail,
                None,
                &mut dst[CH * 4..],
                ScalarRowParams::prefix(sample, CH, false, 0, acc),
            );
        }
    }

    fn ordered_ref64<const CH: usize>(
        p: [&[u8]; 8],
        col0: &mut [u64; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let mut acc = [0u64; 4];
        for c in 0..CH {
            let z = u64::from_le_bytes([
                p[0][c], p[1][c], p[2][c], p[3][c], p[4][c], p[5][c], p[6][c], p[7][c],
            ]);
            let pred = if first_row { 0 } else { col0[c] };
            let v = pred.wrapping_add(unzigzag64(z));
            col0[c] = v;
            acc[c] = v;
            dst[c * 8..c * 8 + 8].copy_from_slice(&unordered64(v, sample).to_le_bytes());
        }
        let n = p[0].len();
        if n > CH {
            let p_tail: [&[u8]; 8] = core::array::from_fn(|k| &p[k][CH..]);
            inverse_row64_scalar(
                p_tail,
                None,
                &mut dst[CH * 8..],
                ScalarRowParams::prefix(sample, CH, false, 0, acc),
            );
        }
    }

    fn make_ordered32<const CH: usize>(sample: SampleType, seed: u64) -> Vec<OrderedCase32> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let n = width * CH;
                let planes = gen_planes::<4>(n, &mut s);
                let col0_in = core::array::from_fn(|_| rng(&mut s) as u32);
                let mut want_col0 = col0_in;
                let mut want_dst = vec![0u8; n * 4];
                ordered_ref32::<CH>(
                    planes32(&planes),
                    &mut want_col0,
                    &mut want_dst,
                    sample,
                    first_row,
                );
                out.push(OrderedCase32 {
                    planes,
                    col0_in,
                    want_col0,
                    want_dst,
                    first_row,
                    sample,
                });
            }
        }
        out
    }

    fn make_ordered64<const CH: usize>(sample: SampleType, seed: u64) -> Vec<OrderedCase64> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let n = width * CH;
                let planes = gen_planes::<8>(n, &mut s);
                let col0_in = core::array::from_fn(|_| rng(&mut s));
                let mut want_col0 = col0_in;
                let mut want_dst = vec![0u8; n * 8];
                ordered_ref64::<CH>(
                    planes64(&planes),
                    &mut want_col0,
                    &mut want_dst,
                    sample,
                    first_row,
                );
                out.push(OrderedCase64 {
                    planes,
                    col0_in,
                    want_col0,
                    want_dst,
                    first_row,
                    sample,
                });
            }
        }
        out
    }

    fn check_planar32<const CH: usize>(
        mode: u8,
        cases: &[PlanarCase32],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            planar_row32::<CH>(
                mode,
                planes32(&case.planes),
                &mut prev,
                &mut dst,
                case.sample,
            );
            assert_eq!(
                prev, case.want_prev,
                "u32 {:?} CH{CH} P{mode} case{i} prev {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "u32 {:?} CH{CH} P{mode} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_planar64<const CH: usize>(
        mode: u8,
        cases: &[PlanarCase64],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            planar_row64::<CH>(
                mode,
                planes64(&case.planes),
                &mut prev,
                &mut dst,
                case.sample,
            );
            assert_eq!(
                prev, case.want_prev,
                "u64 {:?} CH{CH} P{mode} case{i} prev {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "u64 {:?} CH{CH} P{mode} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_ordered32<const CH: usize>(cases: &[OrderedCase32], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut col0 = case.col0_in;
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row32::<CH>(
                planes32(&case.planes),
                &mut col0,
                &mut dst,
                case.sample,
                case.first_row,
            );
            assert_eq!(
                col0, case.want_col0,
                "ordered u32 {:?} CH{CH} case{i} col0 {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "ordered u32 {:?} CH{CH} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_ordered64<const CH: usize>(cases: &[OrderedCase64], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut col0 = case.col0_in;
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row64::<CH>(
                planes64(&case.planes),
                &mut col0,
                &mut dst,
                case.sample,
                case.first_row,
            );
            assert_eq!(
                col0, case.want_col0,
                "ordered u64 {:?} CH{CH} case{i} col0 {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "ordered u64 {:?} CH{CH} case{i} dst {perm}",
                case.sample
            );
        }
    }

    #[test]
    fn fused_rows_match_scalar_all_types_widths_and_tiers() {
        let samples32 = [SampleType::U32, SampleType::I32, SampleType::F32];
        let samples64 = [SampleType::U64, SampleType::I64, SampleType::F64];

        let mut p32: Vec<(
            u8,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
        )> = Vec::new();
        let mut p64: Vec<(
            u8,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
        )> = Vec::new();
        for (si, &st) in samples32.iter().enumerate() {
            for mode in 0u8..4 {
                let base = 0x1000 + (si as u64) * 0x100 + u64::from(mode);
                p32.push((
                    mode,
                    make_planar32::<1>(mode, st, base + 0x10),
                    make_planar32::<2>(mode, st, base + 0x18),
                    make_planar32::<3>(mode, st, base + 0x20),
                    make_planar32::<4>(mode, st, base + 0x30),
                ));
            }
        }
        for (si, &st) in samples64.iter().enumerate() {
            for mode in 0u8..4 {
                let base = 0x4000 + (si as u64) * 0x100 + u64::from(mode);
                p64.push((
                    mode,
                    make_planar64::<1>(mode, st, base + 0x10),
                    make_planar64::<2>(mode, st, base + 0x18),
                    make_planar64::<3>(mode, st, base + 0x20),
                    make_planar64::<4>(mode, st, base + 0x30),
                ));
            }
        }

        let o32: Vec<_> = samples32
            .iter()
            .enumerate()
            .map(|(si, &st)| {
                let base = 0x7000 + (si as u64) * 0x100;
                (
                    make_ordered32::<1>(st, base + 1),
                    make_ordered32::<2>(st, base + 2),
                    make_ordered32::<3>(st, base + 3),
                    make_ordered32::<4>(st, base + 4),
                )
            })
            .collect();
        let o64: Vec<_> = samples64
            .iter()
            .enumerate()
            .map(|(si, &st)| {
                let base = 0x8000 + (si as u64) * 0x100;
                (
                    make_ordered64::<1>(st, base + 1),
                    make_ordered64::<2>(st, base + 2),
                    make_ordered64::<3>(st, base + 3),
                    make_ordered64::<4>(st, base + 4),
                )
            })
            .collect();

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (mode, c1, c2, c3, c4) in &p32 {
                check_planar32::<1>(*mode, c1, perm);
                check_planar32::<2>(*mode, c2, perm);
                check_planar32::<3>(*mode, c3, perm);
                check_planar32::<4>(*mode, c4, perm);
            }
            for (mode, c1, c2, c3, c4) in &p64 {
                check_planar64::<1>(*mode, c1, perm);
                check_planar64::<2>(*mode, c2, perm);
                check_planar64::<3>(*mode, c3, perm);
                check_planar64::<4>(*mode, c4, perm);
            }
            for (c1, c2, c3, c4) in &o32 {
                check_ordered32::<1>(c1, perm);
                check_ordered32::<2>(c2, perm);
                check_ordered32::<3>(c3, perm);
                check_ordered32::<4>(c4, perm);
            }
            for (c1, c2, c3, c4) in &o64 {
                check_ordered64::<1>(c1, perm);
                check_ordered64::<2>(c2, perm);
                check_ordered64::<3>(c3, perm);
                check_ordered64::<4>(c4, perm);
            }
        });
        assert!(report.permutations_run >= 1);
    }
}
