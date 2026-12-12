// Pure-safe (`#![forbid(unsafe_code)]`) AArch64 NEON PivCo encode kernels.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::neon` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman NEON primitives, adapted to bounds-checked slices and
// zero raw pointers.

use archmage::prelude::*;

use super::vert_split;

/// P16_A[m0] with P16_B[m1][pc0..] compacts the left ranks of 16 lanes forward
/// and the right ranks backward, as upstream's NEON partition tables.
static P16_A: [[u8; 16]; 256] = p16_tabs().0;
static P16_B: [[u8; 32]; 256] = p16_tabs().1;
/// CTAB[0/1][m] compacts right ranks of the low/high eight lanes forward.
static CTAB: [[[u8; 8]; 256]; 2] = ctabs();
/// Natural-pack compacting table and per-level variable shift counts.
static NAT_PACK_TAB: [[[u8; 16]; 5]; 8] = nat_pack_tabs();

const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

const fn p16_tabs() -> ([[u8; 16]; 256], [[u8; 32]; 256]) {
    let (mut a, mut b) = ([[0u8; 16]; 256], [[0u8; 32]; 256]);
    let mut m = 0;
    while m < 256 {
        let (mut la, mut ra, mut lb, mut rb) = (0usize, 15usize, 8usize, 15usize);
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                a[m][ra] = k as u8;
                b[m][rb] = 8 + k as u8;
                ra -= 1;
                rb -= 1;
            } else {
                a[m][la] = k as u8;
                b[m][lb] = 8 + k as u8;
                la += 1;
                lb += 1;
            }
            k += 1;
        }
        m += 1;
    }
    (a, b)
}

const fn ctabs() -> [[[u8; 8]; 256]; 2] {
    let mut t = [[[0u8; 8]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let mut q = 0usize;
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                t[0][m][q] = k as u8;
                t[1][m][q] = 8 + k as u8;
                q += 1;
            }
            k += 1;
        }
        while q < 8 {
            t[0][m][q] = 0xff;
            t[1][m][q] = 0xff;
            q += 1;
        }
        m += 1;
    }
    t
}

const fn nat_pack_tabs() -> [[[u8; 16]; 5]; 8] {
    let mut t = [[[0u8; 16]; 5]; 8];
    let mut d = 2;
    while d <= 7 {
        // The pyramid leaves the 8d bits of each u64 at bit 32-4d; odd d shift
        // four more to start on a byte boundary.
        let (s, sr) = ((8 - d) as u8, (4 * (d & 1)) as u8);
        let b0 = (32 - 4 * d - sr as usize) / 8;
        t[d][0] = [0xff; 16];
        let mut i = 0;
        while i < d {
            t[d][0][i] = (b0 + i) as u8;
            t[d][0][d + i] = (8 + b0 + i) as u8;
            i += 1;
        }
        let mut i = 0;
        while i < 16 {
            t[d][1][i] = s;
            t[d][1][i + 2] = s;
            t[d][2][i] = s;
            t[d][2][i + 2] = s.wrapping_neg();
            i += 4;
        }
        let mut i = 0;
        while i < 16 {
            t[d][3][i] = 2 * s;
            t[d][3][i + 4] = (2 * s).wrapping_neg();
            t[d][4][i] = sr.wrapping_neg();
            i += 8;
        }
        d += 1;
    }
    t
}

#[attune(neon, import_intrinsics)]
fn ld16(_t: NeonToken, s: &[u8], off: usize) -> uint8x16_t {
    vld1q_u8(s[off..off + 16].try_into().unwrap())
}

#[attune(neon, import_intrinsics)]
fn st16(_t: NeonToken, s: &mut [u8], off: usize, v: uint8x16_t) {
    vst1q_u8((&mut s[off..off + 16]).try_into().unwrap(), v);
}

#[attune(neon, import_intrinsics)]
fn ld8(_t: NeonToken, s: &[u8], off: usize) -> uint8x8_t {
    vld1_u8(s[off..off + 8].try_into().unwrap())
}

/// Loads four consecutive vectors with one range proof and the NEON multi-structure load.
#[attune(neon, import_intrinsics)]
fn ld64x4(_t: NeonToken, s: &[u8], off: usize) -> uint8x16x4_t {
    let block: &[u8; 64] = s[off..off + 64].try_into().unwrap();
    vld1q_u8_x4(block.as_chunks::<16>().0.try_into().unwrap())
}

#[attune(neon, import_intrinsics)]
fn st8(_t: NeonToken, s: &mut [u8], off: usize, v: uint8x8_t) {
    vst1_u8((&mut s[off..off + 8]).try_into().unwrap(), v);
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_neon(t: NeonToken, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    if src.len() == super::MAX_BLOCK_SIZE {
        gather_neon_impl::<{ super::MAX_BLOCK_SIZE }>(t, ranks, src, s2r)
    } else {
        gather_neon_impl::<0>(t, ranks, src, s2r)
    }
}

#[attune(wrap, import_intrinsics)]
fn gather_neon_impl<const EXACT_LEN: usize>(
    t: NeonToken,
    ranks: &mut [u8],
    src: &[u8],
    s2r: &[u8; 256],
) -> u8 {
    let n = if EXACT_LEN == 0 {
        src.len()
    } else {
        assert!(src.len() == EXACT_LEN);
        EXACT_LEN
    };
    // Keep the logical output window, as upstream: the vector loop's end then
    // proves both input and rank accesses in-bounds.
    let ranks = &mut ranks[..n];
    let t0 = uint8x16x4_t(
        ld16(t, s2r, 0),
        ld16(t, s2r, 16),
        ld16(t, s2r, 32),
        ld16(t, s2r, 48),
    );
    let t1 = uint8x16x4_t(
        ld16(t, s2r, 64),
        ld16(t, s2r, 80),
        ld16(t, s2r, 96),
        ld16(t, s2r, 112),
    );
    let t2 = uint8x16x4_t(
        ld16(t, s2r, 128),
        ld16(t, s2r, 144),
        ld16(t, s2r, 160),
        ld16(t, s2r, 176),
    );
    let t3 = uint8x16x4_t(
        ld16(t, s2r, 192),
        ld16(t, s2r, 208),
        ld16(t, s2r, 224),
        ld16(t, s2r, 240),
    );
    let c64 = vdupq_n_u8(64);
    let mut mx = vdupq_n_u8(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let mut v = ld16(t, src, i);
        let mut r = vqtbl4q_u8(t0, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t1, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t2, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t3, v);
        mx = vmaxq_u8(r, mx);
        st16(t, ranks, i, r);
        i += 16;
    }
    let mut m = vmaxvq_u8(mx);
    while i < n {
        let r = s2r[usize::from(src[i])];
        ranks[i] = r;
        m = m.max(r);
        i += 1;
    }
    m
}

/// The partition masks of four vectors, one byte per eight input lanes.
#[attune(neon, import_intrinsics)]
fn masks64(_t: NeonToken, v: uint8x16x4_t, thr: uint8x16_t, w: uint8x16_t) -> uint8x8_t {
    let a = vpaddq_u8(
        vandq_u8(vcgtq_u8(v.0, thr), w),
        vandq_u8(vcgtq_u8(v.1, thr), w),
    );
    let b = vpaddq_u8(
        vandq_u8(vcgtq_u8(v.2, thr), w),
        vandq_u8(vcgtq_u8(v.3, thr), w),
    );
    let a = vpaddq_u8(a, b);
    vget_low_u8(vpaddq_u8(a, a))
}

#[attune(neon, import_intrinsics)]
fn mask8(_t: NeonToken, v: uint8x16_t, thr: uint8x16_t, w: uint8x16_t) -> u8 {
    vaddv_u8(vget_low_u8(vandq_u8(vcgtq_u8(v, thr), w)))
}

/// Compacts/scatters 16 lanes as upstream's P16 primitive and stores the full
/// vector at both destinations. Junk after either side is overwritten by the
/// next group or lies in caller-provided slack.
#[attune(neon, import_intrinsics)]
fn p16(
    t: NeonToken,
    v: uint8x16_t,
    m: u64,
    pops: u64,
    rev: uint8x16_t,
    ranks: &mut [u8],
    left_off: usize,
    right: &mut [u8],
    right_off: usize,
) {
    let (m0, m1, pc0) = (
        usize::from(m as u8),
        usize::from((m >> 8) as u8),
        usize::from(pops as u8).min(8),
    );
    let a = vld1q_u8(&P16_A[m0]);
    let b: &[u8; 16] = P16_B[m1][pc0..pc0 + 16].try_into().unwrap();
    let x = vqtbl1q_u8(v, vorrq_u8(a, vld1q_u8(b)));
    st16(t, ranks, left_off, x);
    st16(t, right, right_off, vqtbl1q_u8(x, rev));
}

/// Partitions ranks in place by rank > thr, compacting the right side.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_full_neon(
    t: NeonToken,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let rev = vcombine_u8(
        vcreate_u8(0x0809_0a0b_0c0d_0e0f),
        vcreate_u8(0x0001_0203_0405_0607),
    );
    let (mut i, mut nl, mut nr) = (0usize, 0usize, 0usize);
    while i + 64 <= n {
        let v = ld64x4(t, ranks, i);
        let mv = masks64(t, v, vt, w);
        let m = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
        bm[i / 8..i / 8 + 8].copy_from_slice(&m.to_le_bytes());
        let pops = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));
        let pc = pops.wrapping_mul(0x0101_0101_0101_0101);
        // Both compacted outputs advance contiguously through the 64 ranks of
        // this step. Whole-vector padding stores therefore stay in one fixed
        // 64-byte window per side; making those windows explicit turns eight
        // dynamic global range proofs per step into two.
        let lwin = &mut ranks[nl..nl + 64];
        let rwin = &mut right[nr..nr + 64];
        for (g, x) in [v.0, v.1, v.2, v.3].into_iter().enumerate() {
            // c is the number of right ranks in previous 16-lane groups of
            // this step, so 16g-c is the corresponding left-store position.
            let c = usize::from((pc << 8 >> (16 * g)) as u8).min(16 * g);
            p16(
                t,
                x,
                m >> (16 * g),
                pops >> (16 * g),
                rev,
                lwin,
                16 * g - c,
                rwin,
                c,
            );
        }
        let tr = (pc >> 56) as usize;
        nl += 64 - tr;
        nr += tr;
        i += 64;
    }
    // Scalar tail. The vector part has already compacted its left ranks into
    // ranks[..nl], so continue there directly.
    while i < n {
        if i % 8 == 0 {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        right[nr] = v;
        ranks[nl] = v;
        nr += g;
        nl += g ^ 1;
        i += 1;
    }
    nr
}

/// Compacts the right ranks of v's low or high eight lanes and stores eight
/// bytes; the bytes after the compacted prefix are padding overwritten later.
#[attune(neon, import_intrinsics)]
fn c8(t: NeonToken, v: uint8x16_t, high: bool, m: u8, right: &mut [u8], off: usize) {
    let tab = &CTAB[usize::from(high)][usize::from(m)];
    let x = vqtbl1_u8(v, vld1_u8(tab));
    st8(t, right, off, x);
}

/// Partitions ranks by rank > thr without compacting the left side.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_right_neon(
    t: NeonToken,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let (mut i, mut nr) = (0usize, 0usize);
    while i + 64 <= n {
        let v = ld64x4(t, ranks, i);
        let mv = masks64(t, v, vt, w);
        let m = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
        bm[i / 8..i / 8 + 8].copy_from_slice(&m.to_le_bytes());
        let pops = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));
        let pc = pops.wrapping_mul(0x0101_0101_0101_0101);
        // As in part_full, one step's compacted right stores and their
        // overwriteable padding stay inside a fixed 64-byte window.
        let rwin = &mut right[nr..nr + 64];
        for (h, x) in [v.0, v.0, v.1, v.1, v.2, v.2, v.3, v.3]
            .into_iter()
            .enumerate()
        {
            let c = usize::from((pc << 8 >> (8 * h)) as u8).min(8 * h);
            c8(t, x, h & 1 != 0, (m >> (8 * h)) as u8, rwin, c);
        }
        nr += (pc >> 56) as usize;
        i += 64;
    }
    while i + 8 <= n {
        let v = vcombine_u8(ld8(t, ranks, i), vdup_n_u8(0));
        let m = mask8(t, v, vt, w);
        bm[i / 8] = m;
        c8(t, v, false, m, right, nr);
        nr += m.count_ones() as usize;
        i += 8;
    }
    while i < n {
        if i % 8 == 0 {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        right[nr] = v;
        nr += g;
        i += 1;
    }
    nr
}

/// Writes only the bitmap of ranks and returns the number of right ranks.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_none_neon(
    t: NeonToken,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let (mut i, mut nr) = (0usize, 0usize);
    while i + 64 <= n {
        let v = ld64x4(t, ranks, i);
        let mv = masks64(t, v, vt, w);
        vst1_u8((&mut bm[i / 8..i / 8 + 8]).try_into().unwrap(), mv);
        nr += usize::from(vaddlv_u8(vcnt_u8(mv)));
        i += 64;
    }
    while i + 8 <= n {
        let v = vcombine_u8(ld8(t, ranks, i), vdup_n_u8(0));
        let m = mask8(t, v, vt, w);
        bm[i / 8] = m;
        nr += m.count_ones() as usize;
        i += 8;
    }
    while i < n {
        if i % 8 == 0 {
            bm[i / 8] = 0;
        }
        let g = usize::from(ranks[i] > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        nr += g;
        i += 1;
    }
    nr
}

/// VSLI chain: insert each following vector at the given bit position.
macro_rules! sli {
    ($a:expr $(, $n:literal: $b:expr)*) => {{
        let x = $a;
        $(let x = vsliq_n_u8::<$n>(x, $b);)*
        x
    }};
}

/// The vertical pack block loop. `f` builds D bitplane columns from eight rows.
/// Lane count is specialized at the two sizes PivCo uses so LLVM sees the
/// fixed 128/512-byte input and output blocks instead of proving every affine
/// index anew.
#[attune(neon, import_intrinsics)]
fn vp_loop<const D: usize>(
    t: NeonToken,
    dst: &mut [u8],
    ranks: &[u8],
    n: usize,
    ln: usize,
    base: uint8x16_t,
    f: impl Fn([uint8x16_t; 8]) -> [uint8x16_t; D],
) {
    debug_assert_eq!(n % (8 * ln), 0);
    if ln == 64 {
        vp_loop_impl::<D, 64>(t, dst, ranks, base, &f);
    } else {
        debug_assert_eq!(ln, 16);
        vp_loop_impl::<D, 16>(t, dst, ranks, base, &f);
    }
}

#[attune(neon, import_intrinsics)]
fn vp_loop_impl<const D: usize, const LN: usize>(
    t: NeonToken,
    dst: &mut [u8],
    ranks: &[u8],
    base: uint8x16_t,
    f: impl Fn([uint8x16_t; 8]) -> [uint8x16_t; D],
) {
    for (block, dblock) in ranks.chunks_exact(8 * LN).zip(dst.chunks_exact_mut(D * LN)) {
        for g in (0..LN).step_by(16) {
            let v = core::array::from_fn(|s| vsubq_u8(ld16(t, block, g + s * LN), base));
            for (j, c) in f(v).into_iter().enumerate() {
                st16(t, dblock, g + j * LN, c);
            }
        }
    }
}

/// Packs vertical 512/128-value blocks for one flat depth.
#[attune(wrap, import_intrinsics)]
pub(crate) fn vert_pack_neon(
    t: NeonToken,
    dst: &mut [u8],
    ranks: &[u8],
    n: usize,
    ln: usize,
    d: u8,
    base: u8,
) {
    let b = vdupq_n_u8(base);
    match d {
        2 => vp_loop::<2>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 2: v[1], 4: v[2], 6: v[3]),
                sli!(v[4], 2: v[5], 4: v[6], 6: v[7]),
            ]
        }),
        3 => vp_loop::<3>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 3: v[1], 6: v[2]),
                sli!(vshrq_n_u8::<2>(v[2]), 1: v[3], 4: v[4], 7: v[5]),
                sli!(vshrq_n_u8::<1>(v[5]), 2: v[6], 5: v[7]),
            ]
        }),
        4 => vp_loop::<4>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 4: v[1]),
                sli!(v[2], 4: v[3]),
                sli!(v[4], 4: v[5]),
                sli!(v[6], 4: v[7]),
            ]
        }),
        5 => vp_loop::<5>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 5: v[1]),
                sli!(vshrq_n_u8::<3>(v[1]), 2: v[2], 7: v[3]),
                sli!(vshrq_n_u8::<1>(v[3]), 4: v[4]),
                sli!(vshrq_n_u8::<4>(v[4]), 1: v[5], 6: v[6]),
                sli!(vshrq_n_u8::<2>(v[6]), 3: v[7]),
            ]
        }),
        6 => vp_loop::<6>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 6: v[1]),
                sli!(vshrq_n_u8::<2>(v[1]), 4: v[2]),
                sli!(vshrq_n_u8::<4>(v[2]), 2: v[3]),
                sli!(v[4], 6: v[5]),
                sli!(vshrq_n_u8::<2>(v[5]), 4: v[6]),
                sli!(vshrq_n_u8::<4>(v[6]), 2: v[7]),
            ]
        }),
        _ => vp_loop::<7>(t, dst, ranks, n, ln, b, |v| {
            [
                sli!(v[0], 7: v[1]),
                sli!(vshrq_n_u8::<1>(v[1]), 6: v[2]),
                sli!(vshrq_n_u8::<2>(v[2]), 5: v[3]),
                sli!(vshrq_n_u8::<3>(v[3]), 4: v[4]),
                sli!(vshrq_n_u8::<4>(v[4]), 3: v[5]),
                sli!(vshrq_n_u8::<5>(v[5]), 2: v[6]),
                sli!(vshrq_n_u8::<6>(v[6]), 1: v[7]),
            ]
        }),
    }
}

/// Vector natural packing. Returns the number of input codes completed.
#[attune(neon, import_intrinsics)]
fn nat_pack_neon_kernel(t: NeonToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) -> usize {
    let n = ranks.len();
    let b = vdupq_n_u8(base);
    let mut left = n;
    let (mut si, mut di, mut dst_len) = (0usize, 0usize, dst.len());
    if d == 8 {
        while left >= 64 {
            for k in 0..4 {
                st16(
                    t,
                    dst,
                    di + 16 * k,
                    vsubq_u8(ld16(t, ranks, si + 16 * k), b),
                );
            }
            si += 64;
            di += 64;
            left -= 64;
        }
        while left >= 16 {
            st16(t, dst, di, vsubq_u8(ld16(t, ranks, si), b));
            si += 16;
            di += 16;
            left -= 16;
        }
        return n - left;
    }
    let tb = vld1q_u8(&NAT_PACK_TAB[usize::from(d)][0]);
    let s8 = vreinterpretq_s8_u8(vld1q_u8(&NAT_PACK_TAB[usize::from(d)][1]));
    let s16 = vreinterpretq_s16_u8(vld1q_u8(&NAT_PACK_TAB[usize::from(d)][2]));
    let s32 = vreinterpretq_s32_u8(vld1q_u8(&NAT_PACK_TAB[usize::from(d)][3]));
    let s64 = vreinterpretq_s64_u8(vld1q_u8(&NAT_PACK_TAB[usize::from(d)][4]));
    let w = 2 * usize::from(d);
    while left >= 16 && dst_len >= 16 {
        let v = vshlq_u8(vsubq_u8(ld16(t, ranks, si), b), s8);
        let v = vshlq_u16(vreinterpretq_u16_u8(v), s16);
        let v = vshlq_u32(vreinterpretq_u32_u16(v), s32);
        let v = vshlq_u64(vreinterpretq_u64_u32(v), s64);
        st16(t, dst, di, vqtbl1q_u8(vreinterpretq_u8_u64(v), tb));
        si += 16;
        di += w;
        dst_len -= w;
        left -= 16;
    }
    n - left
}

/// Scalar natural packing tail, identical to the portable encoder.
fn nat_pack_tail(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if d == 8 {
        for (o, &r) in dst.iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (i, g) in ranks.chunks(8).enumerate() {
        let mut w = 0u64;
        for (k, &r) in g.iter().enumerate() {
            w |= (u64::from(r.wrapping_sub(base)) & mask) << (k * du);
        }
        let o = &mut dst[i * du..];
        if o.len() >= 8 {
            o[..8].copy_from_slice(&w.to_le_bytes());
        } else {
            for (j, x) in o[..(g.len() * du).div_ceil(8)].iter_mut().enumerate() {
                *x = (w >> (8 * j)) as u8;
            }
        }
    }
}

/// Packs the codes of a flat region in PivCo's vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_neon(t: NeonToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 || !(2..=8).contains(&d) {
        nat_pack_tail(dst, ranks, d, base);
        return;
    }
    let du = usize::from(d);
    let (n512, n128) = vert_split(n, d);
    if n512 > 0 {
        vert_pack_neon(
            t,
            &mut dst[..n512 * du / 8],
            &ranks[..n512],
            n512,
            64,
            d,
            base,
        );
    }
    let mut si = n512;
    let mut di = n512 * du / 8;
    if n128 > 0 {
        vert_pack_neon(
            t,
            &mut dst[di..di + n128 * du / 8],
            &ranks[si..si + n128],
            n128,
            16,
            d,
            base,
        );
        si += n128;
        di += n128 * du / 8;
    }
    let rest = &ranks[si..];
    let mut done = 0usize;
    if rest.len() >= 16 {
        done = nat_pack_neon_kernel(t, &mut dst[di..], rest, d, base);
    }
    nat_pack_tail(&mut dst[di + done * du / 8..], &rest[done..], d, base);
}
