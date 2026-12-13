//! Multi-ISA safe SIMD block matching and SubGreen residual SAD kernels for
//! the Block2D (`KIND_BLOCK2D = 8`) encoder.
//!
//! Zero hash tables: searches a bounded causal window `(max_dx, max_dy)` for
//! both exact 64-pixel matches (`OP_COPY2D`) and minimum SubGreen residual SAD
//! candidates (`OP_COPY2D_RES`), with early-out on exact match and on partial
//! SAD >= current best. The SIMD token is summoned once per group and each
//! non-solid block enters the target-feature kernel once, hoisting destination
//! row loads (`d0..d7`) and exact-filter splats across all scanned rows. All
//! SIMD tiers (AVX2, NEON, WASM128) match the scalar reference bit-for-bit,
//! including tie-breaking order and `diff == 0x80`.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

pub(super) const BW: usize = 8;
pub(super) const BH: usize = 8;

/// Bounded causal search window around block `(bx, by)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block2dWindow {
    /// Max horizontal displacement `|dx|` for exact-match scan (`dx ∈ -max_dx..=max_dx`).
    pub max_dx: usize,
    /// Max vertical displacement `dy` for exact-match scan (`dy ∈ {0} ∪ 8..=max_dy`).
    pub max_dy: usize,
    /// Max horizontal displacement `|dx|` for residual-SAD scan (`<= max_dx`).
    pub max_sad_dx: usize,
    /// Max vertical displacement `dy` for residual-SAD scan (`<= max_dy`).
    pub max_sad_dy: usize,
}

impl Block2dWindow {
    /// Default balanced window (`±128 × 64` SIMD exact scan, `±16 × 16` SAD).
    pub(crate) const DEFAULT: Self = Self {
        max_dx: 128,
        max_dy: 64,
        max_sad_dx: 16,
        max_sad_dy: 16,
    };

    /// Fast window (`±32 × 16` SIMD exact scan, predictor-only SAD) for the
    /// instant/fast row-sampled tiers (`UltraFast` / `Light`).
    pub(crate) const FAST: Self = Self {
        max_dx: 32,
        max_dy: 16,
        max_sad_dx: 0,
        max_sad_dy: 0,
    };
}

/// Result of searching for a causal 8×8 copy or residual-copy match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockMatch {
    None,
    Exact(usize, usize),
    Near(usize, usize),
}

/// Pre-validated causal search bounds for one full 8×8 block, shared identically
/// across scalar, AVX2, NEON, and WASM128 implementations.
#[derive(Clone, Copy)]
struct SearchPlan<'a> {
    dst: &'a [[u32; 8]; 8],
    pixels: &'a [u32],
    width: usize,
    by: usize,
    lit_cost: u32,
    diff_r: usize,
    diff_c: usize,
    /// Same-row causal `[sx_min, sx_max]` for exact scan (`sy == by`).
    exact_left: Option<(usize, usize)>,
    /// Rows-above `(dy_max, sx_min, sx_max)` for exact scan (`dy ∈ 8..=dy_max`).
    exact_above: Option<(usize, usize, usize)>,
    /// Same-row causal `[sx_min, sx_max]` for residual SAD scan (`sy == by`).
    sad_left: Option<(usize, usize)>,
    /// Rows-above `(dy_max, sx_min, sx_max)` for residual SAD scan (`dy ∈ 8..=dy_max`).
    sad_above: Option<(usize, usize, usize)>,
}

/// Inputs describing one full 8×8 block search.
#[derive(Clone, Copy)]
pub(super) struct BlockSearchArgs<'a> {
    pub dst: &'a [[u32; 8]; 8],
    pub pixels: &'a [u32],
    pub width: usize,
    pub height: usize,
    pub bx: usize,
    pub by: usize,
    pub lit_cost: u32,
    pub diff_r: usize,
    pub diff_c: usize,
    pub window: Block2dWindow,
}

#[inline]
fn novel_sad_limit(best_sad: u32, lit_cost: u32, has_pred_near: bool) -> u32 {
    if lit_cost < 192 {
        return 0;
    }
    let mut win_sad = best_sad.min(lit_cost / 2);
    if has_pred_near {
        win_sad = win_sad.saturating_sub(96);
    }
    win_sad
}

// =============================================================================
// Scalar reference
// =============================================================================

/// Exact SubGreen wrapping-byte SAD of one 8-pixel row (scalar reference).
#[inline]
fn row8_sad_scalar(dst: &[u32; 8], src: &[u32; 8]) -> u32 {
    let mut sad = 0u32;
    for (&dp, &sp) in dst.iter().zip(src) {
        let [sr, sg, sb, _] = sp.to_le_bytes();
        let [dr, dg, db, _] = dp.to_le_bytes();
        let eg = dg.wrapping_sub(sg);
        let er = dr.wrapping_sub(sr).wrapping_sub(eg);
        let eb = db.wrapping_sub(sb).wrapping_sub(eg);
        sad += u32::from(eg.cast_signed().unsigned_abs())
            + u32::from(er.cast_signed().unsigned_abs())
            + u32::from(eb.cast_signed().unsigned_abs());
    }
    sad
}

/// Scalar bounded 8×8 SubGreen SAD. Returns `Some(sad)` iff `sad < limit`
/// (with `Some(0)` indicating a bit-exact 64-pixel match), else `None`.
fn block8_sad_bounded_scalar(
    dst: &[[u32; 8]; 8],
    pixels: &[u32],
    width: usize,
    sx: usize,
    sy: usize,
    limit: u32,
) -> Option<u32> {
    if limit == 0 {
        return None;
    }
    let mut sad = 0u32;
    for (r0, r1) in [(0usize, 4usize), (2, 6), (1, 5), (3, 7)] {
        let s0 = <&[u32; 8]>::try_from(&pixels[(sy + r0) * width + sx..][..8]).unwrap();
        let s1 = <&[u32; 8]>::try_from(&pixels[(sy + r1) * width + sx..][..8]).unwrap();
        sad += row8_sad_scalar(&dst[r0], s0) + row8_sad_scalar(&dst[r1], s1);
        if sad >= limit {
            return None;
        }
    }
    Some(sad)
}

#[inline]
fn block8_exact_eq_scalar(
    dst: &[[u32; 8]; 8],
    pixels: &[u32],
    width: usize,
    sx: usize,
    sy: usize,
) -> bool {
    for r in 0..8 {
        if pixels[(sy + r) * width + sx..][..8] != dst[r] {
            return false;
        }
    }
    true
}

fn scan_row_exact_scalar(
    plan: &SearchPlan<'_>,
    sy: usize,
    sx_min: usize,
    sx_max: usize,
) -> Option<usize> {
    let p00 = plan.dst[0][0];
    let pd = plan.dst[plan.diff_r][plan.diff_c];
    let p77 = plan.dst[7][7];
    let r0 = &plan.pixels[sy * plan.width..];
    let rd = &plan.pixels[(sy + plan.diff_r) * plan.width..];
    let r7 = &plan.pixels[(sy + 7) * plan.width..];
    (sx_min..=sx_max).find(|&sx| {
        rd[sx + plan.diff_c] == pd
            && r0[sx] == p00
            && r7[sx + 7] == p77
            && block8_exact_eq_scalar(plan.dst, plan.pixels, plan.width, sx, sy)
    })
}

fn scan_row_sad_scalar(
    plan: &SearchPlan<'_>,
    sy: usize,
    sx_min: usize,
    sx_max: usize,
    best_sad: &mut u32,
) -> Option<usize> {
    let mut best_sx = None;
    for sx in sx_min..=sx_max {
        if let Some(sad) =
            block8_sad_bounded_scalar(plan.dst, plan.pixels, plan.width, sx, sy, *best_sad)
        {
            *best_sad = sad;
            best_sx = Some(sx);
            if sad == 0 {
                return best_sx;
            }
        }
    }
    best_sx
}

fn search_block8_scalar(plan: &SearchPlan<'_>, preds: &[(usize, usize)]) -> BlockMatch {
    let mut best_sad = (plan.lit_cost * 7) / 10;
    let mut best_near: Option<(usize, usize)> = None;

    for &(sx, sy) in preds {
        if let Some(sad) =
            block8_sad_bounded_scalar(plan.dst, plan.pixels, plan.width, sx, sy, best_sad.max(1))
        {
            if sad == 0 {
                return BlockMatch::Exact(sx, sy);
            }
            if sad < best_sad {
                best_sad = sad;
                best_near = Some((sx, sy));
            }
        }
    }

    if let Some((sx_min, sx_max)) = plan.exact_left
        && let Some(sx) = scan_row_exact_scalar(plan, plan.by, sx_min, sx_max)
    {
        return BlockMatch::Exact(sx, plan.by);
    }
    if let Some((dy_max, sx_min, sx_max)) = plan.exact_above {
        for dy in BH..=dy_max {
            let sy = plan.by - dy;
            if let Some(sx) = scan_row_exact_scalar(plan, sy, sx_min, sx_max) {
                return BlockMatch::Exact(sx, sy);
            }
        }
    }

    let mut win_sad = novel_sad_limit(best_sad, plan.lit_cost, best_near.is_some());
    if win_sad > 0 {
        if let Some((sx_min, sx_max)) = plan.sad_left
            && let Some(sx) = scan_row_sad_scalar(plan, plan.by, sx_min, sx_max, &mut win_sad)
        {
            if win_sad == 0 {
                return BlockMatch::Exact(sx, plan.by);
            }
            best_near = Some((sx, plan.by));
        }
        if let Some((dy_max, sx_min, sx_max)) = plan.sad_above
            && win_sad > 0
        {
            for dy in BH..=dy_max {
                let sy = plan.by - dy;
                if let Some(sx) = scan_row_sad_scalar(plan, sy, sx_min, sx_max, &mut win_sad) {
                    if win_sad == 0 {
                        return BlockMatch::Exact(sx, sy);
                    }
                    best_near = Some((sx, sy));
                }
            }
        }
    }

    match best_near {
        Some((sx, sy)) => BlockMatch::Near(sx, sy),
        None => BlockMatch::None,
    }
}

// =============================================================================
// x86-64 AVX2
// =============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    const SHUF_G_BYTES: [u8; 32] = [
        1, 0x80, 1, 0x80, 5, 0x80, 5, 0x80, 9, 0x80, 9, 0x80, 13, 0x80, 13, 0x80, // lane 0
        1, 0x80, 1, 0x80, 5, 0x80, 5, 0x80, 9, 0x80, 9, 0x80, 13, 0x80, 13, 0x80, // lane 1
    ];

    #[attune(wrap, import_intrinsics)]
    fn row8_sad_v3(
        _t: X64V3Token,
        dst: __m256i,
        src: __m256i,
        shuf_g: __m256i,
        zero: __m256i,
    ) -> __m256i {
        let diff = _mm256_sub_epi8(dst, src);
        let g = _mm256_shuffle_epi8(diff, shuf_g);
        let sg = _mm256_sub_epi8(diff, g);
        _mm256_sad_epu8(_mm256_abs_epi8(sg), zero)
    }

    #[attune(wrap, import_intrinsics)]
    fn hsum64x4_v3(_t: X64V3Token, acc: __m256i) -> u32 {
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s2 = _mm_add_epi64(lo, hi);
        let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
        _mm_cvtsi128_si32(s1) as u32
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_exact_eq_v3(
        _t: X64V3Token,
        d: &[__m256i; 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
    ) -> bool {
        let mut diff = _mm256_setzero_si256();
        for (r, &dr) in d.iter().enumerate() {
            let s = _mm256_loadu_si256(
                <&[u32; 8]>::try_from(&pixels[(sy + r) * width + sx..][..8]).unwrap(),
            );
            diff = _mm256_or_si256(diff, _mm256_xor_si256(dr, s));
        }
        _mm256_testz_si256(diff, diff) != 0
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_sad_regs_v3(
        t: X64V3Token,
        d: &[__m256i; 8],
        pixels: &[u32],
        width: usize,
        pos: (usize, usize),
        limit: u32,
        consts: (__m256i, __m256i),
    ) -> Option<u32> {
        if limit == 0 {
            return None;
        }
        let (sx, sy) = pos;
        let (shuf_g, zero) = consts;
        let mut acc = zero;
        for (r0, r1) in [(0usize, 4usize), (2, 6), (1, 5), (3, 7)] {
            let s0 = _mm256_loadu_si256(
                <&[u32; 8]>::try_from(&pixels[(sy + r0) * width + sx..][..8]).unwrap(),
            );
            let s1 = _mm256_loadu_si256(
                <&[u32; 8]>::try_from(&pixels[(sy + r1) * width + sx..][..8]).unwrap(),
            );
            acc = _mm256_add_epi64(acc, row8_sad_v3(t, d[r0], s0, shuf_g, zero));
            acc = _mm256_add_epi64(acc, row8_sad_v3(t, d[r1], s1, shuf_g, zero));
            if hsum64x4_v3(t, acc) >= limit {
                return None;
            }
        }
        Some(hsum64x4_v3(t, acc))
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_exact_v3(
        t: X64V3Token,
        plan: &SearchPlan<'_>,
        d: &[__m256i; 8],
        sy: usize,
        sx_range: (usize, usize),
        splats: (__m256i, __m256i),
    ) -> Option<usize> {
        let (sx_min, sx_max) = sx_range;
        let (v00, vd) = splats;
        let p00 = plan.dst[0][0];
        let pd = plan.dst[plan.diff_r][plan.diff_c];
        let p77 = plan.dst[7][7];
        let r0 = &plan.pixels[sy * plan.width..];
        let rd = &plan.pixels[(sy + plan.diff_r) * plan.width..];
        let r7 = &plan.pixels[(sy + 7) * plan.width..];
        let sx_end = sx_max + 1;
        let mut sx = sx_min;
        while sx + 8 <= sx_end {
            let ad = _mm256_loadu_si256(
                <&[u32; 8]>::try_from(&rd[sx + plan.diff_c..sx + plan.diff_c + 8]).unwrap(),
            );
            let a0 = _mm256_loadu_si256(<&[u32; 8]>::try_from(&r0[sx..sx + 8]).unwrap());
            let eq = _mm256_and_si256(_mm256_cmpeq_epi32(ad, vd), _mm256_cmpeq_epi32(a0, v00));
            let mut mask = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = sx + bit;
                if r7[cand + 7] == p77
                    && block8_exact_eq_v3(t, d, plan.pixels, plan.width, cand, sy)
                {
                    return Some(cand);
                }
                mask &= mask - 1;
            }
            sx += 8;
        }
        while sx <= sx_max {
            if rd[sx + plan.diff_c] == pd
                && r0[sx] == p00
                && r7[sx + 7] == p77
                && block8_exact_eq_v3(t, d, plan.pixels, plan.width, sx, sy)
            {
                return Some(sx);
            }
            sx += 1;
        }
        None
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_sad_v3(
        t: X64V3Token,
        plan: &SearchPlan<'_>,
        d: &[__m256i; 8],
        sy: usize,
        sx_range: (usize, usize),
        best_sad: &mut u32,
        consts: (__m256i, __m256i),
    ) -> Option<usize> {
        let mut limit = *best_sad;
        if limit == 0 {
            return None;
        }
        let (sx_min, sx_max) = sx_range;
        let (shuf_g, zero) = consts;
        let w = plan.width;
        let row0 = &plan.pixels[sy * w..];
        let row1 = &plan.pixels[(sy + 1) * w..];
        let row2 = &plan.pixels[(sy + 2) * w..];
        let row3 = &plan.pixels[(sy + 3) * w..];
        let row4 = &plan.pixels[(sy + 4) * w..];
        let row5 = &plan.pixels[(sy + 5) * w..];
        let row6 = &plan.pixels[(sy + 6) * w..];
        let row7 = &plan.pixels[(sy + 7) * w..];
        let mut best_sx = None;

        for sx in sx_min..=sx_max {
            let mut acc = _mm256_add_epi64(
                row8_sad_v3(
                    t,
                    d[0],
                    _mm256_loadu_si256(<&[u32; 8]>::try_from(&row0[sx..sx + 8]).unwrap()),
                    shuf_g,
                    zero,
                ),
                row8_sad_v3(
                    t,
                    d[4],
                    _mm256_loadu_si256(<&[u32; 8]>::try_from(&row4[sx..sx + 8]).unwrap()),
                    shuf_g,
                    zero,
                ),
            );
            if hsum64x4_v3(t, acc) >= limit {
                continue;
            }
            acc = _mm256_add_epi64(
                acc,
                _mm256_add_epi64(
                    row8_sad_v3(
                        t,
                        d[2],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row2[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                    row8_sad_v3(
                        t,
                        d[6],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row6[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                ),
            );
            if hsum64x4_v3(t, acc) >= limit {
                continue;
            }
            acc = _mm256_add_epi64(
                acc,
                _mm256_add_epi64(
                    row8_sad_v3(
                        t,
                        d[1],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row1[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                    row8_sad_v3(
                        t,
                        d[5],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row5[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                ),
            );
            if hsum64x4_v3(t, acc) >= limit {
                continue;
            }
            acc = _mm256_add_epi64(
                acc,
                _mm256_add_epi64(
                    row8_sad_v3(
                        t,
                        d[3],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row3[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                    row8_sad_v3(
                        t,
                        d[7],
                        _mm256_loadu_si256(<&[u32; 8]>::try_from(&row7[sx..sx + 8]).unwrap()),
                        shuf_g,
                        zero,
                    ),
                ),
            );
            let total = hsum64x4_v3(t, acc);
            if total < limit {
                limit = total;
                *best_sad = total;
                best_sx = Some(sx);
                if total == 0 {
                    return best_sx;
                }
            }
        }
        best_sx
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn search_block8_v3(
        t: X64V3Token,
        plan: &SearchPlan<'_>,
        preds: &[(usize, usize)],
    ) -> BlockMatch {
        let zero = _mm256_setzero_si256();
        let shuf_g = _mm256_loadu_si256(&SHUF_G_BYTES);
        let d: [__m256i; 8] = [
            _mm256_loadu_si256(&plan.dst[0]),
            _mm256_loadu_si256(&plan.dst[1]),
            _mm256_loadu_si256(&plan.dst[2]),
            _mm256_loadu_si256(&plan.dst[3]),
            _mm256_loadu_si256(&plan.dst[4]),
            _mm256_loadu_si256(&plan.dst[5]),
            _mm256_loadu_si256(&plan.dst[6]),
            _mm256_loadu_si256(&plan.dst[7]),
        ];

        let mut best_sad = (plan.lit_cost * 7) / 10;
        let mut best_near: Option<(usize, usize)> = None;

        for &(sx, sy) in preds {
            if let Some(sad) = block8_sad_regs_v3(
                t,
                &d,
                plan.pixels,
                plan.width,
                (sx, sy),
                best_sad.max(1),
                (shuf_g, zero),
            ) {
                if sad == 0 {
                    return BlockMatch::Exact(sx, sy);
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_near = Some((sx, sy));
                }
            }
        }

        if plan.exact_left.is_some() || plan.exact_above.is_some() {
            let splats = (
                _mm256_set1_epi32(plan.dst[0][0] as i32),
                _mm256_set1_epi32(plan.dst[plan.diff_r][plan.diff_c] as i32),
            );
            if let Some(sx_range) = plan.exact_left
                && let Some(sx) = scan_row_exact_v3(t, plan, &d, plan.by, sx_range, splats)
            {
                return BlockMatch::Exact(sx, plan.by);
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.exact_above {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) = scan_row_exact_v3(t, plan, &d, sy, (sx_min, sx_max), splats) {
                        return BlockMatch::Exact(sx, sy);
                    }
                }
            }
        }

        let mut win_sad = novel_sad_limit(best_sad, plan.lit_cost, best_near.is_some());
        if win_sad > 0 {
            if let Some(sx_range) = plan.sad_left
                && let Some(sx) =
                    scan_row_sad_v3(t, plan, &d, plan.by, sx_range, &mut win_sad, (shuf_g, zero))
            {
                if win_sad == 0 {
                    return BlockMatch::Exact(sx, plan.by);
                }
                best_near = Some((sx, plan.by));
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.sad_above
                && win_sad > 0
            {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) = scan_row_sad_v3(
                        t,
                        plan,
                        &d,
                        sy,
                        (sx_min, sx_max),
                        &mut win_sad,
                        (shuf_g, zero),
                    ) {
                        if win_sad == 0 {
                            return BlockMatch::Exact(sx, sy);
                        }
                        best_near = Some((sx, sy));
                    }
                }
            }
        }

        match best_near {
            Some((sx, sy)) => BlockMatch::Near(sx, sy),
            None => BlockMatch::None,
        }
    }

    #[cfg(test)]
    #[attune(wrap, import_intrinsics)]
    pub(super) fn block8_sad_bounded_v3(
        t: X64V3Token,
        dst: &[[u32; 8]; 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
        limit: u32,
    ) -> Option<u32> {
        let zero = _mm256_setzero_si256();
        let shuf_g = _mm256_loadu_si256(&SHUF_G_BYTES);
        let d: [__m256i; 8] = [
            _mm256_loadu_si256(&dst[0]),
            _mm256_loadu_si256(&dst[1]),
            _mm256_loadu_si256(&dst[2]),
            _mm256_loadu_si256(&dst[3]),
            _mm256_loadu_si256(&dst[4]),
            _mm256_loadu_si256(&dst[5]),
            _mm256_loadu_si256(&dst[6]),
            _mm256_loadu_si256(&dst[7]),
        ];
        block8_sad_regs_v3(t, &d, pixels, width, (sx, sy), limit, (shuf_g, zero))
    }
}

// =============================================================================
// AArch64 NEON
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::*;

    const SHUF_G_16: [u8; 16] = [
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ];

    #[attune(wrap, import_intrinsics)]
    fn load_row8_neon(_t: NeonToken, row: &[u32; 8]) -> (uint8x16_t, uint8x16_t) {
        let a = vreinterpretq_u8_u32(vld1q_u32(<&[u32; 4]>::try_from(&row[0..4]).unwrap()));
        let b = vreinterpretq_u8_u32(vld1q_u32(<&[u32; 4]>::try_from(&row[4..8]).unwrap()));
        (a, b)
    }

    #[attune(wrap, import_intrinsics)]
    fn half_sad_neon(
        _t: NeonToken,
        dst: uint8x16_t,
        src: uint8x16_t,
        shuf_g: uint8x16_t,
        acc: uint16x8_t,
    ) -> uint16x8_t {
        let diff = vsubq_u8(dst, src);
        let g = vqtbl1q_u8(diff, shuf_g);
        let sg = vreinterpretq_s8_u8(vsubq_u8(diff, g));
        let adiff = vreinterpretq_u8_s8(vabsq_s8(sg));
        vpadalq_u8(acc, adiff)
    }

    #[attune(wrap, import_intrinsics)]
    fn row8_sad_acc_neon(
        t: NeonToken,
        dst: (uint8x16_t, uint8x16_t),
        src: &[u32; 8],
        shuf_g: uint8x16_t,
        acc: uint16x8_t,
    ) -> uint16x8_t {
        let (s0, s1) = load_row8_neon(t, src);
        let acc = half_sad_neon(t, dst.0, s0, shuf_g, acc);
        half_sad_neon(t, dst.1, s1, shuf_g, acc)
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_exact_eq_neon(
        _t: NeonToken,
        d: &[(uint8x16_t, uint8x16_t); 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
    ) -> bool {
        let mut diff = vdupq_n_u32(0);
        for (r, &(a0, a1)) in d.iter().enumerate() {
            let s = &pixels[(sy + r) * width + sx..][..8];
            let b0 = vld1q_u32(<&[u32; 4]>::try_from(&s[0..4]).unwrap());
            let b1 = vld1q_u32(<&[u32; 4]>::try_from(&s[4..8]).unwrap());
            diff = vorrq_u32(diff, veorq_u32(vreinterpretq_u32_u8(a0), b0));
            diff = vorrq_u32(diff, veorq_u32(vreinterpretq_u32_u8(a1), b1));
        }
        vmaxvq_u32(diff) == 0
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_sad_regs_neon(
        t: NeonToken,
        d: &[(uint8x16_t, uint8x16_t); 8],
        pixels: &[u32],
        width: usize,
        pos: (usize, usize),
        limit: u32,
        consts: (uint8x16_t, uint16x8_t),
    ) -> Option<u32> {
        if limit == 0 {
            return None;
        }
        let (sx, sy) = pos;
        let (shuf_g, zero16) = consts;
        let mut acc = zero16;
        for (r0, r1) in [(0usize, 4usize), (2, 6), (1, 5), (3, 7)] {
            let s0 = <&[u32; 8]>::try_from(&pixels[(sy + r0) * width + sx..][..8]).unwrap();
            let s1 = <&[u32; 8]>::try_from(&pixels[(sy + r1) * width + sx..][..8]).unwrap();
            acc = row8_sad_acc_neon(t, d[r0], s0, shuf_g, acc);
            acc = row8_sad_acc_neon(t, d[r1], s1, shuf_g, acc);
            if vaddlvq_u16(acc) >= limit {
                return None;
            }
        }
        Some(vaddlvq_u16(acc))
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_exact_neon(
        t: NeonToken,
        plan: &SearchPlan<'_>,
        d: &[(uint8x16_t, uint8x16_t); 8],
        sy: usize,
        sx_range: (usize, usize),
        splats: (uint32x4_t, uint32x4_t),
    ) -> Option<usize> {
        let (sx_min, sx_max) = sx_range;
        let (v00, vd) = splats;
        let p00 = plan.dst[0][0];
        let pd = plan.dst[plan.diff_r][plan.diff_c];
        let p77 = plan.dst[7][7];
        let r0 = &plan.pixels[sy * plan.width..];
        let rd = &plan.pixels[(sy + plan.diff_r) * plan.width..];
        let r7 = &plan.pixels[(sy + 7) * plan.width..];
        let sx_end = sx_max + 1;
        let mut sx = sx_min;
        while sx + 4 <= sx_end {
            let ad = vld1q_u32(
                <&[u32; 4]>::try_from(&rd[sx + plan.diff_c..sx + plan.diff_c + 4]).unwrap(),
            );
            let a0 = vld1q_u32(<&[u32; 4]>::try_from(&r0[sx..sx + 4]).unwrap());
            let eq = vandq_u32(vceqq_u32(ad, vd), vceqq_u32(a0, v00));
            if vmaxvq_u32(eq) != 0 {
                let mut lanes = [0u32; 4];
                vst1q_u32(&mut lanes, eq);
                for (lane, &m) in lanes.iter().enumerate() {
                    if m != 0 {
                        let cand = sx + lane;
                        if r7[cand + 7] == p77
                            && block8_exact_eq_neon(t, d, plan.pixels, plan.width, cand, sy)
                        {
                            return Some(cand);
                        }
                    }
                }
            }
            sx += 4;
        }
        while sx <= sx_max {
            if rd[sx + plan.diff_c] == pd
                && r0[sx] == p00
                && r7[sx + 7] == p77
                && block8_exact_eq_neon(t, d, plan.pixels, plan.width, sx, sy)
            {
                return Some(sx);
            }
            sx += 1;
        }
        None
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_sad_neon(
        t: NeonToken,
        plan: &SearchPlan<'_>,
        d: &[(uint8x16_t, uint8x16_t); 8],
        sy: usize,
        sx_range: (usize, usize),
        best_sad: &mut u32,
        consts: (uint8x16_t, uint16x8_t),
    ) -> Option<usize> {
        let mut limit = *best_sad;
        if limit == 0 {
            return None;
        }
        let (sx_min, sx_max) = sx_range;
        let (shuf_g, zero16) = consts;
        let w = plan.width;
        let row0 = &plan.pixels[sy * w..];
        let row1 = &plan.pixels[(sy + 1) * w..];
        let row2 = &plan.pixels[(sy + 2) * w..];
        let row3 = &plan.pixels[(sy + 3) * w..];
        let row4 = &plan.pixels[(sy + 4) * w..];
        let row5 = &plan.pixels[(sy + 5) * w..];
        let row6 = &plan.pixels[(sy + 6) * w..];
        let row7 = &plan.pixels[(sy + 7) * w..];
        let mut best_sx = None;

        for sx in sx_min..=sx_max {
            let mut acc = row8_sad_acc_neon(
                t,
                d[0],
                <&[u32; 8]>::try_from(&row0[sx..sx + 8]).unwrap(),
                shuf_g,
                zero16,
            );
            acc = row8_sad_acc_neon(
                t,
                d[4],
                <&[u32; 8]>::try_from(&row4[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            if vaddlvq_u16(acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_neon(
                t,
                d[2],
                <&[u32; 8]>::try_from(&row2[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            acc = row8_sad_acc_neon(
                t,
                d[6],
                <&[u32; 8]>::try_from(&row6[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            if vaddlvq_u16(acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_neon(
                t,
                d[1],
                <&[u32; 8]>::try_from(&row1[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            acc = row8_sad_acc_neon(
                t,
                d[5],
                <&[u32; 8]>::try_from(&row5[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            if vaddlvq_u16(acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_neon(
                t,
                d[3],
                <&[u32; 8]>::try_from(&row3[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            acc = row8_sad_acc_neon(
                t,
                d[7],
                <&[u32; 8]>::try_from(&row7[sx..sx + 8]).unwrap(),
                shuf_g,
                acc,
            );
            let total = vaddlvq_u16(acc);
            if total < limit {
                limit = total;
                *best_sad = total;
                best_sx = Some(sx);
                if total == 0 {
                    return best_sx;
                }
            }
        }
        best_sx
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn search_block8_neon(
        t: NeonToken,
        plan: &SearchPlan<'_>,
        preds: &[(usize, usize)],
    ) -> BlockMatch {
        let shuf_g = vld1q_u8(&SHUF_G_16);
        let zero16 = vdupq_n_u16(0);
        let d: [(uint8x16_t, uint8x16_t); 8] = [
            load_row8_neon(t, &plan.dst[0]),
            load_row8_neon(t, &plan.dst[1]),
            load_row8_neon(t, &plan.dst[2]),
            load_row8_neon(t, &plan.dst[3]),
            load_row8_neon(t, &plan.dst[4]),
            load_row8_neon(t, &plan.dst[5]),
            load_row8_neon(t, &plan.dst[6]),
            load_row8_neon(t, &plan.dst[7]),
        ];

        let mut best_sad = (plan.lit_cost * 7) / 10;
        let mut best_near: Option<(usize, usize)> = None;

        for &(sx, sy) in preds {
            if let Some(sad) = block8_sad_regs_neon(
                t,
                &d,
                plan.pixels,
                plan.width,
                (sx, sy),
                best_sad.max(1),
                (shuf_g, zero16),
            ) {
                if sad == 0 {
                    return BlockMatch::Exact(sx, sy);
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_near = Some((sx, sy));
                }
            }
        }

        if plan.exact_left.is_some() || plan.exact_above.is_some() {
            let splats = (
                vdupq_n_u32(plan.dst[0][0]),
                vdupq_n_u32(plan.dst[plan.diff_r][plan.diff_c]),
            );
            if let Some(sx_range) = plan.exact_left
                && let Some(sx) = scan_row_exact_neon(t, plan, &d, plan.by, sx_range, splats)
            {
                return BlockMatch::Exact(sx, plan.by);
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.exact_above {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) = scan_row_exact_neon(t, plan, &d, sy, (sx_min, sx_max), splats)
                    {
                        return BlockMatch::Exact(sx, sy);
                    }
                }
            }
        }

        let mut win_sad = novel_sad_limit(best_sad, plan.lit_cost, best_near.is_some());
        if win_sad > 0 {
            if let Some(sx_range) = plan.sad_left
                && let Some(sx) = scan_row_sad_neon(
                    t,
                    plan,
                    &d,
                    plan.by,
                    sx_range,
                    &mut win_sad,
                    (shuf_g, zero16),
                )
            {
                if win_sad == 0 {
                    return BlockMatch::Exact(sx, plan.by);
                }
                best_near = Some((sx, plan.by));
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.sad_above
                && win_sad > 0
            {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) = scan_row_sad_neon(
                        t,
                        plan,
                        &d,
                        sy,
                        (sx_min, sx_max),
                        &mut win_sad,
                        (shuf_g, zero16),
                    ) {
                        if win_sad == 0 {
                            return BlockMatch::Exact(sx, sy);
                        }
                        best_near = Some((sx, sy));
                    }
                }
            }
        }

        match best_near {
            Some((sx, sy)) => BlockMatch::Near(sx, sy),
            None => BlockMatch::None,
        }
    }

    #[cfg(test)]
    #[attune(wrap, import_intrinsics)]
    pub(super) fn block8_sad_bounded_neon(
        t: NeonToken,
        dst: &[[u32; 8]; 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
        limit: u32,
    ) -> Option<u32> {
        let shuf_g = vld1q_u8(&SHUF_G_16);
        let zero16 = vdupq_n_u16(0);
        let d: [(uint8x16_t, uint8x16_t); 8] = [
            load_row8_neon(t, &dst[0]),
            load_row8_neon(t, &dst[1]),
            load_row8_neon(t, &dst[2]),
            load_row8_neon(t, &dst[3]),
            load_row8_neon(t, &dst[4]),
            load_row8_neon(t, &dst[5]),
            load_row8_neon(t, &dst[6]),
            load_row8_neon(t, &dst[7]),
        ];
        block8_sad_regs_neon(t, &d, pixels, width, (sx, sy), limit, (shuf_g, zero16))
    }
}

// =============================================================================
// WASM simd128
// =============================================================================

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn load_row8_wasm(_t: Wasm128Token, row: &[u32; 8]) -> (v128, v128) {
        (
            v128_load(<&[u32; 4]>::try_from(&row[0..4]).unwrap()),
            v128_load(<&[u32; 4]>::try_from(&row[4..8]).unwrap()),
        )
    }

    #[attune(wrap, import_intrinsics)]
    fn half_sad_wasm(_t: Wasm128Token, dst: v128, src: v128, zero: v128) -> v128 {
        let diff = i8x16_sub(dst, src);
        let g =
            i8x16_shuffle::<1, 16, 1, 16, 5, 16, 5, 16, 9, 16, 9, 16, 13, 16, 13, 16>(diff, zero);
        let adiff = i8x16_abs(i8x16_sub(diff, g));
        i16x8_extadd_pairwise_u8x16(adiff)
    }

    #[attune(wrap, import_intrinsics)]
    fn hsum16x8_wasm(_t: Wasm128Token, acc: v128) -> u32 {
        let s32 = i32x4_extadd_pairwise_u16x8(acc);
        let s2 = i32x4_add(s32, i32x4_shuffle::<2, 3, 0, 1>(s32, s32));
        let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
        u32x4_extract_lane::<0>(s1)
    }

    #[attune(wrap, import_intrinsics)]
    fn row8_sad_acc_wasm(
        t: Wasm128Token,
        dst: (v128, v128),
        src: &[u32; 8],
        zero: v128,
        acc: v128,
    ) -> v128 {
        let (s0, s1) = load_row8_wasm(t, src);
        let a = i16x8_add(acc, half_sad_wasm(t, dst.0, s0, zero));
        i16x8_add(a, half_sad_wasm(t, dst.1, s1, zero))
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_exact_eq_wasm(
        _t: Wasm128Token,
        d: &[(v128, v128); 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
    ) -> bool {
        let mut diff = u32x4_splat(0);
        for (r, &(a0, a1)) in d.iter().enumerate() {
            let s = &pixels[(sy + r) * width + sx..][..8];
            let b0 = v128_load(<&[u32; 4]>::try_from(&s[0..4]).unwrap());
            let b1 = v128_load(<&[u32; 4]>::try_from(&s[4..8]).unwrap());
            diff = v128_or(diff, v128_xor(a0, b0));
            diff = v128_or(diff, v128_xor(a1, b1));
        }
        !v128_any_true(diff)
    }

    #[attune(wrap, import_intrinsics)]
    fn block8_sad_regs_wasm(
        t: Wasm128Token,
        d: &[(v128, v128); 8],
        pixels: &[u32],
        width: usize,
        pos: (usize, usize),
        limit: u32,
        zero: v128,
    ) -> Option<u32> {
        if limit == 0 {
            return None;
        }
        let (sx, sy) = pos;
        let mut acc = zero;
        for (r0, r1) in [(0usize, 4usize), (2, 6), (1, 5), (3, 7)] {
            let s0 = <&[u32; 8]>::try_from(&pixels[(sy + r0) * width + sx..][..8]).unwrap();
            let s1 = <&[u32; 8]>::try_from(&pixels[(sy + r1) * width + sx..][..8]).unwrap();
            acc = row8_sad_acc_wasm(t, d[r0], s0, zero, acc);
            acc = row8_sad_acc_wasm(t, d[r1], s1, zero, acc);
            if hsum16x8_wasm(t, acc) >= limit {
                return None;
            }
        }
        Some(hsum16x8_wasm(t, acc))
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_exact_wasm(
        t: Wasm128Token,
        plan: &SearchPlan<'_>,
        d: &[(v128, v128); 8],
        sy: usize,
        sx_range: (usize, usize),
        splats: (v128, v128),
    ) -> Option<usize> {
        let (sx_min, sx_max) = sx_range;
        let (v00, vd) = splats;
        let p00 = plan.dst[0][0];
        let pd = plan.dst[plan.diff_r][plan.diff_c];
        let p77 = plan.dst[7][7];
        let r0 = &plan.pixels[sy * plan.width..];
        let rd = &plan.pixels[(sy + plan.diff_r) * plan.width..];
        let r7 = &plan.pixels[(sy + 7) * plan.width..];
        let sx_end = sx_max + 1;
        let mut sx = sx_min;
        while sx + 4 <= sx_end {
            let ad = v128_load(
                <&[u32; 4]>::try_from(&rd[sx + plan.diff_c..sx + plan.diff_c + 4]).unwrap(),
            );
            let a0 = v128_load(<&[u32; 4]>::try_from(&r0[sx..sx + 4]).unwrap());
            let eq = v128_and(u32x4_eq(ad, vd), u32x4_eq(a0, v00));
            let mut mask = u32x4_bitmask(eq) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = sx + bit;
                if r7[cand + 7] == p77
                    && block8_exact_eq_wasm(t, d, plan.pixels, plan.width, cand, sy)
                {
                    return Some(cand);
                }
                mask &= mask - 1;
            }
            sx += 4;
        }
        while sx <= sx_max {
            if rd[sx + plan.diff_c] == pd
                && r0[sx] == p00
                && r7[sx + 7] == p77
                && block8_exact_eq_wasm(t, d, plan.pixels, plan.width, sx, sy)
            {
                return Some(sx);
            }
            sx += 1;
        }
        None
    }

    #[attune(wrap, import_intrinsics)]
    fn scan_row_sad_wasm(
        t: Wasm128Token,
        plan: &SearchPlan<'_>,
        d: &[(v128, v128); 8],
        sy: usize,
        sx_range: (usize, usize),
        best_sad: &mut u32,
        zero: v128,
    ) -> Option<usize> {
        let mut limit = *best_sad;
        if limit == 0 {
            return None;
        }
        let (sx_min, sx_max) = sx_range;
        let w = plan.width;
        let row0 = &plan.pixels[sy * w..];
        let row1 = &plan.pixels[(sy + 1) * w..];
        let row2 = &plan.pixels[(sy + 2) * w..];
        let row3 = &plan.pixels[(sy + 3) * w..];
        let row4 = &plan.pixels[(sy + 4) * w..];
        let row5 = &plan.pixels[(sy + 5) * w..];
        let row6 = &plan.pixels[(sy + 6) * w..];
        let row7 = &plan.pixels[(sy + 7) * w..];
        let mut best_sx = None;

        for sx in sx_min..=sx_max {
            let mut acc = row8_sad_acc_wasm(
                t,
                d[0],
                <&[u32; 8]>::try_from(&row0[sx..sx + 8]).unwrap(),
                zero,
                zero,
            );
            acc = row8_sad_acc_wasm(
                t,
                d[4],
                <&[u32; 8]>::try_from(&row4[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            if hsum16x8_wasm(t, acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_wasm(
                t,
                d[2],
                <&[u32; 8]>::try_from(&row2[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            acc = row8_sad_acc_wasm(
                t,
                d[6],
                <&[u32; 8]>::try_from(&row6[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            if hsum16x8_wasm(t, acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_wasm(
                t,
                d[1],
                <&[u32; 8]>::try_from(&row1[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            acc = row8_sad_acc_wasm(
                t,
                d[5],
                <&[u32; 8]>::try_from(&row5[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            if hsum16x8_wasm(t, acc) >= limit {
                continue;
            }
            acc = row8_sad_acc_wasm(
                t,
                d[3],
                <&[u32; 8]>::try_from(&row3[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            acc = row8_sad_acc_wasm(
                t,
                d[7],
                <&[u32; 8]>::try_from(&row7[sx..sx + 8]).unwrap(),
                zero,
                acc,
            );
            let total = hsum16x8_wasm(t, acc);
            if total < limit {
                limit = total;
                *best_sad = total;
                best_sx = Some(sx);
                if total == 0 {
                    return best_sx;
                }
            }
        }
        best_sx
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn search_block8_wasm(
        t: Wasm128Token,
        plan: &SearchPlan<'_>,
        preds: &[(usize, usize)],
    ) -> BlockMatch {
        let zero = u32x4_splat(0);
        let d: [(v128, v128); 8] = [
            load_row8_wasm(t, &plan.dst[0]),
            load_row8_wasm(t, &plan.dst[1]),
            load_row8_wasm(t, &plan.dst[2]),
            load_row8_wasm(t, &plan.dst[3]),
            load_row8_wasm(t, &plan.dst[4]),
            load_row8_wasm(t, &plan.dst[5]),
            load_row8_wasm(t, &plan.dst[6]),
            load_row8_wasm(t, &plan.dst[7]),
        ];

        let mut best_sad = (plan.lit_cost * 7) / 10;
        let mut best_near: Option<(usize, usize)> = None;

        for &(sx, sy) in preds {
            if let Some(sad) = block8_sad_regs_wasm(
                t,
                &d,
                plan.pixels,
                plan.width,
                (sx, sy),
                best_sad.max(1),
                zero,
            ) {
                if sad == 0 {
                    return BlockMatch::Exact(sx, sy);
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_near = Some((sx, sy));
                }
            }
        }

        if plan.exact_left.is_some() || plan.exact_above.is_some() {
            let splats = (
                u32x4_splat(plan.dst[0][0]),
                u32x4_splat(plan.dst[plan.diff_r][plan.diff_c]),
            );
            if let Some(sx_range) = plan.exact_left
                && let Some(sx) = scan_row_exact_wasm(t, plan, &d, plan.by, sx_range, splats)
            {
                return BlockMatch::Exact(sx, plan.by);
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.exact_above {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) = scan_row_exact_wasm(t, plan, &d, sy, (sx_min, sx_max), splats)
                    {
                        return BlockMatch::Exact(sx, sy);
                    }
                }
            }
        }

        let mut win_sad = novel_sad_limit(best_sad, plan.lit_cost, best_near.is_some());
        if win_sad > 0 {
            if let Some(sx_range) = plan.sad_left
                && let Some(sx) =
                    scan_row_sad_wasm(t, plan, &d, plan.by, sx_range, &mut win_sad, zero)
            {
                if win_sad == 0 {
                    return BlockMatch::Exact(sx, plan.by);
                }
                best_near = Some((sx, plan.by));
            }
            if let Some((dy_max, sx_min, sx_max)) = plan.sad_above
                && win_sad > 0
            {
                for dy in BH..=dy_max {
                    let sy = plan.by - dy;
                    if let Some(sx) =
                        scan_row_sad_wasm(t, plan, &d, sy, (sx_min, sx_max), &mut win_sad, zero)
                    {
                        if win_sad == 0 {
                            return BlockMatch::Exact(sx, sy);
                        }
                        best_near = Some((sx, sy));
                    }
                }
            }
        }

        match best_near {
            Some((sx, sy)) => BlockMatch::Near(sx, sy),
            None => BlockMatch::None,
        }
    }

    #[cfg(test)]
    #[attune(wrap, import_intrinsics)]
    pub(super) fn block8_sad_bounded_wasm(
        t: Wasm128Token,
        dst: &[[u32; 8]; 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
        limit: u32,
    ) -> Option<u32> {
        let zero = u32x4_splat(0);
        let d: [(v128, v128); 8] = [
            load_row8_wasm(t, &dst[0]),
            load_row8_wasm(t, &dst[1]),
            load_row8_wasm(t, &dst[2]),
            load_row8_wasm(t, &dst[3]),
            load_row8_wasm(t, &dst[4]),
            load_row8_wasm(t, &dst[5]),
            load_row8_wasm(t, &dst[6]),
            load_row8_wasm(t, &dst[7]),
        ];
        block8_sad_regs_wasm(t, &d, pixels, width, (sx, sy), limit, zero)
    }
}

// =============================================================================
// Group-level SIMD token dispatch
// =============================================================================

/// Summoned once per Block2D group so inner blocks never re-check CPU features.
#[derive(Clone, Copy)]
pub(super) enum Block2dSearcher {
    #[cfg(target_arch = "x86_64")]
    Avx2(X64V3Token),
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon(NeonToken),
    #[cfg(target_arch = "wasm32")]
    Wasm128(Wasm128Token),
    Scalar,
}

impl Block2dSearcher {
    pub(super) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            return Self::Avx2(t);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = NeonToken::summon() {
            return Self::Neon(t);
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = Wasm128Token::summon() {
            return Self::Wasm128(t);
        }
        Self::Scalar
    }

    pub(super) fn search(
        self,
        args: &BlockSearchArgs<'_>,
        predictors: &[(i32, i32)],
    ) -> BlockMatch {
        let mut pred_pos = [(0usize, 0usize); 16];
        let mut pred_len = 0usize;
        for &(vx, vy) in predictors {
            if vy < 0 || (vx == 0 && vy == 0) {
                continue;
            }
            let dy = vy as usize;
            if dy > args.by {
                continue;
            }
            let sx_i = args.bx as i32 - vx;
            if sx_i < 0 {
                continue;
            }
            let sx = sx_i as usize;
            let sy = args.by - dy;
            if sx + BW > args.width || sy + BH > args.height {
                continue;
            }
            if !(sy + BH <= args.by || (sy == args.by && sx + BW <= args.bx)) {
                continue;
            }
            if pred_pos[..pred_len].contains(&(sx, sy)) {
                continue;
            }
            if pred_len < pred_pos.len() {
                pred_pos[pred_len] = (sx, sy);
                pred_len += 1;
            }
        }

        let exact_left = (args.window.max_dx >= BW && args.bx >= BW)
            .then(|| (args.bx.saturating_sub(args.window.max_dx), args.bx - BW));
        let exact_above = (args.window.max_dy >= BH && args.by >= BH).then(|| {
            (
                args.by.min(args.window.max_dy),
                args.bx.saturating_sub(args.window.max_dx),
                (args.bx + args.window.max_dx).min(args.width - BW),
            )
        });
        let sad_left = (args.window.max_sad_dx >= BW && args.bx >= BW)
            .then(|| (args.bx.saturating_sub(args.window.max_sad_dx), args.bx - BW));
        let sad_above = (args.window.max_sad_dy >= BH && args.by >= BH).then(|| {
            (
                args.by.min(args.window.max_sad_dy),
                args.bx.saturating_sub(args.window.max_sad_dx),
                (args.bx + args.window.max_sad_dx).min(args.width - BW),
            )
        });

        let plan = SearchPlan {
            dst: args.dst,
            pixels: args.pixels,
            width: args.width,
            by: args.by,
            lit_cost: args.lit_cost,
            diff_r: args.diff_r,
            diff_c: args.diff_c,
            exact_left,
            exact_above,
            sad_left,
            sad_above,
        };
        let preds = &pred_pos[..pred_len];

        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(t) => x86::search_block8_v3(t, &plan, preds),
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Self::Neon(t) => neon::search_block8_neon(t, &plan, preds),
            #[cfg(target_arch = "wasm32")]
            Self::Wasm128(t) => wasm::search_block8_wasm(t, &plan, preds),
            Self::Scalar => search_block8_scalar(&plan, preds),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn rgb_word(r: u8, g: u8, b: u8) -> u32 {
        u32::from_le_bytes([r, g, b, 0])
    }

    fn block8_sad_bounded_dispatch(
        dst: &[[u32; 8]; 8],
        pixels: &[u32],
        width: usize,
        sx: usize,
        sy: usize,
        limit: u32,
    ) -> Option<u32> {
        match Block2dSearcher::detect() {
            #[cfg(target_arch = "x86_64")]
            Block2dSearcher::Avx2(t) => {
                x86::block8_sad_bounded_v3(t, dst, pixels, width, sx, sy, limit)
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Block2dSearcher::Neon(t) => {
                neon::block8_sad_bounded_neon(t, dst, pixels, width, sx, sy, limit)
            }
            #[cfg(target_arch = "wasm32")]
            Block2dSearcher::Wasm128(t) => {
                wasm::block8_sad_bounded_wasm(t, dst, pixels, width, sx, sy, limit)
            }
            Block2dSearcher::Scalar => block8_sad_bounded_scalar(dst, pixels, width, sx, sy, limit),
        }
    }

    #[test]
    fn sad_and_window_search_match_scalar_across_all_tiers_and_edge_bytes() {
        // Explicit diff == 0x80 (-128i8) wrap-abs parity check across all tiers.
        let mut dst_edge = [[0u32; 8]; 8];
        let mut src_edge = vec![0u32; 16 * 16];
        for r in 0..8 {
            for c in 0..8 {
                dst_edge[r][c] = rgb_word(0x80, 0x00, 0x80);
                src_edge[r * 16 + c] = rgb_word(0x00, 0x80, 0x00);
            }
        }
        assert_eq!(
            block8_sad_bounded_scalar(&dst_edge, &src_edge, 16, 0, 0, u32::MAX),
            Some(64 * 128)
        );
        for r in 0..8 {
            for c in 0..8 {
                dst_edge[r][c] = rgb_word(0x80, 0x00, 0x80);
                src_edge[r * 16 + c] = rgb_word(0x00, 0x00, 0x00);
            }
        }
        let want_edge2 = block8_sad_bounded_scalar(&dst_edge, &src_edge, 16, 0, 0, u32::MAX);
        assert_eq!(want_edge2, Some(64 * 256));

        // Synthetic 96x64 image with planted non-grid exact, near, and bottom-right corner copies.
        let (w, h) = (96usize, 64usize);
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut pixels: Vec<u32> = (0..w * h)
            .map(|_| {
                let v = rng(&mut s);
                rgb_word(v as u8, (v >> 8) as u8, (v >> 16) as u8)
            })
            .collect();
        // Plant exact copy of (11, 13) at (32, 32) -> dx=21, dy=19.
        for r in 0..8 {
            for c in 0..8 {
                pixels[(32 + r) * w + (32 + c)] = pixels[(13 + r) * w + (11 + c)];
            }
        }
        // Plant near copy of (53, 19) at (40, 32) with +-2 delta -> dx=-13, dy=13.
        for r in 0..8 {
            for c in 0..8 {
                let [pr, pg, pb, _] = pixels[(19 + r) * w + (53 + c)].to_le_bytes();
                pixels[(32 + r) * w + (40 + c)] =
                    rgb_word(pr.wrapping_add(1), pg.wrapping_sub(2), pb.wrapping_add(1));
            }
        }
        // Plant bottom-right corner exact copy with diff_r=7, diff_c=7 (tightest slice bound).
        let base_c = rgb_word(12, 34, 56);
        for r in 0..8 {
            for c in 0..8 {
                let p = if r == 7 && c == 7 {
                    rgb_word(200, 100, 50)
                } else {
                    base_c
                };
                pixels[(56 + r) * w + (72 + c)] = p;
                pixels[(56 + r) * w + (88 + c)] = p;
            }
        }

        let load_dst = |bx: usize, by: usize| -> [[u32; 8]; 8] {
            core::array::from_fn(|r| {
                <[u32; 8]>::try_from(&pixels[(by + r) * w + bx..][..8]).unwrap()
            })
        };
        let d_exact = load_dst(32, 32);
        let d_near = load_dst(40, 32);
        let d_rand = load_dst(64, 48);
        let d_corner = load_dst(88, 56);
        let win = Block2dWindow {
            max_dx: 64,
            max_dy: 32,
            max_sad_dx: 32,
            max_sad_dy: 24,
        };

        let q_exact = BlockSearchArgs {
            dst: &d_exact,
            pixels: &pixels,
            width: w,
            height: h,
            bx: 32,
            by: 32,
            lit_cost: 6000,
            diff_r: 0,
            diff_c: 1,
            window: win,
        };
        let q_near = BlockSearchArgs {
            dst: &d_near,
            pixels: &pixels,
            width: w,
            height: h,
            bx: 40,
            by: 32,
            lit_cost: 6000,
            diff_r: 0,
            diff_c: 1,
            window: win,
        };
        let q_rand = BlockSearchArgs {
            dst: &d_rand,
            pixels: &pixels,
            width: w,
            height: h,
            bx: 64,
            by: 48,
            lit_cost: 12000,
            diff_r: 0,
            diff_c: 1,
            window: win,
        };
        let q_corner = BlockSearchArgs {
            dst: &d_corner,
            pixels: &pixels,
            width: w,
            height: h,
            bx: 88,
            by: 56,
            lit_cost: 2000,
            diff_r: 7,
            diff_c: 7,
            window: win,
        };
        let preds = [(8, 0), (0, 8), (16, 0)];

        let want_exact = Block2dSearcher::Scalar.search(&q_exact, &preds);
        let want_near = Block2dSearcher::Scalar.search(&q_near, &preds);
        let want_rand = Block2dSearcher::Scalar.search(&q_rand, &preds);
        let want_corner = Block2dSearcher::Scalar.search(&q_corner, &preds);
        assert_eq!(want_exact, BlockMatch::Exact(11, 13));
        assert_eq!(want_near, BlockMatch::Near(53, 19));
        assert_eq!(want_corner, BlockMatch::Exact(72, 56));

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            assert_eq!(
                block8_sad_bounded_dispatch(&dst_edge, &src_edge, 16, 0, 0, u32::MAX),
                want_edge2,
                "edge 0x80 parity {perm}"
            );
            assert_eq!(
                block8_sad_bounded_dispatch(&dst_edge, &src_edge, 16, 0, 0, want_edge2.unwrap()),
                None,
                "limit eq {perm}"
            );
            assert_eq!(
                block8_sad_bounded_dispatch(
                    &dst_edge,
                    &src_edge,
                    16,
                    0,
                    0,
                    want_edge2.unwrap() + 1
                ),
                want_edge2,
                "limit+1 {perm}"
            );
            let searcher = Block2dSearcher::detect();
            assert_eq!(
                searcher.search(&q_exact, &preds),
                want_exact,
                "exact {perm}"
            );
            assert_eq!(searcher.search(&q_near, &preds), want_near, "near {perm}");
            assert_eq!(searcher.search(&q_rand, &preds), want_rand, "rand {perm}");
            assert_eq!(
                searcher.search(&q_corner, &preds),
                want_corner,
                "corner {perm}"
            );
        });
        assert!(report.permutations_run >= 1);
    }
}
