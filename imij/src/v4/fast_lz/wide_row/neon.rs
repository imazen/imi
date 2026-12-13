//! AArch64 NEON fused wide-word row inverses.

use super::*;

#[attune(wrap, import_intrinsics)]
fn load_unshuffle32x8_neon(_t: NeonToken, p: [&[u8]; 4], i: usize) -> (uint32x4_t, uint32x4_t) {
    let z8 = vdup_n_u8(0);
    let q0 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[0][i..i + 8]).unwrap()), z8);
    let q1 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[1][i..i + 8]).unwrap()), z8);
    let q2 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[2][i..i + 8]).unwrap()), z8);
    let q3 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[3][i..i + 8]).unwrap()), z8);
    let lo01 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
    let lo23 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
    (
        vreinterpretq_u32_u16(vzip1q_u16(lo01, lo23)),
        vreinterpretq_u32_u16(vzip2q_u16(lo01, lo23)),
    )
}

#[attune(wrap, import_intrinsics)]
fn load_unshuffle64x4_neon(_t: NeonToken, p: [&[u8]; 8], i: usize) -> (uint64x2_t, uint64x2_t) {
    let z8 = vdup_n_u8(0);
    let q0 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q1 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q2 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q3 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q4 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[4][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q5 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[5][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q6 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[6][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let q7 = vcombine_u8(
        vcreate_u8(u64::from(u32::from_le_bytes(
            <[u8; 4]>::try_from(&p[7][i..i + 4]).unwrap(),
        ))),
        z8,
    );
    let p01 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
    let p23 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
    let p45 = vreinterpretq_u16_u8(vzip1q_u8(q4, q5));
    let p67 = vreinterpretq_u16_u8(vzip1q_u8(q6, q7));
    let lo32 = vreinterpretq_u32_u16(vzip1q_u16(p01, p23));
    let hi32 = vreinterpretq_u32_u16(vzip1q_u16(p45, p67));
    (
        vreinterpretq_u64_u32(vzip1q_u32(lo32, hi32)),
        vreinterpretq_u64_u32(vzip2q_u32(lo32, hi32)),
    )
}

#[attune(wrap, import_intrinsics)]
fn unzigzag32x4_neon(
    _t: NeonToken,
    z: uint32x4_t,
    zero: uint32x4_t,
    one: uint32x4_t,
) -> uint32x4_t {
    let mask = vsubq_u32(zero, vandq_u32(z, one));
    veorq_u32(vshrq_n_u32::<1>(z), mask)
}

#[attune(wrap, import_intrinsics)]
fn unzigzag64x2_neon(
    _t: NeonToken,
    z: uint64x2_t,
    zero: uint64x2_t,
    one: uint64x2_t,
) -> uint64x2_t {
    let mask = vsubq_u64(zero, vandq_u64(z, one));
    veorq_u64(vshrq_n_u64::<1>(z), mask)
}

#[attune(wrap, import_intrinsics)]
fn unordered32x4_neon(
    _t: NeonToken,
    v: uint32x4_t,
    fmask: uint32x4_t,
    xmask: uint32x4_t,
) -> uint32x4_t {
    let s = vreinterpretq_u32_s32(vshrq_n_s32::<31>(vreinterpretq_s32_u32(v)));
    let flip = veorq_u32(vbicq_u32(fmask, s), xmask);
    veorq_u32(v, flip)
}

#[attune(wrap, import_intrinsics)]
fn unordered64x2_neon(
    _t: NeonToken,
    v: uint64x2_t,
    fmask: uint64x2_t,
    xmask: uint64x2_t,
) -> uint64x2_t {
    let s = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(v)));
    let flip = veorq_u64(vbicq_u64(fmask, s), xmask);
    veorq_u64(v, flip)
}

#[attune(wrap, import_intrinsics)]
fn finish32x4_neon(
    t: NeonToken,
    v: uint32x4_t,
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    i: usize,
    has_north: bool,
    fmask: uint32x4_t,
    xmask: uint32x4_t,
) {
    let mut v = v;
    if let Some(prev) = prev {
        let pv = <&mut [u32; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
        if has_north {
            v = vaddq_u32(v, vld1q_u32(&*pv));
        }
        vst1q_u32(pv, v);
    }
    let out = unordered32x4_neon(t, v, fmask, xmask);
    vst1q_u8(
        <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
        vreinterpretq_u8_u32(out),
    );
}

#[attune(wrap, import_intrinsics)]
fn finish64x2_neon(
    t: NeonToken,
    v: uint64x2_t,
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    i: usize,
    has_north: bool,
    fmask: uint64x2_t,
    xmask: uint64x2_t,
) {
    let mut v = v;
    if let Some(prev) = prev {
        let pv = <&mut [u64; 2]>::try_from(&mut prev[i..i + 2]).unwrap();
        if has_north {
            v = vaddq_u64(v, vld1q_u64(&*pv));
        }
        vst1q_u64(pv, v);
    }
    let out = unordered64x2_neon(t, v, fmask, xmask);
    vst1q_u8(
        <&mut [u8; 16]>::try_from(&mut dst[i * 8..i * 8 + 16]).unwrap(),
        vreinterpretq_u8_u64(out),
    );
}

#[attune(wrap, import_intrinsics)]
fn prefix32x4_ch1_neon(
    _t: NeonToken,
    v: uint32x4_t,
    zero: uint32x4_t,
    carry: &mut uint32x4_t,
) -> uint32x4_t {
    let mut v = v;
    v = vaddq_u32(v, vextq_u32::<3>(zero, v));
    v = vaddq_u32(v, vextq_u32::<2>(zero, v));
    let sum_all = vdupq_laneq_u32::<3>(v);
    let out = vaddq_u32(v, *carry);
    *carry = vaddq_u32(*carry, sum_all);
    out
}

#[attune(wrap, import_intrinsics)]
fn prefix64x2_ch1_neon(
    _t: NeonToken,
    v: uint64x2_t,
    zero: uint64x2_t,
    carry: &mut uint64x2_t,
) -> uint64x2_t {
    let mut v = v;
    v = vaddq_u64(v, vextq_u64::<1>(zero, v));
    let sum_all = vdupq_laneq_u64::<1>(v);
    let out = vaddq_u64(v, *carry);
    *carry = vaddq_u64(*carry, sum_all);
    out
}

#[attune(wrap, import_intrinsics)]
fn rgb32_prefix4_neon(
    _t: NeonToken,
    v0: uint32x4_t,
    v1: uint32x4_t,
    v2: uint32x4_t,
    zero: uint32x4_t,
    tbl_1231: uint8x16_t,
    c0: &mut uint32x4_t,
) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
    let t0 = vaddq_u32(v0, vextq_u32::<1>(zero, v0));
    let out0 = vaddq_u32(t0, *c0);
    let c1 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out0), tbl_1231));
    let t1 = vaddq_u32(v1, vextq_u32::<1>(zero, v1));
    let out1 = vaddq_u32(t1, c1);
    let c2 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out1), tbl_1231));
    let t2 = vaddq_u32(v2, vextq_u32::<1>(zero, v2));
    let out2 = vaddq_u32(t2, c2);
    *c0 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out2), tbl_1231));
    (out0, out1, out2)
}

#[attune(wrap, import_intrinsics)]
fn rgb64_prefix2_neon(
    _t: NeonToken,
    v0: uint64x2_t,
    v1: uint64x2_t,
    v2: uint64x2_t,
    c_rg: &mut uint64x2_t,
    c_b: &mut uint64x2_t,
) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
    let out0 = vaddq_u64(v0, *c_rg);
    let c_br = vzip1q_u64(*c_b, out0);
    let out1 = vaddq_u64(v1, c_br);
    let c_gb = vextq_u64::<1>(out0, out1);
    let out2 = vaddq_u64(v2, c_gb);
    *c_rg = vextq_u64::<1>(out1, out2);
    *c_b = vdupq_laneq_u64::<1>(out2);
    (out0, out1, out2)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row32_noprefix_neon(
    t: NeonToken,
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    let n = p[0].len();
    let zero = vdupq_n_u32(0);
    let one = vdupq_n_u32(1);
    let (fm, xm) = unordered_masks32(sample);
    let fmask = vdupq_n_u32(fm);
    let xmask = vdupq_n_u32(xm);
    let mut i = 0;
    while i + 8 <= n {
        let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
        let v0 = unzigzag32x4_neon(t, z0, zero, one);
        let v1 = unzigzag32x4_neon(t, z1, zero, one);
        finish32x4_neon(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
        finish32x4_neon(t, v1, Some(prev), dst, i + 4, has_north, fmask, xmask);
        i += 8;
    }
    inverse_row32_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, i),
    );
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row32_prefix_neon<const CH: usize>(
    t: NeonToken,
    p: [&[u8]; 4],
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u32; 4],
) {
    let mut prev = prev;
    let n = p[0].len();
    let zero = vdupq_n_u32(0);
    let one = vdupq_n_u32(1);
    let (fm, xm) = unordered_masks32(sample);
    let fmask = vdupq_n_u32(fm);
    let xmask = vdupq_n_u32(xm);
    let mut acc = acc0;
    let mut i = 0;

    if CH == 1 {
        let mut carry = vdupq_n_u32(acc[0]);
        while i + 8 <= n {
            let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
            let out0 =
                prefix32x4_ch1_neon(t, unzigzag32x4_neon(t, z0, zero, one), zero, &mut carry);
            let out1 =
                prefix32x4_ch1_neon(t, unzigzag32x4_neon(t, z1, zero, one), zero, &mut carry);
            finish32x4_neon(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            i += 8;
        }
        acc[0] = vgetq_lane_u32::<0>(carry);
    } else if CH == 2 {
        let mut carry = vld1q_u32(&[acc[0], acc[1], acc[0], acc[1]]);
        while i + 8 <= n {
            let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
            let d0 = unzigzag32x4_neon(t, z0, zero, one);
            let s0 = vaddq_u32(d0, vextq_u32::<2>(zero, d0));
            let out0 = vaddq_u32(s0, carry);
            let hi0 = vget_high_u32(out0);
            carry = vcombine_u32(hi0, hi0);
            let d1 = unzigzag32x4_neon(t, z1, zero, one);
            let s1 = vaddq_u32(d1, vextq_u32::<2>(zero, d1));
            let out1 = vaddq_u32(s1, carry);
            let hi1 = vget_high_u32(out1);
            carry = vcombine_u32(hi1, hi1);
            finish32x4_neon(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            i += 8;
        }
        acc = [vgetq_lane_u32::<0>(carry), vgetq_lane_u32::<1>(carry), 0, 0];
    } else if CH == 4 {
        let mut carry = vld1q_u32(&acc);
        while i + 8 <= n {
            let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
            let d0 = unzigzag32x4_neon(t, z0, zero, one);
            let d1 = unzigzag32x4_neon(t, z1, zero, one);
            carry = vaddq_u32(carry, d0);
            let out0 = carry;
            carry = vaddq_u32(carry, d1);
            let out1 = carry;
            finish32x4_neon(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            i += 8;
        }
        vst1q_u32(&mut acc, carry);
    } else {
        let tbl_1231 = vld1q_u8(&[4u8, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7]);
        let mut c0 = vld1q_u32(&[acc[0], acc[1], acc[2], acc[0]]);
        while i + 24 <= n {
            let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
            let (z2, z3) = load_unshuffle32x8_neon(t, p, i + 8);
            let (z4, z5) = load_unshuffle32x8_neon(t, p, i + 16);
            let (o0, o1, o2) = rgb32_prefix4_neon(
                t,
                unzigzag32x4_neon(t, z0, zero, one),
                unzigzag32x4_neon(t, z1, zero, one),
                unzigzag32x4_neon(t, z2, zero, one),
                zero,
                tbl_1231,
                &mut c0,
            );
            let (o3, o4, o5) = rgb32_prefix4_neon(
                t,
                unzigzag32x4_neon(t, z3, zero, one),
                unzigzag32x4_neon(t, z4, zero, one),
                unzigzag32x4_neon(t, z5, zero, one),
                zero,
                tbl_1231,
                &mut c0,
            );
            finish32x4_neon(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
            finish32x4_neon(
                t,
                o1,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                o2,
                prev.as_deref_mut(),
                dst,
                i + 8,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                o3,
                prev.as_deref_mut(),
                dst,
                i + 12,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                o4,
                prev.as_deref_mut(),
                dst,
                i + 16,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_neon(
                t,
                o5,
                prev.as_deref_mut(),
                dst,
                i + 20,
                has_north,
                fmask,
                xmask,
            );
            i += 24;
        }
        let mut tmp = [0u32; 4];
        vst1q_u32(&mut tmp, c0);
        acc = [tmp[0], tmp[1], tmp[2], 0];
    }

    if i < n {
        inverse_row32_scalar(
            p,
            prev,
            dst,
            ScalarRowParams::prefix(sample, CH, has_north, i, acc),
        );
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row64_noprefix_neon(
    t: NeonToken,
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    let n = p[0].len();
    let zero = vdupq_n_u64(0);
    let one = vdupq_n_u64(1);
    let (fm, xm) = unordered_masks64(sample);
    let fmask = vdupq_n_u64(fm);
    let xmask = vdupq_n_u64(xm);
    let mut i = 0;
    while i + 4 <= n {
        let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
        let v0 = unzigzag64x2_neon(t, z0, zero, one);
        let v1 = unzigzag64x2_neon(t, z1, zero, one);
        finish64x2_neon(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
        finish64x2_neon(t, v1, Some(prev), dst, i + 2, has_north, fmask, xmask);
        i += 4;
    }
    inverse_row64_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, i),
    );
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row64_prefix_neon<const CH: usize>(
    t: NeonToken,
    p: [&[u8]; 8],
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u64; 4],
) {
    let mut prev = prev;
    let n = p[0].len();
    let zero = vdupq_n_u64(0);
    let one = vdupq_n_u64(1);
    let (fm, xm) = unordered_masks64(sample);
    let fmask = vdupq_n_u64(fm);
    let xmask = vdupq_n_u64(xm);
    let mut acc = acc0;
    let mut i = 0;

    if CH == 1 {
        let mut carry = vdupq_n_u64(acc[0]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
            let out0 =
                prefix64x2_ch1_neon(t, unzigzag64x2_neon(t, z0, zero, one), zero, &mut carry);
            let out1 =
                prefix64x2_ch1_neon(t, unzigzag64x2_neon(t, z1, zero, one), zero, &mut carry);
            finish64x2_neon(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 2,
                has_north,
                fmask,
                xmask,
            );
            i += 4;
        }
        acc[0] = vgetq_lane_u64::<0>(carry);
    } else if CH == 2 {
        let mut carry = vld1q_u64(&[acc[0], acc[1]]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
            carry = vaddq_u64(carry, unzigzag64x2_neon(t, z0, zero, one));
            let out0 = carry;
            carry = vaddq_u64(carry, unzigzag64x2_neon(t, z1, zero, one));
            let out1 = carry;
            finish64x2_neon(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 2,
                has_north,
                fmask,
                xmask,
            );
            i += 4;
        }
        acc = [vgetq_lane_u64::<0>(carry), vgetq_lane_u64::<1>(carry), 0, 0];
    } else if CH == 4 {
        let mut carry0 = vld1q_u64(&[acc[0], acc[1]]);
        let mut carry1 = vld1q_u64(&[acc[2], acc[3]]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
            carry0 = vaddq_u64(carry0, unzigzag64x2_neon(t, z0, zero, one));
            carry1 = vaddq_u64(carry1, unzigzag64x2_neon(t, z1, zero, one));
            finish64x2_neon(
                t,
                carry0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                carry1,
                prev.as_deref_mut(),
                dst,
                i + 2,
                has_north,
                fmask,
                xmask,
            );
            i += 4;
        }
        let mut lo = [0u64; 2];
        let mut hi = [0u64; 2];
        vst1q_u64(&mut lo, carry0);
        vst1q_u64(&mut hi, carry1);
        acc = [lo[0], lo[1], hi[0], hi[1]];
    } else {
        let mut c_rg = vld1q_u64(&[acc[0], acc[1]]);
        let mut c_b = vdupq_n_u64(acc[2]);
        while i + 12 <= n {
            let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
            let (z2, z3) = load_unshuffle64x4_neon(t, p, i + 4);
            let (z4, z5) = load_unshuffle64x4_neon(t, p, i + 8);
            let (o0, o1, o2) = rgb64_prefix2_neon(
                t,
                unzigzag64x2_neon(t, z0, zero, one),
                unzigzag64x2_neon(t, z1, zero, one),
                unzigzag64x2_neon(t, z2, zero, one),
                &mut c_rg,
                &mut c_b,
            );
            let (o3, o4, o5) = rgb64_prefix2_neon(
                t,
                unzigzag64x2_neon(t, z3, zero, one),
                unzigzag64x2_neon(t, z4, zero, one),
                unzigzag64x2_neon(t, z5, zero, one),
                &mut c_rg,
                &mut c_b,
            );
            finish64x2_neon(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
            finish64x2_neon(
                t,
                o1,
                prev.as_deref_mut(),
                dst,
                i + 2,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                o2,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                o3,
                prev.as_deref_mut(),
                dst,
                i + 6,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                o4,
                prev.as_deref_mut(),
                dst,
                i + 8,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_neon(
                t,
                o5,
                prev.as_deref_mut(),
                dst,
                i + 10,
                has_north,
                fmask,
                xmask,
            );
            i += 12;
        }
        let mut rg = [0u64; 2];
        vst1q_u64(&mut rg, c_rg);
        acc = [rg[0], rg[1], vgetq_lane_u64::<0>(c_b), 0];
    }

    inverse_row64_scalar(
        p,
        prev,
        dst,
        ScalarRowParams::prefix(sample, CH, has_north, i, acc),
    );
}
