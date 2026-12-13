//! WASM simd128 fused wide-word row inverses.

use super::*;

#[attune(wrap, import_intrinsics)]
fn load_unshuffle32x4_wasm(_t: Wasm128Token, p: [&[u8]; 4], i: usize) -> v128 {
    let b0 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b1 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b2 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b3 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let lo01 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
    let lo23 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
    i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23)
}

#[attune(wrap, import_intrinsics)]
fn load_unshuffle64x4_wasm(_t: Wasm128Token, p: [&[u8]; 8], i: usize) -> (v128, v128) {
    let b0 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b1 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b2 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b3 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b4 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[4][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b5 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[5][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b6 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[6][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let b7 = u32x4(
        u32::from_le_bytes(<[u8; 4]>::try_from(&p[7][i..i + 4]).unwrap()),
        0,
        0,
        0,
    );
    let p01 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
    let p23 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
    let p45 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b4, b5);
    let p67 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b6, b7);
    let lo32 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01, p23);
    let hi32 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p45, p67);
    (
        i32x4_shuffle::<0, 4, 1, 5>(lo32, hi32),
        i32x4_shuffle::<2, 6, 3, 7>(lo32, hi32),
    )
}

#[attune(wrap, import_intrinsics)]
fn unzigzag32x4_wasm(_t: Wasm128Token, z: v128, one: v128) -> v128 {
    v128_xor(u32x4_shr(z, 1), i32x4_neg(v128_and(z, one)))
}

#[attune(wrap, import_intrinsics)]
fn unzigzag64x2_wasm(_t: Wasm128Token, z: v128, one: v128) -> v128 {
    v128_xor(u64x2_shr(z, 1), i64x2_neg(v128_and(z, one)))
}

#[attune(wrap, import_intrinsics)]
fn unordered32x4_wasm(_t: Wasm128Token, v: v128, fmask: v128, xmask: v128) -> v128 {
    let s = i32x4_shr(v, 31);
    let flip = v128_xor(v128_andnot(fmask, s), xmask);
    v128_xor(v, flip)
}

#[attune(wrap, import_intrinsics)]
fn unordered64x2_wasm(_t: Wasm128Token, v: v128, fmask: v128, xmask: v128) -> v128 {
    let s = i64x2_shr(v, 63);
    let flip = v128_xor(v128_andnot(fmask, s), xmask);
    v128_xor(v, flip)
}

#[attune(wrap, import_intrinsics)]
fn finish32x4_wasm(
    t: Wasm128Token,
    v: v128,
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    i: usize,
    has_north: bool,
    fmask: v128,
    xmask: v128,
) {
    let mut v = v;
    if let Some(prev) = prev {
        let pv = <&mut [u32; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
        if has_north {
            v = i32x4_add(v, v128_load(&*pv));
        }
        v128_store(pv, v);
    }
    let out = unordered32x4_wasm(t, v, fmask, xmask);
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
        out,
    );
}

#[attune(wrap, import_intrinsics)]
fn finish64x2_wasm(
    t: Wasm128Token,
    v: v128,
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    i: usize,
    has_north: bool,
    fmask: v128,
    xmask: v128,
) {
    let mut v = v;
    if let Some(prev) = prev {
        let pv = <&mut [u64; 2]>::try_from(&mut prev[i..i + 2]).unwrap();
        if has_north {
            v = i64x2_add(v, v128_load(&*pv));
        }
        v128_store(pv, v);
    }
    let out = unordered64x2_wasm(t, v, fmask, xmask);
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[i * 8..i * 8 + 16]).unwrap(),
        out,
    );
}

#[attune(wrap, import_intrinsics)]
fn prefix64x2_ch1_wasm(_t: Wasm128Token, v: v128, zero: v128, carry: &mut v128) -> v128 {
    let mut v = v;
    v = i64x2_add(v, i64x2_shuffle::<2, 0>(v, zero));
    let sum_all = i64x2_shuffle::<1, 1>(v, v);
    let out = i64x2_add(v, *carry);
    *carry = i64x2_add(*carry, sum_all);
    out
}

#[attune(wrap, import_intrinsics)]
fn rgb64_prefix2_wasm(
    _t: Wasm128Token,
    v0: v128,
    v1: v128,
    v2: v128,
    c_rg: &mut v128,
    c_b: &mut v128,
) -> (v128, v128, v128) {
    let out0 = i64x2_add(v0, *c_rg);
    let c_br = i64x2_shuffle::<0, 2>(*c_b, out0);
    let out1 = i64x2_add(v1, c_br);
    let c_gb = i64x2_shuffle::<1, 2>(out0, out1);
    let out2 = i64x2_add(v2, c_gb);
    *c_rg = i64x2_shuffle::<1, 2>(out1, out2);
    *c_b = i64x2_shuffle::<1, 1>(out2, out2);
    (out0, out1, out2)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row32_noprefix_wasm(
    t: Wasm128Token,
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    let n = p[0].len();
    let one = u32x4_splat(1);
    let (fm, xm) = unordered_masks32(sample);
    let fmask = u32x4_splat(fm);
    let xmask = u32x4_splat(xm);
    let mut i = 0;
    while i + 4 <= n {
        let z = load_unshuffle32x4_wasm(t, p, i);
        let v = unzigzag32x4_wasm(t, z, one);
        finish32x4_wasm(t, v, Some(prev), dst, i, has_north, fmask, xmask);
        i += 4;
    }
    inverse_row32_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, i),
    );
}

#[attune(wrap, import_intrinsics)]
pub(super) fn inverse_row32_prefix_wasm<const CH: usize>(
    t: Wasm128Token,
    p: [&[u8]; 4],
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u32; 4],
) {
    let mut prev = prev;
    let n = p[0].len();
    let zero = u32x4_splat(0);
    let one = u32x4_splat(1);
    let (fm, xm) = unordered_masks32(sample);
    let fmask = u32x4_splat(fm);
    let xmask = u32x4_splat(xm);
    let mut acc = acc0;
    let mut i = 0;

    if CH == 1 {
        let mut carry = u32x4_splat(acc[0]);
        while i + 4 <= n {
            let mut v = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
            v = i32x4_add(v, i32x4_shuffle::<4, 0, 1, 2>(v, zero));
            v = i32x4_add(v, i32x4_shuffle::<4, 5, 0, 1>(v, zero));
            let sum_all = i32x4_shuffle::<3, 3, 3, 3>(v, v);
            let out = i32x4_add(v, carry);
            carry = i32x4_add(carry, sum_all);
            finish32x4_wasm(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
            i += 4;
        }
        acc[0] = u32x4_extract_lane::<0>(carry);
    } else if CH == 2 {
        let mut carry = u32x4(acc[0], acc[1], acc[0], acc[1]);
        while i + 4 <= n {
            let d = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
            let v = i32x4_add(d, i32x4_shuffle::<4, 5, 0, 1>(d, zero));
            let out = i32x4_add(v, carry);
            carry = i32x4_shuffle::<2, 3, 2, 3>(out, out);
            finish32x4_wasm(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
            i += 4;
        }
        acc = [
            u32x4_extract_lane::<0>(carry),
            u32x4_extract_lane::<1>(carry),
            0,
            0,
        ];
    } else if CH == 4 {
        let mut carry = v128_load(&acc);
        while i + 4 <= n {
            let d = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
            carry = i32x4_add(carry, d);
            finish32x4_wasm(
                t,
                carry,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            i += 4;
        }
        v128_store(&mut acc, carry);
    } else {
        let mut c0 = u32x4(acc[0], acc[1], acc[2], acc[0]);
        while i + 12 <= n {
            let v0 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
            let v1 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i + 4), one);
            let v2 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i + 8), one);
            let t0 = i32x4_add(v0, i32x4_shuffle::<4, 4, 4, 0>(v0, zero));
            let out0 = i32x4_add(t0, c0);
            let c1 = i32x4_shuffle::<1, 2, 3, 1>(out0, out0);
            let t1 = i32x4_add(v1, i32x4_shuffle::<4, 4, 4, 0>(v1, zero));
            let out1 = i32x4_add(t1, c1);
            let c2 = i32x4_shuffle::<1, 2, 3, 1>(out1, out1);
            let t2 = i32x4_add(v2, i32x4_shuffle::<4, 4, 4, 0>(v2, zero));
            let out2 = i32x4_add(t2, c2);
            c0 = i32x4_shuffle::<1, 2, 3, 1>(out2, out2);
            finish32x4_wasm(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_wasm(
                t,
                out1,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            finish32x4_wasm(
                t,
                out2,
                prev.as_deref_mut(),
                dst,
                i + 8,
                has_north,
                fmask,
                xmask,
            );
            i += 12;
        }
        let mut tmp = [0u32; 4];
        v128_store(&mut tmp, c0);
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
pub(super) fn inverse_row64_noprefix_wasm(
    t: Wasm128Token,
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    let n = p[0].len();
    let one = u64x2_splat(1);
    let (fm, xm) = unordered_masks64(sample);
    let fmask = u64x2_splat(fm);
    let xmask = u64x2_splat(xm);
    let mut i = 0;
    while i + 4 <= n {
        let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
        let v0 = unzigzag64x2_wasm(t, z0, one);
        let v1 = unzigzag64x2_wasm(t, z1, one);
        finish64x2_wasm(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
        finish64x2_wasm(t, v1, Some(prev), dst, i + 2, has_north, fmask, xmask);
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
pub(super) fn inverse_row64_prefix_wasm<const CH: usize>(
    t: Wasm128Token,
    p: [&[u8]; 8],
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u64; 4],
) {
    let mut prev = prev;
    let n = p[0].len();
    let zero = u64x2_splat(0);
    let one = u64x2_splat(1);
    let (fm, xm) = unordered_masks64(sample);
    let fmask = u64x2_splat(fm);
    let xmask = u64x2_splat(xm);
    let mut acc = acc0;
    let mut i = 0;

    if CH == 1 {
        let mut carry = u64x2_splat(acc[0]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
            let out0 = prefix64x2_ch1_wasm(t, unzigzag64x2_wasm(t, z0, one), zero, &mut carry);
            let out1 = prefix64x2_ch1_wasm(t, unzigzag64x2_wasm(t, z1, one), zero, &mut carry);
            finish64x2_wasm(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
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
        acc[0] = u64x2_extract_lane::<0>(carry);
    } else if CH == 2 {
        let mut carry = u64x2(acc[0], acc[1]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
            carry = i64x2_add(carry, unzigzag64x2_wasm(t, z0, one));
            let out0 = carry;
            carry = i64x2_add(carry, unzigzag64x2_wasm(t, z1, one));
            let out1 = carry;
            finish64x2_wasm(
                t,
                out0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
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
        acc = [
            u64x2_extract_lane::<0>(carry),
            u64x2_extract_lane::<1>(carry),
            0,
            0,
        ];
    } else if CH == 4 {
        let mut carry0 = u64x2(acc[0], acc[1]);
        let mut carry1 = u64x2(acc[2], acc[3]);
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
            carry0 = i64x2_add(carry0, unzigzag64x2_wasm(t, z0, one));
            carry1 = i64x2_add(carry1, unzigzag64x2_wasm(t, z1, one));
            finish64x2_wasm(
                t,
                carry0,
                prev.as_deref_mut(),
                dst,
                i,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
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
        v128_store(&mut lo, carry0);
        v128_store(&mut hi, carry1);
        acc = [lo[0], lo[1], hi[0], hi[1]];
    } else {
        let mut c_rg = u64x2(acc[0], acc[1]);
        let mut c_b = u64x2_splat(acc[2]);
        while i + 12 <= n {
            let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
            let (z2, z3) = load_unshuffle64x4_wasm(t, p, i + 4);
            let (z4, z5) = load_unshuffle64x4_wasm(t, p, i + 8);
            let (o0, o1, o2) = rgb64_prefix2_wasm(
                t,
                unzigzag64x2_wasm(t, z0, one),
                unzigzag64x2_wasm(t, z1, one),
                unzigzag64x2_wasm(t, z2, one),
                &mut c_rg,
                &mut c_b,
            );
            let (o3, o4, o5) = rgb64_prefix2_wasm(
                t,
                unzigzag64x2_wasm(t, z3, one),
                unzigzag64x2_wasm(t, z4, one),
                unzigzag64x2_wasm(t, z5, one),
                &mut c_rg,
                &mut c_b,
            );
            finish64x2_wasm(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
            finish64x2_wasm(
                t,
                o1,
                prev.as_deref_mut(),
                dst,
                i + 2,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
                t,
                o2,
                prev.as_deref_mut(),
                dst,
                i + 4,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
                t,
                o3,
                prev.as_deref_mut(),
                dst,
                i + 6,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
                t,
                o4,
                prev.as_deref_mut(),
                dst,
                i + 8,
                has_north,
                fmask,
                xmask,
            );
            finish64x2_wasm(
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
        v128_store(&mut rg, c_rg);
        acc = [rg[0], rg[1], u64x2_extract_lane::<0>(c_b), 0];
    }

    inverse_row64_scalar(
        p,
        prev,
        dst,
        ScalarRowParams::prefix(sample, CH, has_north, i, acc),
    );
}
