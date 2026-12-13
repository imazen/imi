//! Independent wide-integer formulas against scalar and actual SIMD predictors.

fn reference(p: u8, w: u32, n: u32, nw: u32, ne: u32, mask: u32) -> u32 {
    let (w, n, nw, ne) = (w as i64, n as i64, nw as i64, ne as i64);
    let plane = w + n - nw;
    let v = match p {
        0 => w,
        1 => n,
        2 => (w + n) / 2,
        3 => plane.clamp(w.min(n), w.max(n)),
        4 => plane,
        5 => {
            let distances = [(plane - w).abs(), (plane - n).abs(), (plane - nw).abs()];
            let best = distances
                .iter()
                .enumerate()
                .min_by_key(|&(i, d)| (*d, i))
                .unwrap()
                .0;
            [w, n, nw][best]
        }
        6 => (w + ne) / 2,
        _ => unreachable!(),
    };
    (v as u32) & mask
}

fn batch(bits: u32, w: [u16; 16], n: [u16; 16], nw: [u16; 16], ne: [u16; 16]) {
    let mask = crate::mask_of(bits);
    let expected: [[u16; 16]; 7] = core::array::from_fn(|p| {
        core::array::from_fn(|i| {
            reference(
                p as u8,
                w[i] as u32,
                n[i] as u32,
                nw[i] as u32,
                ne[i] as u32,
                mask,
            ) as u16
        })
    });
    for (p, row) in expected.iter().enumerate() {
        for i in 0..16 {
            assert_eq!(
                super::predict(
                    p as u8,
                    w[i] as u32,
                    n[i] as u32,
                    nw[i] as u32,
                    ne[i] as u32,
                    mask
                ),
                row[i] as u32,
                "scalar p{p}/{bits} ({},{},{},{})",
                w[i],
                n[i],
                nw[i],
                ne[i]
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            assert_eq!(
                crate::recon::avx2::predictor_parity_batch(t, &w, &n, &nw, &ne, bits),
                expected,
                "AVX2 {bits} ({w:?},{n:?},{nw:?},{ne:?})"
            );
        }
    }
}

#[test]
fn predictor_boundaries() {
    for bits in 1..=16 {
        let mask = crate::mask_of(bits) as u16;
        let values = [0, 1, mask / 2, mask / 2 + 1, mask.saturating_sub(1), mask];
        for &a in &values {
            for &b in &values {
                for &c in &values {
                    batch(
                        bits,
                        [a; 16],
                        [b; 16],
                        [c; 16],
                        core::array::from_fn(|i| values[i % values.len()]),
                    );
                }
            }
        }
    }
    // Extended predictors use 32-bit modular samples and wide Paeth math.
    for bits in 17..=32 {
        let mask = crate::mask_of(bits);
        let values = [0, 1, mask / 2, mask / 2 + 1, mask - 1, mask];
        for &w in &values {
            for &n in &values {
                for &nw in &values {
                    for p in 0..7 {
                        assert_eq!(
                            super::predict(p, w, n, nw, n ^ mask, mask),
                            reference(p, w, n, nw, n ^ mask, mask)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn unpredict_row_u16_matches_scalar_all_predictors() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u16 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as u16
    };
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        for width in [1usize, 7, 16, 17, 33, 65] {
            let (lw, widths, _) = crate::rans::lane_widths(width);
            let prev: alloc::vec::Vec<[u16; 16]> = (0..lw)
                .map(|_| core::array::from_fn(|_| next_u16()))
                .collect();
            let res: alloc::vec::Vec<[u16; 16]> = (0..lw)
                .map(|_| core::array::from_fn(|_| next_u16()))
                .collect();
            for row in [0usize, 1] {
                for pred_id in [
                    super::P_W,
                    super::P_N,
                    super::P_AVG_WN,
                    super::P_MED,
                    super::P_GRAD,
                    super::P_PAETH,
                    super::P_AVG_WNE,
                    super::P_MOD_CLAMPED_GRAD,
                    super::P_MOD_AVG_NNE,
                    super::P_MOD_PLANAR3,
                ] {
                    let mut got_z = alloc::vec![[0u16; 16]; lw];
                    let mut want_z = alloc::vec![[0u16; 16]; lw];
                    super::unpredict_row_u16::<true>(
                        pred_id, lw, row, &widths, &res, &prev, &mut got_z,
                    );
                    super::scalar::unpredict_row_u16::<true>(
                        pred_id,
                        lw,
                        row,
                        &widths,
                        &res,
                        &prev,
                        &mut want_z,
                    );
                    assert_eq!(got_z, want_z, "u16 zz w={width} r={row} p={pred_id} {perm}");

                    let mut got_r = alloc::vec![[0u16; 16]; lw];
                    let mut want_r = alloc::vec![[0u16; 16]; lw];
                    super::unpredict_row_u16::<false>(
                        pred_id, lw, row, &widths, &res, &prev, &mut got_r,
                    );
                    super::scalar::unpredict_row_u16::<false>(
                        pred_id,
                        lw,
                        row,
                        &widths,
                        &res,
                        &prev,
                        &mut want_r,
                    );
                    assert_eq!(
                        got_r, want_r,
                        "u16 raw w={width} r={row} p={pred_id} {perm}"
                    );
                }
            }
            let prev4: [alloc::vec::Vec<[u16; 16]>; 4] = core::array::from_fn(|_| {
                (0..lw)
                    .map(|_| core::array::from_fn(|_| next_u16()))
                    .collect()
            });
            let res4: [alloc::vec::Vec<[u16; 16]>; 4] = core::array::from_fn(|_| {
                (0..lw)
                    .map(|_| core::array::from_fn(|_| next_u16()))
                    .collect()
            });
            for row in [0usize, 1] {
                for preds in [
                    [
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_MOD_CLAMPED_GRAD,
                    ],
                    [super::P_W, super::P_MED, super::P_MED],
                    [super::P_AVG_WN, super::P_AVG_WN, super::P_N],
                    [
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_W,
                        super::P_MOD_CLAMPED_GRAD,
                    ],
                    [super::P_W, super::P_N, super::P_MED],
                ] {
                    let mut got = core::array::from_fn::<_, 3, _>(|_| alloc::vec![[0u16; 16]; lw]);
                    let mut want = core::array::from_fn::<_, 3, _>(|_| alloc::vec![[0u16; 16]; lw]);
                    let [g0, g1, g2] = &mut got;
                    super::unpredict_rgb_u16::<true>(
                        preds,
                        lw,
                        row,
                        &widths,
                        [&res4[0], &res4[1], &res4[2]],
                        [&prev4[0], &prev4[1], &prev4[2]],
                        [g0, g1, g2],
                    );
                    for c in 0..3 {
                        super::scalar::unpredict_row_u16::<true>(
                            preds[c],
                            lw,
                            row,
                            &widths,
                            &res4[c],
                            &prev4[c],
                            &mut want[c],
                        );
                    }
                    assert_eq!(got, want, "u16 rgb w={width} r={row} p={preds:?} {perm}");
                }
                for preds in [
                    [
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_MOD_CLAMPED_GRAD,
                    ],
                    [super::P_MED, super::P_MED, super::P_MED, super::P_W],
                    [
                        super::P_W,
                        super::P_MOD_CLAMPED_GRAD,
                        super::P_W,
                        super::P_MOD_CLAMPED_GRAD,
                    ],
                    [super::P_W, super::P_N, super::P_AVG_WN, super::P_MED],
                ] {
                    let mut got = core::array::from_fn::<_, 4, _>(|_| alloc::vec![[0u16; 16]; lw]);
                    let mut want = core::array::from_fn::<_, 4, _>(|_| alloc::vec![[0u16; 16]; lw]);
                    let [g0, g1, g2, g3] = &mut got;
                    super::unpredict_rgba_u16::<true>(
                        preds,
                        lw,
                        row,
                        &widths,
                        [&res4[0], &res4[1], &res4[2], &res4[3]],
                        [&prev4[0], &prev4[1], &prev4[2], &prev4[3]],
                        [g0, g1, g2, g3],
                    );
                    for c in 0..4 {
                        super::scalar::unpredict_row_u16::<true>(
                            preds[c],
                            lw,
                            row,
                            &widths,
                            &res4[c],
                            &prev4[c],
                            &mut want[c],
                        );
                    }
                    assert_eq!(got, want, "u16 rgba w={width} r={row} p={preds:?} {perm}");
                }
            }
        }
    });
    assert!(report.permutations_run >= 1);
}

#[test]
#[ignore = "explicit exhaustive gate: all 256^3 U8 neighbor triples, seven predictors"]
fn predictor_exhaustive_u8() {
    for w in 0..256 {
        for n in 0..256 {
            for start in (0..256).step_by(16) {
                let nw = core::array::from_fn(|i| start + i as u16);
                let ne = nw.map(|v| v ^ 0x55);
                batch(8, [w; 16], [n; 16], nw, ne);
            }
        }
    }
}

#[test]
#[ignore = "explicit full-value gate: every U16 value with boundary neighbors"]
fn predictor_all_u16_values() {
    for bits in [14, 15, 16] {
        let mask = crate::mask_of(bits) as u16;
        let anchors = [0, 1, mask / 2, mask / 2 + 1, mask - 1, mask];
        for &n in &anchors {
            for &nw in &anchors {
                for start in (0..=mask as usize).step_by(16) {
                    let w = core::array::from_fn(|i| (start + i) as u16);
                    batch(bits, w, [n; 16], [nw; 16], w.map(|v| v ^ mask));
                }
            }
        }
    }
}
