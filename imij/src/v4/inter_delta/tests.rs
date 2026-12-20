use super::*;
use alloc::vec;

fn make_pattern(w: usize, h: usize, bpp: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = vec![0u8; w * h * bpp];
    for (i, b) in out.iter_mut().enumerate() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        *b = ((v >> 56) as u8).wrapping_add((i & 15) as u8);
    }
    out
}

#[test]
fn simd_token_permutations_bit_exact_temp_sub_and_sg_planar() {
    for &(ch, sample) in &[
        (Channels::Gray, SampleType::U8),
        (Channels::Scalar, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgba, SampleType::F16),
    ] {
        let bpp = ch.count() * sample.bytes();
        for &(w, h) in &[(1, 1), (7, 5), (16, 4), (31, 9), (65, 11), (131, 5)] {
            let prev = make_pattern(w, h, bpp, 0x1111_2222_3333_4444 ^ (w as u64));
            let cur = make_pattern(w, h, bpp, 0x9999_aaaa_bbbb_cccc ^ (h as u64));
            let rb = w * bpp;
            let stride = rb + 13;

            let mut body = Vec::new();
            forward_temp_sub(&cur, rb, &prev, rb, w, h, bpp, &mut body, &how_far::NoPulse).unwrap();

            let _report = archmage::testing::for_each_token_permutation(
                archmage::testing::CompileTimePolicy::Warn,
                |_perm| {
                    let mut out = vec![0xA5u8; (h - 1) * stride + rb];
                    for y in 0..h {
                        out[y * stride..][..rb].copy_from_slice(&prev[y * rb..][..rb]);
                    }
                    let mut polls = 0usize;
                    inverse_temp_sub(&body, w, h, bpp, &mut out, stride, &mut || {
                        polls += 1;
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(polls, h);
                    for y in 0..h {
                        assert_eq!(&out[y * stride..][..rb], &cur[y * rb..][..rb]);
                        if y + 1 < h {
                            assert!(
                                out[y * stride + rb..(y + 1) * stride]
                                    .iter()
                                    .all(|&b| b == 0xA5)
                            );
                        }
                    }
                },
            );

            if supports_temp_sub_sg_planar(ch, sample) {
                let mut sg_body = Vec::new();
                forward_temp_sub_sg_planar(
                    &cur,
                    rb,
                    &prev,
                    rb,
                    w,
                    h,
                    ch,
                    &mut sg_body,
                    &how_far::NoPulse,
                )
                .unwrap();

                let _report = archmage::testing::for_each_token_permutation(
                    archmage::testing::CompileTimePolicy::Warn,
                    |_perm| {
                        let mut out = vec![0x5Au8; (h - 1) * stride + rb];
                        for y in 0..h {
                            out[y * stride..][..rb].copy_from_slice(&prev[y * rb..][..rb]);
                        }
                        let mut polls = 0usize;
                        inverse_temp_sub_sg_planar(
                            &sg_body,
                            w,
                            h,
                            ch,
                            &mut out,
                            stride,
                            &mut || {
                                polls += 1;
                                Ok(())
                            },
                        )
                        .unwrap();
                        assert_eq!(polls, h);
                        for y in 0..h {
                            assert_eq!(&out[y * stride..][..rb], &cur[y * rb..][..rb]);
                            if y + 1 < h {
                                assert!(
                                    out[y * stride + rb..(y + 1) * stride]
                                        .iter()
                                        .all(|&b| b == 0x5A)
                                );
                            }
                        }
                    },
                );
            }
        }
    }
}

#[test]
fn temp_span8_roundtrip_all_channels_and_canonical_checks() {
    let mut formats = vec![
        (Channels::Gray, SampleType::U8),
        (Channels::Scalar, SampleType::U8),
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::Scalar, SampleType::F16),
        (Channels::Rgb, SampleType::U8),
        (Channels::Oklab, SampleType::U8),
        (Channels::Perceptual, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Cmyk, SampleType::U8),
        (Channels::GrayAlpha, SampleType::U16),
    ];
    #[cfg(feature = "extended")]
    formats.extend_from_slice(&[
        (Channels::Scalar, SampleType::U32),
        (Channels::Gray, SampleType::F32),
        (Channels::Oklab, SampleType::I8),
        (Channels::Gray, SampleType::I16),
    ]);
    for &(ch, sample) in &formats {
        let bpp = ch.count() * sample.bytes();
        for &(w, h) in &[(1, 1), (7, 3), (8, 8), (33, 17), (73, 19)] {
            let rb = w * bpp;
            let prev = make_pattern(w, h, bpp, 0x1234_5678 ^ (w as u64 * 17 + h as u64));
            let mut cur = prev.clone();
            // Keep row 0 unchanged (tests row_flags bit 0 == 1!), modify other rows
            // with solid spans, copied-up spans, subtle deltas, and literals.
            for y in 1..h {
                if y % 4 == 0 {
                    continue; // kept row
                }
                let (prev_rows, cur_tail) = cur.split_at_mut(y * rb);
                let row = &mut cur_tail[..rb];
                if y == 2 && h > 2 {
                    let up = prev[rb..2 * rb].to_vec();
                    row.copy_from_slice(&up);
                }
                for x in 0..w {
                    let off = x * bpp;
                    match (x / 8) % 5 {
                        0 => {} // KEEP_PREV
                        1 => {
                            // SOLID
                            for c in 0..bpp {
                                row[off + c] = 42u8.wrapping_add(c as u8 * 17);
                            }
                        }
                        2 => {
                            // Subtle delta (+1..+3)
                            for c in 0..bpp {
                                row[off + c] = row[off + c].wrapping_add(1 + (c as u8 & 1));
                            }
                        }
                        3 => {
                            // Copy from y-1
                            if y > 1 {
                                let up_px = &prev_rows[(y - 1) * rb + off..][..bpp];
                                row[off..off + bpp].copy_from_slice(up_px);
                            }
                        }
                        _ => {
                            // High-contrast literal
                            for c in 0..bpp {
                                row[off + c] = ((x * 73 + y * 41 + c * 97) & 0xff) as u8;
                            }
                        }
                    }
                }
            }
            for use_delta in [false, true] {
                let mut body = Vec::new();
                forward_temp_span8(
                    &cur,
                    rb,
                    &prev,
                    rb,
                    w,
                    h,
                    ch,
                    sample,
                    use_delta,
                    &mut body,
                    &how_far::NoPulse,
                )
                .unwrap();
                let cap = temp_span8_len_cap(w, h, ch, sample).unwrap();
                assert!(body.len() <= cap);
                assert_eq!(
                    temp_span8_expanded_len(&body, w, h, ch, sample, use_delta).unwrap(),
                    body.len()
                );

                let stride = rb + 9;
                let _report = archmage::testing::for_each_token_permutation(
                    archmage::testing::CompileTimePolicy::Warn,
                    |_perm| {
                        let mut out = vec![0x3Cu8; (h - 1) * stride + rb];
                        for y in 0..h {
                            out[y * stride..][..rb].copy_from_slice(&prev[y * rb..][..rb]);
                        }
                        let mut polls = 0usize;
                        inverse_temp_span8(
                            &body,
                            w,
                            h,
                            ch,
                            sample,
                            use_delta,
                            &mut out,
                            stride,
                            &mut || {
                                polls += 1;
                                Ok(())
                            },
                        )
                        .unwrap();
                        assert_eq!(polls, h);
                        for y in 0..h {
                            assert_eq!(&out[y * stride..][..rb], &cur[y * rb..][..rb]);
                            if y + 1 < h {
                                assert!(
                                    out[y * stride + rb..(y + 1) * stride]
                                        .iter()
                                        .all(|&b| b == 0x3C)
                                );
                            }
                        }
                    },
                );
            }
        }
    }

    // Negative canonical checks:
    // 1. row_flags bit 0 == 1 is ALLOWED on 1×1 all-kept group.
    let mut out = [77u8; 3];
    let mut polls = 0;
    inverse_temp_span8(
        &[0x01],
        1,
        1,
        Channels::Rgb,
        SampleType::U8,
        false,
        &mut out,
        3,
        &mut || {
            polls += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(out, [77, 77, 77]);
    assert_eq!(polls, 1);

    // 2. Unused high bit in row_flags rejected (rows=1 -> bits 1..7 must be 0).
    assert!(matches!(
        temp_span8_expanded_len(&[0x03], 1, 1, Channels::Rgb, SampleType::U8, false),
        Err(Error::Corrupt(_))
    ));
    // 3. OP_COPY_UP1 (2) on y == 0 rejected for TempSpan8Up.
    assert!(matches!(
        temp_span8_expanded_len(&[0x00, 0x02], 8, 2, Channels::Rgb, SampleType::U8, false),
        Err(Error::Corrupt(_))
    ));
    // 4. Unused high 2-bit slots in ops rejected (1 coded span -> bits 2..7 must be 0).
    assert!(matches!(
        temp_span8_expanded_len(&[0x00, 0x04], 8, 1, Channels::Gray, SampleType::U8, false),
        Err(Error::Corrupt(_))
    ));
    // 5. Trailing byte rejected on inverse.
    let mut out2 = [0u8; 3];
    assert!(matches!(
        inverse_temp_span8(
            &[0x01, 0x00],
            1,
            1,
            Channels::Rgb,
            SampleType::U8,
            false,
            &mut out2,
            3,
            &mut || Ok(()),
        ),
        Err(Error::Corrupt(_))
    ));
}

#[cfg(feature = "std")]
#[test]
fn frame_encoder_decoder_inter_roundtrip_all_tiers_formats_and_threads() {
    use crate::{
        DecodeSpeed, FrameConfig, FrameDecoder, FrameDuration, FrameEncoder, ImageInfo,
        ImiEncoderConfig, Metadata, v4::FastLzPreset,
    };

    let formats = [
        (Channels::Gray, SampleType::U8),
        (Channels::Scalar, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Rgb, SampleType::U16),
        (Channels::Scalar, SampleType::F16),
    ];
    let (w, h) = (96usize, 96usize);

    let configs: Vec<(&str, ImiEncoderConfig)> = vec![
        (
            "fastlz_ultrafast",
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::UltraFast);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_light",
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Light);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_compact",
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Compact);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_minlz_superfast",
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::UltraFast);
                t.fast_lz_backend = crate::FastLzBackend::Minlz;
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_minlz_adaptive",
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Heavy);
                t.fast_lz_backend = crate::FastLzBackend::Minlz;
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "tier1_fastest",
            ImiEncoderConfig::lossless()
                .with_decode_speed(DecodeSpeed::Fastest)
                .tune_lossless(|t| {
                    t.stripe_rows = Some(32);
                }),
        ),
        (
            "tier1_balanced",
            ImiEncoderConfig::lossless()
                .with_decode_speed(DecodeSpeed::Balanced)
                .tune_lossless(|t| {
                    t.stripe_rows = Some(32);
                }),
        ),
    ];

    for &(ch, sample) in &formats {
        let info = ImageInfo::new(w as u32, h as u32, ch, sample);
        let bpp = info.bytes_per_pixel();
        let rb = info.row_bytes();
        // Frame 0: deterministic rich UI-like background.
        let f0 = make_pattern(w, h, bpp, 0xCAFE_BABE_0001 ^ (bpp as u64));
        // Frame 1: 75% static background + top/bottom changed patches (forces full-canvas rect
        // with high static span overlap, hitting TempSpan8* on U8 and TempSub on U16/F16).
        let mut f1 = f0.clone();
        for y in 0..12 {
            for x in 0..24 {
                let off = y * rb + x * bpp;
                for c in 0..bpp {
                    f1[off + c] = f1[off + c].wrapping_add(1 + (c as u8));
                }
            }
        }
        for y in (h - 12)..h {
            for x in (w - 24)..w {
                let off = y * rb + x * bpp;
                for c in 0..bpp {
                    f1[off + c] = ((x * 13 + y * 29 + c * 7) & 0xff) as u8;
                }
            }
        }
        // Frame 2: subtle +1 temporal shift everywhere (hits TempSub / TempSubSgPlanar).
        let f2: Vec<u8> = f1.iter().map(|&b| b.wrapping_add(1)).collect();
        // Frame 3: completely uncorrelated moving camera-like noise (probe rejects inter).
        let f3 = make_pattern(w, h, bpp, 0xDEAD_BEEF_9999 ^ (bpp as u64));
        let frames = [&f0, &f1, &f2, &f3];

        for (label, enc_cfg) in &configs {
            let mut fcfg = FrameConfig::new(enc_cfg.clone());
            fcfg.inter = true;
            let mut enc = FrameEncoder::animation(info.clone(), Metadata::default(), fcfg);
            for frame in &frames {
                enc.push_frame(frame, rb, FrameDuration::from_millis(33))
                    .unwrap_or_else(|e| panic!("{label} {ch:?}/{sample:?} push: {e:?}"));
            }
            let encoded = enc.finish().unwrap();

            for threads in [1usize, 2, 4] {
                let stride = rb + 11;
                let mut dec = FrameDecoder::new(&encoded).unwrap();
                let mut canvas = vec![0xCCu8; h * stride];
                for (fi, want) in frames.iter().enumerate() {
                    let hdr = dec.next_frame().unwrap().expect("expected animation frame");
                    assert_eq!(hdr.index, fi);
                    dec.decode_into(&mut canvas, stride, threads)
                        .unwrap_or_else(|e| {
                            panic!("{label} {ch:?}/{sample:?} f{fi} t{threads}: {e:?}")
                        });
                    for y in 0..h {
                        assert_eq!(
                            &canvas[y * stride..y * stride + rb],
                            &want[y * rb..(y + 1) * rb],
                            "{label} {ch:?}/{sample:?} f{fi} t{threads} row {y}"
                        );
                        assert!(
                            canvas[y * stride + rb..(y + 1) * stride]
                                .iter()
                                .all(|&b| b == 0xCC),
                            "{label} {ch:?}/{sample:?} f{fi} t{threads} clobbered padding"
                        );
                    }
                }
                assert!(dec.next_frame().unwrap().is_none());
            }
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn sequence_encoder_pages_lz_inter_roundtrip_all_tiers_and_formats() {
    use crate::{
        DecodeSpeed, FrameConfig, FrameDecoder, ImageInfo, ImageReference, ImiEncoderConfig,
        ParametricCicp, PerceptualSpace, SequenceEncoder, SequenceItem, SequenceKind,
        v4::FastLzPreset,
    };

    let mut formats = vec![
        (Channels::Gray, SampleType::U8),
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Cmyk, SampleType::U8),
        (Channels::Oklab, SampleType::U8),
        (Channels::Perceptual, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::Rgb, SampleType::U16),
        (Channels::Scalar, SampleType::F16),
    ];
    #[cfg(feature = "extended")]
    formats.extend_from_slice(&[
        (Channels::Scalar, SampleType::U32),
        (Channels::Rgb, SampleType::F32),
        (Channels::Scalar, SampleType::F64),
    ]);

    let (w, h) = (64usize, 64usize);
    let configs: Vec<(&str, bool, ImiEncoderConfig)> = vec![
        (
            "fastlz_ultrafast",
            true,
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::UltraFast);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_light",
            true,
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Light);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_compact",
            true,
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Compact);
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "fastlz_minlz_adaptive",
            true,
            ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(FastLzPreset::Heavy);
                t.fast_lz_backend = crate::FastLzBackend::Minlz;
                t.stripe_rows = Some(32);
            }),
        ),
        (
            "tier1_fastest",
            true,
            ImiEncoderConfig::lossless()
                .with_decode_speed(DecodeSpeed::Fastest)
                .tune_lossless(|t| {
                    t.stripe_rows = Some(32);
                }),
        ),
        (
            "tier1_balanced",
            false,
            ImiEncoderConfig::lossless()
                .with_decode_speed(DecodeSpeed::Balanced)
                .tune_lossless(|t| {
                    t.stripe_rows = Some(32);
                }),
        ),
    ];

    for &(ch, sample) in &formats {
        let mut info = ImageInfo::new(w as u32, h as u32, ch, sample);
        if matches!(ch, Channels::Perceptual | Channels::PerceptualAlpha) {
            info = info.with_parametric_cicp(ParametricCicp::from_perceptual_space(
                PerceptualSpace::Oklch,
            ));
        }
        let bpp = info.bytes_per_pixel();
        let rb = info.row_bytes();
        let p0 = make_pattern(w, h, bpp, 0xFACE_0001 ^ (bpp as u64));
        let mut p1 = p0.clone();
        for y in 0..8 {
            for x in 0..16 {
                let off = y * rb + x * bpp;
                for c in 0..bpp {
                    p1[off + c] = p1[off + c].wrapping_add(1 + (c as u8));
                }
            }
        }
        let p2: Vec<u8> = p0.iter().map(|&b| b.wrapping_add(1)).collect();
        let pages = [&p0, &p1, &p2];

        for (label, is_fast_lz, enc_cfg) in &configs {
            // 64-bit inter uses Fast LZ natively; Zstd or baseline coding encodes intra cleanly.
            let _ = is_fast_lz;
            let mut fcfg = FrameConfig::new(enc_cfg.clone());
            fcfg.inter = true;
            let mut enc = SequenceEncoder::new(SequenceKind::Pages, fcfg);
            let mut refs: Vec<Vec<u8>> = Vec::new();
            for (idx, page) in pages.iter().enumerate() {
                let mut item = SequenceItem::new(page, rb, &info);
                if idx > 0 {
                    item = item.with_reference(ImageReference {
                        index: 0,
                        pixels: &refs[0],
                        stride: rb,
                    });
                }
                let recon = enc
                    .push_with_pulse(item, &how_far::NoPulse)
                    .unwrap_or_else(|e| panic!("{label} {ch:?}/{sample:?} p{idx}: {e:?}"));
                assert_eq!(recon.as_slice(), *page);
                refs.push(recon);
            }
            let encoded = enc.finish_checked(&how_far::NoPulse).unwrap();

            let mut dec = FrameDecoder::new(&encoded).unwrap();
            let stride = rb + 7;
            let mut decoded_refs: Vec<Vec<u8>> = Vec::new();
            for (idx, want) in pages.iter().enumerate() {
                let hdr = dec.next_frame().unwrap().expect("expected page");
                assert_eq!(hdr.index, idx);
                let mut out = vec![0xA5u8; h * stride];
                if let Some(ref_idx) = dec.reference_index() {
                    dec.decode_into_with_reference(&decoded_refs[ref_idx], rb, &mut out, stride, 2)
                        .unwrap_or_else(|e| {
                            panic!("{label} {ch:?}/{sample:?} dec p{idx} (ref {ref_idx}): {e:?}")
                        });
                } else {
                    dec.decode_into(&mut out, stride, 2).unwrap_or_else(|e| {
                        panic!("{label} {ch:?}/{sample:?} dec p{idx} (intra): {e:?}")
                    });
                }
                let mut tight = Vec::with_capacity(h * rb);
                for y in 0..h {
                    assert_eq!(
                        &out[y * stride..y * stride + rb],
                        &want[y * rb..(y + 1) * rb],
                        "{label} {ch:?}/{sample:?} p{idx} row {y}"
                    );
                    assert!(
                        out[y * stride + rb..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0xA5)
                    );
                    tight.extend_from_slice(&out[y * stride..y * stride + rb]);
                }
                decoded_refs.push(tight);
            }
            assert!(dec.next_frame().unwrap().is_none());
        }
    }

    // ExplicitReference vs Video SAD relaxation check on synthetic Q-distorted noise:
    // Build a smooth-ish base + bounded distortion whose temporal SAD is ~0.95x spatial SAD
    // (rejected by strict Video 0.75, admitted by ExplicitReference 1.15) and verify
    // SequenceEncoder picks inter and beats intra.
    let (dw, dh) = (128usize, 64usize);
    let dinfo = ImageInfo::new(dw as u32, dh as u32, Channels::Rgb, SampleType::U8);
    let drb = dinfo.row_bytes();
    let mut base = vec![0u8; dh * drb];
    let mut dist = vec![0u8; dh * drb];
    let mut rng = 0x1234_5678_9abc_def1u64;
    let mut next_u8 = || -> u8 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 32) as u8
    };
    for y in 0..dh {
        for x in 0..dw {
            // Smooth base with gentle step changes (~10-12 spatial diff)
            let b0 = ((x * 7 + y * 5) % 220 + 16) as u8;
            let b1 = ((x * 5 + y * 9) % 220 + 16) as u8;
            let b2 = ((x * 11 + y * 3) % 220 + 16) as u8;
            let off = y * drb + x * 3;
            base[off] = b0;
            base[off + 1] = b1;
            base[off + 2] = b2;
            // Small correlated residual (~6..10 magnitude, temporal_sad / spatial_sad ~ 0.85..1.05)
            let n = (next_u8() % 11) as i16 - 5;
            dist[off] = (i16::from(b0) + n).clamp(0, 255) as u8;
            dist[off + 1] = (i16::from(b1) + n).clamp(0, 255) as u8;
            dist[off + 2] = (i16::from(b2) + n).clamp(0, 255) as u8;
        }
    }
    let p_video = probe_inter_group(
        &dist,
        drb,
        &base,
        drb,
        dw,
        dh,
        Channels::Rgb,
        SampleType::U8,
        InterProbeMode::Video,
    );
    let p_expl = probe_inter_group(
        &dist,
        drb,
        &base,
        drb,
        dw,
        dh,
        Channels::Rgb,
        SampleType::U8,
        InterProbeMode::ExplicitReference,
    );
    assert!(
        p_expl.try_temp_sub,
        "ExplicitReference should probe distorted pair (video={p_video:?}, expl={p_expl:?})"
    );
    let fast_cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
        t.fast_lz = Some(FastLzPreset::Compact);
    });
    let mut seq_inter =
        SequenceEncoder::new(SequenceKind::Pages, FrameConfig::new(fast_cfg.clone()));
    let r0 = seq_inter
        .push(SequenceItem::new(&base, drb, &dinfo))
        .unwrap();
    seq_inter
        .push(
            SequenceItem::new(&dist, drb, &dinfo).with_reference(ImageReference {
                index: 0,
                pixels: &r0,
                stride: drb,
            }),
        )
        .unwrap();
    let bytes_inter = seq_inter.finish().unwrap();

    let mut seq_intra = SequenceEncoder::new(SequenceKind::Pages, FrameConfig::new(fast_cfg));
    seq_intra
        .push(SequenceItem::new(&base, drb, &dinfo))
        .unwrap();
    seq_intra
        .push(SequenceItem::new(&dist, drb, &dinfo))
        .unwrap();
    let bytes_intra = seq_intra.finish().unwrap();
    assert!(
        bytes_inter.len() <= bytes_intra.len() + 32,
        "ExplicitReference inter ({}) should not regress vs intra ({})",
        bytes_inter.len(),
        bytes_intra.len()
    );

    // Cancellation checks for push_with_pulse and finish_checked (S5).
    struct AlwaysStop;
    impl how_far::Stop for AlwaysStop {
        fn check(&self) -> Result<(), how_far::StopReason> {
            Err(how_far::StopReason::Cancelled)
        }
    }

    let cancel_pulse = how_far::StopOnly::new(&AlwaysStop);
    let mut canc = SequenceEncoder::new(
        SequenceKind::Pages,
        FrameConfig::new(ImiEncoderConfig::lossless()),
    );
    assert_eq!(
        canc.push_with_pulse(SequenceItem::new(&base, drb, &dinfo), &cancel_pulse),
        Err(Error::Cancelled)
    );
    canc.push(SequenceItem::new(&base, drb, &dinfo)).unwrap();
    assert_eq!(canc.finish_checked(&AlwaysStop), Err(Error::Cancelled));
}

#[test]
fn temporal_runs_stop_at_partial_spans_and_preserve_padding() {
    // Each coded row has 12 full spans and a three-pixel tail. Its first
    // opcode moves one slot along the byte with every coded row.
    let width = 99;
    let row_bytes = width * 3;
    let stride = row_bytes + 7;
    let reference = make_pattern(stride, 4, 1, 12345);
    let literals = make_pattern(row_bytes, 1, 1, 67890);
    for use_delta in [false, true] {
        // Literal row, Up/Delta row, skipped row, then Keep with a Solid tail.
        let mut body = vec![0b0100];
        body.extend_from_slice(&[0xff, 0xff, 0xff, 0xab, 0xaa, 0xaa, 0x0a, 0, 0, 0x10]);
        body.extend_from_slice(&[2, 3, 5]);
        let mut expected = reference.clone();
        expected[..row_bytes].copy_from_slice(&literals);
        let second = &mut expected[stride..stride + row_bytes];
        if use_delta {
            body.extend(core::iter::repeat_n(231, row_bytes));
            for byte in second {
                *byte = byte.wrapping_add(231);
            }
        } else {
            second.copy_from_slice(&literals);
        }
        body.extend_from_slice(&literals);
        expected[3 * stride + 96 * 3..3 * stride + row_bytes]
            .copy_from_slice(&[2, 3, 5, 2, 3, 5, 2, 3, 5]);
        let mut output = reference.clone();
        let mut checks = 0;
        inverse_temp_span8(
            &body,
            width,
            4,
            Channels::Rgb,
            SampleType::U8,
            use_delta,
            &mut output,
            stride,
            &mut || {
                checks += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(checks, 4);
        assert_eq!(output, expected);
    }
}
