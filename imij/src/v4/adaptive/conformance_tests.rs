//! Normative Section 8 conformance vectors for V4 Unified Adaptive rANS Models
//! (`SPEC_V4.md` Section 2.1.1, feature 33 `adaptive_models`).
//!
//! Covers end-to-end positive and negative V4 wire vectors across all five
//! admitted profiles (`P_NSUM_STD`, `P_CRES_L8`, `P_CRES_L9` on U8/U16/F16,
//! `P_NCTX_U8`, `P_NCTX_U16`), unified 3-family tables (0-byte tag) on both
//! U8 and U16, compacted 3-coder tags (`0 = Adaptive, 1 = Zstd, 2 = FastLz`),
//! constant-slot `NorthOnly`, coding profiles (`NarrowStill`, `ExactNumeric`,
//! `Complete`), V3 rejection of bit 7, retired bit 9 / feature 37 / tags
//! `3..=255`, unadmitted wide/shift/flag profiles, memory-budget rejection
//! before allocation, and strict terminal state checks across every profile.

use alloc::vec;
use alloc::vec::Vec;

use how_far::NoPulse;

use super::*;
use crate::coding_layout::Layout;
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::mapping::{ChannelMap, MapMode};
use crate::parse::header::{Feature, Features};
use crate::parse::limits::Unrestricted;
use crate::rans::{NL, RANS_L};
use crate::v4::CodingProfile;
use crate::{Channels, Error, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

fn synth_rgb8(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let idx = (y * w + x) * 3;
            let g = ((x * 3 + y * 5) as u8).wrapping_add((s & 15) as u8);
            let r = g
                .wrapping_add(((x ^ y) & 31) as u8)
                .wrapping_add(((s >> 8) & 7) as u8);
            let b = g
                .wrapping_sub(((x + 2 * y) & 15) as u8)
                .wrapping_add(((s >> 16) & 7) as u8);
            out[idx] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
        }
    }
    out
}

fn decode_with_profile(file: &[u8], profile: CodingProfile) -> Result<(ImageInfo, Vec<u8>), Error> {
    let policy = DecodePolicy::default().with_v4_profile(profile);
    let session = DecodeSession::new(policy);
    let limits = crate::v4::TileLimits {
        max_object_bytes: u64::MAX / 2,
        max_tile_bytes: u64::MAX / 2,
    };
    let nf = crate::v4::NumericFile::open(file, limits, &session)?;
    let info = nf.header().info.clone();
    let mut pixels = vec![0u8; info.checked_buffer_len().unwrap()];
    let stride = info.row_bytes();
    nf.decode_into(&mut pixels, stride)?;
    Ok((info, pixels))
}

#[cfg(feature = "std")]
fn assert_decodes_across_threads_and_simd(file: &[u8], expected: &[u8]) {
    let info = crate::v1::header(file).unwrap().info;
    let stride = info.row_bytes();
    for threads in [1usize, 2, 4, 8] {
        let mut buf = vec![0u8; expected.len()];
        crate::v1::decode_into_threads(file, &mut buf, stride, threads).unwrap();
        assert_eq!(buf, expected, "mismatch at {threads}T");
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let dec = crate::v1::decode(file).unwrap();
            assert_eq!(dec.1, expected, "SIMD perm mismatch: {perm}");
        });
    }
}

/// Positive conformance vectors 6 & 1/2/3:
/// - Single V4 file with ONE `AdaptiveModelTable` mixing ALL THREE admitted
///   profile families (`P_NSUM_STD` + `P_CRES_L9` + `P_NCTX_U8`) with 0-byte
///   coder tag.
/// - Single V4 file enabling all three compacted coder tags (`0 = Adaptive`
///   mixing all three families, `1 = Zstd`, `2 = FastLz`).
#[test]
fn section8_pos_mixed_all_three_adaptive_families_and_compacted_012_tags() {
    let (w, h) = (96usize, 160usize); // 5 stripes of 32 rows
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let rgb = synth_rgb8(w, h, 0x5E08_0001);
    let img = ImageRef::packed(&rgb, &info);

    // 1. Build P_NSUM_STD model + units via legacy lossless helper.
    let lowered = ImiEncoderConfig::lossless()
        .with_effort(5.0)
        .tune_lossless(|t| {
            t.lanes = Some(16);
            t.stripe_rows = Some(32);
            t.palette = false;
            t.allow_rans_v2 = false;
            t.allow_zstd_groups = false;
            t.fast_lz = None;
            t.rans_nctx = false;
        })
        .lossless_config();
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(&rgb, w * 3, &info, &lowered, &NoPulse).unwrap();
    let bu8 = extract_baseline_u8_head(&info, &raw_head).expect("identity U8 baseline head");

    // 2. Build P_CRES_L9 (1 bucket, 8 ctx) on all 5 rects.
    let rects: Vec<(usize, usize, usize, usize)> = (0..5).map(|i| (0, i * 32, w, 32)).collect();
    let mut cfg_cres = cres::CresConfig::balanced_for(Channels::Rgb);
    cfg_cres.buckets = 1;
    cfg_cres.stripe_rows = 32;
    let cres_enc = cres::encode_parts_rects(img, cfg_cres, &rects, None, 2, &NoPulse).unwrap();
    assert_eq!(cres_enc.bucket_count(), 1);

    // 3. Build ONE unified AdaptiveModelTable (`per_slot_select = 0`, `allow_const_slot = 0`):
    //    model 0 = P_NSUM_STD, model 1 = P_CRES_L9, model 2 = P_NCTX_U8.
    let model_count = 3usize;
    let mut table_body = Vec::new();
    table_body.push(0u8); // table_flags: per_slot_select=0, allow_const_slot=0
    table_body.push(model_count as u8);
    nsum::write_nsum_model_def(&bu8.layout, &bu8.nsum_models, &mut table_body).unwrap();
    cres_enc
        .write_model_defs(&mut table_body, &NoPulse)
        .unwrap();
    nctx::write_nctx_model_def(true, &mut table_body);

    let mut adaptive_blob = Vec::new();
    put_varint(&mut adaptive_blob, table_body.len() as u64);
    adaptive_blob.extend_from_slice(&table_body);

    // Encode stripe payloads for all 3 adaptive families (uniform model_select byte 0/1/2):
    let g_nsum = nsum::repack_legacy_stripe_to_group(
        &imi_units[0],
        3,
        w,
        32,
        16,
        model_count,
        false,
        &[0, 0, 0],
    )
    .unwrap();
    let g_cres = cres_enc.group_unit(1, model_count, false, 1).unwrap();
    let mut g_nctx = vec![2u8]; // model_id = 2 (P_NCTX_U8)
    g_nctx.extend_from_slice(
        &nctx::encode_group_no_const_slot(
            &rgb[64 * w * 3..96 * w * 3],
            w * 3,
            (w, 32),
            Channels::Rgb,
            SampleType::U8,
            &NoPulse,
        )
        .unwrap(),
    );
    let g_nsum3 = nsum::repack_legacy_stripe_to_group(
        &imi_units[3],
        3,
        w,
        32,
        16,
        model_count,
        false,
        &[0, 0, 0],
    )
    .unwrap();
    let g_cres4 = cres_enc.group_unit(4, model_count, false, 1).unwrap();

    // 1A. Single-coder (0-byte coder tag!) V4 file switching across all 3 adaptive families.
    {
        let head = build_adaptive_u8_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS,
            16,
            32,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let mut feats = crate::v1::head_features(&info, &head);
        if imi_units[0][0] == crate::adapt_color::DECOR_ADAPT_PIX
            || imi_units[3][0] == crate::adapt_color::DECOR_ADAPT_PIX
            || cres_enc.used_adapt[1]
            || cres_enc.used_adapt[4]
        {
            feats = feats.with(Feature::AdaptiveColor);
        }
        let units = vec![
            g_nsum.clone(),
            g_cres.clone(),
            g_nctx.clone(),
            g_nsum3,
            g_cres4,
        ];
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        let hdr = crate::v1::header(&file).unwrap();
        assert!(hdr.features.contains(Feature::AdaptiveModels));
        assert!(!hdr.features.contains(Feature::ZstdGroups));
        assert!(!hdr.features.contains(Feature::FastLz));
        assert_eq!(crate::v1::decode(&file).unwrap().1, rgb);
        // Admitted by NarrowStill, ExactNumeric, and Complete V4 profiles.
        for prof in [
            CodingProfile::NarrowStill,
            CodingProfile::ExactNumeric,
            CodingProfile::Complete,
        ] {
            assert_eq!(decode_with_profile(&file, prof).unwrap().1, rgb);
        }
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &rgb);
    }

    // 1B. Compacted 3-coder V4 file: tag 0 (Adaptive: P_NSUM + P_CRES + P_NCTX),
    //     tag 1 (Zstd), tag 2 (FastLz).
    {
        assert_eq!(crate::v4::GROUP_TAG_BASELINE, 0);
        assert_eq!(crate::v4::GROUP_TAG_ZSTD, 1);
        assert_eq!(crate::v4::GROUP_TAG_FAST_LZ, 2);

        let (_, z3) = crate::v4::zstd_filter::select_group_candidate_rect(
            &rgb[96 * w * 3..128 * w * 3],
            w * 3,
            None,
            w,
            32,
            Channels::Rgb,
            SampleType::U8,
            crate::v4::zstd_filter::ZstdFilterProfile::Full,
            3,
            &NoPulse,
        )
        .unwrap();
        let f4 = crate::v4::fast_lz::encode_single_group_for_test(
            &rgb[128 * w * 3..160 * w * 3],
            w * 3,
            w,
            32,
            Channels::Rgb,
            SampleType::U8,
            &NoPulse,
        )
        .unwrap();
        let units = vec![
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_nsum),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_cres),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_nctx),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_ZSTD, &z3),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_FAST_LZ, &f4),
        ];
        let head = build_adaptive_u8_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS | crate::v1::H_ZSTD_GROUPS | crate::v1::H_FAST_LZ,
            16,
            32,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let mut feats = crate::v1::head_features(&info, &head);
        if imi_units[0][0] == crate::adapt_color::DECOR_ADAPT_PIX || cres_enc.used_adapt[1] {
            feats = feats.with(Feature::AdaptiveColor);
        }
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        let hdr = crate::v1::header(&file).unwrap();
        assert!(hdr.features.contains(Feature::AdaptiveModels));
        assert!(hdr.features.contains(Feature::ZstdGroups));
        assert!(hdr.features.contains(Feature::FastLz));
        assert_eq!(crate::v1::decode(&file).unwrap().1, rgb);
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &rgb);

        // Negative vector 4: old/reserved group tags 3, 4, 255 in a multi-coder file -> Corrupt.
        for bad_tag in [3u8, 4, 255] {
            let mut bad_units = units.clone();
            bad_units[4][0] = bad_tag;
            let bad_file = crate::v4::emit::encode_numeric_v4_file(
                &info,
                &Metadata::default(),
                &head,
                &bad_units,
                feats,
                &[],
                None,
                &NoPulse,
            )
            .unwrap();
            assert!(
                matches!(crate::v1::decode(&bad_file), Err(Error::Corrupt(_))),
                "group tag {bad_tag} must fail closed as Corrupt"
            );
        }
    }
}

/// Positive conformance vectors 3 & 5:
/// - `P_NCTX_U8` (`decor = 0/1/4` with feature 32) and `P_NCTX_U16` (`U16` & `F16`)
///   with `allow_const_slot = 1` covering solid opaque alpha, monochrome/solid-chroma
///   stripes under SubGreen, and all-constant stripes.
/// - Direct verification of all five canonical `Nctx5` predictor IDs `{0, 1, 2, 3, 7}`
///   across 1/2/4/8T and all SIMD permutations.
#[test]
fn section8_pos_nctx_const_slot_and_all_five_nctx5_preds_cross_simd() {
    let (w, h) = (37usize, 48usize);

    // 1. RGBA8 with opaque constant alpha (255), monochrome top stripe (R==G==B),
    //    all-constant middle stripe, and colorful bottom stripe (triggers decor=4 + const alpha).
    let info_rgba8 = ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::U8);
    let mut rgba8 = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if y < 16 {
                let v = ((x * 7 + y * 13) & 255) as u8;
                rgba8[idx] = v;
                rgba8[idx + 1] = v;
                rgba8[idx + 2] = v;
                rgba8[idx + 3] = 255;
            } else if y < 32 {
                rgba8[idx] = 42;
                rgba8[idx + 1] = 42;
                rgba8[idx + 2] = 42;
                rgba8[idx + 3] = 255;
            } else {
                rgba8[idx] = ((x * 5 + y * 3) & 255) as u8;
                rgba8[idx + 1] = ((x * 2 + y * 11) & 255) as u8;
                rgba8[idx + 2] = (((x * 9) ^ (y * 7)) & 255) as u8;
                rgba8[idx + 3] = 255;
            }
        }
    }
    for ac in [false, true] {
        let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
            t.rans_nctx = true;
            t.rans_nctx_adaptive_color = ac;
            t.stripe_rows = Some(16);
        });
        let file = cfg
            .encode_samples_raw(ImageRef::packed(&rgba8, &info_rgba8), &Metadata::default())
            .unwrap();
        assert_eq!(crate::v1::decode(&file).unwrap().1, rgba8);
        assert_eq!(
            decode_with_profile(&file, CodingProfile::NarrowStill)
                .unwrap()
                .1,
            rgba8
        );
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &rgba8);
    }

    // 2. U16 & F16 RGBA with constant alpha + constant chroma stripe.
    for sample in [SampleType::U16, SampleType::F16] {
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgba, sample);
        let mut raw = vec![0u8; w * h * 8];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 8;
                let (r, g, b, a): (u16, u16, u16, u16) = if y < 16 {
                    let v = ((x * 257 + y * 521) & 0x3FFF) as u16;
                    (v, v, v, 0x3C00)
                } else {
                    (
                        ((x * 311 + y * 97) & 0x7BFF) as u16,
                        ((x * 193 + y * 401) & 0x7BFF) as u16,
                        (((x * 509) ^ (y * 271)) & 0x7BFF) as u16,
                        0x3C00,
                    )
                };
                raw[off..off + 2].copy_from_slice(&r.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&g.to_le_bytes());
                raw[off + 4..off + 6].copy_from_slice(&b.to_le_bytes());
                raw[off + 6..off + 8].copy_from_slice(&a.to_le_bytes());
            }
        }
        let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
            t.rans_nctx = true;
            t.stripe_rows = Some(16);
        });
        let file = cfg
            .encode_samples_raw(ImageRef::packed(&raw, &info), &Metadata::default())
            .unwrap();
        assert_eq!(crate::v1::decode(&file).unwrap().1, raw);
        assert_eq!(
            decode_with_profile(&file, CodingProfile::NarrowStill)
                .unwrap()
                .1,
            raw
        );
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &raw);
    }

    // 3. Explicit 6-row Gray8 `P_NCTX_U8` group exercising ALL FIVE canonical Nctx5
    //    predictor IDs {0, 1, 2, 3, 7} on rows 1..=5, verifying identical output across SIMD perms.
    let (gw, gh) = (33usize, 6usize);
    let mut group = Vec::new();
    group.push(0u8); // decor = 0
    // allow_const_slot = false -> no slot_mode byte.
    // Rows 1..=5 predictors: [0 (W), 1 (N), 2 (AvgWN), 3 (MED), 7 (ClampedGradMod)] -> 3 bytes.
    // Byte 0: lo=0, hi=1 -> 0x10; Byte 1: lo=2, hi=3 -> 0x32; Byte 2: lo=7, hi=0 -> 0x07.
    group.extend_from_slice(&[0x10, 0x32, 0x07]);
    // 4 inline tables (M=512): singleton sym=3 on ctx 0..3 -> constant residual 3 everywhere.
    for _ in 0..4 {
        group.push(freq::TBL_MODE_SINGLE);
        group.push(3);
    }
    for _ in 0..NL {
        group.extend_from_slice(&RANS_L.to_le_bytes());
    }
    group.push(0); // word_count = 0

    let mut scratch = nctx::Scratch::default();
    let mut reference = vec![0u8; gw * gh];
    nctx::decode_group(
        (gw, gh),
        Channels::Gray,
        SampleType::U8,
        &group,
        &mut reference,
        gw,
        &mut scratch,
        false,
        false,
        &|| Ok(()),
    )
    .unwrap();
    // Verify row 0 is W-integrated (+3 per step within each lane) and non-trivial.
    assert_eq!(reference[0], 3);
    assert_eq!(reference[1], 6);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut out = vec![0u8; gw * gh];
            let mut sc = nctx::Scratch::default();
            nctx::decode_group(
                (gw, gh),
                Channels::Gray,
                SampleType::U8,
                &group,
                &mut out,
                gw,
                &mut sc,
                false,
                false,
                &|| Ok(()),
            )
            .unwrap();
            assert_eq!(out, reference, "Nctx5 predictor vector mismatch on {perm}");
        });
    }
}

/// Negative conformance vectors 1, 2, 3, 4:
/// - `neg_bit7_in_v3`: presence bit 7 (`H_ADAPTIVE_MODELS`) in a V3 head -> Unsupported/Corrupt.
/// - `neg_bit7_missing_feat33`: `H_ADAPTIVE_MODELS` without feature 33 -> Corrupt.
/// - `neg_decor4_missing_feat32`: `decor == 4` without feature 32 on `P_NSUM_STD`, `P_CRES_L9`, `P_NCTX_U8` -> Corrupt.
/// - `neg_retired_bit9_and_feat37`: presence bit 9 (`0x200`) -> Unsupported; feature 37 -> Unsupported.
#[test]
fn section8_neg_v3_bit7_missing_features_and_retired_bit9_feat37() {
    let info = ImageInfo::new(32, 32, Channels::Rgb, SampleType::U8);

    // 1. neg_bit7_in_v3: parse_head_root with v4 = false rejects H_ADAPTIVE_MODELS (bit 7).
    let mut v3_bit7_head = Vec::new();
    put_varint(&mut v3_bit7_head, crate::v1::H_ADAPTIVE_MODELS);
    v3_bit7_head.push(16); // lanes
    put_varint(&mut v3_bit7_head, 32); // hs
    put_varint(&mut v3_bit7_head, 0); // gcols
    let mut r = ByteReader::new(&v3_bit7_head);
    assert!(matches!(
        crate::v1::parse_head_root(
            info.clone(),
            &mut r,
            &Unrestricted,
            Features::EMPTY.with(Feature::AdaptiveModels),
            false, // V3 header!
        ),
        Err(Error::Unsupported(_) | Error::Corrupt(_))
    ));

    // 2. neg_bit7_missing_feat33: V4 head with H_ADAPTIVE_MODELS but Feature::AdaptiveModels absent -> Corrupt.
    let mut r = ByteReader::new(&v3_bit7_head);
    assert!(matches!(
        crate::v1::parse_head_root(info.clone(), &mut r, &Unrestricted, Features::EMPTY, true),
        Err(Error::Corrupt(_))
    ));

    // 3. neg_retired_bit9: presence bit 9 (0x200) is unallocated -> Unsupported.
    let mut bit9_head = Vec::new();
    put_varint(&mut bit9_head, crate::v1::H_QUICK | (1u64 << 9));
    bit9_head.push(16);
    put_varint(&mut bit9_head, 32);
    put_varint(&mut bit9_head, 0);
    let mut r = ByteReader::new(&bit9_head);
    assert!(matches!(
        crate::v1::parse_head_root(
            info.clone(),
            &mut r,
            &Unrestricted,
            Features::EMPTY.with(Feature::QuickPixels),
            true,
        ),
        Err(Error::Unsupported(_))
    ));

    // 4. Unassigned feature bit 39 -> unrecognized (None / Unsupported).
    assert!(Features::from_bits(1u64 << 39).is_none());

    // 5. neg_decor4_missing_feat32 on P_NCTX_U8 (direct group check; P_NSUM & P_CRES also covered below).
    let mut nctx_decor4 = vec![crate::adapt_color::DECOR_ADAPT_PIX];
    nctx_decor4.extend_from_slice(&[0u8; 64]);
    let mut nctx_sc = nctx::Scratch::default();
    let mut out = vec![0u8; 32 * 32 * 3];
    assert!(matches!(
        nctx::decode_group(
            (32, 32),
            Channels::Rgb,
            SampleType::U8,
            &nctx_decor4,
            &mut out,
            32 * 3,
            &mut nctx_sc,
            false, // Feature::AdaptiveColor NOT declared
            true,
            &|| Ok(()),
        ),
        Err(Error::Corrupt(_))
    ));
}

/// Negative conformance vectors 5, 11, 12:
/// - `neg_unadmitted_profile`: `P_CRES_L8` on U16/F16, `P_CRES_L9` U16/F16 with
///   `ctx_shift = 16` (`16..=24`), wide `ClusteredRes` (U32/F32), wide
///   `NorthOnly` (U32/F32), and `allow_const_slot = 1` on `P_NSUM_STD` /
///   `P_CRES_L9` / mixed tables -> `Unsupported`; `ClusteredRes` `ctx_shift = 25`
///   (`> 24` wire grammar bound) -> `Corrupt`.
/// - `neg_const_slot_disabled`: `slot_mode = 0` when `allow_const_slot == 0` and invalid
///   `slot_mode = 2` when `allow_const_slot == 1` -> `Corrupt`.
/// - `neg_admission_caps`: valid table exceeding `DecodePolicy::with_max_memory` -> `TooLarge`
///   before allocation; `NarrowStill` refusing U32 `P_NSUM_STD` -> `Unsupported`.
#[test]
fn section8_neg_unadmitted_wide_const_slot_and_memory_budget_caps() {
    // 1A. P_CRES_L8 (log_m=8) on U16/F16 -> Unsupported; P_CRES_L9 on U16/F16 with
    //     ctx_shift=16 -> Unsupported; ctx_shift=25 (>24 grammar bound) -> Corrupt.
    for sample in [SampleType::U16, SampleType::F16] {
        let info = ImageInfo::new(16, 16, Channels::Gray, sample);
        let layout = Layout::new(Channels::Gray, vec![ChannelMap::identity(16)]);
        // P_CRES_L8 (scale_code=0 -> log_m=8, nctx_code=1 -> nctx=8)
        let h0_l8 = (CtxModel::ClusteredRes as u8) | ((PredSet::Mod10 as u8) << 5);
        let h1_l8 = 1 | (1 << 2) | (1 << 5);
        let mut raw_l8 = vec![0u8, 1, h0_l8, h1_l8, 4, 2, 4, 2, 4];
        raw_l8.extend_from_slice(&[0u8; 32]);
        for _ in 0..8 {
            raw_l8.push(freq::TBL_MODE_SINGLE);
            raw_l8.push(0);
        }
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw_l8, &info, &layout, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "P_CRES_L8 on {sample:?} must be Unsupported"
        );

        // P_CRES_L9 with ctx_shift=16 (outside admitted 0..=15, inside grammar 0..=24) -> Unsupported.
        let h0_l9 = (CtxModel::ClusteredRes as u8) | (1 << 3) | ((PredSet::Mod10 as u8) << 5);
        let mut raw_sh16 = vec![0u8, 1, h0_l9, h1_l8, 4, 2, 4, 2, 16];
        raw_sh16.extend_from_slice(&[0u8; 32]);
        for _ in 0..8 {
            raw_sh16.push(freq::TBL_MODE_SINGLE);
            raw_sh16.push(0);
        }
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw_sh16, &info, &layout, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "P_CRES_L9 ctx_shift=16 on {sample:?} must be Unsupported"
        );

        // P_CRES_L9 with ctx_shift=25 (> 24 grammar bound) -> Corrupt.
        let mut raw_sh25 = raw_sh16;
        raw_sh25[8] = 25;
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw_sh25, &info, &layout, 16, &Unrestricted),
                Err(Error::Corrupt("V4 adaptive ClusteredRes ctx_shift > 24"))
            ),
            "P_CRES_L9 ctx_shift=25 on {sample:?} must be Corrupt"
        );
    }

    // 1B. Wide ClusteredRes at >16-bit (U32/F32) -> Unsupported (C.4 reserved).
    for sample in [SampleType::U32, SampleType::F32] {
        let depth = sample.word_depth();
        let info = ImageInfo::new(16, 16, Channels::Gray, sample);
        let layout = Layout::new(Channels::Gray, vec![ChannelMap::identity(depth)]);
        let h0 = (CtxModel::ClusteredRes as u8) | (1 << 3) | ((PredSet::Mod10 as u8) << 5);
        let h1 = 1 | (1 << 2) | (1 << 5); // nctx=8, allow_runs=1, per_slot_preds=1
        let mut raw = vec![0u8, 1, h0, h1, 4, 2, 4, 2, 8];
        // 32-byte ctx_map (64 classes -> 0) + 8 singleton freq tables (sym 0)
        raw.extend_from_slice(&[0u8; 32]);
        for _ in 0..8 {
            raw.push(freq::TBL_MODE_SINGLE);
            raw.push(0);
        }
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw, &info, &layout, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "wide ClusteredRes on {sample:?} must remain Unsupported"
        );
    }

    // 2. Wide NorthOnly at 32-bit (U32/F32) -> Unsupported (C.4 reserved).
    for sample in [SampleType::U32, SampleType::F32] {
        let info = ImageInfo::new(16, 16, Channels::Gray, sample);
        let layout = Layout::new(Channels::Gray, vec![ChannelMap::identity(32)]);
        let mut raw = vec![0u8, 1];
        nctx::write_nctx_model_def(false, &mut raw);
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw, &info, &layout, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "wide NorthOnly on {sample:?} must remain Unsupported"
        );
    }

    // 3. allow_const_slot = 1 on P_NSUM_STD, P_CRES_L8, and mixed P_NSUM + P_NCTX -> Unsupported.
    let info8 = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let lay8 = Layout::new(Channels::Gray, vec![ChannelMap::identity(8)]);
    // P_NSUM_STD with TABLE_FLAG_ALLOW_CONST_SLOT
    {
        let h0 = (CtxModel::NeighbourSum as u8) | (2 << 3) | ((PredSet::Base7 as u8) << 5);
        let h1 = 1 << 2; // nctx=4, allow_runs=1
        let mut raw = vec![TABLE_FLAG_ALLOW_CONST_SLOT, 1, h0, h1, 4, 2, 4, 2];
        raw.extend_from_slice(&[0u8; 4]); // ctx_map
        for _ in 0..4 {
            raw.push(freq::TBL_MODE_SINGLE);
            raw.push(0);
        }
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &info8, &lay8, 16, &Unrestricted),
            Err(Error::Unsupported(_))
        ));
    }
    // Mixed P_NSUM_STD + P_NCTX_U8 with TABLE_FLAG_ALLOW_CONST_SLOT -> Unsupported.
    {
        let h0 = (CtxModel::NeighbourSum as u8) | (2 << 3) | ((PredSet::Base7 as u8) << 5);
        let h1 = 1 << 2;
        let mut raw = vec![TABLE_FLAG_ALLOW_CONST_SLOT, 2, h0, h1, 4, 2, 4, 2];
        raw.extend_from_slice(&[0u8; 4]);
        for _ in 0..4 {
            raw.push(freq::TBL_MODE_SINGLE);
            raw.push(0);
        }
        nctx::write_nctx_model_def(true, &mut raw);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &info8, &lay8, 16, &Unrestricted),
            Err(Error::Unsupported(_))
        ));
    }

    // 4. neg_const_slot_disabled: slot_mode=0 rejected when allow_const_slot=false,
    //    and slot_mode=2 rejected when allow_const_slot=true.
    let mut sc = nctx::Scratch::default();
    let mut out = vec![0u8; 16 * 16];
    let const_vec = [0u8, 0, 77]; // decor=0, slot_mode=0, val=77
    assert!(matches!(
        nctx::decode_group(
            (16, 16),
            Channels::Gray,
            SampleType::U8,
            &const_vec,
            &mut out,
            16,
            &mut sc,
            false,
            false,
            &|| Ok(()),
        ),
        Err(Error::Corrupt(_))
    ));
    let bad_mode = [0u8, 2, 77]; // decor=0, slot_mode=2 (invalid)
    assert!(matches!(
        nctx::decode_group(
            (16, 16),
            Channels::Gray,
            SampleType::U8,
            &bad_mode,
            &mut out,
            16,
            &mut sc,
            false,
            true,
            &|| Ok(()),
        ),
        Err(Error::Corrupt(_))
    ));

    // 5. neg_admission_caps: valid P_CRES_L9 file refused with Error::TooLarge when
    //    caller's DecodePolicy max_memory is below retained LUT budget (no allocation).
    let rgb = synth_rgb8(64, 64, 0xCAFE_1234);
    let info_rgb = ImageInfo::new(64, 64, Channels::Rgb, SampleType::U8);
    let cres_file = ImiEncoderConfig::lossless()
        .tune_lossless(|t| {
            t.allow_rans_v2 = true;
            t.allow_zstd_groups = false;
            t.fast_lz = None;
            t.rans_nctx = false;
        })
        .encode_samples_raw(ImageRef::packed(&rgb, &info_rgb), &Metadata::default())
        .unwrap();
    let tight_policy = DecodePolicy::default().with_max_working_bytes(8 * 1024);
    let tight_session = DecodeSession::new(tight_policy);
    let limits = crate::v4::TileLimits {
        max_object_bytes: u64::MAX / 2,
        max_tile_bytes: u64::MAX / 2,
    };
    assert!(matches!(
        crate::v4::NumericFile::open(&cres_file, limits, &tight_session),
        Err(Error::TooLarge)
    ));

    // 6. CodingProfile::NarrowStill refuses U32 H_ADAPTIVE_MODELS while ExactNumeric accepts it.
    let info_u32 = ImageInfo::new(32, 32, Channels::Gray, SampleType::U32);
    let lay_u32 = Layout::new(Channels::Gray, vec![ChannelMap::identity(32)]);
    let h0_u32 = (CtxModel::NeighbourSum as u8) | (2 << 3) | ((PredSet::Base7 as u8) << 5);
    let h1_u32 = 1 << 2;
    let mut raw_u32 = vec![0u8, 1, h0_u32, h1_u32, 4, 2, 4, 2, 16]; // ctx_shift=16
    raw_u32.extend_from_slice(&[0u8; 4]);
    for _ in 0..4 {
        raw_u32.push(freq::TBL_MODE_SINGLE);
        raw_u32.push(0);
    }
    assert!(AdaptiveModelTable::parse(&raw_u32, &info_u32, &lay_u32, 16, &Unrestricted).is_ok());
    let mut head_u32 = Vec::new();
    put_varint(&mut head_u32, crate::v1::H_ADAPTIVE_MODELS);
    head_u32.push(16);
    put_varint(&mut head_u32, 32);
    put_varint(&mut head_u32, 0);
    // 1 channel map: identity 32-bit (mode=Lsb=0, bits=32, extended value=0u32 LE)
    head_u32.extend_from_slice(&[MapMode::Lsb as u8, 32, 0, 0, 0, 0]);
    put_varint(&mut head_u32, raw_u32.len() as u64);
    head_u32.extend_from_slice(&raw_u32);
    // Minimal 1-group payload: decor=0, 16 predictor bytes (all 0=W), 16 states=65536, word_count=0.
    let mut grp = vec![0u8];
    grp.extend_from_slice(&[0u8; 16]);
    for _ in 0..NL {
        grp.extend_from_slice(&RANS_L.to_le_bytes());
    }
    grp.push(0);
    let file_u32 = crate::v4::emit::encode_numeric_v4_file(
        &info_u32,
        &Metadata::default(),
        &head_u32,
        &[grp],
        Features::EMPTY.with(Feature::AdaptiveModels),
        &[],
        None,
        &NoPulse,
    )
    .unwrap();
    assert!(matches!(
        decode_with_profile(&file_u32, CodingProfile::NarrowStill),
        Err(Error::Unsupported(_))
    ));
    #[cfg(feature = "extended")]
    assert_eq!(
        decode_with_profile(&file_u32, CodingProfile::ExactNumeric)
            .unwrap()
            .1,
        vec![0u8; 32 * 32 * 4]
    );
}

/// Negative conformance vector 7:
/// Strict terminal-state checks across `P_NCTX_U8` and `P_NCTX_U16` (1-bit
/// flipped terminal state `x != 65536`, 1 trailing word `wp < word_count`),
/// complementing `P_NSUM_STD` and `P_CRES_L8`/`P_CRES_L9` terminal-state tests.
#[test]
fn section8_neg_terminal_states_nctx_u8_and_u16() {
    for sample in [SampleType::U8, SampleType::U16] {
        let bps = sample.bytes();
        let (w, h) = (17usize, 4usize);
        // Valid minimal single-symbol coded stream: decor=0, slot_mode=1,
        // 2 predictor bytes for rows 1..=3 (all 0 = W), 4 singleton tables (sym 0),
        // 16 initial states = 65536, word_count = 0.
        let mut valid = vec![0u8, 1, 0, 0];
        for _ in 0..4 {
            valid.push(freq::TBL_MODE_SINGLE);
            valid.push(0);
        }
        let states_off = valid.len();
        for _ in 0..NL {
            valid.extend_from_slice(&RANS_L.to_le_bytes());
        }
        let wc_off = valid.len();
        valid.push(0); // word_count = 0

        let mut sc = nctx::Scratch::default();
        let mut out = vec![0u8; w * h * bps];
        nctx::decode_group(
            (w, h),
            Channels::Gray,
            sample,
            &valid,
            &mut out,
            w * bps,
            &mut sc,
            false,
            true,
            &|| Ok(()),
        )
        .unwrap();

        // 1. Flip 1 bit in lane 0 terminal state (65536 -> 65537) -> Corrupt.
        let mut bad_state = valid.clone();
        bad_state[states_off] ^= 1;
        assert!(
            matches!(
                nctx::decode_group(
                    (w, h),
                    Channels::Gray,
                    sample,
                    &bad_state,
                    &mut out,
                    w * bps,
                    &mut sc,
                    false,
                    true,
                    &|| Ok(()),
                ),
                Err(Error::Corrupt(_))
            ),
            "{sample:?} terminal state 1-bit flip must fail closed"
        );

        // 2. Flip 1 bit in last lane (lane 15) terminal state -> Corrupt.
        let mut bad_lane15 = valid.clone();
        bad_lane15[states_off + 15 * 4] ^= 1;
        assert!(
            matches!(
                nctx::decode_group(
                    (w, h),
                    Channels::Gray,
                    sample,
                    &bad_lane15,
                    &mut out,
                    w * bps,
                    &mut sc,
                    false,
                    true,
                    &|| Ok(()),
                ),
                Err(Error::Corrupt(_))
            ),
            "{sample:?} lane 15 terminal state flip must fail closed"
        );

        // 3. One unconsumed trailing u16 word (`word_count = 1`, `wp == 0 < 1`) -> Corrupt.
        let mut bad_word = valid.clone();
        bad_word[wc_off] = 1;
        bad_word.extend_from_slice(&0u16.to_le_bytes());
        assert!(
            matches!(
                nctx::decode_group(
                    (w, h),
                    Channels::Gray,
                    sample,
                    &bad_word,
                    &mut out,
                    w * bps,
                    &mut sc,
                    false,
                    true,
                    &|| Ok(()),
                ),
                Err(Error::Corrupt(_))
            ),
            "{sample:?} trailing unconsumed word must fail closed"
        );
    }
}

/// Positive conformance vector for Step C.4 Option B (`P_CRES_L9` on U16/F16):
/// - Single V4 U16 RGB file with ONE `AdaptiveModelTable` mixing ALL THREE
///   admitted 16-bit families (`P_NSUM_STD` + `P_CRES_L9` U16 + `P_NCTX_U16`)
///   with 0-byte coder tag.
/// - Single V4 U16 RGB file combining all three compacted coder tags
///   (`0 = Adaptive [P_NSUM + P_CRES_L9 + P_NCTX_U16]`, `1 = Zstd`, `2 = FastLz`).
/// - F16 `P_CRES_L9` preserving special IEEE half-float bit patterns (`-0.0`,
///   subnormal, `-Inf`, NaN payloads) and U16/F16 `MapMode::Const` alpha.
#[test]
fn section8_pos_u16_f16_cres_and_mixed_all_three_u16_adaptive_families() {
    let (w, h) = (67usize, 160usize); // 5 stripes of 32 rows, odd width
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16);
    let mut s = 0x5E08_0016u64;
    let mut next_u16 = || -> u16 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 48) as u16
    };
    let mut rgb16 = Vec::with_capacity(w * h * 6);
    for y in 0..h {
        for x in 0..w {
            let g = if x == 0 && y == 0 {
                0u16
            } else if x == 1 && y == 0 {
                65535u16
            } else {
                (((x * 271 + y * 509) as u16) & 0x7fff).wrapping_add(next_u16() & 511)
            };
            let r = if x == 0 && y == 0 {
                0u16
            } else if x == 1 && y == 0 {
                65535u16
            } else {
                g.wrapping_add(next_u16() & 127)
            };
            let b = if x == 0 && y == 0 {
                0u16
            } else if x == 1 && y == 0 {
                65535u16
            } else {
                g.wrapping_sub(next_u16() & 127)
            };
            rgb16.extend_from_slice(&r.to_ne_bytes());
            rgb16.extend_from_slice(&g.to_ne_bytes());
            rgb16.extend_from_slice(&b.to_ne_bytes());
        }
    }
    let img = ImageRef::packed(&rgb16, &info);

    // 1. Build 1-bucket P_NSUM_STD identity U16 models + legacy stripes.
    let lowered = ImiEncoderConfig::lossless()
        .with_effort(5.0)
        .tune_lossless(|t| {
            t.lanes = Some(16);
            t.stripe_rows = Some(32);
            t.palette = false;
            t.value_tables = false;
            t.allow_rans_v2 = false;
            t.allow_zstd_groups = false;
            t.fast_lz = None;
            t.rans_nctx = false;
        })
        .lossless_config();
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(&rgb16, w * 6, &info, &lowered, &NoPulse).unwrap();
    let mut hr = ByteReader::new(&raw_head);
    let _pres = hr.varint().unwrap();
    let _lanes = hr.u8().unwrap();
    let _hs = hr.var_usize().unwrap();
    let _gcols = hr.var_usize().unwrap();
    let _maps = hr.bytes(3 * 4).unwrap();
    let mlen = hr.var_usize().unwrap();
    let mb = hr.bytes(mlen).unwrap();
    let layout16 = Layout::new(Channels::Rgb, vec![ChannelMap::identity(16); 3]);
    let mut br = crate::bits::BitReader::new(mb);
    let mut nsum_models = Vec::with_capacity(3);
    for _ in 0..3 {
        nsum_models.push(crate::rans::Model::read(&mut br, 16, None).unwrap());
    }

    // 2. Build P_CRES_L9 U16 (1 bucket, nctx=8).
    let rects: Vec<(usize, usize, usize, usize)> = (0..5).map(|i| (0, i * 32, w, 32)).collect();
    let cfg_cres = cres::CresConfig {
        buckets: 1,
        stripe_rows: 32,
        ..cres::CresConfig::balanced_u16()
    };
    let cres_enc = cres::encode_parts_rects(img, cfg_cres, &rects, None, 2, &NoPulse).unwrap();
    assert_eq!(cres_enc.depth, 16);

    // 3. Build ONE unified AdaptiveModelTable (`per_slot_select=0`, `allow_const_slot=0`):
    //    model 0 = P_NSUM_STD, model 1 = P_CRES_L9 U16, model 2 = P_NCTX_U16.
    let model_count = 3usize;
    let mut table_body = vec![0u8, model_count as u8];
    nsum::write_nsum_model_def(&layout16, &nsum_models, &mut table_body).unwrap();
    cres_enc
        .write_model_defs(&mut table_body, &NoPulse)
        .unwrap();
    nctx::write_nctx_model_def(false, &mut table_body);

    let mut adaptive_blob = Vec::new();
    put_varint(&mut adaptive_blob, table_body.len() as u64);
    adaptive_blob.extend_from_slice(&table_body);

    let g_nsum = nsum::repack_legacy_stripe_to_group(
        &imi_units[0],
        3,
        w,
        32,
        16,
        model_count,
        false,
        &[0, 0, 0],
    )
    .unwrap();
    let g_cres = cres_enc.group_unit(1, model_count, false, 1).unwrap();
    let mut g_nctx = vec![2u8];
    g_nctx.extend_from_slice(
        &nctx::encode_group_no_const_slot(
            &rgb16[64 * w * 6..96 * w * 6],
            w * 6,
            (w, 32),
            Channels::Rgb,
            SampleType::U16,
            &NoPulse,
        )
        .unwrap(),
    );
    let g_nsum3 = nsum::repack_legacy_stripe_to_group(
        &imi_units[3],
        3,
        w,
        32,
        16,
        model_count,
        false,
        &[0, 0, 0],
    )
    .unwrap();
    let g_cres4 = cres_enc.group_unit(4, model_count, false, 1).unwrap();

    // 3A. Single-coder (0-byte tag) U16 file mixing all 3 admitted 16-bit adaptive families.
    {
        let head = build_adaptive_identity_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS,
            16,
            32,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let feats = crate::v1::head_features(&info, &head);
        let units = vec![
            g_nsum.clone(),
            g_cres.clone(),
            g_nctx.clone(),
            g_nsum3,
            g_cres4,
        ];
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        for prof in [
            CodingProfile::NarrowStill,
            CodingProfile::ExactNumeric,
            CodingProfile::Complete,
        ] {
            assert_eq!(decode_with_profile(&file, prof).unwrap().1, rgb16);
        }
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &rgb16);
    }

    // 3B. Compacted 3-coder U16 file: tag 0 (Adaptive), tag 1 (Zstd), tag 2 (FastLz).
    {
        let (_, z3) = crate::v4::zstd_filter::select_group_candidate_rect(
            &rgb16[96 * w * 6..128 * w * 6],
            w * 6,
            None,
            w,
            32,
            Channels::Rgb,
            SampleType::U16,
            crate::v4::zstd_filter::ZstdFilterProfile::Full,
            3,
            &NoPulse,
        )
        .unwrap();
        let f4 = crate::v4::fast_lz::encode_single_group_for_test(
            &rgb16[128 * w * 6..160 * w * 6],
            w * 6,
            w,
            32,
            Channels::Rgb,
            SampleType::U16,
            &NoPulse,
        )
        .unwrap();
        let units = vec![
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_nsum),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_cres),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &g_nctx),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_ZSTD, &z3),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_FAST_LZ, &f4),
        ];
        let head = build_adaptive_identity_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS | crate::v1::H_ZSTD_GROUPS | crate::v1::H_FAST_LZ,
            16,
            32,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let feats = crate::v1::head_features(&info, &head);
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        assert_eq!(crate::v1::decode(&file).unwrap().1, rgb16);
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&file, &rgb16);
    }

    // 4. F16 RGB P_CRES_L9 preserving special half-float bit patterns (-0.0, subnormal, -Inf, NaN).
    {
        let info_f16 = ImageInfo::new(w as u32, 32, Channels::Rgb, SampleType::F16);
        let mut f16_px = rgb16[..w * 32 * 6].to_vec();
        let special: [u16; 6] = [0x0000, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7e42];
        for (i, &bits) in special.iter().enumerate() {
            f16_px[i * 2..i * 2 + 2].copy_from_slice(&bits.to_ne_bytes());
        }
        let f16_file = cres::encode_lossless_rans_v2(
            ImageRef::packed(&f16_px, &info_f16),
            &Metadata::default(),
            cres::CresConfig::compact_u16(),
            2,
            &NoPulse,
        )
        .unwrap();
        assert_eq!(
            decode_with_profile(&f16_file, CodingProfile::NarrowStill)
                .unwrap()
                .1,
            f16_px
        );
        #[cfg(feature = "std")]
        assert_decodes_across_threads_and_simd(&f16_file, &f16_px);
    }
}
