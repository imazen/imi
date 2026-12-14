//! Conformance test suite for V4 Tag 1 (Zstd filter groups) and Tag 2 (Fast-LZ
//! groups), corresponding to `SPEC_V4.md` Section 12.
//!
//! Runs every committed positive `.imi` vector across:
//! - every `archmage` SIMD token permutation (`scalar`, SSE/AVX2/AVX-512 on x86_64,
//!   NEON on AArch64, `simd128` on `wasm32-wasip1`);
//! - whole-image decode (`imij::decode`) with exact XXH3-128 pixel digest check;
//! - strided decode (`DecodeSession::decode_into`) with sentinel padding preservation;
//! - row-by-row streaming decode (`StreamDecoder`);
//! - `1/2/4/8` worker threads (`decode_into_threads`) on multi-group files (native);
//! - `CodingProfile` admission (`ExactNumeric`, `Complete`, `NarrowStill`, `Fixed8x8Photo`).
//!
//! Runs every committed negative `.imi` vector and asserts the exact expected
//! error class (`Corrupt`, `Unsupported`, `TooLarge`) with zero panics across
//! `decode`, `DecodeSession`, and `StreamDecoder`.
#![forbid(unsafe_code)]

#[path = "common/v4_byte_filter_manifest.rs"]
mod manifest;

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::v4::CodingProfile;
use imij::{Channels, Error, FrameDecoder, SampleType, StreamDecoder};
use manifest::{INTER_NEG_VECTORS, INTER_POS_VECTORS, NEG_VECTORS, NegError, POS_VECTORS};
use xxhash_rust::xxh3::xxh3_128;

fn channels_from_code(code: u8) -> Channels {
    match code {
        1 => Channels::Gray,
        2 => Channels::GrayAlpha,
        3 => Channels::Rgb,
        4 => Channels::Rgba,
        5 => Channels::Cmyk,
        6 => Channels::Oklab,
        7 => Channels::OklabAlpha,
        8 => Channels::Scalar,
        _ => panic!("unknown channel code {code}"),
    }
}

fn sample_from_code(code: u8) -> SampleType {
    match code {
        0 => SampleType::U8,
        1 => SampleType::U16,
        2 => SampleType::F16,
        3 => SampleType::U32,
        4 => SampleType::I32,
        5 => SampleType::F32,
        6 => SampleType::I8,
        7 => SampleType::I16,
        8 => SampleType::U64,
        9 => SampleType::I64,
        10 => SampleType::F64,
        _ => panic!("unknown sample code {code}"),
    }
}

fn matches_neg(expect: NegError, err: &Error) -> bool {
    matches!(
        (expect, err),
        (NegError::Corrupt, Error::Corrupt(_))
            | (NegError::Unsupported, Error::Unsupported(_))
            | (NegError::TooLarge, Error::TooLarge)
    )
}

#[test]
fn positive_vectors_match_expected_xxh3_across_all_simd_tiers() {
    assert!(!POS_VECTORS.is_empty());
    // Every committed vector must remain well below the 30 KiB size budget.
    for v in POS_VECTORS {
        assert!(
            v.bytes.len() < 30_720,
            "vector {} is {} bytes (>= 30 KiB)",
            v.name,
            v.bytes.len()
        );
    }

    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        for v in POS_VECTORS {
            #[cfg(not(feature = "extended"))]
            if v.extended {
                let err = imij::decode(v.bytes)
                    .expect_err(&format!("{} must fail without extended", v.name));
                assert!(
                    matches!(err, Error::Unsupported(_)),
                    "{} without extended: expected Unsupported, got {err:?}",
                    v.name
                );
                continue;
            }

            let (info, px) = imij::decode(v.bytes)
                .unwrap_or_else(|e| panic!("{} failed on {perm}: {e:?}", v.name));
            assert_eq!(info.width, v.width, "{} width on {perm}", v.name);
            assert_eq!(info.height, v.height, "{} height on {perm}", v.name);
            assert_eq!(
                info.channels,
                channels_from_code(v.channels_code),
                "{} channels on {perm}",
                v.name
            );
            assert_eq!(
                info.sample,
                sample_from_code(v.sample_code),
                "{} sample on {perm}",
                v.name
            );
            let got_hash = xxh3_128(&px);
            assert_eq!(
                got_hash, v.xxh3_128,
                "{} XXH3-128 mismatch on {perm}: got {got_hash:032x}, want {:032x}",
                v.name, v.xxh3_128
            );
        }
    });
    assert!(report.permutations_run >= 1);
}

#[test]
fn positive_vectors_match_across_strided_stream_profile_and_threads() {
    for v in POS_VECTORS {
        #[cfg(not(feature = "extended"))]
        if v.extended {
            continue;
        }

        let (info, packed) = imij::decode(v.bytes)
            .unwrap_or_else(|e| panic!("{} baseline decode failed: {e:?}", v.name));
        assert_eq!(xxh3_128(&packed), v.xxh3_128, "{}", v.name);

        // 1. Strided decode preserving sentinel padding bytes after every row.
        let rb = info.row_bytes();
        let pad = 17usize;
        let stride = rb + pad;
        let h = info.height as usize;
        let mut strided = vec![0x5au8; h * stride];
        let mut sess = DecodeSession::new(DecodePolicy::default());
        let got_info = sess
            .decode_into(v.bytes, &mut strided, stride)
            .unwrap_or_else(|e| panic!("{} strided decode failed: {e:?}", v.name));
        assert_eq!(got_info, info, "{}", v.name);
        for y in 0..h {
            assert_eq!(
                &strided[y * stride..y * stride + rb],
                &packed[y * rb..(y + 1) * rb],
                "{} strided row {y}",
                v.name
            );
            assert!(
                strided[y * stride + rb..(y + 1) * stride]
                    .iter()
                    .all(|&b| b == 0x5a),
                "{} strided padding clobbered on row {y}",
                v.name
            );
        }

        // 2. Row-by-row StreamDecoder.
        let mut stream = StreamDecoder::new(v.bytes)
            .unwrap_or_else(|e| panic!("{} StreamDecoder::new failed: {e:?}", v.name));
        let mut row_buf = vec![0u8; rb];
        let mut streamed = Vec::with_capacity(packed.len());
        while stream
            .next_row(&mut row_buf)
            .unwrap_or_else(|e| panic!("{} StreamDecoder::next_row failed: {e:?}", v.name))
        {
            streamed.extend_from_slice(&row_buf);
        }
        assert_eq!(streamed, packed, "{} StreamDecoder mismatch", v.name);

        // 3. CodingProfile checks (SPEC_V4.md §12.1).
        for profile in [CodingProfile::ExactNumeric, CodingProfile::Complete] {
            let mut ps = DecodeSession::new(DecodePolicy::default().with_v4_profile(profile));
            let (_, ppx) = ps
                .decode(v.bytes)
                .unwrap_or_else(|e| panic!("{} profile {profile:?} failed: {e:?}", v.name));
            assert_eq!(ppx, packed, "{} profile {profile:?}", v.name);
        }
        let narrow_ok = matches!(
            info.channels,
            Channels::Gray | Channels::GrayAlpha | Channels::Rgb | Channels::Rgba
        ) && matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::F16
        );
        let mut ns =
            DecodeSession::new(DecodePolicy::default().with_v4_profile(CodingProfile::NarrowStill));
        if narrow_ok {
            let (_, npx) = ns
                .decode(v.bytes)
                .unwrap_or_else(|e| panic!("{} NarrowStill failed: {e:?}", v.name));
            assert_eq!(npx, packed, "{} NarrowStill", v.name);
        } else {
            assert!(
                matches!(ns.decode(v.bytes), Err(Error::Unsupported(_))),
                "{} NarrowStill must reject non-narrow format",
                v.name
            );
        }
        let mut fs = DecodeSession::new(
            DecodePolicy::default().with_v4_profile(CodingProfile::Fixed8x8Photo),
        );
        assert!(
            matches!(fs.decode(v.bytes), Err(Error::Unsupported(_))),
            "{} Fixed8x8Photo must reject lossless",
            v.name
        );

        // 4. Multi-thread decode (1/2/4/8 workers) on multi-group vectors (native).
        #[cfg(not(target_family = "wasm"))]
        if v.multi_group {
            for threads in [1usize, 2, 4, 8] {
                let mut out = vec![0xa5u8; h * stride];
                let tinfo = imij::decode_into_threads(v.bytes, &mut out, stride, threads)
                    .unwrap_or_else(|e| panic!("{} threads={threads} failed: {e:?}", v.name));
                assert_eq!(tinfo, info);
                for y in 0..h {
                    assert_eq!(
                        &out[y * stride..y * stride + rb],
                        &packed[y * rb..(y + 1) * rb],
                        "{} threads={threads} row {y}",
                        v.name
                    );
                    assert!(
                        out[y * stride + rb..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0xa5),
                        "{} threads={threads} padding clobbered",
                        v.name
                    );
                }
            }
        }
    }
}

#[test]
fn negative_vectors_fail_with_exact_expected_error_class() {
    assert!(!NEG_VECTORS.is_empty());
    for v in NEG_VECTORS {
        assert!(
            v.bytes.len() < 30_720,
            "negative vector {} is {} bytes (>= 30 KiB)",
            v.name,
            v.bytes.len()
        );

        // Under baseline builds without `extended`, outer header admission
        // (SPEC_V4.md §12.4 step 1) rejects SampleType::U32 as Unsupported
        // before DATA setup validation is reached.
        let expect = {
            #[cfg(not(feature = "extended"))]
            if v.name == "neg_t1_setup_u32" {
                NegError::Unsupported
            } else {
                v.expect
            }
            #[cfg(feature = "extended")]
            {
                v.expect
            }
        };

        // Bit 37 (`ParametricCicp`) and bit 38 (`Planar`) are now assigned;
        // lift the legacy `neg_setup_unknown_feat37` vector in-memory to the
        // first unassigned feature bit (bit 39: byte 16 `0x06` -> `0x12`)
        // without modifying binary fixtures.
        let owned_bytes;
        let bytes: &[u8] = if v.name == "neg_setup_unknown_feat37" {
            let mut patched = v.bytes.to_vec();
            assert_eq!(patched[16], 0x06);
            patched[16] = 0x12; // (1 << 36) | (1 << 39)
            owned_bytes = patched;
            &owned_bytes
        } else {
            v.bytes
        };

        // 1. Whole-image decode
        let err = imij::decode(bytes).expect_err(&format!(
            "negative vector {} unexpectedly succeeded",
            v.name
        ));
        assert!(
            matches_neg(expect, &err),
            "negative vector {}: expected {:?}, got {err:?}",
            v.name,
            expect
        );

        // 2. DecodeSession decode
        let mut sess = DecodeSession::new(DecodePolicy::default());
        let serr = sess
            .decode(bytes)
            .expect_err(&format!("negative vector {} succeeded in session", v.name));
        assert!(
            matches_neg(expect, &serr),
            "negative vector {} (session): expected {:?}, got {serr:?}",
            v.name,
            expect
        );

        // 3. StreamDecoder must also fail with the exact same error class (never panic).
        let stream_res: Result<(), Error> = (|| {
            let mut s = StreamDecoder::new(bytes)?;
            let rb = s.info().row_bytes();
            let mut row = vec![0u8; rb];
            while s.next_row(&mut row)? {}
            Ok(())
        })();
        let st_err = stream_res.expect_err(&format!(
            "negative vector {} unexpectedly succeeded in StreamDecoder",
            v.name
        ));
        assert!(
            matches_neg(expect, &st_err),
            "negative vector {} (StreamDecoder): expected {:?}, got {st_err:?}",
            v.name,
            expect
        );
    }
}

#[test]
fn caller_output_invalid_extent_returns_invalid_input() {
    let v = POS_VECTORS
        .iter()
        .find(|v| v.name == "t1_k0_rgb8_raw_planes")
        .unwrap();
    let rb = v.width as usize * 3;
    let mut sess = DecodeSession::new(DecodePolicy::default());
    let mut short = vec![0u8; rb * v.height as usize - 1];
    assert!(matches!(
        sess.decode_into(v.bytes, &mut short, rb),
        Err(Error::InvalidInput(_))
    ));
    let mut wide_enough = vec![0u8; rb * v.height as usize];
    assert!(matches!(
        sess.decode_into(v.bytes, &mut wide_enough, rb - 1),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn tight_working_memory_policy_refuses_before_decode_as_too_large() {
    for name in ["t1_k0_rgb8_raw_planes", "t2_f1_pgd_rgb8_misa_heavy"] {
        let v = POS_VECTORS.iter().find(|v| v.name == name).unwrap();
        let mut sess = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(4096));
        assert!(
            matches!(sess.decode(v.bytes), Err(Error::TooLarge)),
            "{name} should fail TooLarge under 4 KiB working budget"
        );
    }
}

#[test]
fn inter_positive_vectors_match_expected_xxh3_across_simd_strided_and_threads() {
    assert!(!INTER_POS_VECTORS.is_empty());
    for v in INTER_POS_VECTORS {
        assert!(
            v.bytes.len() < 30_720,
            "inter vector {} is {} bytes (>= 30 KiB)",
            v.name,
            v.bytes.len()
        );
    }

    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        for v in INTER_POS_VECTORS {
            #[cfg(not(feature = "extended"))]
            if v.extended {
                let res = (|| -> Result<(), Error> {
                    let mut dec = FrameDecoder::new(v.bytes)?;
                    let info = dec.info().clone();
                    let mut buf = vec![0u8; info.row_bytes() * info.height as usize];
                    while dec.next_frame()?.is_some() {
                        dec.decode_into(&mut buf, info.row_bytes(), 1)?;
                    }
                    Ok(())
                })();
                let err = res.expect_err(&format!("{} must fail without extended", v.name));
                assert!(
                    matches!(err, Error::Unsupported(_)),
                    "{} without extended: expected Unsupported, got {err:?}",
                    v.name
                );
                continue;
            }

            let mut dec = FrameDecoder::new(v.bytes)
                .unwrap_or_else(|e| panic!("{} FrameDecoder::new on {perm}: {e:?}", v.name));
            let info = dec.info().clone();
            assert_eq!(info.width, v.width, "{} width", v.name);
            assert_eq!(info.height, v.height, "{} height", v.name);
            assert_eq!(
                info.channels,
                channels_from_code(v.channels_code),
                "{}",
                v.name
            );
            assert_eq!(info.sample, sample_from_code(v.sample_code), "{}", v.name);
            let rb = info.row_bytes();
            let h = info.height as usize;
            let stride = rb + 13;
            let mut canvas = vec![0x5Au8; h * stride];

            for (fi, &want_hash) in [v.frame0_xxh3_128, v.frame1_xxh3_128].iter().enumerate() {
                let hdr = dec
                    .next_frame()
                    .unwrap_or_else(|e| panic!("{} f{fi} next_frame on {perm}: {e:?}", v.name))
                    .expect("expected 2 animation frames");
                assert_eq!(hdr.index, fi);
                assert_eq!(hdr.uses_previous, fi == 1);
                dec.decode_into(&mut canvas, stride, 1)
                    .unwrap_or_else(|e| panic!("{} f{fi} decode on {perm}: {e:?}", v.name));
                let mut packed = Vec::with_capacity(h * rb);
                for y in 0..h {
                    packed.extend_from_slice(&canvas[y * stride..y * stride + rb]);
                    assert!(
                        canvas[y * stride + rb..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0x5A),
                        "{} f{fi} strided padding clobbered on {perm}",
                        v.name
                    );
                }
                assert_eq!(
                    xxh3_128(&packed),
                    want_hash,
                    "{} f{fi} XXH3-128 mismatch on {perm}",
                    v.name
                );
            }
            assert!(dec.next_frame().unwrap().is_none());
        }
    });
    assert!(report.permutations_run >= 1);

    // Multi-thread decode (1/2/4/8 workers) on multi-group inter vectors (native).
    #[cfg(not(target_family = "wasm"))]
    for v in INTER_POS_VECTORS.iter().filter(|v| v.multi_group) {
        #[cfg(not(feature = "extended"))]
        if v.extended {
            continue;
        }
        for threads in [1usize, 2, 4, 8] {
            let mut dec = FrameDecoder::new(v.bytes).unwrap();
            let info = dec.info().clone();
            let rb = info.row_bytes();
            let h = info.height as usize;
            let stride = rb + 17;
            let mut canvas = vec![0xA5u8; h * stride];
            for (fi, &want_hash) in [v.frame0_xxh3_128, v.frame1_xxh3_128].iter().enumerate() {
                assert!(dec.next_frame().unwrap().is_some());
                dec.decode_into(&mut canvas, stride, threads)
                    .unwrap_or_else(|e| panic!("{} f{fi} t{threads}: {e:?}", v.name));
                let mut packed = Vec::with_capacity(h * rb);
                for y in 0..h {
                    packed.extend_from_slice(&canvas[y * stride..y * stride + rb]);
                    assert!(
                        canvas[y * stride + rb..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0xA5),
                        "{} f{fi} t{threads} padding clobbered",
                        v.name
                    );
                }
                assert_eq!(xxh3_128(&packed), want_hash, "{} f{fi} t{threads}", v.name);
            }
        }
    }
}

#[test]
fn inter_negative_vectors_fail_with_exact_expected_error_class() {
    assert!(!INTER_NEG_VECTORS.is_empty());
    for v in INTER_NEG_VECTORS {
        assert!(
            v.bytes.len() < 30_720,
            "inter negative vector {} is {} bytes (>= 30 KiB)",
            v.name,
            v.bytes.len()
        );
        let res = (|| -> Result<(), Error> {
            let mut dec = FrameDecoder::new(v.bytes)?;
            let info = dec.info().clone();
            let rb = info.row_bytes();
            let mut canvas = vec![0u8; rb * info.height as usize];
            while dec.next_frame()?.is_some() {
                dec.decode_into(&mut canvas, rb, 1)?;
            }
            Ok(())
        })();
        let err = res.expect_err(&format!(
            "inter negative vector {} unexpectedly succeeded",
            v.name
        ));
        assert!(
            matches_neg(v.expect, &err),
            "inter negative vector {}: expected {:?}, got {err:?}",
            v.name,
            v.expect
        );
    }
}
