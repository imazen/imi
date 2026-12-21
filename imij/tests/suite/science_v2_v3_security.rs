//! Comprehensive V4 science v2/v3, big-CBOR, bomb-security, and RawBytes hint tests:
//! - >20 MiB Zstd-compressed CBOR round-trip via `CborWriter` + `metadata_pack` Mode 2
//! - >100,000-entry `cATG` v2 with >100 KiB strings, `""`, `'\0'`, raw bytes, 5+ planes
//! - `cALB` v3 exact `u64`/`i64` valid bounds above `2^53`, bitwise float `NaN` vs `FloatBits` null,
//!   and `Feature::Planar` `mask_plane` validation
//! - O(1) `SecurityProfile::WebUntrusted` rejection via `HEADER_RESOURCE_HINT = 8` (`Error::TooLarge`)
//! - Deceptive understated `HEADER_RESOURCE_HINT = 8` rejection (`Error::Corrupt`)
//! - Zip-bomb `max_expansion_ratio` rejection (`Error::TooLarge`) before allocation
//! - `LosslessTuning::raw_bytes_only` (`G6`) across Zstd and Fast LZ

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::science::{
    Category, CborEvent, CborMapBuilder, CborWriter, ChannelCalibration, FloatBitsNodata,
    IntegerNodata, IntegerValidRange, ScienceRecords, StructuredFormat, StructuredMetadata,
};
use imij::v4::FastLzPreset;
use imij::{
    Channels, Error, ImageInfo, ImageRef, ImiEncoderConfig, LosslessTuning, Metadata,
    MetadataLimits, PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, ResourceHint,
    ResourceProfileTier, SampleType, SecurityProfile, decode_planar, encode_planar,
};

#[test]
fn big_cbor_over_20mib_roundtrips_mode2_zstd_and_rejects_web_untrusted_o1() {
    // Build a >20 MiB deterministic CBOR document (~22 MiB uncompressed) that
    // compresses tightly via metadata_pack Mode 2 (zenzstd).
    let mut w = CborWriter::with_capacity(24 << 20);
    let mut root = CborMapBuilder::new();
    root.insert("schema", |w| w.write_text("big-cbor-test/v1"));
    root.insert("rows", |w| {
        let count = 250_000usize;
        w.write_array_header(count);
        for i in 0..count {
            // ~112 bytes per entry => ~22.4 MiB total uncompressed CBOR.
            w.write_map_header(3);
            w.write_text("i");
            w.write_unsigned(i as u64);
            w.write_text("v");
            w.write_f64((i as f64) * 0.25);
            w.write_text("label");
            let s = format!(
                "specimen_record_group_{:04}_channel_{:02}_measurement_payload_value_{:06}",
                i / 1000,
                i % 16,
                i
            );
            w.write_text(&s);
        }
    });
    root.finish(&mut w).unwrap();
    let raw_cbor = w.into_bytes();
    assert!(
        raw_cbor.len() > 20 << 20,
        "expected >20 MiB raw CBOR, got {}",
        raw_cbor.len()
    );

    let info = ImageInfo::new(4, 4, Channels::Scalar, SampleType::U8);
    let pixels = vec![7u8; 16];
    let mut rec = ScienceRecords::default();
    rec.structured.push(StructuredMetadata::new(
        "imi-big-cbor",
        StructuredFormat::Cbor,
        raw_cbor.clone(),
    ));
    let mut meta = Metadata::default();
    rec.write_metadata(&info, &mut meta).unwrap();

    // Verify sMDT selected metadata_pack Mode 2 (Zstd) and compressed dramatically.
    let smdt_chunk = meta.chunks().iter().find(|c| c.tag == *b"sMDT").unwrap();
    assert!(
        smdt_chunk.data.len() < 4 << 20,
        "Mode 2 Zstd should shrink >20 MiB CBOR below 4 MiB, got {}",
        smdt_chunk.data.len()
    );

    let file = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&pixels, &info), &meta)
        .unwrap();

    // Auto-emitted HEADER_RESOURCE_HINT = 8 must be present and Extended tier.
    let hdr = imij::header(&file).unwrap();
    let hint = hdr
        .resource_hint
        .expect("auto-emitted HEADER_RESOURCE_HINT");
    assert!(hint.total_metadata_raw_bytes().unwrap() > 20 << 20);
    assert!(hint.max_single_metadata_raw_bytes().unwrap() > 20 << 20);
    assert_eq!(hint.profile_tier(), Some(ResourceProfileTier::Extended));

    // O(1) rejection under SecurityProfile::WebUntrusted at header parse — even
    // when the file is truncated right after the header (no metadata bytes read)!
    let mut web_session = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::WebUntrusted),
    );
    let truncated_after_header = &file[..64.min(file.len())];
    assert_eq!(
        web_session.decode(truncated_after_header),
        Err(Error::TooLarge.into())
    );
    let mut web_session2 = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::WebUntrusted),
    );
    assert_eq!(web_session2.decode(&file), Err(Error::TooLarge.into()));

    // Passes under SecurityProfile::LocalTrusted & Unbounded.
    for profile in [SecurityProfile::LocalTrusted, SecurityProfile::Unbounded] {
        let mut session =
            DecodeSession::new(DecodePolicy::default().with_security_profile(profile));
        let mut out_px = Vec::new();
        let (dec_info, dec_meta) = session
            .decode_reader(file.as_slice(), |_, _, row| {
                out_px.extend_from_slice(row);
                Ok(())
            })
            .unwrap();
        assert_eq!(out_px, pixels);
        let back = ScienceRecords::from_metadata_with_limits(
            &dec_info,
            &dec_meta,
            profile.metadata_limits(),
        )
        .unwrap();
        assert_eq!(back.structured.len(), 1);
        assert_eq!(back.structured[0].data.len(), raw_cbor.len());
        assert_eq!(back.structured[0].data, raw_cbor);

        // Validate the expanded >20 MiB CBOR through CborReader under the profile's limits.
        let mut cbor = back.structured[0]
            .cbor_events(profile.metadata_limits().cbor_limits())
            .unwrap();
        assert_eq!(cbor.next_event().unwrap(), Some(CborEvent::Map(2)));
        assert_eq!(cbor.next_event().unwrap(), Some(CborEvent::Key("rows")));
        assert_eq!(cbor.next_event().unwrap(), Some(CborEvent::Array(250_000)));
        // Consume cleanly to EOF.
        while cbor.next_event().unwrap().is_some() {}
        // ScienceRecords::from_metadata_with_limits under WebUntrusted returns TooLarge (not Corrupt).
        assert_eq!(
            ScienceRecords::from_metadata_with_limits(
                &dec_info,
                &dec_meta,
                SecurityProfile::WebUntrusted.metadata_limits()
            ),
            Err(Error::TooLarge)
        );
    }

    // Plain imij::probe uses safe default limits (16 MiB) and rejects in O(1) via HEADER_RESOURCE_HINT.
    assert_eq!(imij::probe(&file), Err(Error::TooLarge.into()));
}

#[test]
fn catg_v2_over_100k_entries_long_empty_nul_raw_bytes_and_planar() {
    // 1. >100,000 entries with >100 KiB strings, "" empty string, and '\0' bytes!
    let info = ImageInfo::new(4, 4, Channels::Scalar, SampleType::U32);
    let mut entries = Vec::with_capacity(105_000);
    entries.push(Category::new_unsigned(1).with_name(""));
    entries.push(Category::new_unsigned(2).with_name("has\0embedded\0nul"));
    entries.push(Category::new_unsigned(3).with_name("L".repeat(120 * 1024)));
    for i in 4..=105_000u64 {
        entries.push(Category::new_unsigned(i).with_name(format!("cls_{i}")));
    }
    let mut rec = ScienceRecords::default();
    rec.categories.push(entries.clone());

    let mut meta = Metadata::default();
    rec.write_metadata(&info, &mut meta).unwrap();
    let catg = meta.chunks().iter().find(|c| c.tag == *b"cATG").unwrap();
    assert_eq!(catg.data[0], 1, "must emit cATG v1");
    assert_eq!(catg.data[1], 1, "1 channel");
    // DenseUnsigned + Mode 2 Zstd compresses 105k entries + 120 KiB string tightly!
    assert!(
        catg.data.len() < 400 * 1024,
        "got {} bytes",
        catg.data.len()
    );

    let back = ScienceRecords::from_metadata_with_limits(
        &info,
        &meta,
        SecurityProfile::LocalTrusted.metadata_limits(),
    )
    .unwrap();
    assert_eq!(back.categories[0].len(), 105_000);
    assert_eq!(back.categories[0][0].unsigned_value, Some(1));
    assert_eq!(back.categories[0][0].name.as_deref(), Some(""));
    assert_eq!(
        back.categories[0][1].name.as_deref(),
        Some("has\0embedded\0nul")
    );
    assert_eq!(
        back.categories[0][2].name.as_ref().unwrap().len(),
        120 * 1024
    );
    assert_eq!(back.categories[0][104_999].unsigned_value, Some(105_000));
    assert_eq!(back, rec);

    // String limit enforcement returns TooLarge (not Corrupt).
    let tight_str = MetadataLimits::from_profile(SecurityProfile::LocalTrusted)
        .with_max_string_bytes(64 * 1024);
    assert_eq!(
        ScienceRecords::from_metadata_with_limits(&info, &meta, tight_str),
        Err(Error::TooLarge)
    );

    // 2. Raw bytes flag (arbitrary non-UTF-8 bytes) + SparseUnsigned (u64::MAX) + SparseSigned + DenseSigned
    let planar_info = PlanarInfo::new(
        4,
        4,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::U64),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::I64),
            PlaneSpec::new(PlanarRole::Generic(2), SampleType::I32),
            PlaneSpec::new(PlanarRole::Generic(3), SampleType::U8),
            PlaneSpec::new(PlanarRole::Generic(4), SampleType::U16),
        ],
    );
    let mut prec = ScienceRecords::default();
    let mut sparse_u = Category::new_unsigned(u64::MAX).with_raw_name(vec![0xff, 0x00, 0xfe]);
    sparse_u.color = Some([1, 2, 3, 65535]); // 16-bit color
    sparse_u.description = Some("max unsigned key".into());
    prec.categories = vec![
        vec![Category::new_unsigned(0).with_raw_name(vec![]), sparse_u],
        vec![
            Category::new(i64::MIN).with_raw_name(vec![0x80, 0x81]),
            Category::new(i64::MAX).with_raw_name(vec![0x7f]),
        ],
        vec![
            Category::new(-2).with_raw_name(vec![b'a', 0, b'b']),
            Category::new(-1).with_raw_name(vec![b'c']),
            Category::new(0).with_raw_name(vec![]),
        ],
        vec![], // Empty non-categorical plane
        vec![Category::new_unsigned(1).with_raw_name(vec![0xde, 0xad, 0xbe, 0xef])],
    ];
    let mut pmeta = Metadata::default();
    prec.write_planar_metadata(&planar_info, &mut pmeta)
        .unwrap();
    let pback = ScienceRecords::from_planar_metadata(
        &planar_info,
        &pmeta,
        SecurityProfile::LocalTrusted.metadata_limits(),
    )
    .unwrap();
    assert_eq!(pback, prec);
}

#[test]
fn calb_v3_exact_64bit_bounds_bitwise_float_null_and_planar_mask_plane() {
    // 1. Exact u64 & i64 valid_min / valid_max above 2^53 (zero binary64 rounding).
    let u64_info = ImageInfo::new(2, 2, Channels::Scalar, SampleType::U64);
    let big_u = (1u64 << 53) + 1;
    let mut ucal = ChannelCalibration::default();
    ucal.integer_nodata = Some(IntegerNodata::Unsigned(vec![u64::MAX]));
    ucal.integer_valid_range = Some(IntegerValidRange::Unsigned {
        min: Some(big_u),
        max: Some(big_u + 2),
    });
    let mut urec = ScienceRecords::default();
    urec.calibration.push(ucal);
    let mut umeta = Metadata::default();
    urec.write_metadata(&u64_info, &mut umeta).unwrap();
    assert_eq!(umeta.chunks()[0].tag, *b"cALB");
    assert_eq!(umeta.chunks()[0].data[0], 1, "must emit cALB v1");
    let uback = ScienceRecords::from_metadata(&u64_info, &umeta).unwrap();
    assert_eq!(uback, urec);
    let cal = &uback.calibration[0];
    assert!(cal.is_missing_u64(big_u - 1));
    assert!(!cal.is_missing_u64(big_u));
    assert!(!cal.is_missing_u64(big_u + 1));
    assert!(!cal.is_missing_u64(big_u + 2));
    assert!(cal.is_missing_u64(big_u + 3));
    assert!(cal.is_missing_u64(u64::MAX));

    let i64_info = ImageInfo::new(2, 2, Channels::Scalar, SampleType::I64);
    let big_i = -(1i64 << 53) - 3;
    let mut ical = ChannelCalibration::default();
    ical.integer_nodata = Some(IntegerNodata::Signed(vec![i64::MIN]));
    ical.integer_valid_range = Some(IntegerValidRange::Signed {
        min: Some(big_i),
        max: Some(big_i + 1),
    });
    let mut irec = ScienceRecords::default();
    irec.calibration.push(ical);
    let mut imeta = Metadata::default();
    irec.write_metadata(&i64_info, &mut imeta).unwrap();
    let iback = ScienceRecords::from_metadata(&i64_info, &imeta).unwrap();
    assert_eq!(iback, irec);
    assert!(iback.calibration[0].is_missing_i64(big_i - 1));
    assert!(!iback.calibration[0].is_missing_i64(big_i));
    assert!(!iback.calibration[0].is_missing_i64(big_i + 1));
    assert!(iback.calibration[0].is_missing_i64(big_i + 2));
    assert!(iback.calibration[0].is_missing_i64(i64::MIN));

    // 2. Bitwise float nodata (F32 & F64): SQL NULL quiet-NaN payload (0x7FC0_0001)
    //    is missing, while ordinary computed IEEE NaN (0x7FC0_0000) is NOT missing!
    let f32_info = ImageInfo::new(4, 1, Channels::Scalar, SampleType::F32);
    let null_f32_bits: u32 = 0x7FC0_0001;
    let computed_nan_bits: u32 = 0x7FC0_0000;
    let mut fcal = ChannelCalibration::default();
    fcal.float_bits_nodata = Some(FloatBitsNodata::F32(vec![null_f32_bits]));
    let mut frec = ScienceRecords::default();
    frec.calibration.push(fcal);
    let mut fmeta = Metadata::default();
    frec.write_metadata(&f32_info, &mut fmeta).unwrap();
    assert_eq!(fmeta.chunks()[0].data[0], 1);
    let fpx: Vec<u8> = [
        1.5f32.to_bits(),
        computed_nan_bits,
        null_f32_bits,
        (-0.0f32).to_bits(),
    ]
    .into_iter()
    .flat_map(u32::to_ne_bytes)
    .collect();
    let ffile = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&fpx, &f32_info), &fmeta)
        .unwrap();
    let (_, dec_fpx) = imij::decode(&ffile).unwrap();
    assert_eq!(
        dec_fpx, fpx,
        "exact NaN payloads must survive V4 lossless round-trip"
    );
    let (pinfo, pmeta) = imij::probe(&ffile).unwrap();
    let fback = ScienceRecords::from_metadata(&pinfo, &pmeta).unwrap();
    assert_eq!(fback, frec);
    let cal = &fback.calibration[0];
    assert!(cal.is_missing_f32_bits(null_f32_bits));
    assert!(!cal.is_missing_f32_bits(computed_nan_bits));
    assert!(!cal.is_missing_f32_bits(1.5f32.to_bits()));

    // 3. Feature::Planar with 5 planes + mask_plane referencing a Bilevel (U8 sig_bits=1) plane.
    let planar_info = PlanarInfo::new(
        8,
        4,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::F64),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U64),
            PlaneSpec::new(PlanarRole::Generic(2), SampleType::I64),
            PlaneSpec::new(PlanarRole::Generic(3), SampleType::F16),
            PlaneSpec::new(PlanarRole::Generic(4), SampleType::U8).with_significant_bits(1),
        ],
    );
    let mut c0 = ChannelCalibration::default();
    c0.float_bits_nodata = Some(FloatBitsNodata::F64(vec![0x7FF8_0000_0000_0001]));
    c0.mask_plane = Some(4);
    let mut c1 = ChannelCalibration::default();
    c1.integer_valid_range = Some(IntegerValidRange::Unsigned {
        min: Some(10),
        max: Some(u64::MAX - 1),
    });
    let c2 = ChannelCalibration::default();
    let mut c3 = ChannelCalibration::default();
    c3.float_bits_nodata = Some(FloatBitsNodata::F16(vec![0x7E01]));
    let c4 = ChannelCalibration::default();
    let mut prec = ScienceRecords::default();
    prec.calibration = vec![c0, c1, c2, c3, c4];
    let mut pmeta = Metadata::default();
    prec.write_planar_metadata(&planar_info, &mut pmeta)
        .unwrap();
    let bufs: Vec<Vec<u8>> = (0..5)
        .map(|k| {
            let len = planar_info.plane_row_bytes(k).unwrap() * 4;
            if k == 4 {
                vec![1u8; len]
            } else {
                vec![0u8; len]
            }
        })
        .collect();
    let slices: Vec<PlaneSlice<'_>> = bufs
        .iter()
        .enumerate()
        .map(|(k, b)| PlaneSlice::packed(b, planar_info.plane_row_bytes(k).unwrap()))
        .collect();
    let pfile =
        encode_planar(&planar_info, &slices, &pmeta, &ImiEncoderConfig::lossless()).unwrap();
    let dec = decode_planar(&pfile).unwrap();
    assert_eq!(dec.info(), &planar_info);
    let (_, probed) = imij::probe(&pfile).unwrap();
    let pback = ScienceRecords::from_planar_metadata(
        &planar_info,
        &probed,
        SecurityProfile::LocalTrusted.metadata_limits(),
    )
    .unwrap();
    assert_eq!(pback, prec);
    assert!(pback.calibration[0].is_missing_f64_bits(0x7FF8_0000_0000_0001));
    assert!(!pback.calibration[0].is_missing_f64_bits(0x7FF8_0000_0000_0000));
    assert!(pback.calibration[3].is_missing_f16_bits(0x7E01));
    assert!(!pback.calibration[3].is_missing_f16_bits(0x7E00));

    // mask_plane pointing at a non-1-bit plane or itself must be rejected.
    let mut bad_rec = prec.clone();
    bad_rec.calibration[0].mask_plane = Some(1); // U64, not U8 sig_bits=1
    assert!(
        bad_rec
            .write_planar_metadata(&planar_info, &mut Metadata::default())
            .is_err()
    );
    let mut self_rec = prec.clone();
    self_rec.calibration[4].mask_plane = Some(4); // self-reference
    assert!(
        self_rec
            .write_planar_metadata(&planar_info, &mut Metadata::default())
            .is_err()
    );
}

#[test]
fn deceptive_understated_resource_hint_and_zip_bomb_rejection() {
    let info = ImageInfo::new(4, 4, Channels::Scalar, SampleType::U8);
    let pixels = vec![1u8; 16];

    // 1. Deceptive understated total_metadata_raw_bytes -> Error::Corrupt!
    let mut rec = ScienceRecords::default();
    rec.structured.push(StructuredMetadata::new(
        "payload",
        StructuredFormat::Text,
        vec![b'A'; 4096],
    ));
    let mut meta = Metadata::default();
    rec.write_metadata(&info, &mut meta).unwrap();
    meta.set_resource_hint(Some(
        ResourceHint::new()
            .with_total_metadata_raw_bytes(128) // Lie! Actual is 4096.
            .with_max_single_metadata_raw_bytes(128),
    ));
    let deceptive_bytes_file = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&pixels, &info), &meta)
        .unwrap();
    let mut session = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::LocalTrusted),
    );
    assert!(matches!(
        session
            .decode(&deceptive_bytes_file)
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 2. Deceptive understated max_cbor_depth -> Error::Corrupt!
    let mut cw = CborWriter::new();
    for _ in 0..8 {
        cw.write_array_header(1);
    }
    cw.write_unsigned(42);
    let deep_cbor = cw.into_bytes();
    let mut rec2 = ScienceRecords::default();
    rec2.structured.push(StructuredMetadata::new(
        "deep",
        StructuredFormat::Cbor,
        deep_cbor,
    ));
    let mut meta2 = Metadata::default();
    rec2.write_metadata(&info, &mut meta2).unwrap();
    meta2.set_resource_hint(Some(ResourceHint::new().with_max_cbor_depth(3))); // Lie! Actual depth is 8.
    let deceptive_depth_file = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&pixels, &info), &meta2)
        .unwrap();
    let mut session2 = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::LocalTrusted),
    );
    assert!(matches!(
        session2
            .decode(&deceptive_depth_file)
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 3. Zip-bomb rejection (max_expansion_ratio = 100 under WebUntrusted) BEFORE allocation:
    //    4 MiB of zeroes packs into < 200 bytes via Mode 2 Zstd (>20,000x ratio).
    let mut bomb_rec = ScienceRecords::default();
    bomb_rec.structured.push(StructuredMetadata::new(
        "bomb",
        StructuredFormat::Text,
        vec![b'0'; 4 << 20],
    ));
    let mut bomb_meta = Metadata::default();
    bomb_rec.write_metadata(&info, &mut bomb_meta).unwrap();
    let bomb_file = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&pixels, &info), &bomb_meta)
        .unwrap();
    assert!(bomb_file.len() < 4096);
    // WebUntrusted rejects with TooLarge via max_expansion_ratio BEFORE allocation!
    let mut web = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::WebUntrusted),
    );
    assert_eq!(web.decode(&bomb_file), Err(Error::TooLarge.into()));
    // LocalTrusted allows it cleanly.
    let mut local = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::LocalTrusted),
    );
    let (_, got_px) = local.decode(&bomb_file).unwrap();
    assert_eq!(got_px, pixels);
}

#[test]
fn raw_bytes_only_hint_roundtrips_zstd_and_fast_lz_with_zero_wire_change() {
    // Non-image UTF-8 JSON byte stream folded to 1024 x 64 U8 Scalar.
    let mut text = Vec::with_capacity(65_536);
    let mut i = 0u32;
    while text.len() < 65_536 {
        let s = format!("{{\"row\":{i},\"codec\":\"imij\",\"ok\":true}}\n");
        text.extend_from_slice(s.as_bytes());
        i += 1;
    }
    text.truncate(65_536);
    let info = ImageInfo::new(1024, 64, Channels::Scalar, SampleType::U8);

    for cfg in [
        ImiEncoderConfig::lossless()
            .with_effort(2.0)
            .with_lossless_tuning(LosslessTuning::default().with_raw_bytes_only(true)),
        ImiEncoderConfig::lossless()
            .with_effort(8.0)
            .with_lossless_tuning(LosslessTuning::default().with_raw_bytes_only(true)),
        ImiEncoderConfig::lossless().with_lossless_tuning(
            LosslessTuning::default()
                .with_fast_lz(Some(FastLzPreset::UltraFast))
                .with_fast_lz_backend(imij::FastLzBackend::Minlz)
                .with_raw_bytes_only(true),
        ),
        ImiEncoderConfig::lossless().with_lossless_tuning(
            LosslessTuning::default()
                .with_fast_lz(Some(FastLzPreset::CompactFast))
                .with_raw_bytes_only(true),
        ),
    ] {
        let file = cfg
            .encode_samples(ImageRef::packed(&text, &info), &Metadata::default())
            .unwrap();
        let (dec_info, dec_px) = imij::decode(&file).unwrap();
        assert_eq!(dec_info, info);
        assert_eq!(dec_px, text);
        // Should compress structured JSON strongly (< 20% of raw size).
        assert!(
            file.len() < text.len() / 5,
            "raw_bytes_only file too big: {}",
            file.len()
        );
    }
}
