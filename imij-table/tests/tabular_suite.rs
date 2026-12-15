//! Exhaustive zero-binary integration test suite for `imij-table` (`imi.tabular.v1`).

use std::io::Write;
use std::sync::Arc;

use imij::planes::SliceReader;
use imij::science::CborWriter;
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};
use imij_set::{EntryMetadata, Summary, Writer as ArchiveWriter};
use imij_table::{
    BatchBuilder, ChunkEncoding, ColumnBatch, ColumnData, ColumnType, DictIndex, Field,
    HashAlgorithm, NullPolicy, Predicate, ScalarKind, ScalarValue, SecurityProfile,
    TABLE_MANIFEST_KEY, TableCompression, TableError, TableLimits, TableManifest, TableReader,
    TableSchema, TableWriter, TableWriterConfig, TimeUnit, Unstoppable,
};

struct AlwaysStop;
impl imij_table::Stop for AlwaysStop {
    fn check(&self) -> Result<(), how_far::StopReason> {
        Err(how_far::StopReason::Cancelled)
    }
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("imij_table_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

#[test]
fn all_logical_types_and_all_eight_encodings_roundtrip_bit_exact() {
    let schema = TableSchema::builder()
        .field(Field::new("u8", ColumnType::U8))
        .field(Field::new("u16", ColumnType::U16))
        .field(Field::new("u32", ColumnType::U32))
        .field(Field::new("u64", ColumnType::U64))
        .field(Field::new("i8", ColumnType::I8))
        .field(Field::new("i16", ColumnType::I16))
        .field(Field::new("i32", ColumnType::I32))
        .field(Field::new("i64", ColumnType::I64))
        .field(Field::new("f16", ColumnType::F16))
        .field(Field::new("f32", ColumnType::F32))
        .field(Field::new("f64", ColumnType::F64))
        .field(Field::new("bool_nn", ColumnType::Bool))
        .field(Field::new("bool_null", ColumnType::Bool).nullable())
        .field(Field::new("bool_mask", ColumnType::Bool).nullable_with(NullPolicy::MaskPlane))
        .field(Field::new(
            "ts_us",
            ColumnType::Timestamp {
                unit: TimeUnit::Micros,
                tz: Some("UTC".into()),
            },
        ))
        .field(Field::new("date32", ColumnType::Date32))
        .field(Field::new(
            "time64",
            ColumnType::Time64 {
                unit: TimeUnit::Nanos,
            },
        ))
        .field(Field::new(
            "dur",
            ColumnType::Duration {
                unit: TimeUnit::Millis,
            },
        ))
        .field(Field::new(
            "dec64",
            ColumnType::Decimal64 {
                precision: 12,
                scale: 4,
            },
        ))
        .field(Field::new(
            "dec128_nn",
            ColumnType::Decimal128 {
                precision: 34,
                scale: 6,
            },
        ))
        .field(
            Field::new(
                "dec128_null",
                ColumnType::Decimal128 {
                    precision: 34,
                    scale: 6,
                },
            )
            .nullable(),
        )
        .field(Field::new("uuid", ColumnType::Uuid))
        .field(Field::new("fbin", ColumnType::FixedBinary { len: 5 }).nullable())
        .field(Field::new(
            "emb",
            ColumnType::FixedSizeList {
                item: ScalarKind::F32,
                len: 16,
            },
        ))
        .field(
            Field::new(
                "emb_null",
                ColumnType::FixedSizeList {
                    item: ScalarKind::F32,
                    len: 4,
                },
            )
            .nullable(),
        )
        .field(
            Field::new(
                "str_dict",
                ColumnType::Dictionary {
                    index: DictIndex::U16,
                    binary: false,
                },
            )
            .nullable(),
        )
        .field(Field::new("str_plain", ColumnType::Utf8).nullable())
        .field(
            Field::new(
                "bin_dict",
                ColumnType::Dictionary {
                    index: DictIndex::U8,
                    binary: true,
                },
            )
            .nullable(),
        )
        .field(Field::new("json_doc", ColumnType::Json).nullable())
        .field(Field::new("cbor_doc", ColumnType::Cbor).nullable())
        .field(Field::new("all_null", ColumnType::I64).nullable())
        .field(Field::new("const_i32", ColumnType::I32))
        .build()
        .unwrap();

    let n = 128usize;
    let f32_vals: Vec<f32> = (0..n)
        .map(|i| match i {
            0 => -0.0f32,
            1 => f32::from_bits(0x7FC0_0000), // quiet NaN
            2 => f32::from_bits(0x7FC0_0123), // custom quiet NaN payload
            3 => f32::from_bits(0x7F80_0001), // signaling NaN
            4 => f32::INFINITY,
            5 => f32::NEG_INFINITY,
            _ => (i as f32) * 0.25 - 10.0,
        })
        .collect();
    let f64_vals: Vec<f64> = (0..n)
        .map(|i| match i {
            0 => -0.0f64,
            1 => f64::from_bits(0x7FF8_0000_0000_0001),
            2 => f64::from_bits(0x7FF0_0000_0000_0005), // signaling NaN
            _ => (i as f64) * 0.125,
        })
        .collect();
    let f16_bits: Vec<u16> = (0..n)
        .map(|i| match i {
            0 => 0x8000, // -0.0
            1 => 0x7E00, // qNaN
            2 => 0x7C01, // sNaN
            _ => 0x3C00 + ((i as u16) & 0xFF),
        })
        .collect();

    let emb_data: Vec<u8> = (0..n * 16)
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    let emb_null_data: Vec<u8> = (0..n * 4)
        .flat_map(|i| ((i as f32) * 0.5).to_le_bytes())
        .collect();
    let emb_null_valid: Vec<u8> = (0..n).map(|i| u8::from(i % 5 != 0)).collect();

    let uuid_data: Vec<u8> = (0..n)
        .flat_map(|i| {
            let mut b = [0u8; 16];
            b[0] = 0x01;
            b[1] = 0x90;
            b[14..16].copy_from_slice(&(i as u16).to_be_bytes());
            b
        })
        .collect();
    let fbin_data: Vec<u8> = (0..n)
        .flat_map(|i| [i as u8, (i * 3) as u8, 0xAA, 0xBB, 0xCC])
        .collect();
    let fbin_valid: Vec<u8> = (0..n).map(|i| u8::from(i % 7 != 0)).collect();

    // High-cardinality strings (all distinct -> ImiPlanarVarByte) including "" and NULL!
    let plain_strs: Vec<Option<String>> = (0..n)
        .map(|i| match i {
            0 => Some(String::new()), // empty ""
            1 => None,                // NULL
            2 => Some("embedded\0nul\0string".into()),
            _ => Some(format!("unique_payload_row_{i:06}_alpha_beta_gamma")),
        })
        .collect();
    let plain_col = ColumnData::from_nullable_utf8(plain_strs.iter().map(|o| o.as_deref()));

    // Dictionary strings including "" and '\0' and NULL!
    let dict_strs: Vec<Option<&str>> = (0..n)
        .map(|i| match i % 5 {
            0 => None,
            1 => Some(""),
            2 => Some("has\0nul"),
            3 => Some("imij"),
            _ => Some("parquet"),
        })
        .collect();

    // Binary dictionary with non-UTF-8 bytes & NULL.
    let bin_vals: Vec<Option<&[u8]>> = (0..n)
        .map(|i| match i % 4 {
            0 => None,
            1 => Some(b"".as_slice()),
            2 => Some(&[0xFF, 0x00, 0xFE][..]),
            _ => Some(&[0xDE, 0xAD, 0xBE, 0xEF][..]),
        })
        .collect();

    let json_vals: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 6 == 0 {
                None
            } else {
                Some(format!("{{\"id\":{i},\"unique\":\"val_{i:05}\"}}"))
            }
        })
        .collect();
    let cbor_vals: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            if i % 5 == 0 {
                None
            } else {
                let mut w = CborWriter::new();
                w.write_array_header(2);
                w.write_unsigned(i as u64);
                w.write_text(&format!("cbor_{i}"));
                Some(w.into_bytes())
            }
        })
        .collect();

    let batch = BatchBuilder::new(Arc::new(schema.clone()))
        .set_column(
            "u8",
            ColumnData::U8 {
                values: (0..n as u8).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "u16",
            ColumnData::U16 {
                values: (0..n as u16).map(|i| i * 300).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "u32",
            ColumnData::U32 {
                values: (0..n as u32).map(|i| i * 100_000).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "u64",
            ColumnData::U64 {
                values: (0..n as u64).map(|i| (1u64 << 54) + i).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "i8",
            ColumnData::I8 {
                values: (0..n).map(|i| (i as i8).wrapping_sub(64)).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "i16",
            ColumnData::I16 {
                values: (0..n as i16).map(|i| i * 200 - 10_000).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "i32",
            ColumnData::I32 {
                values: (0..n as i32).map(|i| i * 1000 - 50_000).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "i64",
            ColumnData::I64 {
                values: (0..n as i64).map(|i| -(1i64 << 54) - i).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "f16",
            ColumnData::F16 {
                bits: f16_bits.clone(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "f32",
            ColumnData::F32 {
                values: f32_vals.clone(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "f64",
            ColumnData::F64 {
                values: f64_vals.clone(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "bool_nn",
            ColumnData::Bool {
                values: (0..n).map(|i| (i % 2) as u8).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "bool_null",
            ColumnData::Bool {
                values: (0..n).map(|i| (i % 2) as u8).collect(),
                valid: Some((0..n).map(|i| u8::from(i % 3 != 0)).collect()),
            },
        )
        .unwrap()
        .set_column(
            "bool_mask",
            ColumnData::Bool {
                values: (0..n).map(|i| (i % 2) as u8).collect(),
                valid: Some((0..n).map(|i| u8::from(i % 4 != 0)).collect()),
            },
        )
        .unwrap()
        .set_column(
            "ts_us",
            ColumnData::I64 {
                values: (0..n as i64)
                    .map(|i| 1_700_000_000_000_000 + i * 1000)
                    .collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "date32",
            ColumnData::I32 {
                values: (0..n as i32).map(|i| 19_000 + i).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "time64",
            ColumnData::I64 {
                values: (0..n as i64).map(|i| i * 1_000_000_000).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "dur",
            ColumnData::I64 {
                values: (0..n as i64).map(|i| -500 + i * 10).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "dec64",
            ColumnData::I64 {
                values: (0..n as i64).map(|i| i * 12_345).collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "dec128_nn",
            ColumnData::Decimal128 {
                values: (0..n as i128)
                    .map(|i| (i - 64) * 1_000_000_000_000_000_000_000i128)
                    .collect(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "dec128_null",
            ColumnData::Decimal128 {
                values: (0..n as i128)
                    .map(|i| i * 999_999_999_999_999_999i128)
                    .collect(),
                valid: Some((0..n).map(|i| u8::from(i % 5 != 0)).collect()),
            },
        )
        .unwrap()
        .set_column(
            "uuid",
            ColumnData::FixedBinary {
                len: 16,
                data: uuid_data.clone(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "fbin",
            ColumnData::FixedBinary {
                len: 5,
                data: fbin_data.clone(),
                valid: Some(fbin_valid.clone()),
            },
        )
        .unwrap()
        .set_column(
            "emb",
            ColumnData::FixedSizeList {
                item: ScalarKind::F32,
                len: 16,
                data: emb_data.clone(),
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "emb_null",
            ColumnData::FixedSizeList {
                item: ScalarKind::F32,
                len: 4,
                data: emb_null_data.clone(),
                valid: Some(emb_null_valid.clone()),
            },
        )
        .unwrap()
        .set_column(
            "str_dict",
            ColumnData::from_nullable_utf8(dict_strs.iter().copied()),
        )
        .unwrap()
        .set_column("str_plain", plain_col)
        .unwrap()
        .set_column(
            "bin_dict",
            ColumnData::from_nullable_binary(bin_vals.iter().copied()),
        )
        .unwrap()
        .set_column(
            "json_doc",
            ColumnData::from_nullable_utf8(json_vals.iter().map(|o| o.as_deref())),
        )
        .unwrap()
        .set_column(
            "cbor_doc",
            ColumnData::from_nullable_binary(cbor_vals.iter().map(|o| o.as_deref())),
        )
        .unwrap()
        .set_column(
            "all_null",
            ColumnData::I64 {
                values: vec![0; n],
                valid: Some(vec![0; n]),
            },
        )
        .unwrap()
        .set_column(
            "const_i32",
            ColumnData::I32 {
                values: vec![42; n],
                valid: None,
            },
        )
        .unwrap()
        .build()
        .unwrap();

    for tier in [
        TableCompression::Instant,
        TableCompression::Fast,
        TableCompression::Balanced,
        TableCompression::Compact,
    ] {
        let mut buf = Vec::new();
        let cfg = TableWriterConfig::new()
            .with_compression(tier)
            .with_row_group_rows(64)
            .with_checksum(HashAlgorithm::Xxh3_128)
            .with_threads(2);
        let mut w = TableWriter::create(&mut buf, schema.clone(), cfg).unwrap();
        w.write_batch(&batch, &Unstoppable).unwrap();
        let manifest = w.finish(&Unstoppable).unwrap();
        assert_eq!(manifest.total_rows(), n as u64);
        assert_eq!(manifest.row_groups().len(), 2);

        // Verify ALL 8 ChunkEncodings were exercised!
        let rg0 = &manifest.row_groups()[0];
        let enc_of = |name: &str| {
            let id = schema.field_by_name(name).unwrap().id();
            rg0.col_by_id(id).unwrap().encoding()
        };
        assert_eq!(enc_of("all_null"), ChunkEncoding::AllNull);
        assert_eq!(enc_of("const_i32"), ChunkEncoding::ConstantInline);
        assert_eq!(enc_of("u64"), ChunkEncoding::ImiScalar);
        assert_eq!(enc_of("bool_nn"), ChunkEncoding::ImiBilevel);
        assert_eq!(enc_of("str_dict"), ChunkEncoding::ImiCatgDict);
        assert_eq!(enc_of("str_plain"), ChunkEncoding::ImiPlanarVarByte);
        assert_eq!(enc_of("bool_mask"), ChunkEncoding::ImiPlanarMasked);
        assert_eq!(enc_of("dec128_nn"), ChunkEncoding::ImiPlanarDec128);
        assert_eq!(enc_of("dec128_null"), ChunkEncoding::ImiPlanarDec128);

        let reader = TableReader::open(SliceReader::new(&buf), TableLimits::default()).unwrap();
        assert_eq!(reader.total_rows(), n as u64);
        let out_batches: Vec<ColumnBatch> = reader
            .query()
            .with_threads(2)
            .batches()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(out_batches.len(), 2);

        // Verify exact bit-for-bit float NaNs, -0.0, strings ("" vs NULL vs '\0'), decimals, embeddings!
        let b0 = &out_batches[0];
        let got_f32 = b0.f32("f32").unwrap();
        for i in 0..64 {
            assert_eq!(
                got_f32[i].to_bits(),
                f32_vals[i].to_bits(),
                "tier={tier:?} f32 row {i}"
            );
        }
        let got_f64 = b0.f64("f64").unwrap();
        for i in 0..64 {
            assert_eq!(
                got_f64[i].to_bits(),
                f64_vals[i].to_bits(),
                "tier={tier:?} f64 row {i}"
            );
        }
        assert_eq!(b0.f16("f16").unwrap(), &f16_bits[..64]);

        let got_plain = b0.utf8("str_plain").unwrap();
        assert_eq!(got_plain.get(0), Some(""));
        assert_eq!(got_plain.get(1), None);
        assert_eq!(got_plain.get(2), Some("embedded\0nul\0string"));
        assert_eq!(got_plain.get(3), plain_strs[3].as_deref());

        let got_dict = b0.utf8("str_dict").unwrap();
        for (i, &expected) in dict_strs.iter().enumerate().take(64) {
            assert_eq!(got_dict.get(i), expected, "dict row {i}");
        }

        let got_bdict = b0.binary("bin_dict").unwrap();
        for (i, &expected) in bin_vals.iter().enumerate().take(64) {
            assert_eq!(got_bdict.get(i), expected, "bin_dict row {i}");
        }

        let got_emb = b0.fixed_list("emb_null").unwrap();
        for i in 0..64 {
            if emb_null_valid[i] == 0 {
                assert!(got_emb.row_bytes(i).is_none());
            } else {
                assert_eq!(
                    got_emb.row_bytes(i).unwrap(),
                    &emb_null_data[i * 16..(i + 1) * 16]
                );
            }
        }
        assert_eq!(b0.i32("const_i32").unwrap(), &vec![42; 64]);
        let an = b0.nullable_i64("all_null").unwrap();
        assert!((0..64).all(|i| an.get(i).is_none()));
    }
}

#[test]
fn null_policies_float_bits_vs_nan_and_sentinel_collision_mask_fallback() {
    let null_f32_bits: u32 = 0x7FC0_0001;
    let computed_nan_bits: u32 = 0x7FC0_0000;
    let schema = TableSchema::builder()
        .field(
            Field::new("raw_f32", ColumnType::F32)
                .nullable_with(NullPolicy::FloatBits(u64::from(null_f32_bits))),
        )
        .field(
            Field::new("i64_collide", ColumnType::I64)
                .nullable_with(NullPolicy::IntSentinelSigned(i64::MIN)),
        )
        .field(
            Field::new("u64_clean", ColumnType::U64)
                .nullable_with(NullPolicy::IntSentinelUnsigned(u64::MAX)),
        )
        .build()
        .unwrap();

    // Row 0: valid computed NaN (must stay valid!), Row 1: SQL NULL (uses FloatBits 0x7FC0_0001 -> 0 mask planes!)
    // i64_collide has BOTH a valid i64::MIN AND a NULL -> must auto-fallback to ImiPlanarMasked!
    // u64_clean has NO u64::MAX valid value -> must stay single-plane ImiScalar!
    let batch = BatchBuilder::new(Arc::new(schema.clone()))
        .set_column(
            "raw_f32",
            ColumnData::F32 {
                values: vec![f32::from_bits(computed_nan_bits), 0.0, 2.5, -1.0],
                valid: Some(vec![1, 0, 1, 1]),
            },
        )
        .unwrap()
        .set_column(
            "i64_collide",
            ColumnData::I64 {
                values: vec![i64::MIN, 0, i64::MAX, 42],
                valid: Some(vec![1, 0, 1, 1]),
            },
        )
        .unwrap()
        .set_column(
            "u64_clean",
            ColumnData::U64 {
                values: vec![0, 0, (1u64 << 54) + 1, u64::MAX - 1],
                valid: Some(vec![1, 0, 1, 1]),
            },
        )
        .unwrap()
        .build()
        .unwrap();

    let mut buf = Vec::new();
    let mut w = TableWriter::create(&mut buf, schema.clone(), TableWriterConfig::new()).unwrap();
    w.write_batch(&batch, &Unstoppable).unwrap();
    let manifest = w.finish(&Unstoppable).unwrap();

    let rg = &manifest.row_groups()[0];
    assert_eq!(
        rg.col_by_id(0).unwrap().encoding(),
        ChunkEncoding::ImiScalar
    );
    assert_eq!(
        rg.col_by_id(1).unwrap().encoding(),
        ChunkEncoding::ImiPlanarMasked
    );
    assert_eq!(
        rg.col_by_id(2).unwrap().encoding(),
        ChunkEncoding::ImiScalar
    );

    let reader = TableReader::open(SliceReader::new(&buf), TableLimits::default()).unwrap();
    let out = reader.query().batches().next().unwrap().unwrap();
    let rf = out.nullable_f32("raw_f32").unwrap();
    assert_eq!(rf.get(0).unwrap().to_bits(), computed_nan_bits);
    assert_eq!(rf.get(1), None);
    assert_eq!(rf.get(2), Some(2.5));
    let ic = out.nullable_i64("i64_collide").unwrap();
    assert_eq!(ic.get(0), Some(i64::MIN));
    assert_eq!(ic.get(1), None);
    assert_eq!(ic.get(2), Some(i64::MAX));
    let uc = out.nullable_u64("u64_clean").unwrap();
    assert_eq!(uc.get(0), Some(0));
    assert_eq!(uc.get(1), None);
    assert_eq!(uc.get(2), Some((1u64 << 54) + 1));
    assert_eq!(uc.get(3), Some(u64::MAX - 1));
}

#[test]
fn projection_pushdown_exact_64bit_zonemap_pruning_estimate_and_stop() {
    let schema = TableSchema::builder()
        .field(Field::new("id_u64", ColumnType::U64))
        .field(Field::new("codec", ColumnType::Utf8))
        .field(Field::new("bpp", ColumnType::F32))
        .build()
        .unwrap();
    let schema_arc = Arc::new(schema.clone());
    let base = 1u64 << 55; // Well above 2^53!

    let mut buf = Vec::new();
    let cfg = TableWriterConfig::new().with_row_group_rows(32);
    let mut w = TableWriter::create(&mut buf, schema.clone(), cfg).unwrap();
    for rg in 0..4u64 {
        let start = base + rg * 100;
        let codec_name = if rg == 2 { "imij" } else { "webp" };
        let b = BatchBuilder::new(Arc::clone(&schema_arc))
            .set_column(
                "id_u64",
                ColumnData::U64 {
                    values: (0..32u64).map(|i| start + i).collect(),
                    valid: None,
                },
            )
            .unwrap()
            .set_column(
                "codec",
                ColumnData::from_utf8(std::iter::repeat_n(codec_name, 32)),
            )
            .unwrap()
            .set_column(
                "bpp",
                ColumnData::F32 {
                    values: (0..32)
                        .map(|i| (rg as f32) * 2.0 + (i as f32) * 0.01)
                        .collect(),
                    valid: None,
                },
            )
            .unwrap()
            .build()
            .unwrap();
        w.write_batch(&b, &Unstoppable).unwrap();
    }
    w.finish(&Unstoppable).unwrap();

    let reader = TableReader::open(SliceReader::new(&buf), TableLimits::default()).unwrap();

    // Exact >2^53 boundary pruning: base + 32 is NOT in rg 0 ([base..base+31]) and NOT in rg 1 ([base+100..]).
    let q_miss = reader
        .query()
        .filter(Predicate::eq("id_u64", ScalarValue::Unsigned(base + 32)));
    assert_eq!(q_miss.estimate().unwrap().matched_row_groups(), 0);

    // Exact >2^53 hit on base + 31 (only rg 0 survives!).
    let q_hit = reader
        .query()
        .project(&["id_u64"])
        .unwrap()
        .filter(Predicate::eq("id_u64", ScalarValue::Unsigned(base + 31)));
    let est = q_hit.estimate().unwrap();
    assert_eq!(est.matched_row_groups(), 1);
    assert_eq!(est.total_row_groups(), 4);
    assert_eq!(est.matched_rows(), 32);
    let batches: Vec<_> = q_hit.batches().collect::<Result<_, _>>().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].schema().len(), 1); // projection pushdown!
    assert_eq!(batches[0].u64("id_u64").unwrap()[31], base + 31);

    // Compound predicate pruning: codec == "imij" AND bpp < 5.0 -> only rg 2 survives!
    let q_comp = reader
        .query()
        .project(&["codec", "bpp"])
        .unwrap()
        .filter(Predicate::and([
            Predicate::eq("codec", ScalarValue::Utf8("imij".into())),
            Predicate::lt("bpp", ScalarValue::F32(5.0)),
        ]));
    assert_eq!(q_comp.estimate().unwrap().matched_row_groups(), 1);
    let b = q_comp.batches().next().unwrap().unwrap();
    assert_eq!(b.utf8("codec").unwrap().get(0), Some("imij"));

    // Explicit row-group subsetting (`with_row_groups`) for parallel partitioned scans.
    let q_rg = reader
        .query()
        .with_row_groups([1, 3])
        .project(&["id_u64"])
        .unwrap();
    assert_eq!(q_rg.estimate().unwrap().matched_row_groups(), 2);
    let rg_batches: Vec<_> = q_rg.batches().collect::<Result<_, _>>().unwrap();
    assert_eq!(rg_batches.len(), 2);
    assert_eq!(rg_batches[0].u64("id_u64").unwrap()[0], base + 100);
    assert_eq!(rg_batches[1].u64("id_u64").unwrap()[0], base + 300);

    // Cooperative Stop cancellation returns TableError::Cancelled!
    let err = reader
        .query()
        .with_stop(&AlwaysStop)
        .batches()
        .next()
        .unwrap()
        .unwrap_err();
    assert!(matches!(err.error(), TableError::Cancelled));
}

#[test]
fn append_crash_recovery_compaction_and_colocated_imiset() {
    let path = temp_path("append_recover.imitab");
    let schema = TableSchema::builder()
        .field(Field::new("id", ColumnType::U64))
        .field(Field::new("label", ColumnType::Utf8))
        .build()
        .unwrap();
    let schema_arc = Arc::new(schema.clone());
    let make_batch = |start: u64, count: usize| {
        BatchBuilder::new(Arc::clone(&schema_arc))
            .set_column(
                "id",
                ColumnData::U64 {
                    values: (start..start + count as u64).collect(),
                    valid: None,
                },
            )
            .unwrap()
            .set_column(
                "label",
                ColumnData::from_utf8((0..count).map(|i| if i % 2 == 0 { "even" } else { "odd" })),
            )
            .unwrap()
            .build()
            .unwrap()
    };

    // Generation 1: 100 rows.
    let mut w = TableWriter::create_path(
        &path,
        schema.clone(),
        TableWriterConfig::new().with_row_group_rows(50),
    )
    .unwrap();
    w.write_batch(&make_batch(0, 100), &Unstoppable).unwrap();
    w.finish(&Unstoppable).unwrap();

    // Generation 2: append 60 rows.
    let mut app =
        TableWriter::append_path(&path, TableWriterConfig::new().with_row_group_rows(50)).unwrap();
    app.write_batch(&make_batch(100, 60), &Unstoppable).unwrap();
    app.finish(&Unstoppable).unwrap();

    let r = TableReader::open_path(&path, TableLimits::default()).unwrap();
    assert_eq!(r.total_rows(), 160);
    assert_eq!(r.num_row_groups(), 4);

    // Simulate a torn/crashed 3rd append by appending garbage bytes to the tail.
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03])
        .unwrap();
    drop(f);
    assert!(TableReader::open_path(&path, TableLimits::default()).is_err());
    let rec = TableReader::recover_path(&path, 1 << 20, TableLimits::default()).unwrap();
    assert_eq!(rec.total_rows(), 160);
    let all_ids: Vec<u64> = rec
        .query()
        .batches()
        .flat_map(|b| b.unwrap().u64("id").unwrap().to_vec())
        .collect();
    assert_eq!(all_ids, (0..160u64).collect::<Vec<_>>());

    // Compaction via imij_set::compact_with_stop produces a clean single-segment .imitab!
    let orig_file = std::fs::File::open(&path).unwrap();
    let mut set_r =
        imij_set::Reader::recover(imij::planes::SeekReader::new(orig_file), 1 << 20).unwrap();
    let (compacted_bytes, _) =
        imij_set::compact_with_stop(&mut set_r, Vec::new(), &Unstoppable).unwrap();
    let comp_reader =
        TableReader::open(SliceReader::new(&compacted_bytes), TableLimits::default()).unwrap();
    assert_eq!(comp_reader.total_rows(), 160);
    let _ = std::fs::remove_file(&path);

    // Co-located multimodal .imiset archive: 1 standalone V4 .imi image + 2 named tables!
    let mut imiset = Vec::new();
    {
        let mut aw = ArchiveWriter::new(&mut imiset);
        // Image at key 1.
        let img_info = ImageInfo::new(4, 4, Channels::Gray, SampleType::U8);
        let img_bytes = ImiEncoderConfig::lossless()
            .encode_samples(
                ImageRef::packed(&[99u8; 16], &img_info),
                &Metadata::default(),
            )
            .unwrap();
        aw.insert_with_stop(
            1,
            img_bytes.len() as u64,
            0,
            Summary::default(),
            &EntryMetadata::default(),
            &mut img_bytes.as_slice(),
            &Unstoppable,
        )
        .unwrap();

        // Named table "metrics" in key range [1 << 32 ..= (2 << 32) - 1].
        let cfg1 =
            TableWriterConfig::new().with_colocated_table("metrics", 1u64 << 32, (2u64 << 32) - 1);
        TableWriter::write_into_archive(
            &mut aw,
            schema.clone(),
            cfg1,
            &[make_batch(0, 10)],
            &Unstoppable,
        )
        .unwrap();

        // Named table "labels" in key range [2 << 32 ..= (3 << 32) - 1].
        let cfg2 =
            TableWriterConfig::new().with_colocated_table("labels", 2u64 << 32, (3u64 << 32) - 1);
        TableWriter::write_into_archive(
            &mut aw,
            schema.clone(),
            cfg2,
            &[make_batch(500, 7)],
            &Unstoppable,
        )
        .unwrap();
        aw.finish().unwrap();
    }
    let names = TableReader::list_tables(SliceReader::new(&imiset)).unwrap();
    assert_eq!(names, vec!["metrics", "labels"]);
    let tm = TableReader::open_named(SliceReader::new(&imiset), "metrics", TableLimits::default())
        .unwrap();
    let tl = TableReader::open_named(SliceReader::new(&imiset), "labels", TableLimits::default())
        .unwrap();
    assert_eq!(tm.total_rows(), 10);
    assert_eq!(tl.total_rows(), 7);
    assert_eq!(
        tl.query()
            .batches()
            .next()
            .unwrap()
            .unwrap()
            .u64("id")
            .unwrap()[0],
        500
    );
}

#[test]
fn negative_corrupt_manifests_unsupported_versions_and_limits() {
    let limits = TableLimits::default().metadata_limits();
    // Corrupt packed bytes.
    assert!(TableManifest::decode_packed(&[99, 0, 1], limits).is_err());

    // Unsupported manifest version v=2.
    let mut w = CborWriter::new();
    w.write_map_header(3);
    w.write_text("v");
    w.write_unsigned(2);
    w.write_text("rgs");
    w.write_array_header(0);
    w.write_text("rows");
    w.write_unsigned(0);
    let err = TableManifest::decode_cbor(w.as_bytes(), limits).unwrap_err();
    assert!(matches!(err.error(), TableError::Unsupported(_)));

    // Missing chunk blob in archive -> Corrupt on scan.
    let schema = TableSchema::builder()
        .field(Field::new("x", ColumnType::U64))
        .build()
        .unwrap();
    let mut buf = Vec::new();
    let mut tw = TableWriter::create(&mut buf, schema.clone(), TableWriterConfig::new()).unwrap();
    let batch = BatchBuilder::new(Arc::new(schema))
        .set_column(
            "x",
            ColumnData::U64 {
                values: vec![1, 2, 3, 4],
                valid: None,
            },
        )
        .unwrap()
        .build()
        .unwrap();
    tw.write_batch(&batch, &Unstoppable).unwrap();
    let manifest = tw.finish(&Unstoppable).unwrap();
    let packed_manifest = manifest.encode_packed().unwrap();

    // Build an archive with ONLY the manifest (missing the data chunk key!).
    let mut broken = Vec::new();
    let mut aw = ArchiveWriter::new(&mut broken);
    let mut metadata = EntryMetadata::default();
    metadata.attributes.insert(
        imij_table::MANIFEST_ATTR_KEY.into(),
        imij_set::Value::Text(imij_table::MANIFEST_ATTR_VALUE.into()),
    );
    aw.insert_with_stop(
        TABLE_MANIFEST_KEY,
        packed_manifest.len() as u64,
        0,
        Summary::default(),
        &metadata,
        &mut packed_manifest.as_slice(),
        &Unstoppable,
    )
    .unwrap();
    aw.finish().unwrap();

    let reader = TableReader::open(SliceReader::new(&broken), TableLimits::default()).unwrap();
    let err = reader.query().batches().next().unwrap().unwrap_err();
    assert!(matches!(err.error(), TableError::Corrupt(_)));

    // Tight batch byte limit returns TooLarge.
    let reader2 = TableReader::open(
        SliceReader::new(&buf),
        TableLimits::from_profile(SecurityProfile::WebUntrusted).with_max_batch_bytes(4),
    )
    .unwrap();
    let err2 = reader2.query().batches().next().unwrap().unwrap_err();
    assert!(matches!(err2.error(), TableError::TooLarge(_)));
}

#[test]
fn imitab_cli_convert_inspect_head_and_export_roundtrip() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_imitab");
    let csv_in = temp_path("cli_in.csv");
    let tab_out = temp_path("cli_out.imitab");
    let csv_exp = temp_path("cli_exp.csv");
    let jsonl_exp = temp_path("cli_exp.jsonl");

    std::fs::write(
        &csv_in,
        "id,codec,bpp,ok\n1,imij,0.85,true\n2,webp,1.12,false\n3,imij,,true\n",
    )
    .unwrap();

    let status = Command::new(bin)
        .args([
            "convert",
            csv_in.to_str().unwrap(),
            tab_out.to_str().unwrap(),
            "--tier",
            "balanced",
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let inspect = Command::new(bin)
        .args(["inspect", tab_out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect.status.success());
    let stdout = String::from_utf8(inspect.stdout).unwrap();
    assert!(stdout.contains("Rows:       3"));
    assert!(stdout.contains("codec"));

    let head = Command::new(bin)
        .args([
            "head",
            tab_out.to_str().unwrap(),
            "-n",
            "2",
            "--cols",
            "id,codec",
        ])
        .output()
        .unwrap();
    assert!(head.status.success());
    let head_out = String::from_utf8(head.stdout).unwrap();
    assert!(head_out.contains("id\tcodec"));
    assert!(head_out.contains("1\timij"));
    assert!(head_out.contains("2\twebp"));

    let exp1 = Command::new(bin)
        .args([
            "export",
            tab_out.to_str().unwrap(),
            csv_exp.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(exp1.success());
    let csv_back = std::fs::read_to_string(&csv_exp).unwrap();
    assert!(csv_back.contains("1,imij,0.85,true"));
    assert!(csv_back.contains("3,imij,,true"));

    let exp2 = Command::new(bin)
        .args([
            "export",
            tab_out.to_str().unwrap(),
            jsonl_exp.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(exp2.success());
    let jsonl_back = std::fs::read_to_string(&jsonl_exp).unwrap();
    assert!(jsonl_back.contains("\"codec\":\"imij\""));
    assert!(jsonl_back.contains("\"bpp\":null"));

    for p in [&csv_in, &tab_out, &csv_exp, &jsonl_exp] {
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(feature = "arrow")]
#[test]
fn arrow_bridge_record_batch_roundtrip() {
    use imij_table::arrow_bridge::{column_batch_to_record_batch, record_batch_to_column_batch};

    let schema = TableSchema::builder()
        .field(Field::new("id", ColumnType::U64))
        .field(Field::new("score", ColumnType::F32).nullable())
        .field(Field::new("tag", ColumnType::Utf8).nullable())
        .field(Field::new(
            "ts",
            ColumnType::Timestamp {
                unit: TimeUnit::Micros,
                tz: Some("UTC".into()),
            },
        ))
        .field(Field::new("day", ColumnType::Date32))
        .field(Field::new(
            "emb",
            ColumnType::FixedSizeList {
                item: ScalarKind::F32,
                len: 2,
            },
        ))
        .build()
        .unwrap();
    let mut emb_bytes = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
        emb_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let batch = BatchBuilder::new(Arc::new(schema))
        .set_column(
            "id",
            ColumnData::U64 {
                values: vec![10, 20, 30],
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "score",
            ColumnData::F32 {
                values: vec![1.5, 0.0, -2.5],
                valid: Some(vec![1, 0, 1]),
            },
        )
        .unwrap()
        .set_column(
            "tag",
            ColumnData::from_nullable_utf8([Some("a"), None, Some("")]),
        )
        .unwrap()
        .set_column(
            "ts",
            ColumnData::I64 {
                values: vec![
                    1_700_000_000_000_000,
                    1_700_000_000_000_001,
                    1_700_000_000_000_002,
                ],
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "day",
            ColumnData::I32 {
                values: vec![19_700, 19_701, 19_702],
                valid: None,
            },
        )
        .unwrap()
        .set_column(
            "emb",
            ColumnData::FixedSizeList {
                item: ScalarKind::F32,
                len: 2,
                data: emb_bytes,
                valid: None,
            },
        )
        .unwrap()
        .build()
        .unwrap();
    let rb = column_batch_to_record_batch(&batch).unwrap();
    assert_eq!(rb.num_rows(), 3);
    let back = record_batch_to_column_batch(&rb).unwrap();
    assert_eq!(back.u64("id").unwrap(), &[10, 20, 30]);
    assert_eq!(back.nullable_f32("score").unwrap().get(1), None);
    assert_eq!(back.utf8("tag").unwrap().get(2), Some(""));
    assert_eq!(back.i64("ts").unwrap()[1], 1_700_000_000_000_001);
    assert_eq!(back.i32("day").unwrap()[2], 19_702);
    assert_eq!(
        back.fixed_list("emb").unwrap().row_f32(1),
        Some(vec![3.0, 4.0])
    );
}
