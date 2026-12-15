use super::*;
use crate::codec::{TableCompression, encode_column_chunk};
use crate::{ChunkEncoding, ColumnData, ColumnType, Field, ScalarKind, ScalarValue, chunk_key};
use imij::planes::SliceReader;
use imij_set::{EntryMetadata, Summary, Writer};
use std::sync::atomic::{AtomicUsize, Ordering};

fn schema(types: &[ColumnType]) -> TableSchema {
    TableSchema::from_fields(
        types
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                Field::new(format!("c{i}"), ty.clone())
                    .with_id(i as u16)
                    .nullable()
            })
            .collect(),
    )
    .unwrap()
}

fn manifest(schema: TableSchema, cols: Vec<ColChunkMeta>, rows: u64) -> TableManifest {
    let mut manifest = TableManifest::new(0, schema, Default::default());
    manifest
        .push_row_group(RowGroupMeta::new(0, 0, rows, cols))
        .unwrap();
    manifest
}

fn archive(manifest: &TableManifest, blobs: &[Vec<u8>]) -> Vec<u8> {
    let mut writer = Writer::new(Vec::new());
    for (i, blob) in blobs.iter().enumerate() {
        writer
            .insert(
                chunk_key(0, 0, i as u16).unwrap(),
                blob.len() as u64,
                0,
                Summary::default(),
                &mut blob.as_slice(),
            )
            .unwrap();
    }
    let mut metadata = EntryMetadata::default();
    metadata.insert(
        MANIFEST_ATTR_KEY.into(),
        Value::Text(MANIFEST_ATTR_VALUE.into()),
    );
    let packed = manifest.encode_packed().unwrap();
    writer
        .insert_with_metadata(
            TABLE_MANIFEST_KEY,
            packed.len() as u64,
            0,
            Summary::default(),
            &metadata,
            &mut packed.as_slice(),
        )
        .unwrap();
    writer.finish().unwrap().0
}

fn scalar_chunk(id: u16, encoding: ChunkEncoding, key: Option<u64>, rows: u64) -> ColChunkMeta {
    ColChunkMeta::new(
        id,
        encoding,
        key,
        key.map(|_| 2),
        0,
        0,
        if encoding == ChunkEncoding::AllNull {
            rows
        } else {
            0
        },
        None,
        None,
        None,
        None,
        None,
    )
}

struct CountReads<'a>(SliceReader<'a>, &'a AtomicUsize);

impl ReadAt for CountReads<'_> {
    fn len(&mut self) -> Result<u64, imij::Error> {
        self.0.len()
    }

    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.read_exact_at(offset, out)
    }
}

#[test]
fn joint_archive_extent_is_refused_before_payload_reads() {
    let schema = schema(&[ColumnType::U8, ColumnType::U8]);
    let cols = (0..2)
        .map(|id| {
            scalar_chunk(
                id,
                ChunkEncoding::ImiScalar,
                Some(chunk_key(0, 0, id).unwrap()),
                2,
            )
        })
        .collect();
    let bytes = archive(
        &manifest(schema, cols, 2),
        &[vec![0; 70_000], vec![0; 70_000]],
    );
    for threads in [1, 2] {
        let reads = AtomicUsize::new(0);
        let cap = 120_000 + (worker_count(threads, 2) * WORKER_STACK) as u64;
        let limits = TableLimits::default().with_max_batch_bytes(cap);
        let reader =
            TableReader::open(CountReads(SliceReader::new(&bytes), &reads), limits).unwrap();
        let opened = reads.load(Ordering::Relaxed);
        let query = reader.query().with_threads(threads);
        assert!(matches!(
            query.estimate().unwrap_err().error(),
            TableError::TooLarge(_)
        ));
        assert!(matches!(
            query.batches().next().unwrap().unwrap_err().error(),
            TableError::TooLarge(_)
        ));
        assert_eq!(reads.load(Ordering::Relaxed), opened);
    }
}

#[test]
fn inline_allocation_uses_checked_schema_geometry() {
    for ty in [
        ColumnType::FixedBinary { len: 65_535 },
        ColumnType::FixedSizeList {
            item: ScalarKind::U64,
            len: u32::MAX,
        },
    ] {
        let rows = i64::MAX as u64;
        let table = manifest(
            schema(&[ty]),
            vec![scalar_chunk(0, ChunkEncoding::AllNull, None, rows)],
            rows,
        );
        let bytes = archive(&table, &[]);
        let reader = TableReader::open(
            SliceReader::new(&bytes),
            TableLimits::from_profile(SecurityProfile::WebUntrusted).with_max_batch_bytes(2048),
        )
        .unwrap();
        assert!(matches!(
            reader
                .query()
                .batches()
                .next()
                .unwrap()
                .unwrap_err()
                .error(),
            TableError::TooLarge(_)
        ));
    }
}

#[test]
fn manifest_requires_coverage_keys_and_early_group_limit() {
    let field_types = [ColumnType::U8, ColumnType::U8];
    for ids in [vec![0], vec![0, 0], vec![0, 2]] {
        let cols = ids
            .into_iter()
            .map(|id| scalar_chunk(id, ChunkEncoding::AllNull, None, 2))
            .collect();
        let bytes = manifest(schema(&field_types), cols, 2)
            .encode_packed()
            .unwrap();
        assert!(TableManifest::decode_packed(&bytes, MetadataLimits::default()).is_err());
    }
    let col = scalar_chunk(0, ChunkEncoding::ImiScalar, Some(77), 2);
    let invalid = manifest(schema(&field_types[..1]), vec![col], 2)
        .encode_packed()
        .unwrap();
    assert!(TableManifest::decode_packed(&invalid, MetadataLimits::default()).is_err());
    assert!(matches!(
        TableManifest::decode_packed_bounded(&invalid, MetadataLimits::default(), 0)
            .unwrap_err()
            .error(),
        TableError::TooLarge(_)
    ));
    assert_eq!(
        TableLimits::default()
            .with_security_profile(SecurityProfile::WebUntrusted)
            .max_batch_bytes(),
        TableLimits::from_profile(SecurityProfile::WebUntrusted).max_batch_bytes()
    );
}

#[test]
fn prefixes_and_unknown_nan_counts_match_unpruned_rows() {
    let schema = schema(&[ColumnType::Binary, ColumnType::F32]);
    let mut low = vec![255; 32];
    low.push(3);
    let mut high = low.clone();
    high[32] = 7;
    let columns = [
        ColumnData::from_binary([low.as_slice(), high.as_slice(), low.as_slice()]),
        ColumnData::F32 {
            values: vec![4.0, f32::NAN, 4.0],
            valid: None,
        },
    ];
    let chunks: Vec<_> = columns
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            encode_column_chunk(
                field,
                column,
                chunk_key(0, 0, field.id()).unwrap(),
                TableCompression::default(),
            )
            .unwrap()
        })
        .collect();
    let bin = chunks[0].meta.clone();
    let flt = &chunks[1].meta;
    let flt = ColChunkMeta::new(
        flt.col_id(),
        flt.encoding(),
        flt.blob_key(),
        flt.fold_width(),
        0,
        0,
        0,
        None,
        None,
        Some(ScalarValue::F32(4.0)),
        Some(ScalarValue::F32(4.0)),
        None,
    );
    let table = manifest(schema, vec![bin, flt], 3);
    let blobs: Vec<_> = chunks
        .into_iter()
        .map(|chunk| chunk.blob.unwrap())
        .collect();
    let bytes = archive(&table, &blobs);
    let trusted = TableReader::open(SliceReader::new(&bytes), TableLimits::default()).unwrap();
    let untrusted = TableReader::open(
        SliceReader::new(&bytes),
        TableLimits::from_profile(SecurityProfile::WebUntrusted),
    )
    .unwrap();
    assert!(trusted.manifest().row_groups()[0].cols()[0].max().is_none());
    let cases = [
        Predicate::eq("c0", ScalarValue::Bytes(high.clone())),
        Predicate::gt("c0", ScalarValue::Bytes(low.clone())),
        Predicate::between(
            "c0",
            ScalarValue::Bytes(high.clone()),
            ScalarValue::Bytes(high.clone()),
        ),
        Predicate::ne("c1", ScalarValue::F32(4.0)),
    ];
    for (i, predicate) in cases.into_iter().enumerate() {
        let count = |reader: &TableReader<_>| -> usize {
            reader
                .query()
                .filter(predicate.clone())
                .batches()
                .map(|batch| {
                    let batch = batch.unwrap();
                    (0..batch.num_rows())
                        .filter(|&row| {
                            if i == 3 {
                                batch
                                    .nullable_f32("c1")
                                    .unwrap()
                                    .get(row)
                                    .is_some_and(|value| value != 4.0)
                            } else {
                                batch.binary("c0").unwrap().get(row) == Some(high.as_slice())
                            }
                        })
                        .count()
                })
                .sum()
        };
        assert_eq!(count(&untrusted), 1);
        assert_eq!(count(&trusted), count(&untrusted));
    }
}

#[test]
fn rejects_wide_bilevel_and_out_of_range_inline_integer() {
    let ima = imij::ImageInfo::new(2, 1, imij::Channels::Scalar, imij::SampleType::U8);
    let raw = [0, 1];
    let encode = |info: &imij::ImageInfo| {
        imij::ImiEncoderConfig::lossless()
            .encode_samples(
                imij::ImageRef::packed(&raw, info),
                &imij::Metadata::default(),
            )
            .unwrap()
    };
    let wide = encode(&ima);
    let ima = ima.with_significant_bits(&[1]).unwrap();
    let narrow = encode(&ima);
    let chunk = scalar_chunk(
        0,
        ChunkEncoding::ImiBilevel,
        Some(chunk_key(0, 0, 0).unwrap()),
        2,
    );
    let table = manifest(schema(&[ColumnType::Bool]), vec![chunk], 2);
    let bytes = archive(&table, &[wide]);
    let reader = TableReader::open(SliceReader::new(&bytes), TableLimits::default()).unwrap();
    assert!(matches!(
        reader
            .query()
            .batches()
            .next()
            .unwrap()
            .unwrap_err()
            .error(),
        TableError::Corrupt(_)
    ));
    let bytes = archive(&table, &[narrow]);
    let reader = TableReader::open(SliceReader::new(&bytes), TableLimits::default()).unwrap();
    let batch = reader.query().batches().next().unwrap().unwrap();
    assert_eq!(batch.nullable_bool("c0").unwrap().get(1), Some(true));

    let inline = ColChunkMeta::new(
        0,
        ChunkEncoding::ConstantInline,
        None,
        None,
        0,
        0,
        0,
        None,
        None,
        None,
        None,
        Some(ScalarValue::Unsigned(256)),
    );
    let bytes = archive(&manifest(schema(&[ColumnType::U8]), vec![inline], 2), &[]);
    let reader = TableReader::open(SliceReader::new(&bytes), TableLimits::default()).unwrap();
    assert!(matches!(
        reader
            .query()
            .batches()
            .next()
            .unwrap()
            .unwrap_err()
            .error(),
        TableError::Corrupt(_)
    ));
}

#[test]
fn embedded_decode_checks_cancellation_and_reports_poll_spacing() {
    use std::time::{Duration, Instant};

    struct Polls {
        count: AtomicUsize,
        cancel_at: usize,
        spacing: Mutex<(Instant, Duration)>,
    }
    impl Stop for Polls {
        fn check(&self) -> Result<(), StopReason> {
            let now = Instant::now();
            let mut spacing = self.spacing.lock().unwrap();
            spacing.1 = spacing.1.max(now.duration_since(spacing.0));
            spacing.0 = now;
            if self.count.fetch_add(1, Ordering::Relaxed) >= self.cancel_at {
                return Err(StopReason::Cancelled);
            }
            Ok(())
        }
    }

    let schema = schema(&[ColumnType::U32]);
    let field = &schema.fields()[0];
    let values = (0..65_536u32)
        .map(|i| i.wrapping_mul(1_654_881_733))
        .collect();
    let data = ColumnData::U32 {
        values,
        valid: None,
    };
    let chunk = encode_column_chunk(
        field,
        &data,
        chunk_key(0, 0, 0).unwrap(),
        TableCompression::Fast,
    )
    .unwrap();
    for cancel_at in [8, usize::MAX] {
        let polls = Polls {
            count: AtomicUsize::new(0),
            cancel_at,
            spacing: Mutex::new((Instant::now(), Duration::ZERO)),
        };
        let result = decode_column_chunk(
            field,
            &chunk.meta,
            data.len(),
            chunk.blob.as_deref(),
            ChunkBudget {
                metadata: MetadataLimits::default(),
                space: 64 << 20,
                stop: &polls,
            },
        );
        if cancel_at == 8 {
            assert!(matches!(result.unwrap_err().error(), TableError::Cancelled));
            assert!(polls.count.load(Ordering::Relaxed) > cancel_at);
        } else {
            assert_eq!(result.unwrap(), data);
        }
        eprintln!(
            "embedded decode cancel_at={cancel_at} polls={} max_spacing_us={}",
            polls.count.load(Ordering::Relaxed),
            polls.spacing.lock().unwrap().1.as_micros()
        );
    }
}
