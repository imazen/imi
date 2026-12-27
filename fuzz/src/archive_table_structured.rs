use std::sync::Arc;

use imij::planes::SliceReader;
use imij_set::{HashAlgorithm, Reader, Summary, Writer};
use imij_table::{
    BatchBuilder, ChunkEncoding, ColumnBatch, ColumnData, ColumnType, Field, NullPolicy, Predicate,
    ScalarValue, SecurityProfile, TableLimits, TableReader, TableSchema, TableWriter,
    TableWriterConfig, Unstoppable,
};

use crate::{FILE_CAP, control};

type Row = (u32, u32, Option<u32>, Vec<u8>);

fn matching(reader: &TableReader<SliceReader<'_>>, cutoff: u32, prune: bool) -> Vec<Row> {
    let query = reader.query();
    let query = if prune {
        query.filter(Predicate::ge(
            "id",
            ScalarValue::Unsigned(u64::from(cutoff)),
        ))
    } else {
        query
    };
    let mut rows = Vec::new();
    for batch in query.batches() {
        let batch = batch.unwrap();
        let masked = batch.nullable_u32("masked").unwrap();
        let data = batch.binary("bytes").unwrap();
        let stamp = batch.u32("stamp").unwrap();
        for (i, &id) in batch.u32("id").unwrap().iter().enumerate() {
            if id >= cutoff {
                rows.push((id, stamp[i], masked.get(i), data.get(i).unwrap().to_vec()));
            }
        }
    }
    rows
}

pub fn check(input: &[u8]) {
    let count = 3 + usize::from(control(input, 0) % 8);
    let step = u32::from(control(input, 1) % 8) + 1;
    let cutoff = u32::from(control(input, 2) % 40);
    let stamp = u32::from(control(input, 3));
    let schema = TableSchema::builder()
        .field(Field::new("id", ColumnType::U32))
        .field(Field::new("stamp", ColumnType::U32))
        .field(Field::new("masked", ColumnType::U32).nullable_with(NullPolicy::MaskPlane))
        .field(Field::new("bytes", ColumnType::Binary))
        .build()
        .unwrap();
    let mut oracle = Vec::<Row>::new();
    let mut batches = Vec::<ColumnBatch>::new();
    for group in 0..3u32 {
        let rows: Vec<Row> = (0..count)
            .map(|i| {
                let id = group * 20 + (i as u32 * step) % 20;
                let masked = (i % 3 != 0).then_some(id.wrapping_mul(97));
                let data = vec![0xff; 15 + (i + group as usize) % 21];
                (id, stamp + group, masked, data)
            })
            .collect();
        batches.push(
            BatchBuilder::new(Arc::new(schema.clone()))
                .set_column(
                    "id",
                    ColumnData::U32 {
                        values: rows.iter().map(|r| r.0).collect(),
                        valid: None,
                    },
                )
                .unwrap()
                .set_column(
                    "stamp",
                    ColumnData::U32 {
                        values: vec![stamp + group; count],
                        valid: None,
                    },
                )
                .unwrap()
                .set_column(
                    "masked",
                    ColumnData::U32 {
                        values: rows.iter().map(|r| r.2.unwrap_or(0)).collect(),
                        valid: Some(rows.iter().map(|r| u8::from(r.2.is_some())).collect()),
                    },
                )
                .unwrap()
                .set_column(
                    "bytes",
                    ColumnData::from_binary(rows.iter().map(|r| r.3.as_slice())),
                )
                .unwrap()
                .build()
                .unwrap(),
        );
        oracle.extend(rows.into_iter().filter(|r| r.0 >= cutoff));
    }

    let mut base = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    base.insert(1, 4, 0, Summary::default(), &mut b"base".as_slice())
        .unwrap();
    base.insert(2, 4, 0, Summary::default(), &mut b"kept".as_slice())
        .unwrap();
    let (base, first) = base.finish().unwrap();
    let mut append = Writer::append(base, &first, first.end()).unwrap();
    append
        .insert(1, 4, 0, Summary::default(), &mut b"next".as_slice())
        .unwrap();
    let config =
        TableWriterConfig::new().with_colocated_table("structured", 1 << 32, (2 << 32) - 1);
    TableWriter::write_into_archive(&mut append, schema, config, &batches, &Unstoppable).unwrap();
    let (file, second) = append.finish().unwrap();
    assert_eq!((first.format_version(), second.format_version()), (3, 3));
    assert!(file.len() <= FILE_CAP);

    let mut archive_limits = imij_set::Limits::default();
    archive_limits.max_segments = 2;
    archive_limits.max_batch_keys = 64;
    archive_limits.max_batch_pages = 32;
    archive_limits.max_batch_read_bytes = FILE_CAP as u64;
    let mut archive = Reader::open(SliceReader::new(&file))
        .unwrap()
        .with_limits(archive_limits);
    let latest = archive.get(1).unwrap().unwrap();
    assert_eq!(archive.read_entry_bounded(&latest, 4).unwrap(), b"next");
    let earlier = archive.get(2).unwrap().unwrap();
    assert_eq!(archive.read_entry_bounded(&earlier, 4).unwrap(), b"kept");

    let open = |profile| {
        let limits = TableLimits::from_profile(profile)
            .with_archive_limits(archive_limits)
            .with_max_discovery_entries(32)
            .with_max_row_groups(3)
            .with_max_batch_bytes(64 << 20);
        TableReader::open_named(SliceReader::new(&file), "structured", limits).unwrap()
    };
    let trusted = open(SecurityProfile::LocalTrusted);
    assert_eq!(trusted.num_row_groups(), 3);
    for group in trusted.manifest().row_groups() {
        let encodings: Vec<_> = group
            .cols()
            .iter()
            .map(|column| column.encoding())
            .collect();
        assert_eq!(
            encodings,
            [
                ChunkEncoding::ImiScalar,
                ChunkEncoding::ConstantInline,
                ChunkEncoding::ImiPlanarMasked,
                ChunkEncoding::ImiPlanarVarByte,
            ]
        );
    }
    assert_eq!(matching(&trusted, cutoff, true), oracle);
    assert_eq!(matching(&trusted, cutoff, false), oracle);
    assert_eq!(
        matching(&open(SecurityProfile::WebUntrusted), cutoff, true),
        oracle
    );
}
