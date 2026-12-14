//! Streaming O(1-row-group) `.imitab` writer, crash-safe appender, and `.imiset` co-location writer.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use how_far::Stop;
use imij::HashAlgorithm;
use imij::planes::SeekReader;
use imij_set::{EntryMetadata, IndexPlacement, Summary, Value, Writer as ArchiveWriter};
use rayon::prelude::*;
use whereat::at;

use crate::batch::ColumnBatch;
use crate::codec::{TableCompression, encode_column_chunk};
use crate::error::{TableError, TableResult, check_stop, from_set};
use crate::manifest::{
    MANIFEST_ATTR_KEY, MANIFEST_ATTR_VALUE, RowGroupMeta, TABLE_MANIFEST_KEY, TABLE_NAME_ATTR_KEY,
    TableManifest, chunk_key,
};
use crate::reader::TableLimits;
use crate::schema::TableSchema;

/// Default row group size (`65,536` rows).
pub const DEFAULT_ROW_GROUP_ROWS: usize = 65_536;

/// Configuration for [`TableWriter`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TableWriterConfig {
    compression: TableCompression,
    row_group_rows: usize,
    checksum: HashAlgorithm,
    threads: usize,
    key_base: u64,
    manifest_key: u64,
    table_name: Option<String>,
    meta: BTreeMap<String, String>,
}

impl Default for TableWriterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl TableWriterConfig {
    #[must_use]
    pub fn new() -> Self {
        Self {
            compression: TableCompression::Balanced,
            row_group_rows: DEFAULT_ROW_GROUP_ROWS,
            checksum: HashAlgorithm::Xxh3_128,
            threads: 1,
            key_base: 0,
            manifest_key: TABLE_MANIFEST_KEY,
            table_name: None,
            meta: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn with_compression(mut self, compression: TableCompression) -> Self {
        self.compression = compression;
        self
    }

    /// Set target rows per row group (clamped to `1..=1_048_576`).
    #[must_use]
    pub const fn with_row_group_rows(mut self, rows: usize) -> Self {
        self.row_group_rows = if rows == 0 {
            1
        } else if rows > 1_048_576 {
            1_048_576
        } else {
            rows
        };
        self
    }

    #[must_use]
    pub const fn with_checksum(mut self, algorithm: HashAlgorithm) -> Self {
        self.checksum = algorithm;
        self
    }

    /// Number of threads for parallel column encoding within each row group.
    #[must_use]
    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.threads = if threads == 0 { 1 } else { threads };
        self
    }

    /// Set a disjoint `key_base` and `manifest_key` for co-located `.imiset` named tables.
    /// `manifest_key` MUST be strictly greater than all chunk keys written for this table.
    #[must_use]
    pub fn with_colocated_table(
        mut self,
        table_name: impl Into<String>,
        key_base: u64,
        manifest_key: u64,
    ) -> Self {
        self.table_name = Some(table_name.into());
        self.key_base = key_base;
        self.manifest_key = manifest_key;
        self
    }

    /// Add a table-level provenance/application metadata entry.
    #[must_use]
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.meta.insert(key.into(), value.into());
        self
    }

    #[must_use]
    pub const fn compression(&self) -> TableCompression {
        self.compression
    }

    #[must_use]
    pub const fn row_group_rows(&self) -> usize {
        self.row_group_rows
    }

    #[must_use]
    pub const fn checksum(&self) -> HashAlgorithm {
        self.checksum
    }

    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    #[must_use]
    pub const fn key_base(&self) -> u64 {
        self.key_base
    }

    #[must_use]
    pub const fn manifest_key(&self) -> u64 {
        self.manifest_key
    }

    #[must_use]
    pub fn table_name(&self) -> Option<&str> {
        self.table_name.as_deref()
    }
}

/// Streaming O(1-row-group RAM) writer for `.imitab` files and co-located `.imiset` tables.
pub struct TableWriter<W: Write> {
    archive: ArchiveWriter<W>,
    schema: Arc<TableSchema>,
    config: TableWriterConfig,
    manifest: TableManifest,
    pending: Option<ColumnBatch>,
    pool: Option<rayon::ThreadPool>,
    next_rg_id: u32,
    next_row_offset: u64,
}

impl TableWriter<BufWriter<File>> {
    /// Create a new standalone `.imitab` file at `path`.
    pub fn create_path(
        path: impl AsRef<Path>,
        schema: TableSchema,
        config: TableWriterConfig,
    ) -> TableResult<Self> {
        let file = File::create(path.as_ref()).map_err(|e| at!(TableError::Io(e)))?;
        Self::create(BufWriter::new(file), schema, config)
    }

    /// Open an existing `.imitab` file for crash-safe append-only row-group appends.
    ///
    /// Never rewrites prior bytes; crash mid-append leaves the prior generation
    /// completely recoverable via `imij_set::Reader::recover` / `TableReader::recover_path`.
    pub fn append_path(path: impl AsRef<Path>, config: TableWriterConfig) -> TableResult<Self> {
        let path = path.as_ref();
        let read_file = File::open(path).map_err(|e| at!(TableError::Io(e)))?;
        let mut reader = imij_set::Reader::open(SeekReader::new(read_file))
            .map_err(|e| at!(TableError::Io(e)))?;
        let prev_snapshot = reader.snapshot().clone();
        let manifest_entry = reader
            .get(config.manifest_key)
            .map_err(|e| at!(TableError::Io(e)))?
            .ok_or_else(|| {
                at!(TableError::Corrupt(
                    "existing .imitab missing TABLE_MANIFEST_KEY".into()
                ))
            })?;
        let limits = TableLimits::default();
        let max_manifest = usize::try_from(limits.metadata_limits().max_single_chunk_bytes())
            .unwrap_or(usize::MAX);
        let packed = reader
            .read_entry_bounded(&manifest_entry, max_manifest)
            .map_err(|e| at!(TableError::Io(e)))?;
        let manifest = TableManifest::decode_packed(&packed, limits.metadata_limits())?;
        let schema = Arc::new(manifest.schema().clone());
        let next_rg_id = u32::try_from(manifest.row_groups().len())
            .map_err(|_| at!(TableError::TooLarge("row group id overflow".into())))?;
        let next_row_offset = manifest.total_rows();
        let mut cfg = config;
        cfg.key_base = manifest.key_base();
        drop(reader);

        let mut write_file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| at!(TableError::Io(e)))?;
        let start_offset = prev_snapshot.end();
        write_file
            .seek(SeekFrom::Start(start_offset))
            .map_err(|e| at!(TableError::Io(e)))?;
        let archive =
            ArchiveWriter::append(BufWriter::new(write_file), &prev_snapshot, start_offset)
                .map_err(|e| at!(TableError::Io(e)))?
                .with_hash_algorithm(cfg.checksum)
                .map_err(|e| at!(TableError::Io(e)))?
                .with_index_placement(IndexPlacement::AtCommit)
                .map_err(|e| at!(TableError::Io(e)))?;

        let pool = build_worker_pool(cfg.threads, schema.len())?;
        Ok(Self {
            archive,
            schema,
            config: cfg,
            manifest,
            pending: None,
            pool,
            next_rg_id,
            next_row_offset,
        })
    }
}

impl<W: Write> TableWriter<W> {
    /// Create a new table writer targeting any `std::io::Write` sink.
    pub fn create(sink: W, schema: TableSchema, config: TableWriterConfig) -> TableResult<Self> {
        let archive = ArchiveWriter::new(sink)
            .with_hash_algorithm(config.checksum)
            .map_err(|e| at!(TableError::Io(e)))?
            .with_index_placement(IndexPlacement::AtCommit)
            .map_err(|e| at!(TableError::Io(e)))?;
        let manifest = TableManifest::new(config.key_base, schema.clone(), config.meta.clone());
        let pool = build_worker_pool(config.threads, schema.len())?;
        Ok(Self {
            archive,
            schema: Arc::new(schema),
            config,
            manifest,
            pending: None,
            pool,
            next_rg_id: 0,
            next_row_offset: 0,
        })
    }

    #[must_use]
    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    /// Buffer and stream-flush one [`ColumnBatch`], flushing complete row groups
    /// directly to the underlying `imij-set` archive so peak RAM stays O(1 RG).
    pub fn write_batch(&mut self, batch: &ColumnBatch, stop: &dyn Stop) -> TableResult<()> {
        check_stop(stop)?;
        if batch.schema() != self.schema.as_ref() {
            return Err(at!(TableError::InvalidSchema(
                "batch schema does not match TableWriter schema".into()
            )));
        }
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let target = self.config.row_group_rows;
        let mut offset = 0usize;
        let total = batch.num_rows();

        while offset < total {
            check_stop(stop)?;
            let have = self.pending.as_ref().map_or(0, ColumnBatch::num_rows);
            let need = target - have;
            let take = need.min(total - offset);
            if have == 0 && offset == 0 && take == total && take == target {
                self.flush_row_group(batch, stop)?;
                offset += take;
                continue;
            }
            let slice = if offset == 0 && take == total {
                batch.clone()
            } else {
                batch.slice(offset, offset + take)
            };
            if let Some(p) = &mut self.pending {
                p.extend_from(&slice)?;
            } else {
                self.pending = Some(slice);
            }
            offset += take;
            if self
                .pending
                .as_ref()
                .is_some_and(|p| p.num_rows() >= target)
            {
                let rg_batch = self.pending.take().unwrap();
                self.flush_row_group(&rg_batch, stop)?;
            }
        }
        Ok(())
    }

    fn flush_row_group(&mut self, batch: &ColumnBatch, stop: &dyn Stop) -> TableResult<()> {
        check_stop(stop)?;
        let rg_id = self.next_rg_id;
        let rg_rows = batch.num_rows() as u64;
        let key_base = self.config.key_base;
        let manifest_key = self.config.manifest_key;
        let compression = self.config.compression;
        let fields = self.schema.fields();
        let cols = batch.columns();

        // Precompute keys and ensure strictly < manifest_key.
        let mut keys = Vec::with_capacity(fields.len());
        for f in fields {
            let k = chunk_key(key_base, rg_id, f.id())?;
            if k >= manifest_key {
                return Err(at!(TableError::TooLarge(
                    "chunk key collided with manifest_key".into()
                )));
            }
            keys.push(k);
        }

        let encoded: Vec<_> = if let Some(pool) = &self.pool {
            pool.install(|| {
                (0..fields.len())
                    .into_par_iter()
                    .map(|i| {
                        check_stop(stop)?;
                        encode_column_chunk(&fields[i], &cols[i], keys[i], compression)
                    })
                    .collect::<TableResult<Vec<_>>>()
            })?
        } else {
            let mut out = Vec::with_capacity(fields.len());
            for i in 0..fields.len() {
                check_stop(stop)?;
                out.push(encode_column_chunk(
                    &fields[i],
                    &cols[i],
                    keys[i],
                    compression,
                )?);
            }
            out
        };

        let mut col_metas = Vec::with_capacity(encoded.len());
        let empty_meta = EntryMetadata::default();
        for (i, enc) in encoded.into_iter().enumerate() {
            check_stop(stop)?;
            if let Some(blob) = enc.blob {
                let mut slice = blob.as_slice();
                self.archive
                    .insert_with_stop(
                        keys[i],
                        blob.len() as u64,
                        0,
                        Summary::default(),
                        &empty_meta,
                        &mut slice,
                        stop,
                    )
                    .map_err(from_set)?;
            }
            col_metas.push(enc.meta);
        }

        let rg = RowGroupMeta::new(rg_id, self.next_row_offset, rg_rows, col_metas);
        self.manifest.push_row_group(rg)?;
        self.next_rg_id = rg_id
            .checked_add(1)
            .ok_or_else(|| at!(TableError::TooLarge("row group count overflow".into())))?;
        self.next_row_offset += rg_rows;
        Ok(())
    }

    /// Flush any partial final row group, emit the deterministic CBOR+Mode 2 Zstd
    /// manifest last at `manifest_key`, commit the atomic `IMIJSET\x02` footer,
    /// and return `(sink, manifest)`.
    pub fn finish_into_inner(mut self, stop: &dyn Stop) -> TableResult<(W, TableManifest)> {
        check_stop(stop)?;
        if let Some(rem) = self.pending.take()
            && rem.num_rows() > 0
        {
            self.flush_row_group(&rem, stop)?;
        }
        let packed_manifest = self.manifest.encode_packed()?;
        let mut entry_meta = EntryMetadata::default();
        entry_meta.attributes.insert(
            MANIFEST_ATTR_KEY.into(),
            Value::Text(MANIFEST_ATTR_VALUE.into()),
        );
        if let Some(name) = &self.config.table_name {
            entry_meta
                .attributes
                .insert(TABLE_NAME_ATTR_KEY.into(), Value::Text(name.clone()));
        }
        let mut slice = packed_manifest.as_slice();
        self.archive
            .insert_with_stop(
                self.config.manifest_key,
                packed_manifest.len() as u64,
                0,
                Summary::default(),
                &entry_meta,
                &mut slice,
                stop,
            )
            .map_err(from_set)?;
        let (mut sink, _snapshot) = self.archive.finish().map_err(|e| at!(TableError::Io(e)))?;
        sink.flush().map_err(|e| at!(TableError::Io(e)))?;
        Ok((sink, self.manifest))
    }

    /// Flush, write manifest, and commit the archive, returning the final [`TableManifest`].
    pub fn finish(self, stop: &dyn Stop) -> TableResult<TableManifest> {
        let (_, manifest) = self.finish_into_inner(stop)?;
        Ok(manifest)
    }

    /// Write a complete named table directly into an open `imij-set` archive
    /// writer alongside images or other tables (multimodal `.imiset` co-location).
    ///
    /// All keys emitted lie strictly in `[key_base + (1 << 16) ..= manifest_key]`,
    /// written in strictly ascending key order.
    pub fn write_into_archive(
        archive: &mut ArchiveWriter<W>,
        schema: TableSchema,
        config: TableWriterConfig,
        batches: &[ColumnBatch],
        stop: &dyn Stop,
    ) -> TableResult<TableManifest> {
        check_stop(stop)?;
        let table_name = config.table_name.clone().ok_or_else(|| {
            at!(TableError::InvalidInput(
                "co-located .imiset table requires with_colocated_table(name, key_base, manifest_key)".into()
            ))
        })?;
        let mut manifest = TableManifest::new(config.key_base, schema.clone(), config.meta.clone());
        let mut next_rg_id = 0u32;
        let mut next_row_offset = 0u64;
        let empty_meta = EntryMetadata::default();

        for batch in batches {
            check_stop(stop)?;
            if batch.schema() != &schema {
                return Err(at!(TableError::InvalidSchema(
                    "batch schema mismatch".into()
                )));
            }
            let target = config.row_group_rows;
            let mut off = 0usize;
            while off < batch.num_rows() {
                check_stop(stop)?;
                let take = target.min(batch.num_rows() - off);
                let sub = if off == 0 && take == batch.num_rows() {
                    batch.clone()
                } else {
                    batch.slice(off, off + take)
                };
                off += take;
                let fields = schema.fields();
                let cols = sub.columns();
                let mut col_metas = Vec::with_capacity(fields.len());
                for i in 0..fields.len() {
                    check_stop(stop)?;
                    let k = chunk_key(config.key_base, next_rg_id, fields[i].id())?;
                    if k >= config.manifest_key {
                        return Err(at!(TableError::TooLarge(
                            "co-located chunk key exceeded manifest_key".into()
                        )));
                    }
                    let enc = encode_column_chunk(&fields[i], &cols[i], k, config.compression)?;
                    if let Some(blob) = enc.blob {
                        let mut slice = blob.as_slice();
                        archive
                            .insert_with_stop(
                                k,
                                blob.len() as u64,
                                0,
                                Summary::default(),
                                &empty_meta,
                                &mut slice,
                                stop,
                            )
                            .map_err(from_set)?;
                    }
                    col_metas.push(enc.meta);
                }
                let rg = RowGroupMeta::new(next_rg_id, next_row_offset, take as u64, col_metas);
                manifest.push_row_group(rg)?;
                next_rg_id += 1;
                next_row_offset += take as u64;
            }
        }

        let packed_manifest = manifest.encode_packed()?;
        let mut entry_meta = EntryMetadata::default();
        entry_meta.attributes.insert(
            MANIFEST_ATTR_KEY.into(),
            Value::Text(MANIFEST_ATTR_VALUE.into()),
        );
        entry_meta
            .attributes
            .insert(TABLE_NAME_ATTR_KEY.into(), Value::Text(table_name));
        let mut slice = packed_manifest.as_slice();
        archive
            .insert_with_stop(
                config.manifest_key,
                packed_manifest.len() as u64,
                0,
                Summary::default(),
                &entry_meta,
                &mut slice,
                stop,
            )
            .map_err(from_set)?;
        Ok(manifest)
    }
}

fn build_worker_pool(threads: usize, cols: usize) -> TableResult<Option<rayon::ThreadPool>> {
    if threads > 1 && cols > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.min(cols))
            .build()
            .map_err(|e| at!(TableError::Io(std::io::Error::other(e))))?;
        Ok(Some(pool))
    } else {
        Ok(None)
    }
}
