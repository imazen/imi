//! O(1)-open `.imitab` / `.imiset` reader with projection pushdown, exact zone-map
//! predicate pruning, peak-RAM query estimation, and parallel batch decoding.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use how_far::{NoPulse, Pulse, Stop};
use imij::planes::{ReadAt, SeekReader};
use imij::{MetadataLimits, SecurityProfile};
use imij_set::{Reader as ArchiveReader, Value};
use rayon::prelude::*;
use whereat::at;

use crate::batch::ColumnBatch;
use crate::codec::decode_column_chunk;
use crate::error::{TableError, TableResult, check_pulse, from_set};
use crate::manifest::{
    MANIFEST_ATTR_KEY, MANIFEST_ATTR_VALUE, TABLE_MANIFEST_KEY, TABLE_NAME_ATTR_KEY, TableManifest,
};
use crate::predicate::{Predicate, can_prune_row_group};
use crate::schema::TableSchema;

/// Security and resource admission limits for [`TableReader`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct TableLimits {
    metadata_limits: MetadataLimits,
    max_batch_bytes: u64,
    max_row_groups: usize,
    archive_limits: imij_set::Limits,
}

impl Default for TableLimits {
    fn default() -> Self {
        Self::from_profile(SecurityProfile::LocalTrusted)
    }
}

impl TableLimits {
    /// Construct limits from an `imij` [`SecurityProfile`] preset.
    #[must_use]
    pub fn from_profile(profile: SecurityProfile) -> Self {
        Self {
            metadata_limits: profile.metadata_limits(),
            max_batch_bytes: match profile {
                SecurityProfile::WebUntrusted => 64 << 20,
                SecurityProfile::LocalTrusted => 1 << 30,
                SecurityProfile::Unbounded => u64::MAX,
                _ => 256 << 20,
            },
            max_row_groups: 1_000_000,
            archive_limits: imij_set::Limits::default(),
        }
    }

    #[must_use]
    pub const fn with_security_profile(mut self, profile: SecurityProfile) -> Self {
        self.metadata_limits = profile.metadata_limits();
        self
    }

    #[must_use]
    pub const fn with_metadata_limits(mut self, limits: MetadataLimits) -> Self {
        self.metadata_limits = limits;
        self
    }

    #[must_use]
    pub const fn with_max_batch_bytes(mut self, bytes: u64) -> Self {
        self.max_batch_bytes = bytes;
        self
    }

    #[must_use]
    pub const fn with_max_row_groups(mut self, max: usize) -> Self {
        self.max_row_groups = max;
        self
    }

    #[must_use]
    pub const fn with_archive_limits(mut self, limits: imij_set::Limits) -> Self {
        self.archive_limits = limits;
        self
    }

    #[must_use]
    pub const fn metadata_limits(&self) -> MetadataLimits {
        self.metadata_limits
    }

    #[must_use]
    pub const fn max_batch_bytes(&self) -> u64 {
        self.max_batch_bytes
    }

    #[must_use]
    pub const fn max_row_groups(&self) -> usize {
        self.max_row_groups
    }
}

/// Upfront resource estimate returned by [`TableQuery::estimate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct QueryEstimate {
    peak_ram_bytes: u64,
    compressed_bytes: u64,
    raw_bytes: u64,
    matched_row_groups: usize,
    total_row_groups: usize,
    matched_rows: u64,
}

impl QueryEstimate {
    #[must_use]
    pub const fn peak_ram_bytes(&self) -> u64 {
        self.peak_ram_bytes
    }

    #[must_use]
    pub const fn compressed_bytes(&self) -> u64 {
        self.compressed_bytes
    }

    #[must_use]
    pub const fn raw_bytes(&self) -> u64 {
        self.raw_bytes
    }

    #[must_use]
    pub const fn matched_row_groups(&self) -> usize {
        self.matched_row_groups
    }

    #[must_use]
    pub const fn total_row_groups(&self) -> usize {
        self.total_row_groups
    }

    #[must_use]
    pub const fn matched_rows(&self) -> u64 {
        self.matched_rows
    }
}

/// O(1)-open reader over standalone `.imitab` or co-located `.imiset` tables.
pub struct TableReader<S: ReadAt> {
    archive: Mutex<ArchiveReader<S>>,
    manifest: TableManifest,
    schema: Arc<TableSchema>,
    limits: TableLimits,
}

impl TableReader<SeekReader<File>> {
    /// Open a standalone `.imitab` file from disk.
    pub fn open_path(path: impl AsRef<Path>, limits: TableLimits) -> TableResult<Self> {
        let file = File::open(path.as_ref()).map_err(|e| at!(TableError::Io(e)))?;
        Self::open(SeekReader::new(file), limits)
    }

    /// Open a named table co-located inside an `.imiset` archive on disk.
    pub fn open_named_path(
        path: impl AsRef<Path>,
        table_name: &str,
        limits: TableLimits,
    ) -> TableResult<Self> {
        let file = File::open(path.as_ref()).map_err(|e| at!(TableError::Io(e)))?;
        Self::open_named(SeekReader::new(file), table_name, limits)
    }

    /// Crash-recover a standalone `.imitab` file with a torn/truncated append tail
    /// via `imij_set::Reader::recover`, falling back to the last valid generation.
    pub fn recover_path(
        path: impl AsRef<Path>,
        max_scan_bytes: u64,
        limits: TableLimits,
    ) -> TableResult<Self> {
        let file = File::open(path.as_ref()).map_err(|e| at!(TableError::Io(e)))?;
        let mut archive = ArchiveReader::recover(SeekReader::new(file), max_scan_bytes)
            .map_err(|e| at!(TableError::Io(e)))?;
        archive = archive.with_limits(limits.archive_limits);
        Self::from_archive_key(archive, TABLE_MANIFEST_KEY, limits)
    }
}

impl<S: ReadAt> TableReader<S> {
    /// Open a standalone `.imitab` archive from any positional [`ReadAt`] source.
    pub fn open(source: S, limits: TableLimits) -> TableResult<Self> {
        let archive = ArchiveReader::open(source)
            .map_err(|e| at!(TableError::Io(e)))?
            .with_limits(limits.archive_limits);
        Self::from_archive_key(archive, TABLE_MANIFEST_KEY, limits)
    }

    /// Open a named table co-located inside an `.imiset` archive alongside images.
    pub fn open_named(source: S, table_name: &str, limits: TableLimits) -> TableResult<Self> {
        let mut archive = ArchiveReader::open(source)
            .map_err(|e| at!(TableError::Io(e)))?
            .with_limits(limits.archive_limits);
        let mut listing = archive.listing().map_err(|e| at!(TableError::Io(e)))?;
        let mut found_key = None;
        while let Some(entry) = listing
            .next(&mut archive)
            .map_err(|e| at!(TableError::Io(e)))?
        {
            let attrs = &entry.metadata().attributes;
            let is_manifest =
                attrs.get(MANIFEST_ATTR_KEY) == Some(&Value::Text(MANIFEST_ATTR_VALUE.to_owned()));
            let matches_name =
                attrs.get(TABLE_NAME_ATTR_KEY) == Some(&Value::Text(table_name.to_owned()));
            if is_manifest && matches_name {
                found_key = Some(entry.key());
                break;
            }
        }
        let key = found_key.ok_or_else(|| {
            at!(TableError::InvalidInput(format!(
                "named table {table_name:?} not found in archive"
            )))
        })?;
        Self::from_archive_key(archive, key, limits)
    }

    /// List all co-located named tables present in an `.imiset` archive.
    pub fn list_tables(source: S) -> TableResult<Vec<String>> {
        let mut archive = ArchiveReader::open(source).map_err(|e| at!(TableError::Io(e)))?;
        let mut listing = archive.listing().map_err(|e| at!(TableError::Io(e)))?;
        let mut names = Vec::new();
        while let Some(entry) = listing
            .next(&mut archive)
            .map_err(|e| at!(TableError::Io(e)))?
        {
            let attrs = &entry.metadata().attributes;
            if attrs.get(MANIFEST_ATTR_KEY) == Some(&Value::Text(MANIFEST_ATTR_VALUE.to_owned()))
                && let Some(Value::Text(name)) = attrs.get(TABLE_NAME_ATTR_KEY)
            {
                names.push(name.clone());
            }
        }
        Ok(names)
    }

    fn from_archive_key(
        mut archive: ArchiveReader<S>,
        manifest_key: u64,
        limits: TableLimits,
    ) -> TableResult<Self> {
        let entry = archive
            .get(manifest_key)
            .map_err(|e| at!(TableError::Io(e)))?
            .ok_or_else(|| {
                at!(TableError::Corrupt(format!(
                    "manifest key {manifest_key} not found in archive"
                )))
            })?;
        let max_bytes =
            usize::try_from(limits.metadata_limits.max_single_chunk_bytes()).unwrap_or(usize::MAX);
        if entry.len() > max_bytes as u64 {
            return Err(at!(TableError::TooLarge(
                "manifest blob exceeds metadata limit".into()
            )));
        }
        let packed = archive
            .read_entry_bounded(&entry, max_bytes)
            .map_err(|e| at!(TableError::Io(e)))?;
        let manifest = TableManifest::decode_packed(&packed, limits.metadata_limits)?;
        if manifest.row_groups().len() > limits.max_row_groups {
            return Err(at!(TableError::TooLarge(
                "row group count exceeds TableLimits::max_row_groups".into()
            )));
        }
        let schema = Arc::new(manifest.schema().clone());
        Ok(Self {
            archive: Mutex::new(archive),
            manifest,
            schema,
            limits,
        })
    }

    #[must_use]
    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    #[must_use]
    pub fn manifest(&self) -> &TableManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.manifest.total_rows()
    }

    #[must_use]
    pub fn num_row_groups(&self) -> usize {
        self.manifest.row_groups().len()
    }

    /// Start building a scan query over this table.
    #[must_use]
    pub fn query(&self) -> TableQuery<'_, S> {
        TableQuery {
            reader: self,
            projected: None,
            predicate: None,
            row_groups: None,
            threads: 1,
            stop: None,
            pulse: None,
        }
    }
}

/// Configurable scan query with projection pushdown, zone-map pruning, and resource estimation.
pub struct TableQuery<'a, S: ReadAt> {
    reader: &'a TableReader<S>,
    projected: Option<(Arc<TableSchema>, Vec<usize>)>,
    predicate: Option<Predicate>,
    row_groups: Option<Vec<usize>>,
    threads: usize,
    stop: Option<&'a dyn Stop>,
    pulse: Option<&'a dyn Pulse>,
}

impl<'a, S: ReadAt> TableQuery<'a, S> {
    /// Push down a column projection so ONLY projected column blobs are read and decoded.
    pub fn project(mut self, names: &[&str]) -> TableResult<Self> {
        let (sub, indices) = self.reader.schema.project(names)?;
        self.projected = Some((Arc::new(sub), indices));
        Ok(self)
    }

    /// Attach a zone-map pruning predicate.
    #[must_use]
    pub fn filter(mut self, predicate: Predicate) -> Self {
        self.predicate = Some(predicate);
        self
    }

    /// Restrict scanning to a specific subset of 0-based row-group indices
    /// (useful for parallel partitioned scans across worker threads).
    #[must_use]
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = usize>) -> Self {
        self.row_groups = Some(row_groups.into_iter().collect());
        self
    }

    /// Set the thread count for parallel column decoding within each row group.
    #[must_use]
    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.threads = if threads == 0 { 1 } else { threads };
        self
    }

    /// Attach a cooperative cancellation [`Stop`] token.
    #[must_use]
    pub fn with_stop(mut self, stop: &'a dyn Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Attach a cooperative progress + cancellation [`Pulse`] token.
    #[must_use]
    pub fn with_pulse(mut self, pulse: &'a dyn Pulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn selected_row_groups(&self) -> Vec<usize> {
        let rgs = self.reader.manifest.row_groups();
        let candidates: Vec<usize> = match &self.row_groups {
            Some(list) => list.iter().copied().filter(|&i| i < rgs.len()).collect(),
            None => (0..rgs.len()).collect(),
        };
        match &self.predicate {
            None => candidates,
            Some(pred) => candidates
                .into_iter()
                .filter(|&idx| !can_prune_row_group(pred, &self.reader.schema, &rgs[idx]))
                .collect(),
        }
    }

    fn projected_schema_and_indices(&self) -> (Arc<TableSchema>, Vec<usize>) {
        if let Some((s, idx)) = &self.projected {
            (Arc::clone(s), idx.clone())
        } else {
            (
                Arc::clone(&self.reader.schema),
                (0..self.reader.schema.len()).collect(),
            )
        }
    }

    /// Estimate peak RAM, compressed bytes to read, and surviving row groups
    /// BEFORE reading a single column chunk blob.
    pub fn estimate(&self) -> TableResult<QueryEstimate> {
        let rgs = self.reader.manifest.row_groups();
        let matched = self.selected_row_groups();
        let (proj_schema, _) = self.projected_schema_and_indices();
        let mut compressed_bytes = 0u64;
        let mut raw_bytes = 0u64;
        let mut peak_ram_bytes = 0u64;
        let mut matched_rows = 0u64;
        for &rg_idx in &matched {
            let rg = &rgs[rg_idx];
            matched_rows = matched_rows.saturating_add(rg.rows());
            let mut rg_ram = 0u64;
            for f in proj_schema.fields() {
                if let Some(cm) = rg.col_by_id(f.id()) {
                    compressed_bytes = compressed_bytes.saturating_add(cm.compressed_bytes());
                    raw_bytes = raw_bytes.saturating_add(cm.raw_bytes());
                    rg_ram = rg_ram
                        .saturating_add(cm.compressed_bytes())
                        .saturating_add(cm.raw_bytes());
                }
            }
            if rg_ram > peak_ram_bytes {
                peak_ram_bytes = rg_ram;
            }
        }
        Ok(QueryEstimate {
            peak_ram_bytes,
            compressed_bytes,
            raw_bytes,
            matched_row_groups: matched.len(),
            total_row_groups: rgs.len(),
            matched_rows,
        })
    }

    /// Execute the query and iterate lazily over decoded [`ColumnBatch`]es (one per matched row group).
    #[must_use]
    pub fn batches(self) -> BatchIter<'a, S> {
        let matched = self.selected_row_groups();
        let (proj_schema, _) = self.projected_schema_and_indices();
        let pool = if self.threads > 1 && proj_schema.len() > 1 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads.min(proj_schema.len()))
                .build()
                .ok()
        } else {
            None
        };
        BatchIter {
            reader: self.reader,
            proj_schema,
            matched_rgs: matched,
            pos: 0,
            pool,
            stop: self.stop,
            pulse: self.pulse,
        }
    }
}

/// Lazy iterator over decoded row-group [`ColumnBatch`]es.
pub struct BatchIter<'a, S: ReadAt> {
    reader: &'a TableReader<S>,
    proj_schema: Arc<TableSchema>,
    matched_rgs: Vec<usize>,
    pos: usize,
    pool: Option<rayon::ThreadPool>,
    stop: Option<&'a dyn Stop>,
    pulse: Option<&'a dyn Pulse>,
}

impl<S: ReadAt> Iterator for BatchIter<'_, S> {
    type Item = TableResult<ColumnBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.matched_rgs.len() {
            return None;
        }
        let rg_idx = self.matched_rgs[self.pos];
        self.pos += 1;
        Some(self.decode_row_group(rg_idx))
    }
}

impl<S: ReadAt> BatchIter<'_, S> {
    fn check_cancel(&self) -> TableResult<()> {
        if let Some(s) = self.stop {
            crate::error::check_stop(s)?;
        }
        if let Some(p) = self.pulse {
            check_pulse(p)?;
        }
        Ok(())
    }

    fn decode_row_group(&self, rg_idx: usize) -> TableResult<ColumnBatch> {
        self.check_cancel()?;
        let rg = &self.reader.manifest.row_groups()[rg_idx];
        let rows = usize::try_from(rg.rows())
            .map_err(|_| at!(TableError::TooLarge("row group rows exceed usize".into())))?;
        let fields = self.proj_schema.fields();

        let mut chunk_metas = Vec::with_capacity(fields.len());
        let mut keys_to_fetch = Vec::new();
        let mut key_positions = Vec::new();
        let mut est_raw = 0u64;

        for (i, f) in fields.iter().enumerate() {
            let cm = rg.col_by_id(f.id()).ok_or_else(|| {
                at!(TableError::Corrupt(format!(
                    "row group {} missing column id {}",
                    rg.id(),
                    f.id()
                )))
            })?;
            est_raw = est_raw.saturating_add(cm.raw_bytes());
            if let Some(k) = cm.blob_key() {
                keys_to_fetch.push(k);
                key_positions.push(i);
            }
            chunk_metas.push(cm);
        }
        if est_raw > self.reader.limits.max_batch_bytes {
            return Err(at!(TableError::TooLarge(
                "row group exceeds TableLimits::max_batch_bytes".into()
            )));
        }

        // Batch-fetch only the projected column blobs from imij-set.
        let mut blobs: Vec<Option<Vec<u8>>> = vec![None; fields.len()];
        if !keys_to_fetch.is_empty() {
            let stop_ref: &dyn Stop = self.stop.unwrap_or(&imij_set::Unstoppable);
            let mut archive = self
                .reader
                .archive
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let entries = archive
                .get_many_with_stop(&keys_to_fetch, stop_ref)
                .map_err(from_set)?;
            let max_chunk =
                usize::try_from(self.reader.limits.max_batch_bytes).unwrap_or(usize::MAX);
            for ((pos_idx, key), entry_opt) in
                key_positions.into_iter().zip(keys_to_fetch).zip(entries)
            {
                self.check_cancel()?;
                let entry = entry_opt.ok_or_else(|| {
                    at!(TableError::Corrupt(format!(
                        "missing column chunk blob key {key}"
                    )))
                })?;
                let bytes = archive
                    .read_entry_bounded(&entry, max_chunk)
                    .map_err(|e| at!(TableError::Io(e)))?;
                blobs[pos_idx] = Some(bytes);
            }
        }

        let meta_limits = self.reader.limits.metadata_limits;
        let stop_opt = self.stop;
        let pulse_opt = self.pulse;
        let decoded_cols: Vec<_> = if let Some(pool) = &self.pool {
            pool.install(|| {
                (0..fields.len())
                    .into_par_iter()
                    .map(|i| {
                        if let Some(s) = stop_opt {
                            crate::error::check_stop(s)?;
                        }
                        if let Some(p) = pulse_opt {
                            check_pulse(p)?;
                        }
                        decode_column_chunk(
                            &fields[i],
                            chunk_metas[i],
                            rows,
                            blobs[i].as_deref(),
                            meta_limits,
                        )
                    })
                    .collect::<TableResult<Vec<_>>>()
            })?
        } else {
            let mut out = Vec::with_capacity(fields.len());
            for i in 0..fields.len() {
                self.check_cancel()?;
                out.push(decode_column_chunk(
                    &fields[i],
                    chunk_metas[i],
                    rows,
                    blobs[i].as_deref(),
                    meta_limits,
                )?);
            }
            out
        };
        let _ = NoPulse;
        ColumnBatch::new(Arc::clone(&self.proj_schema), decoded_cols)
    }
}
