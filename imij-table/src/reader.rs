//! `.imitab` / `.imiset` reader with projection pushdown, exact zone-map
//! predicate pruning, peak-RAM query estimation, and parallel batch decoding.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use how_far::{Pulse, Stop, StopReason};
use imij::planes::{ReadAt, SeekReader};
use imij::{MetadataLimits, SecurityProfile};
use imij_set::{Entry, Reader as ArchiveReader, Value};
use rayon::prelude::*;
use whereat::at;

use crate::batch::ColumnBatch;
use crate::codec::{ChunkBudget, column_bounds, decode_column_chunk, reserved};
use crate::error::{TableError, TableResult, check_stop, from_set};
use crate::manifest::{
    ColChunkMeta, MANIFEST_ATTR_KEY, MANIFEST_ATTR_VALUE, RowGroupMeta, TABLE_MANIFEST_KEY,
    TABLE_NAME_ATTR_KEY, TableManifest,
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
    max_discovery_entries: usize,
    trust_statistics: bool,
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
            max_batch_bytes: profile_batch_bytes(profile),
            max_row_groups: 1_000_000,
            max_discovery_entries: 65_536,
            trust_statistics: trusted_statistics(profile),
            archive_limits: imij_set::Limits::default(),
        }
    }

    #[must_use]
    pub const fn with_security_profile(mut self, profile: SecurityProfile) -> Self {
        self.metadata_limits = profile.metadata_limits();
        self.max_batch_bytes = profile_batch_bytes(profile);
        self.trust_statistics = trusted_statistics(profile);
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

    /// Bound the number of archive entries visited during named-table discovery.
    #[must_use]
    pub const fn with_max_discovery_entries(mut self, entries: usize) -> Self {
        self.max_discovery_entries = entries;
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

const fn profile_batch_bytes(profile: SecurityProfile) -> u64 {
    match profile {
        SecurityProfile::WebUntrusted => 64 << 20,
        SecurityProfile::LocalTrusted => 1 << 30,
        SecurityProfile::Unbounded => usize::MAX as u64,
        _ => 256 << 20,
    }
}

const fn trusted_statistics(profile: SecurityProfile) -> bool {
    matches!(
        profile,
        SecurityProfile::LocalTrusted | SecurityProfile::Unbounded
    )
}

fn manifest_entry(entry: &Entry) -> bool {
    matches!(entry.metadata().attributes().get(MANIFEST_ATTR_KEY), Some(Value::Text(tag)) if tag == MANIFEST_ATTR_VALUE)
}

fn budget_error() -> whereat::At<TableError> {
    at!(TableError::TooLarge(
        "row group exceeds simultaneous batch budget".into()
    ))
}

fn budget_add(a: u64, b: u64) -> TableResult<u64> {
    a.checked_add(b).ok_or_else(budget_error)
}

struct QueryStop<'a>(Option<&'a dyn Stop>, Option<&'a dyn Pulse>);

impl Stop for QueryStop<'_> {
    fn check(&self) -> Result<(), StopReason> {
        if let Some(stop) = self.0 {
            stop.check()?;
        }
        if let Some(pulse) = self.1 {
            pulse.check()?;
        }
        Ok(())
    }
    fn may_stop(&self) -> bool {
        self.0.is_some_and(Stop::may_stop) || self.1.is_some_and(|pulse| pulse.may_stop())
    }
}

struct PlannedColumn<'a> {
    meta: &'a ColChunkMeta,
    entry: Option<Entry>,
    workspace: u64,
}

struct BatchPlan<'a> {
    columns: Vec<PlannedColumn<'a>>,
    compressed: u64,
    logical: u64,
    peak: u64,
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
    /// Admitted peak per batch, including retained column blobs, output,
    /// padded rasters, metadata conversion and worker allocations. Excludes
    /// the already-open manifest, archive index cache and caller-held batches.
    #[must_use]
    pub const fn peak_ram_bytes(&self) -> u64 {
        self.peak_ram_bytes
    }

    #[must_use]
    pub const fn compressed_bytes(&self) -> u64 {
        self.compressed_bytes
    }

    /// Schema-derived output allowance before variable bytes and dictionary
    /// labels are known. The peak allowance includes their decoder budgets.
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

/// Reader over standalone `.imitab` or co-located `.imiset` tables.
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
        let mut archive =
            ArchiveReader::recover(SeekReader::new(file), max_scan_bytes).map_err(from_set)?;
        archive = archive.with_limits(limits.archive_limits);
        Self::from_archive_key(archive, TABLE_MANIFEST_KEY, limits)
    }
}

impl<S: ReadAt> TableReader<S> {
    /// Open a standalone `.imitab` archive from any positional [`ReadAt`] source.
    pub fn open(source: S, limits: TableLimits) -> TableResult<Self> {
        let archive = ArchiveReader::open(source)
            .map_err(from_set)?
            .with_limits(limits.archive_limits);
        Self::from_archive_key(archive, TABLE_MANIFEST_KEY, limits)
    }

    /// Open a named table co-located inside an `.imiset` archive alongside images.
    pub fn open_named(source: S, table_name: &str, limits: TableLimits) -> TableResult<Self> {
        let mut archive = ArchiveReader::open(source)
            .map_err(from_set)?
            .with_limits(limits.archive_limits);
        let key = Self::visit_named(&mut archive, limits, |name, key| {
            (name == table_name).then_some(key)
        })?
        .ok_or_else(|| {
            at!(TableError::InvalidInput(format!(
                "named table {table_name:?} not found"
            )))
        })?;
        Self::from_archive_key(archive, key, limits)
    }

    /// List co-located tables using the default discovery allowance.
    pub fn list_tables(source: S) -> TableResult<Vec<String>> {
        Self::list_tables_with_limits(source, TableLimits::default())
    }

    /// List co-located tables using an explicit discovery allowance.
    pub fn list_tables_with_limits(source: S, limits: TableLimits) -> TableResult<Vec<String>> {
        let mut archive = ArchiveReader::open(source)
            .map_err(from_set)?
            .with_limits(limits.archive_limits);
        let mut names = Vec::new();
        Self::visit_named::<()>(&mut archive, limits, |name, _| {
            names.push(name.to_owned());
            None
        })?;
        Ok(names)
    }

    fn visit_named<T>(
        archive: &mut ArchiveReader<S>,
        limits: TableLimits,
        mut visit: impl FnMut(&str, u64) -> Option<T>,
    ) -> TableResult<Option<T>> {
        let mut listing = archive.listing().map_err(from_set)?;
        for _ in 0..limits.max_discovery_entries {
            let Some(entry) = listing.next(archive).map_err(from_set)? else {
                return Ok(None);
            };
            if manifest_entry(&entry)
                && let Some(Value::Text(name)) =
                    entry.metadata().attributes().get(TABLE_NAME_ATTR_KEY)
                && let Some(result) = visit(name.as_str(), entry.key())
            {
                return Ok(Some(result));
            }
        }
        Err(at!(TableError::TooLarge(
            "named table discovery entry limit".into()
        )))
    }

    fn from_archive_key(
        mut archive: ArchiveReader<S>,
        manifest_key: u64,
        limits: TableLimits,
    ) -> TableResult<Self> {
        let entry = archive
            .get(manifest_key)
            .map_err(from_set)?
            .ok_or_else(|| {
                at!(TableError::Corrupt(format!(
                    "manifest key {manifest_key} not found in archive"
                )))
            })?;
        if !manifest_entry(&entry) {
            return Err(at!(TableError::Corrupt(
                "missing table manifest entry tag".into()
            )));
        }
        let max_bytes =
            usize::try_from(limits.metadata_limits.max_single_chunk_bytes()).unwrap_or(usize::MAX);
        if entry.len() > max_bytes as u64 {
            return Err(at!(TableError::TooLarge(
                "manifest blob exceeds metadata limit".into()
            )));
        }
        let packed = archive
            .read_entry_bounded(&entry, max_bytes)
            .map_err(from_set)?;
        let manifest = TableManifest::decode_packed_bounded(
            &packed,
            limits.metadata_limits,
            limits.max_row_groups,
        )?;
        if (manifest_key == TABLE_MANIFEST_KEY && manifest.key_base() != 0)
            || manifest
                .row_groups()
                .iter()
                .flat_map(RowGroupMeta::cols)
                .filter_map(ColChunkMeta::blob_key)
                .any(|key| key >= manifest_key)
        {
            return Err(at!(TableError::Corrupt(
                "table keys outside manifest range".into()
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

    fn plan<'a>(
        &self,
        archive: &mut ArchiveReader<S>,
        rg: &'a RowGroupMeta,
        schema: &TableSchema,
        stop: &dyn Stop,
        workers: usize,
    ) -> TableResult<BatchPlan<'a>> {
        check_stop(stop)?;
        let rows = usize::try_from(rg.rows()).map_err(|_| budget_error())?;
        let count = schema.len();
        // Charge the batch's bookkeeping and any explicitly sized Rayon stacks.
        let overhead = budget_add((count as u64) * 512, workers as u64 * WORKER_STACK as u64)?;
        let mut columns = reserved(count)?;
        let mut keys = reserved(count)?;
        let mut logical = 0;
        let mut raster_space = 0;
        for field in schema.fields() {
            check_stop(stop)?;
            let meta = rg
                .col_by_id(field.id())
                .ok_or_else(|| at!(TableError::Corrupt("missing projected column".into())))?;
            let (output, raster) = column_bounds(field, meta, rows)?;
            logical = budget_add(logical, output)?;
            let workspace = raster.checked_mul(4).ok_or_else(budget_error)?;
            raster_space = budget_add(raster_space, workspace)?;
            if let Some(key) = meta.blob_key() {
                keys.push(key);
            }
            columns.push(PlannedColumn {
                meta,
                workspace,
                entry: None,
            });
        }
        let base = budget_add(budget_add(overhead, logical)?, raster_space)?;
        let mut free = self
            .limits
            .max_batch_bytes
            .checked_sub(base)
            .ok_or_else(budget_error)?;
        let mut compressed = 0;
        if !keys.is_empty() {
            let entries = archive.get_many_with_stop(&keys, stop).map_err(from_set)?;
            let extra = entries
                .into_iter()
                .zip(columns.iter_mut().filter(|c| c.meta.blob_key().is_some()));
            for (entry, column) in extra {
                check_stop(stop)?;
                let entry =
                    entry.ok_or_else(|| at!(TableError::Corrupt("missing column blob".into())))?;
                compressed = budget_add(compressed, entry.len())?;
                free = free.checked_sub(entry.len()).ok_or_else(budget_error)?;
                column.entry = Some(entry);
            }
            let each = free / keys.len() as u64;
            for column in columns.iter_mut().filter(|c| c.entry.is_some()) {
                column.workspace = budget_add(column.workspace, each)?;
            }
            free -= each * keys.len() as u64;
        }
        Ok(BatchPlan {
            columns,
            compressed,
            logical,
            peak: self.limits.max_batch_bytes - free,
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
        match (&self.predicate, self.reader.limits.trust_statistics) {
            (Some(pred), true) => candidates
                .into_iter()
                .filter(|&idx| !can_prune_row_group(pred, &self.reader.schema, &rgs[idx]))
                .collect(),
            _ => candidates,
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
        let stop = QueryStop(self.stop, self.pulse);
        let workers = worker_count(self.threads, proj_schema.len());
        let mut archive = self
            .reader
            .archive
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for &rg_idx in &matched {
            let rg = &rgs[rg_idx];
            matched_rows = budget_add(matched_rows, rg.rows())?;
            let plan = self
                .reader
                .plan(&mut archive, rg, &proj_schema, &stop, workers)?;
            compressed_bytes = budget_add(compressed_bytes, plan.compressed)?;
            raw_bytes = budget_add(raw_bytes, plan.logical)?;
            peak_ram_bytes = peak_ram_bytes.max(plan.peak);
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
        let workers = worker_count(self.threads, proj_schema.len());
        BatchIter {
            reader: self.reader,
            proj_schema,
            matched_rgs: matched,
            pos: 0,
            workers,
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
    workers: usize,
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

const WORKER_STACK: usize = 1 << 20;

fn worker_count(requested: usize, columns: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let count = requested.min(columns).min(available);
    if count > 1 { count } else { 0 }
}

impl<S: ReadAt> BatchIter<'_, S> {
    fn decode_row_group(&self, rg_idx: usize) -> TableResult<ColumnBatch> {
        let stop = QueryStop(self.stop, self.pulse);
        check_stop(&stop)?;
        let rg = &self.reader.manifest.row_groups()[rg_idx];
        let rows = usize::try_from(rg.rows()).map_err(|_| budget_error())?;
        let (plan, blobs) = {
            let mut archive = self
                .reader
                .archive
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let plan =
                self.reader
                    .plan(&mut archive, rg, &self.proj_schema, &stop, self.workers)?;
            let mut blobs = reserved(plan.columns.len())?;
            for column in &plan.columns {
                check_stop(&stop)?;
                let bytes = column
                    .entry
                    .as_ref()
                    .map(|entry| {
                        let limit = usize::try_from(entry.len()).map_err(|_| budget_error())?;
                        archive
                            .read_entry_bounded_with_stop(entry, limit, &stop)
                            .map_err(from_set)
                    })
                    .transpose()?;
                blobs.push(bytes);
            }
            (plan, blobs)
        };
        let fields = self.proj_schema.fields();
        let metadata = self.reader.limits.metadata_limits;
        let decode = |i: usize| {
            let column = &plan.columns[i];
            decode_column_chunk(
                &fields[i],
                column.meta,
                rows,
                blobs[i].as_deref(),
                ChunkBudget {
                    metadata,
                    space: column.workspace,
                    stop: &stop,
                },
            )
        };
        let mut decoded = reserved(fields.len())?;
        if self.workers > 1 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(self.workers)
                .stack_size(WORKER_STACK)
                .build()
                .map_err(|e| at!(TableError::Io(std::io::Error::other(e))))?;
            let mut slots = reserved(fields.len())?;
            slots.resize_with(fields.len(), || None);
            pool.install(|| {
                slots.par_iter_mut().enumerate().try_for_each(|(i, slot)| {
                    *slot = Some(decode(i)?);
                    Ok::<(), whereat::At<TableError>>(())
                })
            })?;
            decoded.extend(slots.into_iter().flatten());
        } else {
            for i in 0..fields.len() {
                decoded.push(decode(i)?);
            }
        }
        check_stop(&stop)?;
        ColumnBatch::new(Arc::clone(&self.proj_schema), decoded)
    }
}

#[cfg(test)]
#[path = "reader/admission_tests.rs"]
mod admission_tests;
