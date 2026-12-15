//! IMI Tabular Profile v1 (`imi.tabular.v1` / `.imitab`):
//! flat typed columnar tables stored directly as standalone V4 `.imi` column
//! chunks inside `imij-set` v2 archives.
//!
//! Zero Arrow/Parquet dependencies in default features; optional `--features arrow`
//! provides `RecordBatch` ↔ [`ColumnBatch`] interop.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

whereat::define_at_crate_info!();

#[cfg(feature = "arrow")]
pub mod arrow_bridge;
mod batch;
mod codec;
mod error;
pub mod manifest;
mod predicate;
mod reader;
mod schema;
mod writer;

pub use batch::{
    BatchBuilder, BinaryCol, ColumnBatch, ColumnData, ColumnView, FixedListView, NullableBool,
    NullableSlice, StringCol, Validity,
};
pub use codec::TableCompression;
pub use error::{TableError, TableResult};
pub use how_far::{NoPulse, Pulse, Stop, Unstoppable};
pub use imij::{HashAlgorithm, MetadataLimits, SecurityProfile};
pub use manifest::{
    ChunkEncoding, ColChunkMeta, MANIFEST_ATTR_KEY, MANIFEST_ATTR_VALUE, RowGroupMeta, ScalarValue,
    TABLE_MANIFEST_KEY, TABLE_NAME_ATTR_KEY, TableManifest, chunk_key,
};
pub use predicate::{Predicate, can_prune_row_group};
pub use reader::{BatchIter, QueryEstimate, TableLimits, TableQuery, TableReader};
pub use schema::{
    ColumnType, DictIndex, Field, NullPolicy, ScalarKind, TableSchema, TableSchemaBuilder, TimeUnit,
};
pub use whereat::At;
pub use writer::{DEFAULT_ROW_GROUP_ROWS, TableWriter, TableWriterConfig};
