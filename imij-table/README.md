# imij-table

Read and write typed columnar tables in `.imitab` archives. Each stored column
chunk is a standalone IMI image. Enable `arrow` for Arrow record-batch conversion.

## Quickstart

```rust
use imij_table::{ColumnBatch, ColumnData, ColumnType, Field, TableLimits, TableReader,
                 TableSchema, TableWriter, TableWriterConfig, Unstoppable};
use std::sync::Arc;

let schema = TableSchema::from_fields(vec![Field::new("id", ColumnType::U32)])?;
let rows = ColumnBatch::new(Arc::new(schema.clone()), vec![
    ColumnData::U32 { values: vec![7, 11], valid: None },
])?;
let mut writer = TableWriter::create(Vec::new(), schema, TableWriterConfig::new())?;
writer.write_batch(&rows, &Unstoppable)?;
let (bytes, _) = writer.finish_into_inner(&Unstoppable)?;

let reader = TableReader::open(imij::planes::SliceReader::new(&bytes), TableLimits::default())?;
let first = reader.query().project(&["id"])?.batches().next().unwrap()?;
assert_eq!(first.u32("id")?, &[7, 11]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

On trusted data, `filter` uses manifest statistics to prune whole row groups.
Apply your predicate to individual rows after reading each surviving batch.

Licensed under MIT OR Apache-2.0.
