//! Optional Apache Arrow (`--features arrow`) `RecordBatch` ↔ [`ColumnBatch`] bridge.
//! Never compiled into default `imij-table` features.

use std::sync::Arc;

use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, FixedSizeBinaryBuilder, Float32Builder, Float64Builder,
    Int8Builder, Int16Builder, Int32Builder, Int64Builder, StringBuilder, UInt8Builder,
    UInt16Builder, UInt32Builder, UInt64Builder,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeBinaryArray, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, RecordBatch, StringArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{
    DataType, Field as ArrowField, Schema as ArrowSchema, TimeUnit as ArrowTimeUnit,
};
use whereat::at;

use crate::batch::{ColumnBatch, ColumnData};
use crate::error::{TableError, TableResult};
use crate::schema::{ColumnType, Field, TableSchema, TimeUnit};

/// Convert an `imij-table` [`TableSchema`] to an Arrow [`ArrowSchema`].
pub fn schema_to_arrow(schema: &TableSchema) -> TableResult<ArrowSchema> {
    let mut fields = Vec::with_capacity(schema.len());
    for f in schema.fields() {
        let dt = match f.col_type() {
            ColumnType::U8 => DataType::UInt8,
            ColumnType::U16 => DataType::UInt16,
            ColumnType::U32 => DataType::UInt32,
            ColumnType::U64 => DataType::UInt64,
            ColumnType::I8 => DataType::Int8,
            ColumnType::I16 => DataType::Int16,
            ColumnType::I32 => DataType::Int32,
            ColumnType::I64 => DataType::Int64,
            ColumnType::F32 => DataType::Float32,
            ColumnType::F64 => DataType::Float64,
            ColumnType::Bool => DataType::Boolean,
            ColumnType::Utf8 | ColumnType::Json | ColumnType::Dictionary { binary: false, .. } => {
                DataType::Utf8
            }
            ColumnType::Binary | ColumnType::Cbor | ColumnType::Dictionary { binary: true, .. } => {
                DataType::Binary
            }
            ColumnType::Timestamp { unit, tz } => DataType::Timestamp(
                match unit {
                    TimeUnit::Seconds => ArrowTimeUnit::Second,
                    TimeUnit::Millis => ArrowTimeUnit::Millisecond,
                    TimeUnit::Micros => ArrowTimeUnit::Microsecond,
                    TimeUnit::Nanos => ArrowTimeUnit::Nanosecond,
                },
                tz.as_deref().map(Arc::from),
            ),
            ColumnType::Date32 => DataType::Date32,
            ColumnType::Uuid => DataType::FixedSizeBinary(16),
            ColumnType::FixedBinary { len } => DataType::FixedSizeBinary(*len as i32),
            other => {
                return Err(at!(TableError::Unsupported(format!(
                    "Arrow bridge does not yet map {other:?}"
                ))));
            }
        };
        fields.push(ArrowField::new(f.name(), dt, f.is_nullable()));
    }
    Ok(ArrowSchema::new(fields))
}

/// Convert an Arrow [`ArrowSchema`] to an `imij-table` [`TableSchema`].
pub fn schema_from_arrow(schema: &ArrowSchema) -> TableResult<TableSchema> {
    let mut b = TableSchema::builder();
    for f in schema.fields() {
        let ct = match f.data_type() {
            DataType::UInt8 => ColumnType::U8,
            DataType::UInt16 => ColumnType::U16,
            DataType::UInt32 => ColumnType::U32,
            DataType::UInt64 => ColumnType::U64,
            DataType::Int8 => ColumnType::I8,
            DataType::Int16 => ColumnType::I16,
            DataType::Int32 => ColumnType::I32,
            DataType::Int64 => ColumnType::I64,
            DataType::Float32 => ColumnType::F32,
            DataType::Float64 => ColumnType::F64,
            DataType::Boolean => ColumnType::Bool,
            DataType::Utf8 => ColumnType::Utf8,
            DataType::Binary => ColumnType::Binary,
            DataType::Timestamp(u, tz) => ColumnType::Timestamp {
                unit: match u {
                    ArrowTimeUnit::Second => TimeUnit::Seconds,
                    ArrowTimeUnit::Millisecond => TimeUnit::Millis,
                    ArrowTimeUnit::Microsecond => TimeUnit::Micros,
                    ArrowTimeUnit::Nanosecond => TimeUnit::Nanos,
                },
                tz: tz.as_deref().map(ToOwned::to_owned),
            },
            DataType::Date32 => ColumnType::Date32,
            DataType::FixedSizeBinary(n) if *n > 0 => ColumnType::FixedBinary { len: *n as u32 },
            other => {
                return Err(at!(TableError::Unsupported(format!(
                    "Arrow DataType {other:?} unsupported in bridge"
                ))));
            }
        };
        let field = if f.is_nullable() {
            Field::new(f.name(), ct).nullable()
        } else {
            Field::new(f.name(), ct)
        };
        b.push(field);
    }
    b.build()
}

/// Convert an `imij-table` [`ColumnBatch`] into an Apache Arrow [`RecordBatch`].
pub fn column_batch_to_record_batch(batch: &ColumnBatch) -> TableResult<RecordBatch> {
    let arrow_schema = Arc::new(schema_to_arrow(batch.schema())?);
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(batch.columns().len());
    for col in batch.columns() {
        let arr: ArrayRef = match col {
            ColumnData::U8 { values, valid } => {
                let mut b = UInt8Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::U16 { values, valid } => {
                let mut b = UInt16Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::U32 { values, valid } => {
                let mut b = UInt32Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::U64 { values, valid } => {
                let mut b = UInt64Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::I8 { values, valid } => {
                let mut b = Int8Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::I16 { values, valid } => {
                let mut b = Int16Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::I32 { values, valid } => {
                let mut b = Int32Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::I64 { values, valid } => {
                let mut b = Int64Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::F32 { values, valid } => {
                let mut b = Float32Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::F64 { values, valid } => {
                let mut b = Float64Builder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::Bool { values, valid } => {
                let mut b = BooleanBuilder::with_capacity(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(v != 0);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::Utf8 {
                offsets,
                data,
                valid,
            } => {
                let mut b = StringBuilder::new();
                for i in 0..offsets.len().saturating_sub(1) {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        let s = std::str::from_utf8(
                            &data[offsets[i] as usize..offsets[i + 1] as usize],
                        )
                        .map_err(|_| at!(TableError::Corrupt("invalid UTF-8".into())))?;
                        b.append_value(s);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::DictUtf8 {
                codes,
                dict,
                nullable,
            } => {
                let mut b = StringBuilder::new();
                for &c in codes {
                    if c == 0 && *nullable {
                        b.append_null();
                    } else {
                        let idx = if c == 0 { 0 } else { (c - 1) as usize };
                        b.append_value(&dict[idx]);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::Binary {
                offsets,
                data,
                valid,
            } => {
                let mut b = BinaryBuilder::new();
                for i in 0..offsets.len().saturating_sub(1) {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(&data[offsets[i] as usize..offsets[i + 1] as usize]);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::DictBinary {
                codes,
                dict,
                nullable,
            } => {
                let mut b = BinaryBuilder::new();
                for &c in codes {
                    if c == 0 && *nullable {
                        b.append_null();
                    } else {
                        let idx = if c == 0 { 0 } else { (c - 1) as usize };
                        b.append_value(&dict[idx]);
                    }
                }
                Arc::new(b.finish())
            }
            ColumnData::FixedBinary { len, data, valid } => {
                let mut b = FixedSizeBinaryBuilder::new(*len as i32);
                let w = *len as usize;
                for i in 0..(data.len() / w) {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(&data[i * w..(i + 1) * w])
                            .map_err(|e| at!(TableError::InvalidInput(e.to_string())))?;
                    }
                }
                Arc::new(b.finish())
            }
            other => {
                return Err(at!(TableError::Unsupported(format!(
                    "Arrow bridge unsupported column {other:?}"
                ))));
            }
        };
        arrays.push(arr);
    }
    RecordBatch::try_new(arrow_schema, arrays)
        .map_err(|e| at!(TableError::InvalidInput(e.to_string())))
}

/// Convert an Apache Arrow [`RecordBatch`] into an `imij-table` [`ColumnBatch`].
pub fn record_batch_to_column_batch(rb: &RecordBatch) -> TableResult<ColumnBatch> {
    let schema = Arc::new(schema_from_arrow(rb.schema().as_ref())?);
    let mut cols = Vec::with_capacity(rb.num_columns());
    for (i, arr) in rb.columns().iter().enumerate() {
        let n = arr.len();
        let valid = if arr.null_count() == 0 {
            None
        } else {
            Some((0..n).map(|r| u8::from(arr.is_valid(r))).collect())
        };
        let col = match schema.fields()[i].col_type() {
            ColumnType::U8 => {
                let a = arr.as_any().downcast_ref::<UInt8Array>().unwrap();
                ColumnData::U8 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::U16 => {
                let a = arr.as_any().downcast_ref::<UInt16Array>().unwrap();
                ColumnData::U16 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::U32 => {
                let a = arr.as_any().downcast_ref::<UInt32Array>().unwrap();
                ColumnData::U32 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::U64 => {
                let a = arr.as_any().downcast_ref::<UInt64Array>().unwrap();
                ColumnData::U64 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::I8 => {
                let a = arr.as_any().downcast_ref::<Int8Array>().unwrap();
                ColumnData::I8 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::I16 => {
                let a = arr.as_any().downcast_ref::<Int16Array>().unwrap();
                ColumnData::I16 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::I32 | ColumnType::Date32 => {
                let a = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                ColumnData::I32 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::I64 | ColumnType::Timestamp { .. } => {
                let a = arr.as_any().downcast_ref::<Int64Array>().unwrap();
                ColumnData::I64 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::F32 => {
                let a = arr.as_any().downcast_ref::<Float32Array>().unwrap();
                ColumnData::F32 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::F64 => {
                let a = arr.as_any().downcast_ref::<Float64Array>().unwrap();
                ColumnData::F64 {
                    values: a.values().to_vec(),
                    valid,
                }
            }
            ColumnType::Bool => {
                let a = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
                let values = (0..n)
                    .map(|r| u8::from(a.is_valid(r) && a.value(r)))
                    .collect();
                ColumnData::Bool { values, valid }
            }
            ColumnType::Utf8 => {
                let a = arr.as_any().downcast_ref::<StringArray>().unwrap();
                let mut offsets = Vec::with_capacity(n + 1);
                offsets.push(0);
                let mut data = Vec::new();
                for r in 0..n {
                    if a.is_valid(r) {
                        data.extend_from_slice(a.value(r).as_bytes());
                    }
                    offsets.push(data.len() as u64);
                }
                ColumnData::Utf8 {
                    offsets,
                    data,
                    valid,
                }
            }
            ColumnType::Binary => {
                let a = arr.as_any().downcast_ref::<BinaryArray>().unwrap();
                let mut offsets = Vec::with_capacity(n + 1);
                offsets.push(0);
                let mut data = Vec::new();
                for r in 0..n {
                    if a.is_valid(r) {
                        data.extend_from_slice(a.value(r));
                    }
                    offsets.push(data.len() as u64);
                }
                ColumnData::Binary {
                    offsets,
                    data,
                    valid,
                }
            }
            ColumnType::FixedBinary { len } => {
                let a = arr.as_any().downcast_ref::<FixedSizeBinaryArray>().unwrap();
                let w = *len as usize;
                let mut data = Vec::with_capacity(n * w);
                for r in 0..n {
                    if a.is_valid(r) {
                        data.extend_from_slice(a.value(r));
                    } else {
                        data.extend(std::iter::repeat_n(0u8, w));
                    }
                }
                ColumnData::FixedBinary {
                    len: *len,
                    data,
                    valid,
                }
            }
            other => {
                return Err(at!(TableError::Unsupported(format!(
                    "Arrow bridge unsupported column {other:?}"
                ))));
            }
        };
        cols.push(col);
    }
    ColumnBatch::new(schema, cols)
}
