//! Logical types, configurable null policies (`cALB`), fields, and table schemas.

use std::collections::{BTreeMap, HashSet};

use imij::SampleType;
use whereat::at;

use crate::error::{TableError, TableResult};

/// Element scalar kind for [`ColumnType::FixedSizeList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScalarKind {
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl ScalarKind {
    /// Convert to IMI [`SampleType`].
    #[must_use]
    pub const fn sample_type(self) -> SampleType {
        match self {
            Self::U8 => SampleType::U8,
            Self::U16 => SampleType::U16,
            Self::U32 => SampleType::U32,
            Self::U64 => SampleType::U64,
            Self::I8 => SampleType::I8,
            Self::I16 => SampleType::I16,
            Self::I32 => SampleType::I32,
            Self::I64 => SampleType::I64,
            Self::F16 => SampleType::F16,
            Self::F32 => SampleType::F32,
            Self::F64 => SampleType::F64,
        }
    }

    /// Byte width of one element.
    #[must_use]
    pub const fn byte_width(self) -> usize {
        self.sample_type().bytes()
    }

    /// Wire CBOR tag string.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Parse wire CBOR tag string.
    pub fn from_tag(s: &str) -> TableResult<Self> {
        Ok(match s {
            "u8" => Self::U8,
            "u16" => Self::U16,
            "u32" => Self::U32,
            "u64" => Self::U64,
            "i8" => Self::I8,
            "i16" => Self::I16,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "f16" => Self::F16,
            "f32" => Self::F32,
            "f64" => Self::F64,
            _ => return Err(at!(TableError::Unsupported(format!("scalar kind {s:?}")))),
        })
    }
}

/// Code width for explicit [`ColumnType::Dictionary`] columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DictIndex {
    U8,
    U16,
    U32,
}

impl DictIndex {
    #[must_use]
    pub const fn sample_type(self) -> SampleType {
        match self {
            Self::U8 => SampleType::U8,
            Self::U16 => SampleType::U16,
            Self::U32 => SampleType::U32,
        }
    }
}

/// Temporal unit for `Timestamp`, `Time64`, and `Duration` columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TimeUnit {
    Seconds,
    Millis,
    Micros,
    Nanos,
}

/// Logical column type in `imi.tabular.v1`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnType {
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    Bool,
    Utf8,
    Binary,
    Json,
    Cbor,
    Dictionary { index: DictIndex, binary: bool },
    Timestamp { unit: TimeUnit, tz: Option<String> },
    Date32,
    Time64 { unit: TimeUnit },
    Duration { unit: TimeUnit },
    Decimal64 { precision: u8, scale: i8 },
    Decimal128 { precision: u8, scale: i8 },
    Uuid,
    FixedBinary { len: u32 },
    FixedSizeList { item: ScalarKind, len: u32 },
}

impl ColumnType {
    /// Wire CBOR type tag (`"t"`).
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::Utf8 => "utf8",
            Self::Binary => "binary",
            Self::Json => "json",
            Self::Cbor => "cbor",
            Self::Dictionary { binary: false, .. } => "dict_utf8",
            Self::Dictionary { binary: true, .. } => "dict_binary",
            Self::Timestamp {
                unit: TimeUnit::Seconds,
                ..
            } => "ts_s",
            Self::Timestamp {
                unit: TimeUnit::Millis,
                ..
            } => "ts_ms",
            Self::Timestamp {
                unit: TimeUnit::Micros,
                ..
            } => "ts_us",
            Self::Timestamp {
                unit: TimeUnit::Nanos,
                ..
            } => "ts_ns",
            Self::Date32 => "date32",
            Self::Time64 {
                unit: TimeUnit::Micros,
            } => "time64_us",
            Self::Time64 {
                unit: TimeUnit::Nanos,
            } => "time64_ns",
            Self::Time64 { .. } => "time64_us",
            Self::Duration {
                unit: TimeUnit::Seconds,
            } => "dur_s",
            Self::Duration {
                unit: TimeUnit::Millis,
            } => "dur_ms",
            Self::Duration {
                unit: TimeUnit::Micros,
            } => "dur_us",
            Self::Duration {
                unit: TimeUnit::Nanos,
            } => "dur_ns",
            Self::Decimal64 { .. } => "dec64",
            Self::Decimal128 { .. } => "dec128",
            Self::Uuid => "uuid",
            Self::FixedBinary { .. } => "fixed_bin",
            Self::FixedSizeList { .. } => "fixed_list",
        }
    }

    /// Default zero-extra-plane [`NullPolicy`] for this logical type.
    /// Zero (`0`) is NEVER used as a numeric null sentinel.
    #[must_use]
    pub const fn default_null_policy(&self) -> NullPolicy {
        match self {
            Self::F16 | Self::F32 | Self::F64 => NullPolicy::Nan,
            Self::I8 => NullPolicy::IntSentinelSigned(i8::MIN as i64),
            Self::I16 => NullPolicy::IntSentinelSigned(i16::MIN as i64),
            Self::I32 | Self::Date32 => NullPolicy::IntSentinelSigned(i32::MIN as i64),
            Self::I64
            | Self::Timestamp { .. }
            | Self::Time64 { .. }
            | Self::Duration { .. }
            | Self::Decimal64 { .. } => NullPolicy::IntSentinelSigned(i64::MIN),
            Self::U8 => NullPolicy::IntSentinelUnsigned(u8::MAX as u64),
            Self::U16 => NullPolicy::IntSentinelUnsigned(u16::MAX as u64),
            Self::U32 => NullPolicy::IntSentinelUnsigned(u32::MAX as u64),
            Self::U64 => NullPolicy::IntSentinelUnsigned(u64::MAX),
            Self::Bool => NullPolicy::IntSentinelUnsigned(2),
            Self::Utf8 | Self::Binary | Self::Json | Self::Cbor | Self::Dictionary { .. } => {
                NullPolicy::IntSentinelUnsigned(0)
            }
            Self::Decimal128 { .. }
            | Self::Uuid
            | Self::FixedBinary { .. }
            | Self::FixedSizeList { .. } => NullPolicy::MaskPlane,
        }
    }

    /// Underlying IMI scalar [`SampleType`] for single-scalar numeric/temporal types.
    #[must_use]
    pub const fn scalar_sample_type(&self) -> Option<SampleType> {
        Some(match self {
            Self::U8 => SampleType::U8,
            Self::U16 => SampleType::U16,
            Self::U32 => SampleType::U32,
            Self::U64 => SampleType::U64,
            Self::I8 => SampleType::I8,
            Self::I16 => SampleType::I16,
            Self::I32 | Self::Date32 => SampleType::I32,
            Self::I64
            | Self::Timestamp { .. }
            | Self::Time64 { .. }
            | Self::Duration { .. }
            | Self::Decimal64 { .. } => SampleType::I64,
            Self::F16 => SampleType::F16,
            Self::F32 => SampleType::F32,
            Self::F64 => SampleType::F64,
            _ => return None,
        })
    }

    /// Logical uncompressed byte width per element for fixed-size types.
    #[must_use]
    pub const fn fixed_byte_width(&self) -> Option<usize> {
        Some(match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 | Self::Date32 => 4,
            Self::U64
            | Self::I64
            | Self::F64
            | Self::Timestamp { .. }
            | Self::Time64 { .. }
            | Self::Duration { .. }
            | Self::Decimal64 { .. } => 8,
            Self::Decimal128 { .. } | Self::Uuid => 16,
            Self::FixedBinary { len } => *len as usize,
            Self::FixedSizeList { item, len } => item.byte_width() * (*len as usize),
            Self::Utf8 | Self::Binary | Self::Json | Self::Cbor | Self::Dictionary { .. } => {
                return None;
            }
        })
    }

    pub(crate) fn validate(&self) -> TableResult<()> {
        match self {
            Self::Time64 { unit } if !matches!(unit, TimeUnit::Micros | TimeUnit::Nanos) => {
                return Err(at!(TableError::InvalidSchema(
                    "Time64 requires TimeUnit::Micros or TimeUnit::Nanos".into()
                )));
            }
            Self::Decimal64 { precision, .. } if !(1..=18).contains(precision) => {
                return Err(at!(TableError::InvalidSchema(
                    "Decimal64 precision must be in 1..=18".into()
                )));
            }
            Self::Decimal128 { precision, .. } if !(1..=38).contains(precision) => {
                return Err(at!(TableError::InvalidSchema(
                    "Decimal128 precision must be in 1..=38".into()
                )));
            }
            Self::FixedBinary { len } | Self::FixedSizeList { len, .. } if *len == 0 => {
                return Err(at!(TableError::InvalidSchema(
                    "fixed column length must be > 0".into()
                )));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Configurable null encoding policy mirrored in `.imi` `cALB` records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NullPolicy {
    /// Float columns: any IEEE quiet NaN marks SQL NULL (`cALB.nan_is_missing = true`).
    Nan,
    /// Float columns: exact bitwise IEEE pattern (e.g. `0x7FC0_0001` for `f32`)
    /// marks SQL NULL via `cALB` v3 bit 10, distinguishing NULL from computed NaN.
    FloatBits(u64),
    /// Signed integer / temporal / decimal64 sentinel via `cALB.integer_nodata`.
    /// Automatically falls back to `MaskPlane` in any row group containing this value.
    IntSentinelSigned(i64),
    /// Unsigned integer / bool sentinel via `cALB.integer_nodata`.
    /// Automatically falls back to `MaskPlane` in any row group containing this value.
    IntSentinelUnsigned(u64),
    /// Explicit 1-bit `Bilevel` validity mask plane inside a `Feature::Planar` `.imi`
    /// (`cALB.mask_plane`), zero sentinel restriction.
    MaskPlane,
}

impl NullPolicy {
    pub(crate) fn validate_for(&self, col_type: &ColumnType) -> TableResult<()> {
        match (self, col_type) {
            (Self::Nan, ColumnType::F16 | ColumnType::F32 | ColumnType::F64) => Ok(()),
            (Self::FloatBits(bits), ColumnType::F16) => {
                if *bits > u64::from(u16::MAX) {
                    return Err(at!(TableError::InvalidSchema(
                        "FloatBits sentinel exceeds 16 bits for F16".into()
                    )));
                }
                Ok(())
            }
            (Self::FloatBits(bits), ColumnType::F32) => {
                if *bits > u64::from(u32::MAX) {
                    return Err(at!(TableError::InvalidSchema(
                        "FloatBits sentinel exceeds 32 bits for F32".into()
                    )));
                }
                Ok(())
            }
            (Self::FloatBits(_), ColumnType::F64) => Ok(()),
            (Self::IntSentinelSigned(v), t) => {
                let Some(s) = t.scalar_sample_type() else {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelSigned invalid for {t:?}"
                    ))));
                };
                if !s.is_signed() {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelSigned requires signed column, got {t:?}"
                    ))));
                }
                let max = i64::MAX >> (64 - (s.bytes() * 8) as u32);
                if !(!max..=max).contains(v) {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelSigned {v} out of range for {t:?}"
                    ))));
                }
                Ok(())
            }
            (Self::IntSentinelUnsigned(v), ColumnType::Bool) => {
                if *v != 2 {
                    return Err(at!(TableError::InvalidSchema(
                        "Bool unsigned null sentinel must be 2".into()
                    )));
                }
                Ok(())
            }
            (
                Self::IntSentinelUnsigned(_),
                ColumnType::Utf8
                | ColumnType::Binary
                | ColumnType::Json
                | ColumnType::Cbor
                | ColumnType::Dictionary { .. },
            ) => Ok(()),
            (Self::IntSentinelUnsigned(v), t) => {
                let Some(s) = t.scalar_sample_type() else {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelUnsigned invalid for {t:?}"
                    ))));
                };
                if s.is_signed() || s.is_float() {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelUnsigned requires unsigned column, got {t:?}"
                    ))));
                }
                let max = u64::MAX >> (64 - (s.bytes() * 8) as u32);
                if *v > max {
                    return Err(at!(TableError::InvalidSchema(format!(
                        "IntSentinelUnsigned {v} out of range for {t:?}"
                    ))));
                }
                Ok(())
            }
            (Self::MaskPlane, _) => Ok(()),
            _ => Err(at!(TableError::InvalidSchema(format!(
                "null policy {self:?} incompatible with column type {col_type:?}"
            )))),
        }
    }
}

/// One column definition in a [`TableSchema`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Field {
    id: u16,
    name: String,
    col_type: ColumnType,
    nullable: bool,
    null_policy: NullPolicy,
    unit: Option<String>,
    meta: BTreeMap<String, String>,
}

impl Field {
    /// Construct a non-nullable field with default type null policy.
    #[must_use]
    pub fn new(name: impl Into<String>, col_type: ColumnType) -> Self {
        let null_policy = col_type.default_null_policy();
        Self {
            id: 0,
            name: name.into(),
            col_type,
            nullable: false,
            null_policy,
            unit: None,
            meta: BTreeMap::new(),
        }
    }

    /// Mark this column nullable with its default zero-extra-plane [`NullPolicy`].
    #[must_use]
    pub fn nullable(mut self) -> Self {
        self.nullable = true;
        self
    }

    /// Mark this column nullable with an explicit [`NullPolicy`].
    #[must_use]
    pub fn nullable_with(mut self, policy: NullPolicy) -> Self {
        self.nullable = true;
        self.null_policy = policy;
        self
    }

    /// Set an optional UDUNITS-2 physical unit mirrored into `cALB`.
    #[must_use]
    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// Assign an explicit stable column ID (`0..=65_534`).
    #[must_use]
    pub fn with_id(mut self, id: u16) -> Self {
        self.id = id;
        self
    }

    /// Attach a custom UTF-8 attribute to this column.
    #[must_use]
    pub fn with_attr(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.meta.insert(key.into(), value.into());
        self
    }

    #[must_use]
    pub const fn id(&self) -> u16 {
        self.id
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn col_type(&self) -> &ColumnType {
        &self.col_type
    }

    #[must_use]
    pub const fn is_nullable(&self) -> bool {
        self.nullable
    }

    #[must_use]
    pub const fn null_policy(&self) -> NullPolicy {
        self.null_policy
    }

    #[must_use]
    pub fn unit(&self) -> Option<&str> {
        self.unit.as_deref()
    }

    #[must_use]
    pub fn meta(&self) -> &BTreeMap<String, String> {
        &self.meta
    }
}

/// Validated, immutable schema of an `imi.tabular.v1` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableSchema {
    fields: Vec<Field>,
    name_index: BTreeMap<String, usize>,
}

impl TableSchema {
    /// Start building a [`TableSchema`].
    #[must_use]
    pub fn builder() -> TableSchemaBuilder {
        TableSchemaBuilder { fields: Vec::new() }
    }

    /// Construct directly from validated fields.
    pub fn from_fields(fields: Vec<Field>) -> TableResult<Self> {
        let mut b = TableSchemaBuilder { fields };
        b.build_preserving_ids()
    }

    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    #[must_use]
    pub fn field(&self, idx: usize) -> Option<&Field> {
        self.fields.get(idx)
    }

    #[must_use]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.name_index.get(name).copied()
    }

    #[must_use]
    pub fn field_by_name(&self, name: &str) -> Option<&Field> {
        self.index_of(name).map(|i| &self.fields[i])
    }

    /// Build a projected sub-schema containing the named columns in order.
    pub fn project(&self, names: &[&str]) -> TableResult<(Self, Vec<usize>)> {
        let mut indices = Vec::with_capacity(names.len());
        let mut fields = Vec::with_capacity(names.len());
        let mut seen = HashSet::with_capacity(names.len());
        for &name in names {
            let idx = self
                .index_of(name)
                .ok_or_else(|| at!(TableError::ColumnNotFound(name.into())))?;
            if !seen.insert(idx) {
                return Err(at!(TableError::InvalidInput(format!(
                    "duplicate projected column {name:?}"
                ))));
            }
            indices.push(idx);
            fields.push(self.fields[idx].clone());
        }
        let sub = Self::from_fields(fields)?;
        Ok((sub, indices))
    }
}

/// Builder for [`TableSchema`].
#[derive(Clone, Debug, Default)]
pub struct TableSchemaBuilder {
    fields: Vec<Field>,
}

impl TableSchemaBuilder {
    /// Append one column field.
    #[must_use]
    pub fn field(mut self, field: Field) -> Self {
        self.fields.push(field);
        self
    }

    /// Append one column field by mutable reference.
    pub fn push(&mut self, field: Field) -> &mut Self {
        self.fields.push(field);
        self
    }

    /// Validate fields, assign sequential column IDs `0..n`, and build [`TableSchema`].
    pub fn build(mut self) -> TableResult<TableSchema> {
        if self.fields.is_empty() || self.fields.len() > 65_535 {
            return Err(at!(TableError::InvalidSchema(
                "schema must contain 1..=65_535 fields".into()
            )));
        }
        for (i, f) in self.fields.iter_mut().enumerate() {
            f.id = i as u16;
        }
        self.build_preserving_ids()
    }

    fn build_preserving_ids(&mut self) -> TableResult<TableSchema> {
        if self.fields.is_empty() || self.fields.len() > 65_535 {
            return Err(at!(TableError::InvalidSchema(
                "schema must contain 1..=65_535 fields".into()
            )));
        }
        let mut name_index = BTreeMap::new();
        let mut ids = HashSet::with_capacity(self.fields.len());
        for (idx, f) in self.fields.iter().enumerate() {
            if f.name.is_empty() || f.name.len() > 256 || f.name.contains('\0') {
                return Err(at!(TableError::InvalidSchema(format!(
                    "invalid column name {:?}",
                    f.name
                ))));
            }
            if f.id == u16::MAX {
                return Err(at!(TableError::InvalidSchema(
                    "column id must be < 65_535".into()
                )));
            }
            if !ids.insert(f.id) {
                return Err(at!(TableError::InvalidSchema(format!(
                    "duplicate column id {}",
                    f.id
                ))));
            }
            if name_index.insert(f.name.clone(), idx).is_some() {
                return Err(at!(TableError::InvalidSchema(format!(
                    "duplicate column name {:?}",
                    f.name
                ))));
            }
            f.col_type.validate()?;
            if f.nullable {
                f.null_policy.validate_for(&f.col_type)?;
            }
            if let Some(u) = &f.unit
                && (u.is_empty() || u.contains('\0'))
            {
                return Err(at!(TableError::InvalidSchema(format!(
                    "invalid unit on column {:?}",
                    f.name
                ))));
            }
        }
        Ok(TableSchema {
            fields: std::mem::take(&mut self.fields),
            name_index,
        })
    }
}
