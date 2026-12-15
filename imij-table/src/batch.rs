//! In-memory columnar batches, builders, and zero-copy typed views.

use std::sync::Arc;

use whereat::at;

use crate::error::{TableError, TableResult};
use crate::schema::{ColumnType, ScalarKind, TableSchema};

/// Owned validity mask (`1 = valid`, `0 = null`) for nullable columns when
/// `None` means all rows are valid (zero extra allocation on non-null columns).
pub type Validity = Option<Vec<u8>>;

/// Owned column storage inside a [`ColumnBatch`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ColumnData {
    U8 {
        values: Vec<u8>,
        valid: Validity,
    },
    U16 {
        values: Vec<u16>,
        valid: Validity,
    },
    U32 {
        values: Vec<u32>,
        valid: Validity,
    },
    U64 {
        values: Vec<u64>,
        valid: Validity,
    },
    I8 {
        values: Vec<i8>,
        valid: Validity,
    },
    I16 {
        values: Vec<i16>,
        valid: Validity,
    },
    I32 {
        values: Vec<i32>,
        valid: Validity,
    },
    I64 {
        values: Vec<i64>,
        valid: Validity,
    },
    /// Raw IEEE-754 binary16 bit patterns (`u16`).
    F16 {
        bits: Vec<u16>,
        valid: Validity,
    },
    F32 {
        values: Vec<f32>,
        valid: Validity,
    },
    F64 {
        values: Vec<f64>,
        valid: Validity,
    },
    /// Stored as `0` = false, `1` = true.
    Bool {
        values: Vec<u8>,
        valid: Validity,
    },
    /// Plain variable-length UTF-8 (or JSON) column: `offsets.len() == rows + 1`.
    Utf8 {
        offsets: Vec<u64>,
        data: Vec<u8>,
        valid: Validity,
    },
    /// Plain variable-length binary (or CBOR) column: `offsets.len() == rows + 1`.
    Binary {
        offsets: Vec<u64>,
        data: Vec<u8>,
        valid: Validity,
    },
    /// Dictionary-encoded UTF-8 column (`0` = NULL when nullable; `1..=K` indexes `dict[code - 1]`).
    DictUtf8 {
        codes: Vec<u32>,
        dict: Vec<String>,
        nullable: bool,
    },
    /// Dictionary-encoded binary column (`0` = NULL when nullable; `1..=K` indexes `dict[code - 1]`).
    DictBinary {
        codes: Vec<u32>,
        dict: Vec<Vec<u8>>,
        nullable: bool,
    },
    /// 128-bit scaled decimal values.
    Decimal128 {
        values: Vec<i128>,
        valid: Validity,
    },
    /// Fixed-width binary (`Uuid` has `len = 16`, `FixedBinary` has `len = N`).
    FixedBinary {
        len: u32,
        data: Vec<u8>,
        valid: Validity,
    },
    /// Fixed-size list of scalar values (`len` elements per row, contiguous LE bytes).
    FixedSizeList {
        item: ScalarKind,
        len: u32,
        data: Vec<u8>,
        valid: Validity,
    },
}

impl ColumnData {
    /// Number of logical rows in this column.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U8 { values, .. } | Self::Bool { values, .. } => values.len(),
            Self::U16 { values, .. } => values.len(),
            Self::U32 { values, .. } => values.len(),
            Self::U64 { values, .. } => values.len(),
            Self::I8 { values, .. } => values.len(),
            Self::I16 { values, .. } => values.len(),
            Self::I32 { values, .. } => values.len(),
            Self::I64 { values, .. } => values.len(),
            Self::F16 { bits, .. } => bits.len(),
            Self::F32 { values, .. } => values.len(),
            Self::F64 { values, .. } => values.len(),
            Self::Utf8 { offsets, .. } | Self::Binary { offsets, .. } => {
                offsets.len().saturating_sub(1)
            }
            Self::DictUtf8 { codes, .. } | Self::DictBinary { codes, .. } => codes.len(),
            Self::Decimal128 { values, .. } => values.len(),
            Self::FixedBinary { len, data, .. } => {
                data.len().checked_div(*len as usize).unwrap_or(0)
            }
            Self::FixedSizeList {
                item, len, data, ..
            } => {
                let row_b = item.byte_width() * (*len as usize);
                data.len().checked_div(row_b).unwrap_or(0)
            }
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Approximate uncompressed logical byte size.
    #[must_use]
    pub fn raw_bytes(&self) -> u64 {
        match self {
            Self::U8 { values, .. } | Self::Bool { values, .. } => values.len() as u64,
            Self::U16 { values, .. } => (values.len() * 2) as u64,
            Self::U32 { values, .. } => (values.len() * 4) as u64,
            Self::U64 { values, .. } => (values.len() * 8) as u64,
            Self::I8 { values, .. } => values.len() as u64,
            Self::I16 { values, .. } => (values.len() * 2) as u64,
            Self::I32 { values, .. } => (values.len() * 4) as u64,
            Self::I64 { values, .. } => (values.len() * 8) as u64,
            Self::F16 { bits, .. } => (bits.len() * 2) as u64,
            Self::F32 { values, .. } => (values.len() * 4) as u64,
            Self::F64 { values, .. } => (values.len() * 8) as u64,
            Self::Utf8 { data, offsets, .. } | Self::Binary { data, offsets, .. } => {
                (data.len() + offsets.len().saturating_sub(1) * 4) as u64
            }
            Self::DictUtf8 { codes, dict, .. } => {
                let sum: usize = codes
                    .iter()
                    .map(|&c| {
                        if c == 0 {
                            0
                        } else {
                            dict.get((c - 1) as usize).map_or(0, String::len)
                        }
                    })
                    .sum();
                sum as u64
            }
            Self::DictBinary { codes, dict, .. } => {
                let sum: usize = codes
                    .iter()
                    .map(|&c| {
                        if c == 0 {
                            0
                        } else {
                            dict.get((c - 1) as usize).map_or(0, Vec::len)
                        }
                    })
                    .sum();
                sum as u64
            }
            Self::Decimal128 { values, .. } => (values.len() * 16) as u64,
            Self::FixedBinary { data, .. } | Self::FixedSizeList { data, .. } => data.len() as u64,
        }
    }

    /// Construct a plain non-null UTF-8 column from an iterator of strings.
    #[must_use]
    pub fn from_utf8<'a>(iter: impl IntoIterator<Item = &'a str>) -> Self {
        let mut offsets = vec![0u64];
        let mut data = Vec::new();
        for s in iter {
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as u64);
        }
        Self::Utf8 {
            offsets,
            data,
            valid: None,
        }
    }

    /// Construct a nullable UTF-8 column from an iterator of `Option<&str>`.
    #[must_use]
    pub fn from_nullable_utf8<'a>(iter: impl IntoIterator<Item = Option<&'a str>>) -> Self {
        let mut offsets = vec![0u64];
        let mut data = Vec::new();
        let mut valid = Vec::new();
        for opt in iter {
            if let Some(s) = opt {
                data.extend_from_slice(s.as_bytes());
                valid.push(1);
            } else {
                valid.push(0);
            }
            offsets.push(data.len() as u64);
        }
        Self::Utf8 {
            offsets,
            data,
            valid: Some(valid),
        }
    }

    /// Construct a plain non-null binary column from an iterator of byte slices.
    #[must_use]
    pub fn from_binary<'a>(iter: impl IntoIterator<Item = &'a [u8]>) -> Self {
        let mut offsets = vec![0u64];
        let mut data = Vec::new();
        for b in iter {
            data.extend_from_slice(b);
            offsets.push(data.len() as u64);
        }
        Self::Binary {
            offsets,
            data,
            valid: None,
        }
    }

    /// Construct a nullable binary column from an iterator of `Option<&[u8]>`.
    #[must_use]
    pub fn from_nullable_binary<'a>(iter: impl IntoIterator<Item = Option<&'a [u8]>>) -> Self {
        let mut offsets = vec![0u64];
        let mut data = Vec::new();
        let mut valid = Vec::new();
        for opt in iter {
            if let Some(b) = opt {
                data.extend_from_slice(b);
                valid.push(1);
            } else {
                valid.push(0);
            }
            offsets.push(data.len() as u64);
        }
        Self::Binary {
            offsets,
            data,
            valid: Some(valid),
        }
    }

    /// Slice a sub-range `start..end` of rows from this column.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        let sv = |v: &Validity| v.as_ref().map(|b| b[start..end].to_vec());
        match self {
            Self::U8 { values, valid } => Self::U8 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::U16 { values, valid } => Self::U16 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::U32 { values, valid } => Self::U32 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::U64 { values, valid } => Self::U64 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::I8 { values, valid } => Self::I8 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::I16 { values, valid } => Self::I16 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::I32 { values, valid } => Self::I32 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::I64 { values, valid } => Self::I64 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::F16 { bits, valid } => Self::F16 {
                bits: bits[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::F32 { values, valid } => Self::F32 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::F64 { values, valid } => Self::F64 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::Bool { values, valid } => Self::Bool {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::Utf8 {
                offsets,
                data,
                valid,
            } => {
                let base = offsets[start];
                let stop = offsets[end];
                let new_off = offsets[start..=end].iter().map(|&o| o - base).collect();
                Self::Utf8 {
                    offsets: new_off,
                    data: data[base as usize..stop as usize].to_vec(),
                    valid: sv(valid),
                }
            }
            Self::Binary {
                offsets,
                data,
                valid,
            } => {
                let base = offsets[start];
                let stop = offsets[end];
                let new_off = offsets[start..=end].iter().map(|&o| o - base).collect();
                Self::Binary {
                    offsets: new_off,
                    data: data[base as usize..stop as usize].to_vec(),
                    valid: sv(valid),
                }
            }
            Self::DictUtf8 {
                codes,
                dict,
                nullable,
            } => Self::DictUtf8 {
                codes: codes[start..end].to_vec(),
                dict: dict.clone(),
                nullable: *nullable,
            },
            Self::DictBinary {
                codes,
                dict,
                nullable,
            } => Self::DictBinary {
                codes: codes[start..end].to_vec(),
                dict: dict.clone(),
                nullable: *nullable,
            },
            Self::Decimal128 { values, valid } => Self::Decimal128 {
                values: values[start..end].to_vec(),
                valid: sv(valid),
            },
            Self::FixedBinary { len, data, valid } => {
                let w = *len as usize;
                Self::FixedBinary {
                    len: *len,
                    data: data[start * w..end * w].to_vec(),
                    valid: sv(valid),
                }
            }
            Self::FixedSizeList {
                item,
                len,
                data,
                valid,
            } => {
                let w = item.byte_width() * (*len as usize);
                Self::FixedSizeList {
                    item: *item,
                    len: *len,
                    data: data[start * w..end * w].to_vec(),
                    valid: sv(valid),
                }
            }
        }
    }

    /// Append rows from `other` (same column variant) into `self`.
    pub(crate) fn extend_from(&mut self, other: &Self) -> TableResult<()> {
        let extend_valid =
            |dst: &mut Validity, dst_len: usize, src: &Validity, src_len: usize| match (
                dst.as_mut(),
                src.as_ref(),
            ) {
                (None, None) => {}
                (Some(d), Some(s)) => d.extend_from_slice(s),
                (Some(d), None) => d.resize(dst_len + src_len, 1),
                (None, Some(s)) => {
                    let mut v = vec![1u8; dst_len];
                    v.extend_from_slice(s);
                    *dst = Some(v);
                }
            };
        let n = self.len();
        let m = other.len();
        match (self, other) {
            (
                Self::U8 {
                    values: a,
                    valid: va,
                },
                Self::U8 {
                    values: b,
                    valid: vb,
                },
            )
            | (
                Self::Bool {
                    values: a,
                    valid: va,
                },
                Self::Bool {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::U16 {
                    values: a,
                    valid: va,
                },
                Self::U16 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::U32 {
                    values: a,
                    valid: va,
                },
                Self::U32 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::U64 {
                    values: a,
                    valid: va,
                },
                Self::U64 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::I8 {
                    values: a,
                    valid: va,
                },
                Self::I8 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::I16 {
                    values: a,
                    valid: va,
                },
                Self::I16 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::I32 {
                    values: a,
                    valid: va,
                },
                Self::I32 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::I64 {
                    values: a,
                    valid: va,
                },
                Self::I64 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (Self::F16 { bits: a, valid: va }, Self::F16 { bits: b, valid: vb }) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::F32 {
                    values: a,
                    valid: va,
                },
                Self::F32 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::F64 {
                    values: a,
                    valid: va,
                },
                Self::F64 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::Utf8 {
                    offsets: oa,
                    data: da,
                    valid: va,
                },
                Self::Utf8 {
                    offsets: ob,
                    data: db,
                    valid: vb,
                },
            )
            | (
                Self::Binary {
                    offsets: oa,
                    data: da,
                    valid: va,
                },
                Self::Binary {
                    offsets: ob,
                    data: db,
                    valid: vb,
                },
            ) => {
                let base = da.len() as u64;
                da.extend_from_slice(db);
                oa.extend(ob.iter().skip(1).map(|&o| base + o));
                extend_valid(va, n, vb, m);
            }
            (
                Self::DictUtf8 {
                    codes: ca,
                    dict: da,
                    nullable: na,
                },
                Self::DictUtf8 {
                    codes: cb,
                    dict: db,
                    nullable: nb,
                },
            ) => {
                *na |= *nb;
                if da == db {
                    ca.extend_from_slice(cb);
                } else {
                    let mut map: std::collections::HashMap<String, u32> = da
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.clone(), (i + 1) as u32))
                        .collect();
                    let mut remap = Vec::with_capacity(db.len());
                    for s in db {
                        let code = if let Some(&c) = map.get(s.as_str()) {
                            c
                        } else {
                            let c = (da.len() + 1) as u32;
                            da.push(s.clone());
                            map.insert(s.clone(), c);
                            c
                        };
                        remap.push(code);
                    }
                    for &c in cb {
                        ca.push(if c == 0 { 0 } else { remap[(c - 1) as usize] });
                    }
                }
            }
            (
                Self::DictBinary {
                    codes: ca,
                    dict: da,
                    nullable: na,
                },
                Self::DictBinary {
                    codes: cb,
                    dict: db,
                    nullable: nb,
                },
            ) => {
                *na |= *nb;
                if da == db {
                    ca.extend_from_slice(cb);
                } else {
                    let mut remap = Vec::with_capacity(db.len());
                    for s in db {
                        let code = if let Some(pos) = da.iter().position(|x| x == s) {
                            (pos + 1) as u32
                        } else {
                            da.push(s.clone());
                            da.len() as u32
                        };
                        remap.push(code);
                    }
                    for &c in cb {
                        ca.push(if c == 0 { 0 } else { remap[(c - 1) as usize] });
                    }
                }
            }
            (
                Self::Decimal128 {
                    values: a,
                    valid: va,
                },
                Self::Decimal128 {
                    values: b,
                    valid: vb,
                },
            ) => {
                a.extend_from_slice(b);
                extend_valid(va, n, vb, m);
            }
            (
                Self::FixedBinary {
                    len: la,
                    data: da,
                    valid: va,
                },
                Self::FixedBinary {
                    len: lb,
                    data: db,
                    valid: vb,
                },
            ) if la == lb => {
                da.extend_from_slice(db);
                extend_valid(va, n, vb, m);
            }
            (
                Self::FixedSizeList {
                    item: ia,
                    len: la,
                    data: da,
                    valid: va,
                },
                Self::FixedSizeList {
                    item: ib,
                    len: lb,
                    data: db,
                    valid: vb,
                },
            ) if ia == ib && la == lb => {
                da.extend_from_slice(db);
                extend_valid(va, n, vb, m);
            }
            _ => {
                return Err(at!(TableError::TypeMismatch(
                    "incompatible column data variants during batch merge".into()
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn matches_type(&self, col_type: &ColumnType) -> bool {
        matches!(
            (self, col_type),
            (Self::U8 { .. }, ColumnType::U8)
                | (Self::U16 { .. }, ColumnType::U16)
                | (Self::U32 { .. }, ColumnType::U32)
                | (Self::U64 { .. }, ColumnType::U64)
                | (Self::I8 { .. }, ColumnType::I8)
                | (Self::I16 { .. }, ColumnType::I16)
                | (Self::I32 { .. }, ColumnType::I32 | ColumnType::Date32)
                | (
                    Self::I64 { .. },
                    ColumnType::I64
                        | ColumnType::Timestamp { .. }
                        | ColumnType::Time64 { .. }
                        | ColumnType::Duration { .. }
                        | ColumnType::Decimal64 { .. }
                )
                | (Self::F16 { .. }, ColumnType::F16)
                | (Self::F32 { .. }, ColumnType::F32)
                | (Self::F64 { .. }, ColumnType::F64)
                | (Self::Bool { .. }, ColumnType::Bool)
                | (
                    Self::Utf8 { .. },
                    ColumnType::Utf8
                        | ColumnType::Json
                        | ColumnType::Dictionary { binary: false, .. }
                )
                | (
                    Self::DictUtf8 { .. },
                    ColumnType::Utf8
                        | ColumnType::Json
                        | ColumnType::Dictionary { binary: false, .. }
                )
                | (
                    Self::Binary { .. },
                    ColumnType::Binary
                        | ColumnType::Cbor
                        | ColumnType::Dictionary { binary: true, .. }
                )
                | (
                    Self::DictBinary { .. },
                    ColumnType::Binary
                        | ColumnType::Cbor
                        | ColumnType::Dictionary { binary: true, .. }
                )
                | (Self::Decimal128 { .. }, ColumnType::Decimal128 { .. })
        ) || matches!(
            (self, col_type),
            (Self::FixedBinary { len: 16, .. }, ColumnType::Uuid)
        ) || matches!(
            (self, col_type),
            (Self::FixedBinary { len: a, .. }, ColumnType::FixedBinary { len: b }) if a == b
        ) || matches!(
            (self, col_type),
            (Self::FixedSizeList { item: ia, len: la, .. }, ColumnType::FixedSizeList { item: ib, len: lb }) if ia == ib && la == lb
        )
    }
}

/// Zero-copy borrowed view over a nullable primitive slice.
#[derive(Clone, Copy, Debug)]
pub struct NullableSlice<'a, T> {
    values: &'a [T],
    valid: Option<&'a [u8]>,
}

impl<'a, T: Copy> NullableSlice<'a, T> {
    #[must_use]
    pub const fn new(values: &'a [T], valid: Option<&'a [u8]>) -> Self {
        Self { values, valid }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        self.valid.is_none_or(|v| v[row] != 0)
    }

    #[must_use]
    pub fn get(&self, row: usize) -> Option<T> {
        if row < self.values.len() && self.is_valid(row) {
            Some(self.values[row])
        } else {
            None
        }
    }

    #[must_use]
    pub const fn raw_values(&self) -> &'a [T] {
        self.values
    }

    #[must_use]
    pub const fn validity(&self) -> Option<&'a [u8]> {
        self.valid
    }
}

/// Zero-copy borrowed view over a nullable boolean column.
#[derive(Clone, Copy, Debug)]
pub struct NullableBool<'a> {
    values: &'a [u8],
    valid: Option<&'a [u8]>,
}

impl<'a> NullableBool<'a> {
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[must_use]
    pub fn get(&self, row: usize) -> Option<bool> {
        if row < self.values.len() && self.valid.is_none_or(|v| v[row] != 0) {
            Some(self.values[row] != 0)
        } else {
            None
        }
    }
}

/// Zero-copy borrowed UTF-8 string column view (handles Plain, `cATG` Dict, Constant, AllNull uniformly).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum StringCol<'a> {
    Plain {
        offsets: &'a [u64],
        data: &'a [u8],
        valid: Option<&'a [u8]>,
    },
    Dict {
        codes: &'a [u32],
        dict: &'a [String],
        nullable: bool,
    },
}

impl<'a> StringCol<'a> {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Plain { offsets, .. } => offsets.len().saturating_sub(1),
            Self::Dict { codes, .. } => codes.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Plain {
                offsets,
                data,
                valid,
            } => {
                if row + 1 >= offsets.len() || valid.is_some_and(|v| v[row] == 0) {
                    return None;
                }
                let s = offsets[row] as usize;
                let e = offsets[row + 1] as usize;
                std::str::from_utf8(&data[s..e]).ok()
            }
            Self::Dict {
                codes,
                dict,
                nullable,
            } => {
                let code = *codes.get(row)?;
                if code == 0 {
                    if *nullable {
                        return None;
                    }
                    return dict.first().map(String::as_str);
                }
                dict.get((code - 1) as usize).map(String::as_str)
            }
        }
    }
}

/// Zero-copy borrowed binary column view (handles Plain, `cATG` Dict, FixedBinary, Uuid uniformly).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum BinaryCol<'a> {
    Plain {
        offsets: &'a [u64],
        data: &'a [u8],
        valid: Option<&'a [u8]>,
    },
    Dict {
        codes: &'a [u32],
        dict: &'a [Vec<u8>],
        nullable: bool,
    },
    Fixed {
        len: usize,
        data: &'a [u8],
        valid: Option<&'a [u8]>,
    },
}

impl<'a> BinaryCol<'a> {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Plain { offsets, .. } => offsets.len().saturating_sub(1),
            Self::Dict { codes, .. } => codes.len(),
            Self::Fixed { len, data, .. } => data.len().checked_div(*len).unwrap_or(0),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn get(&self, row: usize) -> Option<&'a [u8]> {
        match self {
            Self::Plain {
                offsets,
                data,
                valid,
            } => {
                if row + 1 >= offsets.len() || valid.is_some_and(|v| v[row] == 0) {
                    return None;
                }
                Some(&data[offsets[row] as usize..offsets[row + 1] as usize])
            }
            Self::Dict {
                codes,
                dict,
                nullable,
            } => {
                let code = *codes.get(row)?;
                if code == 0 {
                    if *nullable {
                        return None;
                    }
                    return dict.first().map(Vec::as_slice);
                }
                dict.get((code - 1) as usize).map(Vec::as_slice)
            }
            Self::Fixed { len, data, valid } => {
                let start = row.checked_mul(*len)?;
                let end = start.checked_add(*len)?;
                if end > data.len() || valid.is_some_and(|v| v[row] == 0) {
                    return None;
                }
                Some(&data[start..end])
            }
        }
    }
}

/// Zero-copy view over a `FixedSizeList` column.
#[derive(Clone, Copy, Debug)]
pub struct FixedListView<'a> {
    item: ScalarKind,
    len: usize,
    data: &'a [u8],
    valid: Option<&'a [u8]>,
}

impl<'a> FixedListView<'a> {
    #[must_use]
    pub const fn item(&self) -> ScalarKind {
        self.item
    }

    #[must_use]
    pub const fn list_len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn num_rows(&self) -> usize {
        let row_bytes = self.item.byte_width() * self.len;
        self.data.len().checked_div(row_bytes).unwrap_or(0)
    }

    #[must_use]
    pub fn row_bytes(&self, row: usize) -> Option<&'a [u8]> {
        let rb = self.item.byte_width() * self.len;
        let start = row.checked_mul(rb)?;
        let end = start.checked_add(rb)?;
        if end > self.data.len() || self.valid.is_some_and(|v| v[row] == 0) {
            return None;
        }
        Some(&self.data[start..end])
    }

    /// Zero-copy `f32` row slice when `item == ScalarKind::F32` (alignment checked via `bytemuck`).
    #[must_use]
    pub fn row_f32(&self, row: usize) -> Option<Vec<f32>> {
        if self.item != ScalarKind::F32 {
            return None;
        }
        let bytes = self.row_bytes(row)?;
        let mut out = Vec::with_capacity(self.len);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &c in chunks {
            out.push(f32::from_le_bytes(c));
        }
        Some(out)
    }
}

/// Typed zero-copy borrowed view over any column in a [`ColumnBatch`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum ColumnView<'a> {
    U8(NullableSlice<'a, u8>),
    U16(NullableSlice<'a, u16>),
    U32(NullableSlice<'a, u32>),
    U64(NullableSlice<'a, u64>),
    I8(NullableSlice<'a, i8>),
    I16(NullableSlice<'a, i16>),
    I32(NullableSlice<'a, i32>),
    I64(NullableSlice<'a, i64>),
    F16(NullableSlice<'a, u16>),
    F32(NullableSlice<'a, f32>),
    F64(NullableSlice<'a, f64>),
    Bool(NullableBool<'a>),
    Utf8(StringCol<'a>),
    Binary(BinaryCol<'a>),
    Decimal128(NullableSlice<'a, i128>),
    FixedList(FixedListView<'a>),
}

/// One horizontal batch of typed columns sharing a validated [`TableSchema`].
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnBatch {
    schema: Arc<TableSchema>,
    num_rows: usize,
    columns: Vec<ColumnData>,
}

impl ColumnBatch {
    /// Construct a validated [`ColumnBatch`] matching `schema`.
    pub fn new(schema: Arc<TableSchema>, columns: Vec<ColumnData>) -> TableResult<Self> {
        if columns.len() != schema.len() {
            return Err(at!(TableError::InvalidInput(format!(
                "batch has {} columns, schema expects {}",
                columns.len(),
                schema.len()
            ))));
        }
        let num_rows = columns.first().map_or(0, ColumnData::len);
        for (i, (col, field)) in columns.iter().zip(schema.fields()).enumerate() {
            if col.len() != num_rows {
                return Err(at!(TableError::InvalidInput(format!(
                    "column {i} ({}) has {} rows, expected {num_rows}",
                    field.name(),
                    col.len()
                ))));
            }
            if !col.matches_type(field.col_type()) {
                return Err(at!(TableError::TypeMismatch(format!(
                    "column {} data does not match schema type {:?}",
                    field.name(),
                    field.col_type()
                ))));
            }
            if !field.is_nullable() {
                let has_null = match col {
                    ColumnData::U8 { valid, .. }
                    | ColumnData::U16 { valid, .. }
                    | ColumnData::U32 { valid, .. }
                    | ColumnData::U64 { valid, .. }
                    | ColumnData::I8 { valid, .. }
                    | ColumnData::I16 { valid, .. }
                    | ColumnData::I32 { valid, .. }
                    | ColumnData::I64 { valid, .. }
                    | ColumnData::F16 { valid, .. }
                    | ColumnData::F32 { valid, .. }
                    | ColumnData::F64 { valid, .. }
                    | ColumnData::Bool { valid, .. }
                    | ColumnData::Utf8 { valid, .. }
                    | ColumnData::Binary { valid, .. }
                    | ColumnData::Decimal128 { valid, .. }
                    | ColumnData::FixedBinary { valid, .. }
                    | ColumnData::FixedSizeList { valid, .. } => {
                        valid.as_ref().is_some_and(|v| v.contains(&0))
                    }
                    ColumnData::DictUtf8 {
                        codes, nullable, ..
                    }
                    | ColumnData::DictBinary {
                        codes, nullable, ..
                    } => *nullable && codes.contains(&0),
                };
                if has_null {
                    return Err(at!(TableError::InvalidInput(format!(
                        "non-nullable column {} contains null",
                        field.name()
                    ))));
                }
            }
        }
        Ok(Self {
            schema,
            num_rows,
            columns,
        })
    }

    #[must_use]
    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    #[must_use]
    pub fn schema_arc(&self) -> Arc<TableSchema> {
        Arc::clone(&self.schema)
    }

    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[must_use]
    pub fn columns(&self) -> &[ColumnData] {
        &self.columns
    }

    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        let cols = self.columns.iter().map(|c| c.slice(start, end)).collect();
        Self {
            schema: Arc::clone(&self.schema),
            num_rows: end - start,
            columns: cols,
        }
    }

    pub(crate) fn extend_from(&mut self, other: &Self) -> TableResult<()> {
        if self.schema.as_ref() != other.schema.as_ref() {
            return Err(at!(TableError::InvalidSchema(
                "batch schema mismatch".into()
            )));
        }
        for (dst, src) in self.columns.iter_mut().zip(&other.columns) {
            dst.extend_from(src)?;
        }
        self.num_rows += other.num_rows;
        Ok(())
    }

    fn col_data(&self, name: &str) -> TableResult<&ColumnData> {
        let idx = self
            .schema
            .index_of(name)
            .ok_or_else(|| at!(TableError::ColumnNotFound(name.into())))?;
        Ok(&self.columns[idx])
    }

    /// Borrow a dynamic zero-copy [`ColumnView`] by column name.
    pub fn column(&self, name: &str) -> TableResult<ColumnView<'_>> {
        Ok(match self.col_data(name)? {
            ColumnData::U8 { values, valid } => {
                ColumnView::U8(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::U16 { values, valid } => {
                ColumnView::U16(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::U32 { values, valid } => {
                ColumnView::U32(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::U64 { values, valid } => {
                ColumnView::U64(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::I8 { values, valid } => {
                ColumnView::I8(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::I16 { values, valid } => {
                ColumnView::I16(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::I32 { values, valid } => {
                ColumnView::I32(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::I64 { values, valid } => {
                ColumnView::I64(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::F16 { bits, valid } => {
                ColumnView::F16(NullableSlice::new(bits, valid.as_deref()))
            }
            ColumnData::F32 { values, valid } => {
                ColumnView::F32(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::F64 { values, valid } => {
                ColumnView::F64(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::Bool { values, valid } => ColumnView::Bool(NullableBool {
                values,
                valid: valid.as_deref(),
            }),
            ColumnData::Utf8 {
                offsets,
                data,
                valid,
            } => ColumnView::Utf8(StringCol::Plain {
                offsets,
                data,
                valid: valid.as_deref(),
            }),
            ColumnData::DictUtf8 {
                codes,
                dict,
                nullable,
            } => ColumnView::Utf8(StringCol::Dict {
                codes,
                dict,
                nullable: *nullable,
            }),
            ColumnData::Binary {
                offsets,
                data,
                valid,
            } => ColumnView::Binary(BinaryCol::Plain {
                offsets,
                data,
                valid: valid.as_deref(),
            }),
            ColumnData::DictBinary {
                codes,
                dict,
                nullable,
            } => ColumnView::Binary(BinaryCol::Dict {
                codes,
                dict,
                nullable: *nullable,
            }),
            ColumnData::Decimal128 { values, valid } => {
                ColumnView::Decimal128(NullableSlice::new(values, valid.as_deref()))
            }
            ColumnData::FixedBinary { len, data, valid } => ColumnView::Binary(BinaryCol::Fixed {
                len: *len as usize,
                data,
                valid: valid.as_deref(),
            }),
            ColumnData::FixedSizeList {
                item,
                len,
                data,
                valid,
            } => ColumnView::FixedList(FixedListView {
                item: *item,
                len: *len as usize,
                data,
                valid: valid.as_deref(),
            }),
        })
    }

    pub fn u8(&self, name: &str) -> TableResult<&[u8]> {
        match self.col_data(name)? {
            ColumnData::U8 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u8")))),
        }
    }
    pub fn u16(&self, name: &str) -> TableResult<&[u16]> {
        match self.col_data(name)? {
            ColumnData::U16 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u16")))),
        }
    }
    pub fn u32(&self, name: &str) -> TableResult<&[u32]> {
        match self.col_data(name)? {
            ColumnData::U32 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u32")))),
        }
    }
    pub fn u64(&self, name: &str) -> TableResult<&[u64]> {
        match self.col_data(name)? {
            ColumnData::U64 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u64")))),
        }
    }
    pub fn i8(&self, name: &str) -> TableResult<&[i8]> {
        match self.col_data(name)? {
            ColumnData::I8 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i8")))),
        }
    }
    pub fn i16(&self, name: &str) -> TableResult<&[i16]> {
        match self.col_data(name)? {
            ColumnData::I16 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i16")))),
        }
    }
    pub fn i32(&self, name: &str) -> TableResult<&[i32]> {
        match self.col_data(name)? {
            ColumnData::I32 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i32")))),
        }
    }
    pub fn i64(&self, name: &str) -> TableResult<&[i64]> {
        match self.col_data(name)? {
            ColumnData::I64 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i64")))),
        }
    }
    pub fn f16(&self, name: &str) -> TableResult<&[u16]> {
        match self.col_data(name)? {
            ColumnData::F16 { bits, .. } => Ok(bits),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f16")))),
        }
    }
    pub fn f32(&self, name: &str) -> TableResult<&[f32]> {
        match self.col_data(name)? {
            ColumnData::F32 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f32")))),
        }
    }
    pub fn f64(&self, name: &str) -> TableResult<&[f64]> {
        match self.col_data(name)? {
            ColumnData::F64 { values, .. } => Ok(values),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f64")))),
        }
    }

    pub fn nullable_f32(&self, name: &str) -> TableResult<NullableSlice<'_, f32>> {
        match self.col_data(name)? {
            ColumnData::F32 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f32")))),
        }
    }
    pub fn nullable_f64(&self, name: &str) -> TableResult<NullableSlice<'_, f64>> {
        match self.col_data(name)? {
            ColumnData::F64 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f64")))),
        }
    }
    pub fn nullable_f16(&self, name: &str) -> TableResult<NullableSlice<'_, u16>> {
        match self.col_data(name)? {
            ColumnData::F16 { bits, valid } => Ok(NullableSlice::new(bits, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not f16")))),
        }
    }
    pub fn nullable_i64(&self, name: &str) -> TableResult<NullableSlice<'_, i64>> {
        match self.col_data(name)? {
            ColumnData::I64 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i64")))),
        }
    }
    pub fn nullable_u64(&self, name: &str) -> TableResult<NullableSlice<'_, u64>> {
        match self.col_data(name)? {
            ColumnData::U64 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u64")))),
        }
    }
    pub fn nullable_i32(&self, name: &str) -> TableResult<NullableSlice<'_, i32>> {
        match self.col_data(name)? {
            ColumnData::I32 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not i32")))),
        }
    }
    pub fn nullable_u32(&self, name: &str) -> TableResult<NullableSlice<'_, u32>> {
        match self.col_data(name)? {
            ColumnData::U32 { values, valid } => Ok(NullableSlice::new(values, valid.as_deref())),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not u32")))),
        }
    }
    pub fn nullable_bool(&self, name: &str) -> TableResult<NullableBool<'_>> {
        match self.col_data(name)? {
            ColumnData::Bool { values, valid } => Ok(NullableBool {
                values,
                valid: valid.as_deref(),
            }),
            _ => Err(at!(TableError::TypeMismatch(format!("{name} is not bool")))),
        }
    }
    pub fn utf8(&self, name: &str) -> TableResult<StringCol<'_>> {
        match self.column(name)? {
            ColumnView::Utf8(s) => Ok(s),
            _ => Err(at!(TableError::TypeMismatch(format!(
                "{name} is not utf8/json/dict_utf8"
            )))),
        }
    }
    pub fn binary(&self, name: &str) -> TableResult<BinaryCol<'_>> {
        match self.column(name)? {
            ColumnView::Binary(b) => Ok(b),
            _ => Err(at!(TableError::TypeMismatch(format!(
                "{name} is not binary/cbor/fixed_bin/uuid"
            )))),
        }
    }
    pub fn decimal128(&self, name: &str) -> TableResult<NullableSlice<'_, i128>> {
        match self.col_data(name)? {
            ColumnData::Decimal128 { values, valid } => {
                Ok(NullableSlice::new(values, valid.as_deref()))
            }
            _ => Err(at!(TableError::TypeMismatch(format!(
                "{name} is not dec128"
            )))),
        }
    }
    pub fn fixed_list(&self, name: &str) -> TableResult<FixedListView<'_>> {
        match self.column(name)? {
            ColumnView::FixedList(v) => Ok(v),
            _ => Err(at!(TableError::TypeMismatch(format!(
                "{name} is not fixed_list"
            )))),
        }
    }
}

/// Ergonomic column-oriented builder for [`ColumnBatch`].
#[derive(Clone, Debug)]
pub struct BatchBuilder {
    schema: Arc<TableSchema>,
    columns: Vec<Option<ColumnData>>,
}

impl BatchBuilder {
    #[must_use]
    pub fn new(schema: Arc<TableSchema>) -> Self {
        let len = schema.len();
        Self {
            schema,
            columns: vec![None; len],
        }
    }

    pub fn set_column(mut self, name: &str, data: ColumnData) -> TableResult<Self> {
        let idx = self
            .schema
            .index_of(name)
            .ok_or_else(|| at!(TableError::ColumnNotFound(name.into())))?;
        self.columns[idx] = Some(data);
        Ok(self)
    }

    pub fn build(self) -> TableResult<ColumnBatch> {
        let mut cols = Vec::with_capacity(self.columns.len());
        for (i, c) in self.columns.into_iter().enumerate() {
            let data = c.ok_or_else(|| {
                at!(TableError::InvalidInput(format!(
                    "missing column {} in BatchBuilder",
                    self.schema.fields()[i].name()
                )))
            })?;
            cols.push(data);
        }
        ColumnBatch::new(self.schema, cols)
    }
}
