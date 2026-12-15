//! Row-group zone-map predicate AST and exact pruning (zero `>2^53` integer precision loss).

use std::cmp::Ordering;

use crate::manifest::{ColChunkMeta, RowGroupMeta, ScalarValue, f16_to_f32_bits};
use crate::schema::TableSchema;

/// Predicate evaluated against row-group zone-map statistics for pruning.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Predicate {
    Eq(String, ScalarValue),
    Ne(String, ScalarValue),
    Lt(String, ScalarValue),
    Le(String, ScalarValue),
    Gt(String, ScalarValue),
    Ge(String, ScalarValue),
    Between {
        col: String,
        low: ScalarValue,
        high: ScalarValue,
    },
    IsNull(String),
    IsNotNull(String),
    And(Vec<Predicate>),
    Or(Vec<Predicate>),
    Not(Box<Predicate>),
}

impl Predicate {
    #[must_use]
    pub fn eq(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Eq(col.into(), val)
    }
    #[must_use]
    pub fn ne(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Ne(col.into(), val)
    }
    #[must_use]
    pub fn lt(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Lt(col.into(), val)
    }
    #[must_use]
    pub fn le(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Le(col.into(), val)
    }
    #[must_use]
    pub fn gt(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Gt(col.into(), val)
    }
    #[must_use]
    pub fn ge(col: impl Into<String>, val: ScalarValue) -> Self {
        Self::Ge(col.into(), val)
    }
    #[must_use]
    pub fn between(col: impl Into<String>, low: ScalarValue, high: ScalarValue) -> Self {
        Self::Between {
            col: col.into(),
            low,
            high,
        }
    }
    #[must_use]
    pub fn is_null(col: impl Into<String>) -> Self {
        Self::IsNull(col.into())
    }
    #[must_use]
    pub fn is_not_null(col: impl Into<String>) -> Self {
        Self::IsNotNull(col.into())
    }
    #[must_use]
    pub fn and(preds: impl IntoIterator<Item = Predicate>) -> Self {
        Self::And(preds.into_iter().collect())
    }
    #[must_use]
    pub fn or(preds: impl IntoIterator<Item = Predicate>) -> Self {
        Self::Or(preds.into_iter().collect())
    }
    #[must_use]
    pub fn negate(pred: Predicate) -> Self {
        Self::Not(Box::new(pred))
    }
}

impl std::ops::Not for Predicate {
    type Output = Self;
    fn not(self) -> Self::Output {
        Self::Not(Box::new(self))
    }
}

/// Returns `true` ONLY when `rg` is mathematically guaranteed to contain ZERO
/// rows matching `pred` (sound pruning: never false-prunes a matching row group).
#[must_use]
pub fn can_prune_row_group(pred: &Predicate, schema: &TableSchema, rg: &RowGroupMeta) -> bool {
    match pred {
        Predicate::And(ps) => ps.iter().any(|p| can_prune_row_group(p, schema, rg)),
        Predicate::Or(ps) => {
            !ps.is_empty() && ps.iter().all(|p| can_prune_row_group(p, schema, rg))
        }
        Predicate::Not(_) => false,
        Predicate::IsNull(col) => chunk_for(col, schema, rg).is_some_and(|c| c.nulls() == 0),
        Predicate::IsNotNull(col) => {
            chunk_for(col, schema, rg).is_some_and(|c| c.nulls() == rg.rows())
        }
        Predicate::Eq(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            let below_min = c
                .min()
                .and_then(|mn| cmp_scalar(v, mn))
                .is_some_and(|o| o == Ordering::Less);
            let above_max = c
                .max()
                .and_then(|mx| cmp_scalar(v, mx))
                .is_some_and(|o| o == Ordering::Greater);
            below_min || above_max
        }
        Predicate::Ne(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            c.nulls() == 0
                && match schema.field_by_name(col).map(|field| field.col_type()) {
                    Some(
                        crate::ColumnType::F16 | crate::ColumnType::F32 | crate::ColumnType::F64,
                    ) => c.nans() == Some(0),
                    _ => true,
                }
                && matches!(
                    (c.min(), c.max()),
                    (Some(mn), Some(mx))
                        if cmp_scalar(mn, v) == Some(Ordering::Equal)
                            && cmp_scalar(mx, v) == Some(Ordering::Equal)
                )
        }
        Predicate::Lt(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            c.min()
                .and_then(|mn| cmp_scalar(mn, v))
                .is_some_and(|o| matches!(o, Ordering::Greater | Ordering::Equal))
        }
        Predicate::Le(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            c.min()
                .and_then(|mn| cmp_scalar(mn, v))
                .is_some_and(|o| o == Ordering::Greater)
        }
        Predicate::Gt(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            c.max()
                .and_then(|mx| cmp_scalar(mx, v))
                .is_some_and(|o| matches!(o, Ordering::Less | Ordering::Equal))
        }
        Predicate::Ge(col, v) => {
            let Some(c) = chunk_for(col, schema, rg) else {
                return false;
            };
            if c.nulls() == rg.rows() {
                return true;
            }
            c.max()
                .and_then(|mx| cmp_scalar(mx, v))
                .is_some_and(|o| o == Ordering::Less)
        }
        Predicate::Between { col, low, high } => {
            if cmp_scalar(low, high) == Some(Ordering::Greater) {
                return true;
            }
            can_prune_row_group(&Predicate::Ge(col.clone(), low.clone()), schema, rg)
                || can_prune_row_group(&Predicate::Le(col.clone(), high.clone()), schema, rg)
        }
    }
}

fn chunk_for<'a>(
    col: &str,
    schema: &TableSchema,
    rg: &'a RowGroupMeta,
) -> Option<&'a ColChunkMeta> {
    let field = schema.field_by_name(col)?;
    rg.col_by_id(field.id())
}

/// Exact comparison for zone-map bounds: integer comparisons stay exact in
/// 128-bit integer arithmetic (never rounding through `f64`), float comparisons
/// return `None` if either operand is `NaN`.
fn cmp_scalar(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    match (a, b) {
        (ScalarValue::Unsigned(x), ScalarValue::Unsigned(y)) => Some(x.cmp(y)),
        (ScalarValue::Signed(x), ScalarValue::Signed(y)) => Some(x.cmp(y)),
        (ScalarValue::Unsigned(x), ScalarValue::Signed(y)) => {
            Some(i128::from(*x).cmp(&i128::from(*y)))
        }
        (ScalarValue::Signed(x), ScalarValue::Unsigned(y)) => {
            Some(i128::from(*x).cmp(&i128::from(*y)))
        }
        (ScalarValue::Dec128(x), ScalarValue::Dec128(y)) => Some(x.cmp(y)),
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => Some(x.cmp(y)),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        (ScalarValue::Utf8(x), ScalarValue::Bytes(y)) => Some(x.as_bytes().cmp(y.as_slice())),
        (ScalarValue::Bytes(x), ScalarValue::Utf8(y)) => Some(x.as_slice().cmp(y.as_bytes())),
        (ScalarValue::Bytes(x), ScalarValue::Bytes(y)) => Some(x.cmp(y)),
        (ScalarValue::F16(x), ScalarValue::F16(y)) => {
            let fx = f32::from_bits(f16_to_f32_bits(*x));
            let fy = f32::from_bits(f16_to_f32_bits(*y));
            fx.partial_cmp(&fy)
        }
        (ScalarValue::F32(x), ScalarValue::F32(y)) => x.partial_cmp(y),
        (ScalarValue::F64(x), ScalarValue::F64(y)) => x.partial_cmp(y),
        (ScalarValue::F32(x), ScalarValue::F64(y)) => f64::from(*x).partial_cmp(y),
        (ScalarValue::F64(x), ScalarValue::F32(y)) => x.partial_cmp(&f64::from(*y)),
        (ScalarValue::F16(x), ScalarValue::F32(y)) => {
            f32::from_bits(f16_to_f32_bits(*x)).partial_cmp(y)
        }
        (ScalarValue::F32(x), ScalarValue::F16(y)) => {
            x.partial_cmp(&f32::from_bits(f16_to_f32_bits(*y)))
        }
        (ScalarValue::F16(x), ScalarValue::F64(y)) => {
            f64::from(f32::from_bits(f16_to_f32_bits(*x))).partial_cmp(y)
        }
        (ScalarValue::F64(x), ScalarValue::F16(y)) => {
            x.partial_cmp(&f64::from(f32::from_bits(f16_to_f32_bits(*y))))
        }
        _ => None,
    }
}
