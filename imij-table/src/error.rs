//! Traced error type for `imij-table`.

use std::fmt;

use whereat::At;

/// Error returned by `imij-table` operations (wrapped in [`whereat::At`]).
#[derive(Debug)]
#[non_exhaustive]
pub enum TableError {
    /// Underlying filesystem or stream I/O error.
    Io(std::io::Error),
    /// Underlying `imij` V4 codec or science metadata error.
    Imij(imij::Error),
    /// Underlying `imij-set` archive error.
    Set(imij_set::SetError),
    /// Invalid schema definition or incompatible append schema.
    InvalidSchema(String),
    /// Invalid caller input (mismatched row counts, invalid config, etc.).
    InvalidInput(String),
    /// Malformed manifest, chunk metadata, or wire payload.
    Corrupt(String),
    /// Unsupported profile version, chunk encoding, or feature.
    Unsupported(String),
    /// Configured security/resource limit exceeded (`SecurityProfile` / `TableLimits`).
    TooLarge(String),
    /// Cooperative cancellation requested via [`how_far::Stop`] or [`how_far::Pulse`].
    Cancelled,
    /// Named column does not exist in schema or projected batch.
    ColumnNotFound(String),
    /// Requested view/accessor does not match the column's logical type.
    TypeMismatch(String),
}

impl fmt::Display for TableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Imij(e) => write!(f, "imij error: {e}"),
            Self::Set(e) => write!(f, "imij-set error: {e}"),
            Self::InvalidSchema(m) => write!(f, "invalid table schema: {m}"),
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::Corrupt(m) => write!(f, "corrupt table data: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported table feature: {m}"),
            Self::TooLarge(m) => write!(f, "table resource limit exceeded: {m}"),
            Self::Cancelled => f.write_str("table operation cancelled"),
            Self::ColumnNotFound(c) => write!(f, "column not found: {c}"),
            Self::TypeMismatch(m) => write!(f, "column type mismatch: {m}"),
        }
    }
}

impl std::error::Error for TableError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Imij(e) => Some(e),
            Self::Set(e) => Some(e),
            _ => None,
        }
    }
}

impl how_far::AsStopReason for TableError {
    fn as_stop_reason(&self) -> Option<how_far::StopReason> {
        matches!(self, Self::Cancelled).then_some(how_far::StopReason::Cancelled)
    }
}

/// Result alias with [`whereat::At`] source trace.
pub type TableResult<T> = Result<T, At<TableError>>;

pub(crate) fn from_imij(err: imij::Error) -> TableError {
    match err {
        imij::Error::Cancelled => TableError::Cancelled,
        imij::Error::TooLarge => TableError::TooLarge("imij resource limit exceeded".into()),
        imij::Error::Unsupported(s) => TableError::Unsupported(s.into()),
        imij::Error::Corrupt(s) => TableError::Corrupt(s.into()),
        imij::Error::InvalidInput(s) => TableError::InvalidInput(s.into()),
        other => TableError::Imij(other),
    }
}

pub(crate) fn from_set(err: At<imij_set::SetError>) -> At<TableError> {
    let (inner, _trace) = err.decompose();
    match inner {
        imij_set::SetError::Cancelled => whereat::at!(TableError::Cancelled),
        other => whereat::at!(TableError::Set(other)),
    }
}

pub(crate) fn check_stop(stop: &dyn how_far::Stop) -> TableResult<()> {
    stop.check()
        .map_err(|_| whereat::at!(TableError::Cancelled))
}

pub(crate) fn check_pulse(pulse: &dyn how_far::Pulse) -> TableResult<()> {
    pulse
        .check()
        .map_err(|_| whereat::at!(TableError::Cancelled))
}
