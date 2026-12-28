//! Bounded-memory archives of byte-identical standalone images and tiny blobs.
//!
//! See the crate README and FORMAT.md for the append and recovery contract.
//! Numeric keys increase within each append batch. Latest generation wins.
//!
//! ```
//! use imij::planes::SliceReader;
//! use imij_set::{Reader, Summary, Writer};
//!
//! let payload = b"archive entry";
//! let mut writer = Writer::new(Vec::new());
//! writer.insert(7, payload.len() as u64, 0, Summary::default(), &mut &payload[..])?;
//! let (bytes, _) = writer.finish()?;
//! let mut reader = Reader::open(SliceReader::new(&bytes))?;
//! let entry = reader.get(7)?.unwrap();
//! assert_eq!(reader.read_entry_bounded(&entry, 64)?, payload);
//! # Ok::<(), imij_set::At<imij_set::SetError>>(())
//! ```
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

whereat::define_at_crate_info!(path = "imij-set/");

mod commit;
mod fields;
mod file_io;
mod metadata;
mod policy;
pub mod pyramid;
mod reader;
mod sequence;
mod v2_rewrite;
mod wire;
mod writer;
pub use commit::{CommitMetadata, CommitSignature, CommitSigner, CommitVerifier};
pub use fields::{BlobMetadata, BlobRef, IndexedImageDigests, Score};
pub use file_io::FileSource;
use how_far::ProgressExt;
pub use how_far::{NoPulse, Pulse, Stop, Unstoppable};
pub use imij::{Digest, HashAlgorithm, HashProvider};
pub use metadata::{EntryMetadata, Value};
pub use policy::{AccessDecision, EvaluationPurpose, EvaluationRun, HeldOutAccess, ScopeAccess};
pub use pyramid::{
    CATALOG_KEY, CATALOG_MAGIC, PyramidCatalog, PyramidLevel, TileOrder, morton_decode_2d,
    morton_encode_2d,
};
pub use reader::{
    CicpListing, DimensionListing, EntrySource, FacetChange, FilenameListing, KeyChange, Limits,
    Listing, OpenOptions, Reader,
};
pub use sequence::{SequenceIndex, SequenceIndexRef, SequenceLocation};
pub use v2_rewrite::{rewrite_v2_to_v3, rewrite_v2_to_v3_with_stop};
pub use whereat::At;
pub use wire::{Entry, Snapshot, Summary};
pub use writer::{IndexPlacement, Writer};

/// Error type for traced, cooperatively cancellable `imij-set` operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum SetError {
    /// Underlying I/O or container error.
    Io(std::io::Error),
    /// Cooperative cancellation requested via [`how_far::Stop`] or [`how_far::Pulse`].
    Cancelled,
}

impl std::fmt::Display for SetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Cancelled => f.write_str("imij-set operation cancelled"),
        }
    }
}

impl std::error::Error for SetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Cancelled => None,
        }
    }
}

impl From<std::io::Error> for SetError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl how_far::AsStopReason for SetError {
    fn as_stop_reason(&self) -> Option<how_far::StopReason> {
        matches!(self, Self::Cancelled).then_some(how_far::StopReason::Cancelled)
    }
}

/// Result alias carrying a `whereat` location trace.
pub type SetResult<T> = Result<T, At<SetError>>;

#[track_caller]
fn trace_io<T>(operation: impl FnOnce() -> std::io::Result<T>) -> SetResult<T> {
    match operation() {
        Ok(value) => Ok(value),
        Err(error) => Err(whereat::at!(SetError::Io(error))),
    }
}

impl SetError {
    /// Adapt a traced error for an I/O callback while retaining the trace.
    pub fn into_io(error: At<Self>) -> std::io::Error {
        std::io::Error::new(error.error().kind(), error)
    }

    /// The underlying I/O kind, or `Interrupted` for cancellation.
    pub fn kind(&self) -> std::io::ErrorKind {
        match self {
            Self::Io(error) => error.kind(),
            Self::Cancelled => std::io::ErrorKind::Interrupted,
        }
    }
}

pub(crate) fn check_stop(stop: &dyn Stop) -> SetResult<()> {
    stop.check().map_err(|_| whereat::at!(SetError::Cancelled))
}

pub(crate) fn check_pulse(pulse: &dyn Pulse) -> SetResult<()> {
    pulse.check().map_err(|_| whereat::at!(SetError::Cancelled))
}

/// Cooperatively cancellable, `whereat`-traced variant of [`compact`].
///
/// Checks `pulse` on every entry and every 64 KiB copied chunk (`<= 20 ms`
/// cancellation latency) and steps progress once per entry.
pub fn compact_with_pulse<S: imij::planes::ReadAt, W: std::io::Write>(
    reader: &mut Reader<S>,
    sink: W,
    pulse: &dyn Pulse,
) -> SetResult<(W, Snapshot)> {
    check_pulse(pulse)?;
    let mut algorithm: Option<HashAlgorithm> = None;
    let mut mixed = false;
    let mut listing = reader.listing()?;
    while let Some(entry) = listing.next(reader)? {
        check_pulse(pulse)?;
        let next = entry.checksum().algorithm();
        mixed |= algorithm.is_some_and(|prior| prior != next);
        algorithm.get_or_insert(next);
    }
    if mixed {
        let mut required: Option<HashAlgorithm> = None;
        let mut listing = reader.listing()?;
        while let Some(entry) = listing.next(reader)? {
            check_pulse(pulse)?;
            let sequence = SequenceIndexRef::from_metadata(entry.metadata())?;
            let algorithms = sequence.into_iter().flat_map(|reference| {
                [
                    Ok(entry.checksum().algorithm()),
                    Ok(reference.checksum().algorithm()),
                ]
            });
            for next in algorithms.chain(entry.fields().binding_algorithms()) {
                let next = next?;
                if required.is_some_and(|prior| prior != next) {
                    return Err(whereat::at!(SetError::Io(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        "bindings need different digest algorithms; use upgrade_container to retain generations",
                    ))));
                }
                required = Some(next);
            }
        }
        // When no binding dictates the algorithm, preserve the newest generation's
        // algorithm instead of silently downgrading cryptographic archives to XXH3-128.
        algorithm = Some(required.unwrap_or_else(|| reader.snapshot().algorithm()));
    }
    let mut writer = Writer::new(sink)
        .with_hash_algorithm(algorithm.unwrap_or_else(|| reader.snapshot().algorithm()))?;
    if let Some(provider) = reader.shared_hash_provider() {
        writer = writer.with_hash_provider(provider)?;
    }
    let mut listing = reader.listing()?;
    while let Some(entry) = listing.next(reader)? {
        pulse
            .step(1)
            .map_err(|_| whereat::at!(SetError::Cancelled))?;
        let mut cancelled = false;
        let res = writer.insert_stream_with_metadata(
            entry.key(),
            entry.head_size(),
            entry.summary(),
            entry.metadata(),
            |out| match reader.copy_to_with_pulse(&entry, out, pulse) {
                Ok(()) => Ok(()),
                Err(at_err) => {
                    if matches!(at_err.error(), SetError::Cancelled) {
                        cancelled = true;
                        Err(std::io::Error::new(
                            std::io::ErrorKind::Interrupted,
                            "cancelled",
                        ))
                    } else {
                        match at_err.decompose().0 {
                            SetError::Io(io_err) => Err(io_err),
                            SetError::Cancelled => {
                                cancelled = true;
                                Err(std::io::Error::new(
                                    std::io::ErrorKind::Interrupted,
                                    "cancelled",
                                ))
                            }
                        }
                    }
                }
            },
        );
        if cancelled {
            return Err(whereat::at!(SetError::Cancelled));
        }
        res?;
    }
    check_pulse(pulse)?;
    writer.finish()
}

/// Cooperatively cancellable, `whereat`-traced variant of [`compact`] taking a [`Stop`] token.
pub fn compact_with_stop<S: imij::planes::ReadAt, W: std::io::Write>(
    reader: &mut Reader<S>,
    sink: W,
    stop: &dyn Stop,
) -> SetResult<(W, Snapshot)> {
    let pulse = how_far::WithStop::borrowed(&how_far::NoPulse, stop);
    compact_with_pulse(reader, sink, &pulse)
}

/// Merge committed segments into a new archive, removing superseded keys and tombstones.
/// Copies encoded bytes and checks every retained entry; never decodes or re-encodes an image.
/// Preserves a common source digest algorithm. Mixed-algorithm sources select
/// the algorithm required by retained sequence-index or attachment bindings, or
/// the newest generation's algorithm when no binding requires one. Conflicting
/// binding algorithms are refused before writing; [`upgrade_container`] preserves
/// their separate generations.
/// This preflights index metadata; blob bytes are read only once.
pub fn compact<S: imij::planes::ReadAt, W: std::io::Write>(
    reader: &mut Reader<S>,
    sink: W,
) -> SetResult<(W, Snapshot)> {
    compact_with_pulse(reader, sink, &NoPulse)
}

/// Rewrite every committed `IMIJSET\x03` generation using the current index
/// page and footer encodings.
///
/// Rebuilds index pages and footers while retaining keys, tombstones, summaries,
/// metadata, unsigned commit metadata (dropping stale detached signatures),
/// append generations and each generation's digest algorithm. All blobs,
/// including superseded entries, are copied and their original digests checked.
/// Preserving digest identities keeps embedded sequence-index bindings valid.
///
/// To migrate retired `IMIJSET\x02` archives to `IMIJSET\x03`, use
/// [`rewrite_v2_to_v3`] (or `imij-set upgrade-v2`).
///
/// This is a **container-only** rewrite: contained IMI files, nested archives,
/// sequence-index blobs and other opaque data retain their exact bytes and format
/// versions. It neither decodes pixels nor changes hash algorithms. Use
/// [`compact`] separately when removing superseded keys is intended.
///
/// The source must remain immutable. The sink must be a separate empty stream at
/// byte zero and only needs [`std::io::Write`]. Blob copying uses a 64 KiB buffer;
/// index memory is bounded by page size/tree depth plus one snapshot per source
/// generation, admitted by [`Limits::max_segments`]. No entire blob or archive
/// is materialized. A buffering source/sink can add its own memory use.
///
/// On error, the sink may contain partial output or earlier completed
/// generations; it is **not** a successful upgrade. Stage to a separate file,
/// check this result, then apply your own fsync/atomic-publication policy.
/// Successful completion flushes the sink but does not fsync it.
///
/// ```no_run
/// use imij::planes::SeekReader;
/// use imij_set::{Reader, upgrade_container};
/// use std::{fs::File, io::BufWriter};
///
/// let source = File::open("source.imijset")?;
/// let mut reader = Reader::open(SeekReader::new(source))?;
/// // create_new protects existing files, including the source, from truncation.
/// let staging = File::create_new("upgraded.imijset.partial")?;
/// let (mut output, snapshot) = upgrade_container(&mut reader, BufWriter::new(staging))?;
/// output.get_mut().sync_all()?;
/// assert_eq!(snapshot.end(), output.get_ref().metadata()?.len());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn upgrade_container<S: imij::planes::ReadAt, W: std::io::Write>(
    reader: &mut Reader<S>,
    sink: W,
) -> SetResult<(W, Snapshot)> {
    reader.upgrade_container_into(sink)
}

#[cfg(test)]
mod stop_trace_tests {
    use super::*;
    use imij::planes::SliceReader;

    struct AlwaysStop;
    impl how_far::Stop for AlwaysStop {
        fn check(&self) -> Result<(), how_far::StopReason> {
            Err(how_far::StopReason::Cancelled)
        }
    }

    #[test]
    fn insert_get_many_and_compact_support_whereat_and_how_far_stop() {
        let mut buf = Vec::new();
        let mut w = Writer::new(&mut buf);
        let payload = vec![0xABu8; 130_000];
        // Pre-cancelled insert stops immediately with SetError::Cancelled.
        let err = w
            .insert_with_stop(
                1,
                payload.len() as u64,
                0,
                Summary::default(),
                &EntryMetadata::default(),
                &mut payload.as_slice(),
                &AlwaysStop,
            )
            .unwrap_err();
        assert!(matches!(err.error(), SetError::Cancelled));

        // Normal insert_with_stop succeeds.
        w.insert_with_stop(
            1,
            payload.len() as u64,
            0,
            Summary::default(),
            &EntryMetadata::default(),
            &mut payload.as_slice(),
            &Unstoppable,
        )
        .unwrap();
        w.insert_with_stop(
            2,
            4,
            0,
            Summary::default(),
            &EntryMetadata::default(),
            &mut b"test".as_slice(),
            &Unstoppable,
        )
        .unwrap();
        let _snap = w.finish().unwrap();

        let mut reader = Reader::open(SliceReader::new(&buf)).unwrap();
        let err = reader.get_many_with_stop(&[1, 2], &AlwaysStop).unwrap_err();
        assert!(matches!(err.error(), SetError::Cancelled));
        let found = reader
            .get_many_with_stop(&[2, 1, 99], &Unstoppable)
            .unwrap();
        assert!(found[0].is_some());
        assert!(found[1].is_some());
        assert!(found[2].is_none());

        // Pre-cancelled compact_with_stop stops cleanly.
        let err = compact_with_stop(&mut reader, Vec::new(), &AlwaysStop).unwrap_err();
        assert!(matches!(err.error(), SetError::Cancelled));

        // Normal compact_with_stop produces a valid archive with identical bytes.
        let (compacted, _) = compact_with_stop(&mut reader, Vec::new(), &Unstoppable).unwrap();
        let mut creader = Reader::open(SliceReader::new(&compacted)).unwrap();
        let entry = creader.get(1).unwrap().unwrap();
        let mut out = Vec::new();
        creader
            .copy_to_with_pulse(&entry, &mut out, &how_far::NoPulse)
            .unwrap();
        assert_eq!(out, payload);
    }
}
