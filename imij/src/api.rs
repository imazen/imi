//! Error-tracing boundary for the native image API.

use crate::{At, Error, Header, ImageInfo, Limits, Metadata, v1};
use alloc::vec::Vec;

/// Decode the primary image into tightly packed native samples.
pub fn decode(data: &[u8]) -> Result<(ImageInfo, Vec<u8>), At<Error>> {
    v1::decode(data).map_err(|error| error.traced())
}

/// Decode the primary image under explicit output limits.
pub fn decode_with_limits(data: &[u8], limits: &Limits) -> Result<(ImageInfo, Vec<u8>), At<Error>> {
    v1::decode_with_limits(data, limits).map_err(|error| error.traced())
}

/// Decode into caller-owned native samples with a byte stride.
pub fn decode_into(data: &[u8], out: &mut [u8], stride: usize) -> Result<ImageInfo, At<Error>> {
    v1::decode_into(data, out, stride).map_err(|error| error.traced())
}

/// Decode into caller storage using up to the requested number of workers.
#[cfg(feature = "std")]
pub fn decode_into_threads(
    data: &[u8],
    out: &mut [u8],
    stride: usize,
    threads: usize,
) -> Result<ImageInfo, At<Error>> {
    v1::decode_into_threads(data, out, stride, threads).map_err(|error| error.traced())
}

/// Decode into caller storage using explicit output limits and worker count.
#[cfg(feature = "std")]
pub fn decode_into_threads_with_limits(
    data: &[u8],
    out: &mut [u8],
    stride: usize,
    threads: usize,
    limits: &Limits,
) -> Result<ImageInfo, At<Error>> {
    v1::decode_into_threads_with_limits(data, out, stride, threads, limits)
        .map_err(|error| error.traced())
}

/// Read the header without decoding pixels.
pub fn header(data: &[u8]) -> Result<Header, At<Error>> {
    v1::header(data).map_err(|error| error.traced())
}

/// Locate embedded preview codestreams from a file prefix.
pub fn previews(data: &[u8]) -> Result<Vec<&[u8]>, At<Error>> {
    v1::previews(data).map_err(|error| error.traced())
}

/// Read the primary image declaration and file metadata.
pub fn probe(data: &[u8]) -> Result<(ImageInfo, Metadata), At<Error>> {
    v1::probe(data).map_err(|error| error.traced())
}

/// Decode a sequential source and deliver one tightly packed native row at a
/// time. Rows are provisional until the call succeeds, since later chunks can
/// still fail validation. Use a [`crate::decode_resources::DecodeSession`] for
/// cumulative metadata and working-memory budgets.
#[cfg(feature = "std")]
pub fn decode_reader<R: std::io::Read>(
    mut reader: R,
    limits: &Limits,
    on_row: impl FnMut(&ImageInfo, u32, &[u8]) -> Result<(), Error>,
) -> Result<(ImageInfo, Metadata), At<Error>> {
    let mut failure = None;
    let read = std::io::Read::by_ref(&mut reader);
    let result = crate::read::decode_reader(
        ReaderContext {
            read,
            failure: &mut failure,
        },
        limits,
        on_row,
    );
    result.map_err(|error| {
        let at = error.traced();
        match failure {
            Some(error) => at.at_string(|| alloc::format!("reading the IMI source: {error}")),
            None if at.error() == &Error::Read => at.at_str("delivering decoded rows"),
            None => at,
        }
    })
}

#[cfg(feature = "std")]
struct ReaderContext<'a, R> {
    read: &'a mut R,
    failure: &'a mut Option<std::io::Error>,
}

#[cfg(feature = "std")]
impl<R: std::io::Read> std::io::Read for ReaderContext<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.read.read(buffer).inspect_err(|error| {
            if error.kind() != std::io::ErrorKind::Interrupted {
                *self.failure = Some(std::io::Error::new(error.kind(), error.to_string()));
            }
        })
    }
}
