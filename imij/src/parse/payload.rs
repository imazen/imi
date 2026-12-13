//! The `DATA` payload's head (SPEC 2, 2.8): the input it is read from
//! and the head grammar the header's coding selects.
//!
//! The lossless, lossy and native head parsers share [`AsyncHeadInput`]
//! grammar. [`ReadyInput`] adapts [`HeadInput`] for in-memory payloads
//! ([`ByteReader`]) and blocking streams ([`crate::read`]). A suspendable
//! input retains the same parser future: no grammar copy or repeated table
//! parsing is needed to find the head's end.

use crate::{ByteReader, Error};

/// The bytes a payload head is read from. A slice [`HeadInput::bytes`]
/// returns borrows the input until its next read.
pub(crate) trait HeadInput {
    fn u8(&mut self) -> Result<u8, Error>;
    fn u16(&mut self) -> Result<u16, Error>;
    fn u32(&mut self) -> Result<u32, Error>;
    fn varint(&mut self) -> Result<u64, Error>;
    fn bytes(&mut self, n: usize) -> Result<&[u8], Error>;
    /// The position for the codestream trace (lab).
    #[cfg(all(feature = "lab", feature = "std"))]
    fn mark(&self) -> crate::trace::Mark;
    fn var_usize(&mut self) -> Result<usize, Error> {
        usize::try_from(self.varint()?).map_err(|_| Error::TooLarge)
    }
}

/// Drive a parser or row driver instantiated with always-ready adapters. This does not block on
/// `Pending` or restart the parser; such a result is an internal adapter bug.
#[cfg(feature = "std")]
pub(crate) fn ready<T>(future: impl core::future::Future<Output = T>) -> T {
    use core::task::{Context, Poll, Waker};
    match core::pin::pin!(future)
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("synchronous codec adapter suspended"),
    }
}

impl HeadInput for ByteReader<'_> {
    #[inline]
    fn u8(&mut self) -> Result<u8, Error> {
        ByteReader::u8(self)
    }
    #[inline]
    fn u16(&mut self) -> Result<u16, Error> {
        ByteReader::u16(self)
    }
    #[inline]
    fn u32(&mut self) -> Result<u32, Error> {
        ByteReader::u32(self)
    }
    #[inline]
    fn varint(&mut self) -> Result<u64, Error> {
        ByteReader::varint(self)
    }
    #[inline]
    fn bytes(&mut self, n: usize) -> Result<&[u8], Error> {
        ByteReader::bytes(self, n)
    }
    #[cfg(all(feature = "lab", feature = "std"))]
    #[inline]
    fn mark(&self) -> crate::trace::Mark {
        ByteReader::mark(self)
    }
}
