//! Checked offsets into an immutable owned compressed input.
use crate::Error;
use core::ops::Range;

pub(crate) fn span(source: &[u8], bytes: &[u8]) -> Result<Range<usize>, Error> {
    // Optional records may use the canonical empty slice rather than a slice
    // of the input. No bytes are read in that case.
    if bytes.is_empty() {
        return Ok(0..0);
    }
    let start = (bytes.as_ptr() as usize)
        .checked_sub(source.as_ptr() as usize)
        .ok_or(Error::Corrupt("record outside owned input"))?;
    let end = start.checked_add(bytes.len()).ok_or(Error::TooLarge)?;
    if end > source.len() {
        return Err(Error::Corrupt("record outside owned input"));
    }
    Ok(start..end)
}
