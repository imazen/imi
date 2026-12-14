//! The unit records of a `DATA` payload (SPEC 2.7): one grammar, one walker
//! and one set of messages for every route (the slice parsers, the reader,
//! the lossy row driver and the region reader).
//!
//! After a payload head come its unit records, back to back, filling the
//! rest of the payload exactly: each `id varint, len varint, payload`. Main
//! records have odd ids (the kinds below); each may be preceded by its side
//! record (`registry::side_of`, even, ignorable, at most one). A payload
//! always ends with a main record; unit ids follow this positional rule,
//! not the increasing-id rule of ordinary record lists. The
//! head's geometry says which main records come, in which order
//! ([`UnitMap`]). Ids are read under the file's header version: a version 2
//! file's ids translate through the registry (SPEC Appendix V3).
//!
//! The unit table hint (head record 10, ignorable) lists, per main record,
//! the bytes of its span: its side record, if any, and itself. Readers that
//! walk the records check every span against its entry as they walk; the
//! region reader, which finds records through it, feeds every span's record
//! heads through the same [`Walk`] when it opens the file. So every route
//! reaches the same records or fails (`Corrupt`).
//!
//! A head naming more units than the bytes after it is `stripe count
//! exceeds data` before anything is allocated: every unit takes at least
//! one byte.

#[cfg(any(feature = "encode", test))]
use alloc::vec::Vec;

use crate::{ByteReader, Error};

/// Main record kinds (SPEC 2.7).
#[cfg(feature = "encode")]
pub(crate) const R_DC: u64 = crate::registry::UNIT_DC;
#[cfg(feature = "encode")]
pub(crate) const R_ALPHA: u64 = crate::registry::UNIT_ALPHA;
#[cfg(feature = "encode")]
pub(crate) const R_AC: u64 = crate::registry::UNIT_AC;
#[cfg(feature = "encode")]
pub(crate) const R_EXACT: u64 = crate::registry::UNIT_EXACT;
#[cfg(feature = "encode")]
pub(crate) const R_STRIPE: u64 = crate::registry::UNIT_STRIPE;
/// Head record id of the unit table hint (both heads; even, ignorable).
pub(crate) const H_UNIT_TABLE: u64 = crate::registry::HEAD_UNIT_TABLE;
/// Head record id of the unit table reservation (both heads; even,
/// ignorable).
pub(crate) const H_UNIT_RESERVE: u64 = crate::registry::HEAD_UNIT_RESERVE;
/// Head record id of unit record ordinals (both heads; odd, critical).
pub(crate) const H_UNIT_ORDINALS: u64 = crate::registry::HEAD_UNIT_ORDINALS;
#[cfg(feature = "encode")]
pub(crate) const RESERVE_TAIL: u8 = 1;
/// Tag of the trailing unit index chunk (ancillary, public, unsafe to copy).
pub(crate) const UIDX: [u8; 4] = *b"uIDX";

/// Appends a record: `id varint, len varint, payload` (SPEC 1).
#[cfg(any(feature = "encode", test))]
pub(crate) fn put_record(out: &mut Vec<u8>, id: u64, payload: &[u8]) {
    crate::put_varint(out, id);
    crate::put_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Walks a head's record list (SPEC 1): records in strictly increasing
/// id order that fill `list` exactly, each passed to `each` (which decides
/// what an id means in its list).
pub(crate) fn head_records<'a>(
    list: &'a [u8],
    mut each: impl FnMut(u64, &'a [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    head_records_at(list, |id, rec, _| each(id, rec))
}

/// [`head_records`], also passing where each record's payload starts in
/// `list` (a writer fills a reservation in place).
pub(crate) fn head_records_at<'a>(
    list: &'a [u8],
    mut each: impl FnMut(u64, &'a [u8], usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut r = ByteReader::new(list);
    let mut last = None;
    while r.remaining() != 0 {
        let id = r.varint()?;
        let n = r.varint()?;
        if n > r.remaining() as u64 {
            return Err(Error::Corrupt("head record past its list"));
        }
        let at = r.pos;
        let rec = r.bytes(n as usize)?;
        if last.is_some_and(|l| id <= l) {
            return Err(Error::Corrupt("head records out of order"));
        }
        last = Some(id);
        each(id, rec, at)?;
    }
    Ok(())
}

/// Whole bytes of a chunk of `payload` bytes: tag, length field, payload.
#[cfg(any(feature = "std", test))]
pub(crate) fn chunk_len_of(payload: u64) -> u64 {
    4 + crate::varint_len(payload + 1) as u64 + payload
}

#[cfg(all(test, feature = "encode"))]
mod head_record_tests {
    use super::*;
    use alloc::vec;

    fn rec(id: u64, payload: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        put_record(&mut b, id, payload);
        b
    }

    #[test]
    fn head_records_increase_and_fill_their_list() {
        let mut list = rec(2, b"ab");
        list.extend(rec(19, b""));
        let mut seen = Vec::new();
        head_records(&list, |id, r| {
            seen.push((id, r.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(2, b"ab".to_vec()), (19, vec![])]);
        let mut back = rec(19, b"");
        back.extend(rec(2, b"ab"));
        assert_eq!(
            head_records(&back, |_, _| Ok(())),
            Err(Error::Corrupt("head records out of order"))
        );
        let mut twice = rec(2, b"");
        twice.extend(rec(2, b""));
        assert_eq!(
            head_records(&twice, |_, _| Ok(())),
            Err(Error::Corrupt("head records out of order"))
        );
        assert_eq!(
            head_records(&list[..list.len() - 1], |_, _| Ok(())),
            Err(Error::Corrupt("truncated"))
        );
        let mut over = vec![2, 5];
        over.extend_from_slice(b"ab");
        assert_eq!(
            head_records(&over, |_, _| Ok(())),
            Err(Error::Corrupt("head record past its list"))
        );
    }
}
