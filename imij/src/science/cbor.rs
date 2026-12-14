//! Borrowed events and deterministic RFC 8949 §4.2.1 writer for CBOR with
//! text-keyed maps.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::{ByteReader, Error};

/// Per-reader limits for an expanded CBOR body.
#[derive(Clone, Copy, Debug)]
pub struct CborLimits {
    pub max_bytes: usize,
    pub max_depth: usize,
    pub max_items: usize,
    pub max_string_bytes: usize,
}

impl Default for CborLimits {
    fn default() -> Self {
        Self {
            max_bytes: crate::parse::chunks::MAX_PACKED_METADATA,
            max_depth: 32,
            max_items: 1_000_000,
            max_string_bytes: crate::parse::chunks::MAX_PACKED_METADATA,
        }
    }
}

impl CborLimits {
    /// Unbounded limits (trusted inputs only; address-space bounded).
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_bytes: usize::MAX,
            max_depth: usize::MAX,
            max_items: usize::MAX,
            max_string_bytes: usize::MAX,
        }
    }
}

/// Compare two UTF-8 CBOR map keys in RFC 8949 §4.2.1 canonical encoded byte
/// order (length-first, then raw UTF-8 bytes).
#[must_use]
pub fn cmp_cbor_key(a: &str, b: &str) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.as_bytes().cmp(b.as_bytes()))
}

/// One item or container boundary. Floats carry exact IEEE bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CborEvent<'a> {
    Unsigned(u64),
    /// Represents the integer `-1 - n`, including values below i64::MIN.
    Negative(u64),
    Bytes(&'a [u8]),
    Text(&'a str),
    Key(&'a str),
    Array(usize),
    Map(usize),
    End,
    Bool(bool),
    Null,
    Float16(u16),
    Float32(u32),
    Float64(u64),
}

struct Frame<'a> {
    remaining: usize,
    previous_key: Option<&'a [u8]>,
    map: bool,
}

/// Reads exactly one deterministic CBOR value. End events close containers.
/// Map keys are unique text strings in encoded byte order. Tags and other
/// simple values belong to application-specific readers.
pub struct CborReader<'a> {
    bytes: &'a [u8],
    input: ByteReader<'a>,
    stack: Vec<Frame<'a>>,
    limits: CborLimits,
    remaining_items: usize,
    started: bool,
    failed: bool,
}

impl<'a> CborReader<'a> {
    pub fn new(data: &'a [u8], limits: CborLimits) -> Result<Self, Error> {
        if data.len() > limits.max_bytes {
            return Err(Error::TooLarge);
        }
        Ok(Self {
            bytes: data,
            input: ByteReader::new(data),
            stack: Vec::new(),
            limits,
            remaining_items: limits.max_items,
            started: false,
            failed: false,
        })
    }

    /// Read one event. The caller can stop or check cancellation between
    /// events. Consume through `None` to validate the complete body.
    pub fn next_event(&mut self) -> Result<Option<CborEvent<'a>>, Error> {
        if self.failed {
            return Err(Error::Corrupt("failed CBOR reader"));
        }
        let result = self.next_inner();
        self.failed = result.is_err();
        result
    }

    fn next_inner(&mut self) -> Result<Option<CborEvent<'a>>, Error> {
        let mut key = false;
        if let Some(frame) = self.stack.last_mut() {
            if frame.remaining == 0 {
                self.stack.pop();
                return Ok(Some(CborEvent::End));
            }
            key = frame.map && frame.remaining % 2 == 0;
            frame.remaining -= 1;
        } else if self.started {
            return if self.input.remaining() == 0 {
                Ok(None)
            } else {
                Err(Error::Corrupt("trailing CBOR data"))
            };
        }
        self.started = true;
        self.remaining_items = self.remaining_items.checked_sub(1).ok_or(Error::TooLarge)?;
        let start = self.input.pos;
        let header = self.input.u8()?;
        let (major, extra) = (header >> 5, header & 31);
        if key && major != 3 {
            return Err(Error::Unsupported("CBOR map key is not text"));
        }
        let value = match major {
            0 => CborEvent::Unsigned(self.argument(extra)?),
            1 => CborEvent::Negative(self.argument(extra)?),
            2 | 3 => {
                let n = usize::try_from(self.argument(extra)?).map_err(|_| Error::TooLarge)?;
                if n > self.limits.max_string_bytes {
                    return Err(Error::TooLarge);
                }
                let bytes = self.input.bytes(n)?;
                if major == 2 {
                    CborEvent::Bytes(bytes)
                } else {
                    let text = core::str::from_utf8(bytes)
                        .map_err(|_| Error::Corrupt("CBOR text UTF-8"))?;
                    if key {
                        let encoded = &self.bytes[start..self.input.pos];
                        let frame = self.stack.last_mut().unwrap();
                        if frame
                            .previous_key
                            .is_some_and(|previous| previous >= encoded)
                        {
                            return Err(Error::Corrupt("CBOR map key order or duplicate"));
                        }
                        frame.previous_key = Some(encoded);
                        CborEvent::Key(text)
                    } else {
                        CborEvent::Text(text)
                    }
                }
            }
            4 | 5 => {
                let n = usize::try_from(self.argument(extra)?).map_err(|_| Error::TooLarge)?;
                let map = major == 5;
                let remaining = n
                    .checked_mul(if map { 2 } else { 1 })
                    .ok_or(Error::TooLarge)?;
                if self.stack.len() >= self.limits.max_depth || remaining > self.remaining_items {
                    return Err(Error::TooLarge);
                }
                if remaining > self.input.remaining() {
                    return Err(Error::Corrupt("truncated CBOR container"));
                }
                self.stack.try_reserve(1).map_err(|_| Error::TooLarge)?;
                self.stack.push(Frame {
                    remaining,
                    previous_key: None,
                    map,
                });
                if map {
                    CborEvent::Map(n)
                } else {
                    CborEvent::Array(n)
                }
            }
            7 => self.simple(extra)?,
            _ => return Err(Error::Unsupported("CBOR tag")),
        };
        Ok(Some(value))
    }

    fn argument(&mut self, extra: u8) -> Result<u64, Error> {
        let (value, minimum) = match extra {
            0..=23 => return Ok(u64::from(extra)),
            24 => (u64::from(self.input.u8()?), 24),
            25 => (
                u64::from(u16::from_be_bytes(self.input.bytes(2)?.try_into().unwrap())),
                256,
            ),
            26 => (
                u64::from(u32::from_be_bytes(self.input.bytes(4)?.try_into().unwrap())),
                65536,
            ),
            27 => (
                u64::from_be_bytes(self.input.bytes(8)?.try_into().unwrap()),
                1 << 32,
            ),
            _ => return Err(Error::Corrupt("indefinite or reserved CBOR argument")),
        };
        if value < minimum {
            return Err(Error::Corrupt("nonminimal CBOR argument"));
        }
        Ok(value)
    }

    fn simple(&mut self, extra: u8) -> Result<CborEvent<'a>, Error> {
        let nonminimal = Error::Corrupt("nonminimal CBOR float");
        Ok(match extra {
            20 | 21 => CborEvent::Bool(extra == 21),
            22 => CborEvent::Null,
            25 => {
                let bits = u16::from_be_bytes(self.input.bytes(2)?.try_into().unwrap());
                if bits != 0x7e00 && f32::from_bits(crate::mapping::f16_to_f32_bits(bits)).is_nan()
                {
                    return Err(nonminimal);
                }
                CborEvent::Float16(bits)
            }
            26 => {
                let bits = u32::from_be_bytes(self.input.bytes(4)?.try_into().unwrap());
                if f32::from_bits(bits).is_nan()
                    || crate::mapping::f32_to_f16_bits_exact(bits).is_some()
                {
                    return Err(nonminimal);
                }
                CborEvent::Float32(bits)
            }
            27 => {
                let bits = u64::from_be_bytes(self.input.bytes(8)?.try_into().unwrap());
                let value = f64::from_bits(bits);
                if value.is_nan() || ((value as f32) as f64).to_bits() == bits {
                    return Err(nonminimal);
                }
                CborEvent::Float64(bits)
            }
            _ => return Err(Error::Unsupported("CBOR simple value")),
        })
    }
}

/// Canonical RFC 8949 §4.2.1 deterministic CBOR writer (`no_std + alloc`).
///
/// Emits shortest-width integers, shortest-width IEEE floats (canonical `0x7e00`
/// half-float NaN), definite-length arrays/maps, and length-first sorted unique
/// UTF-8 map keys so every output is accepted by [`CborReader`].
#[derive(Clone, Debug, Default)]
pub struct CborWriter {
    buf: Vec<u8>,
}

impl CborWriter {
    /// Create an empty deterministic CBOR writer.
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Create an empty writer with preallocated byte capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Borrow the encoded bytes written so far.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Consume the writer and return the encoded CBOR byte buffer.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Current encoded byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether no bytes have been written yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Clear the internal buffer while retaining capacity.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Append pre-encoded canonical CBOR bytes verbatim.
    pub fn write_raw(&mut self, preencoded: &[u8]) {
        self.buf.extend_from_slice(preencoded);
    }

    fn write_head(&mut self, major: u8, arg: u64) {
        let m = major << 5;
        if arg <= 23 {
            self.buf.push(m | (arg as u8));
        } else if arg <= u64::from(u8::MAX) {
            self.buf.push(m | 24);
            self.buf.push(arg as u8);
        } else if arg <= u64::from(u16::MAX) {
            self.buf.push(m | 25);
            self.buf.extend_from_slice(&(arg as u16).to_be_bytes());
        } else if arg <= u64::from(u32::MAX) {
            self.buf.push(m | 26);
            self.buf.extend_from_slice(&(arg as u32).to_be_bytes());
        } else {
            self.buf.push(m | 27);
            self.buf.extend_from_slice(&arg.to_be_bytes());
        }
    }

    /// Write a canonical unsigned integer (major type 0).
    pub fn write_unsigned(&mut self, v: u64) {
        self.write_head(0, v);
    }

    /// Write a canonical negative integer `-1 - n` (major type 1).
    pub fn write_negative(&mut self, n: u64) {
        self.write_head(1, n);
    }

    /// Write a canonical signed 64-bit integer.
    pub fn write_i64(&mut self, v: i64) {
        if v >= 0 {
            self.write_unsigned(v as u64);
        } else {
            // Exact for all negative i64 including i64::MIN (-1 - i64::MIN = i64::MAX).
            let n = (-1i128 - i128::from(v)) as u64;
            self.write_negative(n);
        }
    }

    /// Write a canonical byte string (major type 2).
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_head(2, bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    /// Write a canonical UTF-8 text string (major type 3).
    pub fn write_text(&mut self, text: &str) {
        self.write_head(3, text.len() as u64);
        self.buf.extend_from_slice(text.as_bytes());
    }

    /// Write a definite-length array header (major type 4).
    pub fn write_array_header(&mut self, len: usize) {
        self.write_head(4, len as u64);
    }

    /// Write a definite-length map header (major type 5).
    ///
    /// Callers using this low-level method directly MUST emit `len` key/value
    /// pairs with unique UTF-8 keys ordered by [`cmp_cbor_key`]. Prefer
    /// [`Self::write_map`] or [`CborMapBuilder`] for automatic canonical sorting.
    pub fn write_map_header(&mut self, len: usize) {
        self.write_head(5, len as u64);
    }

    /// Write a CBOR boolean (`false` = `0xf4`, `true` = `0xf5`).
    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(if v { 0xf5 } else { 0xf4 });
    }

    /// Write a CBOR `null` (`0xf6`).
    pub fn write_null(&mut self) {
        self.buf.push(0xf6);
    }

    /// Write a canonical IEEE 754 binary16 float (any NaN canonicalizes to `0x7e00`).
    pub fn write_f16_bits(&mut self, bits: u16) {
        let canonical = if f32::from_bits(crate::mapping::f16_to_f32_bits(bits)).is_nan() {
            0x7e00u16
        } else {
            bits
        };
        self.buf.push(0xf9);
        self.buf.extend_from_slice(&canonical.to_be_bytes());
    }

    /// Write a canonical shortest-width float from `f32` (binary16 if exact, else binary32).
    pub fn write_f32(&mut self, v: f32) {
        if v.is_nan() {
            self.buf.extend_from_slice(&[0xf9, 0x7e, 0x00]);
            return;
        }
        let bits = v.to_bits();
        if let Some(h) = crate::mapping::f32_to_f16_bits_exact(bits) {
            self.buf.push(0xf9);
            self.buf.extend_from_slice(&h.to_be_bytes());
        } else {
            self.buf.push(0xfa);
            self.buf.extend_from_slice(&bits.to_be_bytes());
        }
    }

    /// Write a canonical shortest-width float from `f64` (binary16 / binary32 if exact, else binary64).
    pub fn write_f64(&mut self, v: f64) {
        if v.is_nan() {
            self.buf.extend_from_slice(&[0xf9, 0x7e, 0x00]);
            return;
        }
        let bits = v.to_bits();
        let as_f32 = v as f32;
        if f64::from(as_f32).to_bits() == bits {
            self.write_f32(as_f32);
        } else {
            self.buf.push(0xfb);
            self.buf.extend_from_slice(&bits.to_be_bytes());
        }
    }

    /// Sort `(key, encoded_value)` entries into canonical RFC 8949 §4.2.1 order,
    /// reject duplicate keys, and write the complete deterministic map.
    pub fn write_map<K: AsRef<str>>(&mut self, entries: &mut [(K, Vec<u8>)]) -> Result<(), Error> {
        entries.sort_by(|(a, _), (b, _)| cmp_cbor_key(a.as_ref(), b.as_ref()));
        for pair in entries.windows(2) {
            if pair[0].0.as_ref() == pair[1].0.as_ref() {
                return Err(Error::InvalidInput("duplicate CBOR map key"));
            }
        }
        self.write_map_header(entries.len());
        for (key, value) in entries.iter() {
            self.write_text(key.as_ref());
            self.buf.extend_from_slice(value);
        }
        Ok(())
    }
}

/// Ergonomic builder for canonical RFC 8949 §4.2.1 CBOR maps.
///
/// Keys may be inserted in any order; [`Self::finish`] sorts them in
/// length-first canonical byte order and rejects duplicates.
#[derive(Clone, Debug, Default)]
pub struct CborMapBuilder<'a> {
    entries: Vec<(Cow<'a, str>, Vec<u8>)>,
}

impl<'a> CborMapBuilder<'a> {
    /// Create an empty map builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Create an empty map builder with preallocated entry capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    /// Insert a key and encode its value with a fresh [`CborWriter`].
    pub fn insert(&mut self, key: impl Into<Cow<'a, str>>, encode: impl FnOnce(&mut CborWriter)) {
        let mut w = CborWriter::new();
        encode(&mut w);
        self.entries.push((key.into(), w.into_bytes()));
    }

    /// Insert a key with pre-encoded canonical CBOR value bytes.
    pub fn insert_raw(&mut self, key: impl Into<Cow<'a, str>>, raw_value: Vec<u8>) {
        self.entries.push((key.into(), raw_value));
    }

    /// Number of entries currently buffered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entries have been added yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Write the canonically sorted map into `out`, rejecting duplicate keys.
    pub fn finish(mut self, out: &mut CborWriter) -> Result<(), Error> {
        out.write_map(&mut self.entries)
    }

    /// Encode this map into a standalone canonical CBOR byte vector.
    pub fn into_bytes(self) -> Result<Vec<u8>, Error> {
        let mut w = CborWriter::new();
        self.finish(&mut w)?;
        Ok(w.into_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn read_all(bytes: &[u8]) -> Vec<CborEvent<'_>> {
        let mut r = CborReader::new(bytes, CborLimits::unbounded()).unwrap();
        let mut events = Vec::new();
        while let Some(ev) = r.next_event().unwrap() {
            events.push(ev);
        }
        events
    }

    #[test]
    fn cbor_writer_canonical_ints_floats_and_length_first_map_order() {
        let mut w = CborWriter::new();
        w.write_array_header(21);
        for v in [
            0u64,
            23,
            24,
            255,
            256,
            65535,
            65536,
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
            u64::MAX,
        ] {
            w.write_unsigned(v);
        }
        for v in [-1i64, -24, -25, -256, -257, i64::MIN] {
            w.write_i64(v);
        }
        w.write_f64(0.0);
        w.write_f64(-0.0);
        w.write_f64(f64::NAN);
        w.write_f32(1.5f32);
        w.write_f64(core::f64::consts::PI);

        let bytes = w.into_bytes();
        let events = read_all(&bytes);
        assert_eq!(events[0], CborEvent::Array(21));
        assert_eq!(events[1], CborEvent::Unsigned(0));
        assert_eq!(events[10], CborEvent::Unsigned(u64::MAX));
        assert_eq!(events[11], CborEvent::Negative(0));
        assert_eq!(events[16], CborEvent::Negative(i64::MAX as u64));
        assert_eq!(events[17], CborEvent::Float16(0x0000));
        assert_eq!(events[18], CborEvent::Float16(0x8000));
        assert_eq!(events[19], CborEvent::Float16(0x7e00));
        assert_eq!(events[20], CborEvent::Float16(0x3e00));
        assert_eq!(
            events[21],
            CborEvent::Float64(core::f64::consts::PI.to_bits())
        );
        assert_eq!(events[22], CborEvent::End);

        // RFC 8949 §4.2.1 length-first map ordering: "b" (len 1) < "z" (len 1) < "aa" (len 2).
        let mut map = CborMapBuilder::new();
        map.insert("aa", |w| w.write_unsigned(1));
        map.insert("z", |w| w.write_bool(true));
        map.insert("b", |w| w.write_null());
        map.insert("", |w| w.write_bytes(&[1, 2, 3]));
        let encoded = map.into_bytes().unwrap();
        let events = read_all(&encoded);
        assert_eq!(
            events,
            vec![
                CborEvent::Map(4),
                CborEvent::Key(""),
                CborEvent::Bytes(&[1, 2, 3]),
                CborEvent::Key("b"),
                CborEvent::Null,
                CborEvent::Key("z"),
                CborEvent::Bool(true),
                CborEvent::Key("aa"),
                CborEvent::Unsigned(1),
                CborEvent::End,
            ]
        );

        // Duplicate keys are rejected.
        let mut dup = CborMapBuilder::new();
        dup.insert("dup", |w| w.write_unsigned(1));
        dup.insert("dup", |w| w.write_unsigned(2));
        assert!(matches!(dup.into_bytes(), Err(Error::InvalidInput(_))));
    }
}
