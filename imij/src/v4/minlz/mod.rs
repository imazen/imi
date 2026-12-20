//! Vendored pure-safe MinLZ v1.1 block codec for V4 fast-LZ groups.
//!
//! Format: MinIO MinLZ v1.1 block format (<https://github.com/minio/minlz>,
//! Apache-2.0). Literal Huffman streams use the PivCo block format (MinIO's
//! `minlz::pivco`, a port of Marcin Zukowski's Apache-2.0 PivCo-Huffman).
//! This module is an independent `#![forbid(unsafe_code)]` Rust implementation
//! that is wire-exact with those formats; portions are translated from MinIO's
//! Apache-2.0 `minlz-rs`. See `LICENSE-APACHE` and `NOTICE` in this directory.
//!
//! Only the block layer is used by IMI; stream framing, CRC and index records
//! are out of scope.

mod classic;
pub(crate) mod encode;
pub(crate) mod pivco;
mod simd_decode;
mod simd_exec;

#[cfg(feature = "encode")]
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

/// Maximum uncompressed MinLZ block size (8 MiB).
pub const MAX_BLOCK_SIZE: usize = 8 << 20;

pub(crate) const MIN_COPY2_OFFSET: usize = 64;
pub(crate) const MIN_COPY3_OFFSET: usize = 65536;

pub(crate) const BLOCK_TYPE_SIMD: u64 = 1;
pub(crate) const MIN_SAVING: usize = 64;
pub(crate) const MAX_CHUNK: usize = crate::v4::minlz::pivco::MAX_BLOCK_SIZE;
pub(crate) const MAX_CHUNKS: usize = 128;
pub(crate) const MAX_LIT_BLOCKS: usize = 1024;
pub(crate) const MAX_LEN: usize = 32;
pub(crate) const SLACK: usize = 64;
pub(crate) const PAD: usize = 64;

pub(crate) const TOK: usize = 0;
pub(crate) const LL: usize = 1;
pub(crate) const OFFC: usize = 2;
pub(crate) const ESC: usize = 3;
pub(crate) const LITS: usize = 4;
pub(crate) const DELTA: usize = 5;

pub(crate) const STORED: usize = 0;
pub(crate) const CURRENT: usize = 1;
pub(crate) const CODE_LENS: usize = 2;
pub(crate) const CLASS_LENS: usize = 3;
pub(crate) const DELTA_LENS: usize = 4;

pub(crate) const CODE_BYTES: [usize; 5] = [68, 17, 88, 128, 128];

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    Corrupt(&'static str),
    TooLarge,
    Unsupported,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(msg) => write!(f, "minlz corrupt: {msg}"),
            Error::TooLarge => write!(f, "minlz block too large"),
            Error::Unsupported => write!(f, "minlz unsupported block type"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Base offset (low 24 bits) and raw bit count (top 8 bits) per offset symbol `0..256`.
pub(crate) static OFF_TAB: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut s = 0usize;
    while s < 256 {
        t[s] = if s == 0 || s > 175 {
            1
        } else if s < 16 {
            s as u32
        } else {
            let (b, m) = ((s + 16) >> 3, (s + 16) & 7);
            ((8 + m as u32) << (b - 3)) | ((b as u32 - 3) << 24)
        };
        s += 1;
    }
    t
};

pub(crate) struct Layout {
    pub(crate) class: [u8; 256],
    pub(crate) inlen: [u8; 256],
    pub(crate) n: usize,
}

pub(crate) static LAYOUTS: [Layout; 6] = [
    new_layout(TOK, 0, 33),
    new_layout(LL, 1, 33),
    new_layout(OFFC, 1, 175),
    new_layout(ESC, 0, 255),
    new_layout(LITS, 0, 255),
    new_layout(DELTA, 0, 255),
];

const fn bits_len(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

const fn class_bounds(last: &[usize], v: usize) -> usize {
    let mut c = 0;
    while last[c] < v {
        c += 1;
    }
    c
}

const fn lit_class(b: u8) -> usize {
    if b == 0 {
        0
    } else if b == b'\t' || b == b'\n' || b == b'\r' {
        1
    } else if b < b' ' || b == 0x7f {
        2
    } else if b == b' ' {
        3
    } else if b.is_ascii_digit() {
        4
    } else if matches!(b, b'a' | b'e' | b'i' | b'n' | b'o' | b'r' | b's' | b't') {
        5
    } else if b.is_ascii_lowercase() {
        6
    } else if b.is_ascii_uppercase() {
        7
    } else if matches!(b, b'"' | b',' | b'-' | b'.' | b'/' | b':' | b'_') {
        8
    } else if b < 0x7f {
        9
    } else if b < 0xc0 {
        10
    } else if b >= 0xc2 && b <= 0xf4 {
        11
    } else {
        12
    }
}

const fn class_of(k: usize, v: usize) -> usize {
    match k {
        TOK => class_bounds(&[0, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 31, 32, 33], v),
        LL => class_bounds(&[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 33], v),
        OFFC if v < 16 => bits_len(v) - 1,
        OFFC => (v + 16) >> 3,
        ESC => class_bounds(
            &[
                0, 1, 2, 4, 6, 10, 14, 22, 30, 46, 62, 94, 126, 190, 254, 255,
            ],
            v,
        ),
        LITS => lit_class(v as u8),
        _ if v == 128 => 8,
        _ => bits_len(if v < 256 - v { v } else { 256 - v }),
    }
}

const fn new_layout(k: usize, lo: usize, hi: usize) -> Layout {
    let mut l = Layout {
        class: [0xff; 256],
        inlen: [0; 256],
        n: 0,
    };
    let (mut cnt, mut idx) = ([0usize; 24], [0usize; 24]);
    let mut v = lo;
    while v <= hi {
        let c = class_of(k, v);
        l.class[v] = c as u8;
        cnt[c] += 1;
        if c + 1 > l.n {
            l.n = c + 1;
        }
        v += 1;
    }
    v = lo;
    while v <= hi {
        let c = l.class[v] as usize;
        let bits = bits_len(cnt[c]) - 1;
        l.inlen[v] = bits as u8;
        if idx[c] >= (1 << (bits + 1)) - cnt[c] {
            l.inlen[v] += 1;
        }
        idx[c] += 1;
        v += 1;
    }
    l
}

#[inline]
pub(crate) fn get_uvarint(src: &[u8]) -> Option<(u64, usize)> {
    const MAX_VARINT_LEN_64: usize = 10;
    let mut x: u64 = 0;
    let mut s: u32 = 0;
    for (i, &b) in src.iter().enumerate() {
        if i == MAX_VARINT_LEN_64 {
            return None;
        }
        if b < 0x80 {
            if i == MAX_VARINT_LEN_64 - 1 && b > 1 {
                return None;
            }
            return Some((x | ((b as u64) << s), i + 1));
        }
        x |= ((b & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

#[inline]
pub(crate) fn rvarint(b: &[u8]) -> Option<(u64, usize)> {
    const MAX_VARINT_LEN_64: usize = 10;
    let (mut x, mut s) = (0u64, 0u32);
    for i in 0..b.len().min(MAX_VARINT_LEN_64) {
        let c = b[b.len() - 1 - i];
        if c < 0x80 {
            if i == MAX_VARINT_LEN_64 - 1 && c > 1 {
                return None;
            }
            return Some((x | ((c as u64) << s), i + 1));
        }
        x |= ((c & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

pub(crate) enum Header<'a> {
    Literal(&'a [u8]),
    Classic { body: &'a [u8], dlen: usize },
    Simd { block: &'a [u8], size: usize },
}

impl Header<'_> {
    fn decoded_len(&self) -> usize {
        match *self {
            Header::Literal(lits) => lits.len(),
            Header::Classic { dlen, .. } => dlen,
            Header::Simd { size, .. } => size,
        }
    }
}

fn simd_header(src: &[u8]) -> Result<(usize, &[u8]), Error> {
    let (v, n) = match get_uvarint(src) {
        Some((v, n)) if n < src.len() && v <= u32::MAX as u64 => (v, n),
        _ => return Err(Error::Corrupt("bad SIMD block header")),
    };
    if v >> 24 != BLOCK_TYPE_SIMD {
        return Err(Error::Unsupported);
    }
    let size = (v & ((1 << 24) - 1)) as usize;
    if size > MAX_BLOCK_SIZE {
        return Err(Error::TooLarge);
    }
    let f = src[n];
    if src.len() + MIN_SAVING > size || f & 0xe0 != 0 || f & 7 > 6 {
        return Err(Error::Corrupt("bad SIMD block flags or size"));
    }
    Ok((size, &src[n..]))
}

pub(crate) fn parse_header(src: &[u8]) -> Result<Header<'_>, Error> {
    if src.is_empty() {
        return Err(Error::Corrupt("empty input"));
    }
    if src.len() == 1 {
        if src[0] == 0 {
            return Ok(Header::Literal(&[]));
        }
        return Err(Error::Corrupt("invalid single-byte block"));
    }
    if src[0] != 0 {
        return Err(Error::Corrupt("snappy/s2 stream not supported"));
    }
    let after_magic = &src[1..];
    let (v, n) = get_uvarint(after_magic).ok_or(Error::Corrupt("bad decoded-length varint"))?;
    if v >= 1 << 24 {
        let (size, block) = simd_header(after_magic)?;
        return Ok(Header::Simd { block, size });
    }
    if v > MAX_BLOCK_SIZE as u64 {
        return Err(Error::TooLarge);
    }
    let dlen = v as usize;
    let body = &after_magic[n..];
    if body.is_empty() {
        return Err(Error::Corrupt("empty block body"));
    }
    if dlen == 0 {
        return Ok(Header::Literal(body));
    }
    if dlen < body.len() {
        return Err(Error::Corrupt("compressed larger than decoded size"));
    }
    Ok(Header::Classic { body, dlen })
}

pub fn decoded_len(src: &[u8]) -> Result<usize, Error> {
    Ok(parse_header(src)?.decoded_len())
}

/// Reusable pure-safe MinLZ v1.1 decoder (zero heap allocations for Classic/Literal blocks;
/// lazily allocates SIMD stream scratch once on first SIMD block).
pub struct Decoder {
    simd: Vec<simd_decode::SimdDecoder>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self { simd: Vec::new() }
    }

    fn simd_decoder(&mut self) -> Result<&mut simd_decode::SimdDecoder, Error> {
        if self.simd.is_empty() {
            self.simd
                .try_reserve_exact(1)
                .map_err(|_| Error::TooLarge)?;
            self.simd.push(simd_decode::SimdDecoder::new());
        }
        Ok(&mut self.simd[0])
    }

    pub fn active_tier(&self) -> &'static str {
        simd_exec::Tier::best().name()
    }

    /// Decodes a MinLZ v1.1 block (classic, literal, or SIMD) into `dst`, replacing its contents.
    /// Like upstream `minlz::decode`, reuses `dst`'s allocation and avoids re-zeroing already
    /// initialized length. On error, `dst` is cleared.
    pub fn decode(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
        let hdr = match parse_header(src) {
            Ok(h) => h,
            Err(e) => {
                dst.clear();
                return Err(e);
            }
        };
        match hdr {
            Header::Literal(lits) => {
                dst.clear();
                dst.try_reserve_exact(lits.len())
                    .map_err(|_| Error::TooLarge)?;
                dst.extend_from_slice(lits);
                Ok(())
            }
            Header::Classic { body, dlen } => {
                if dst.len() < dlen {
                    dst.try_reserve_exact(dlen - dst.len())
                        .map_err(|_| Error::TooLarge)?;
                    dst.resize(dlen, 0);
                } else {
                    dst.truncate(dlen);
                }
                if let Err(e) = classic::decode_classic(&mut dst[..dlen], body) {
                    dst.clear();
                    return Err(e);
                }
                Ok(())
            }
            Header::Simd { block, size } => {
                if dst.len() < size {
                    dst.try_reserve_exact(size - dst.len())
                        .map_err(|_| Error::TooLarge)?;
                    dst.resize(size, 0);
                } else {
                    dst.truncate(size);
                }
                let simd = self.simd_decoder()?;
                if let Err(e) = simd.decode(&mut dst[..size], block) {
                    dst.clear();
                    return Err(e);
                }
                Ok(())
            }
        }
    }

    /// Decodes a MinLZ v1.1 block directly into a caller-provided slice `dst`.
    /// Returns the number of bytes written (`<= dst.len()`).
    pub fn decode_into(&mut self, dst: &mut [u8], src: &[u8]) -> Result<usize, Error> {
        match parse_header(src)? {
            Header::Literal(lits) => {
                if dst.len() < lits.len() {
                    return Err(Error::Corrupt("output slice too short"));
                }
                dst[..lits.len()].copy_from_slice(lits);
                Ok(lits.len())
            }
            Header::Classic { body, dlen } => {
                if dst.len() < dlen {
                    return Err(Error::Corrupt("output slice too short"));
                }
                classic::decode_classic(&mut dst[..dlen], body)?;
                Ok(dlen)
            }
            Header::Simd { block, size } => {
                if dst.len() < size {
                    return Err(Error::Corrupt("output slice too short"));
                }
                let simd = self.simd_decoder()?;
                simd.decode(&mut dst[..size], block)?;
                Ok(size)
            }
        }
    }
}

/// Hidden parity-test hook implemented as an associated constructor on the
/// public Fast-LZ preset type. Keeping the trait in this crate-private module
/// makes it unnameable downstream while still letting the oracle call its
/// methods on the returned trait object; this avoids exposing the unreleased
/// encoder as supported public API.
#[cfg(feature = "encode")]
#[doc(hidden)]
pub trait MinlzParityHook {
    fn minlz_encode_block(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: i32,
    ) -> Result<(), crate::Error>;
    fn minlz_decode_block(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), crate::Error>;
}

#[cfg(feature = "encode")]
struct MinlzParityHookImpl {
    encoder: encode::Encoder,
    decoder: Decoder,
}

#[cfg(feature = "encode")]
impl MinlzParityHook for MinlzParityHookImpl {
    fn minlz_encode_block(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: i32,
    ) -> Result<(), crate::Error> {
        let level = match level {
            -1 => encode::Level::SuperFast,
            1 => encode::Level::Fastest,
            4 => encode::Level::SuperFastSimd,
            5 => encode::Level::FastestSimd,
            _ => return Err(crate::Error::InvalidInput("unsupported MinLZ parity level")),
        };
        self.encoder.encode_block_no_cancel(dst, src, level)
    }

    fn minlz_decode_block(&mut self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), crate::Error> {
        self.decoder
            .decode(dst, src)
            .map_err(|_| crate::Error::Corrupt("safe MinLZ decode failed"))
    }
}

#[cfg(feature = "encode")]
impl crate::v4::FastLzPreset {
    /// Returns the hidden MinLZ parity-test hook. Not a supported API.
    #[doc(hidden)]
    pub fn minlz_parity_hook() -> Box<dyn MinlzParityHook> {
        Box::new(MinlzParityHookImpl {
            encoder: encode::Encoder::new(),
            decoder: Decoder::new(),
        })
    }
}
