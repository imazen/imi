// Pure-safe (`#![forbid(unsafe_code)]`) PivCo ("pivoted coding") Huffman codec.
//
// Wire-exact with MinIO's Apache-2.0 `minlz::pivco` (itself a port of Marcin Zukowski's
// Apache-2.0 PivCo-Huffman PH block format). All SIMD kernels (AVX-512, AVX2, NEON) run
// strictly under `#![forbid(unsafe_code)]` via `archmage` (`#[attune]`) and disjoint
// ping-pong arena buffers.

mod decode;
mod encode;
mod huffman;
mod joint;
mod scalar;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod simd_neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod simd_neon_encode;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm;
#[cfg(target_arch = "x86_64")]
mod simd_x86;
mod table;

pub use decode::Decoder;
pub use encode::Encoder;
pub use huffman::build_lengths;
pub use joint::Shaper;
pub use table::Table;

use core::fmt;

/// Maximum number of symbols in a single PivCo block (`K_right` headers are `u16`).
pub const MAX_BLOCK_SIZE: usize = 65535;
/// Maximum Huffman code length.
pub const MAX_CODE_LEN: usize = 11;
/// Padded rank-to-symbol table size (allows 64-byte SIMD table loads from any `first_rank`).
pub const R2S_LEN: usize = 256 + 64;
/// Guard slack appended to each disjoint ping-pong decode buffer for 64-byte SIMD loads.
pub const ARENA_SLACK: usize = 128;

/// Pre-order schedule record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rec {
    pub op: u8,
    pub param: u8,
    pub right: u8,
}

pub(crate) const KIND_FULL: u8 = 0;
pub(crate) const KIND_FLAT: u8 = 1;
pub(crate) const KIND_BOTH: u8 = 2;
pub(crate) const KIND_LEAF_LEFT: u8 = 3;

impl Rec {
    #[inline(always)]
    pub const fn kind(self) -> u8 {
        self.op & 3
    }

    #[inline(always)]
    pub const fn flat_depth(self) -> u8 {
        self.op >> 2
    }
}

pub(crate) const OP_VV: u8 = 0;
pub(crate) const OP_CV: u8 = 1;
pub(crate) const OP_CC: u8 = 2;
pub(crate) const OP_V512: u8 = 3;
pub(crate) const OP_V128: u8 = 4;
pub(crate) const OP_NAT: u8 = 5;
pub(crate) const OP_COPY: u8 = 6;

pub(crate) const BANK_BUF0: u8 = 0;
pub(crate) const BANK_BUF1: u8 = 1;
pub(crate) const BANK_DST: u8 = 2;

/// One decoded op over strictly disjoint ping-pong banks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Op {
    pub kind: u8,
    pub out_bank: u8,
    pub src_bank: u8,
    pub d: u8,
    pub p: u8,
    pub q: u8,
    pub k: u32,
    pub kr: u32,
    pub bm: u32,
    pub out: u32,
    pub l: u32,
    pub r: u32,
}

/// Execution tier for tests and microbenchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tier {
    #[default]
    Auto,
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Corrupt(&'static str),
    BlockSize,
    SymbolNotInTable,
    InvalidTable,
    Alloc,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(s) => write!(f, "pivco: corrupt input: {s}"),
            Error::BlockSize => f.write_str("pivco: block size must be 1..=65535"),
            Error::SymbolNotInTable => f.write_str("pivco: symbol not in table"),
            Error::InvalidTable => f.write_str("pivco: table not built"),
            Error::Alloc => f.write_str("pivco: scratch allocation failed"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

pub(crate) const ERR_CODE_LEN: Error = Error::Corrupt("code length above 11");
pub(crate) const ERR_NO_SYMBOLS: Error = Error::Corrupt("no code lengths");
pub(crate) const ERR_KRAFT: Error = Error::Corrupt("code lengths are not a complete prefix code");
pub(crate) const ERR_TRUNCATED: Error = Error::Corrupt("truncated block");
pub(crate) const ERR_SINGLE: Error = Error::Corrupt("set bits in a single-symbol bitmap");
pub(crate) const ERR_SPLIT: Error = Error::Corrupt("right count exceeds node count");
pub(crate) const ERR_PADDING: Error = Error::Corrupt("non-zero padding bits");
pub(crate) const ERR_MERGE: Error = Error::Corrupt("bitmap does not match its right count");
pub(crate) const ERR_GEOMETRY: Error = Error::Corrupt("buffer placement out of range");
pub(crate) const ERR_TRAILING: Error = Error::Corrupt("trailing bytes after block");

/// Exact split of an `n`-code flat region of depth `d` into 512-code (64-lane)
/// and 128-code (16-lane) vertical blocks plus a natural tail.
#[inline(always)]
pub(crate) const fn vert_split(n: usize, d: u8) -> (usize, usize) {
    if d < 2 || d > 7 {
        return (0, 0);
    }
    let n512 = if n >= 512 { n & !511 } else { 0 };
    let r = n - n512;
    let n128 = if r >= 128 { r & !127 } else { 0 };
    (n512, n128)
}

#[inline(always)]
pub(crate) fn load16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn store64(b: &mut [u8], i: usize, v: u64) {
    b[i..i + 8].copy_from_slice(&v.to_le_bytes());
}
