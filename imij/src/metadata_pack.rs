//! Bounded byte packing for metadata, directories, and archive index pages.
//! The shared wire definition is in `docs/BYTE_PACK.md`.
//!
//! This is a length-delimited IMI record:
//! - `0, decoded_len:canonical_ULEB128, raw_bytes` (stored uncompressed).
//! - `1, seed_id:u8 (=1), decoded_len:canonical_ULEB128, LZ4_block` (seeded LZ4).
//! - `2, decoded_len:canonical_ULEB128, Zstd_frame` (bounded single-frame Zstd,
//!   checksum-free, dictionary-free, exact `Frame_Content_Size == decoded_len`).
//! - `3, decoded_len:canonical_ULEB128, MinLZ_block` (archive packed pages).
//!
//! Method 1 fixes the standard LZ4 block grammar and immutable seed below.
//! The seed precedes output as external history; offsets are 1..=65535.
//! Final sequences contain literals only, at least five except a sole short
//! sequence; the last match starts at least twelve output bytes before EOF.
//! We additionally require a zero final token match nibble. Unknown methods,
//! unknown seeds, noncanonical lengths, trailing data and wrong output lengths
//! are errors. There is no recursive compression, dictionary download or checksum.
//!
//! Official grammar: <https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md>.
//! Implementation is original safe Rust, not copied from a reference codec.
//! Seed 1 is a hand-written collection of public metadata syntax/field names,
//! not a corpus-trained dictionary. Its bytes are part of the wire contract;
//! changing them requires a new seed ID. SHA-256: 3136211e1ae05153d1b854e5bed190c95d0cadf7a2d56504e35b889a3a4c3dde.
//!
//! Method 2 carries one dictionary-free, checksum-free RFC 8878 Zstd frame
//! whose explicit `Frame_Content_Size` matches `decoded_len`. Decoder
//! validation checks the declared `decoded_len` against caller limits and
//! expansion-ratio policy and walks the frame's block framing BEFORE allocating
//! output memory.
//!
//! Encoding auto-selects the smallest complete record across Mode 0, Mode 1,
//! and Mode 2. Compressed output is selected only when its COMPLETE record is
//! smaller than the original unwrapped input. Otherwise method 0 preserves
//! bytes. No arbitrary wire-level size cap exists; callers bound expansion via
//! [`crate::MetadataLimits`].

use alloc::vec::Vec;

use crate::v4::minlz::{self, encode::Encoder};
use crate::{At, ByteReader, Error, MetadataLimits};

const SEED_ID: u8 = 1;
const MODE_RAW: u8 = 0;
const MODE_LZ4: u8 = 1;
pub(crate) const MODE_ZSTD: u8 = 2;
pub(crate) const MODE_MINLZ: u8 = 3;
/// Pixel groups only. Metadata and index profiles reject this method.
pub(crate) const MODE_MISA: u8 = 4;
const ZSTD_MAGIC: u32 = 0xfd2f_b528;
const ZSTD_MAX_BLOCK: usize = 128 * 1024;
/// Threshold up to which Mode 2 emits a single-segment Zstd frame (well below
/// `zenzstd`'s 128 MiB internal window cap). Larger payloads preserve an
/// explicit `Window_Descriptor` + exact `Frame_Content_Size`.
const ZSTD_SINGLE_SEGMENT_MAX: usize = 64 << 20;
/// Above this input size Mode 2 Zstd always dominates 64 KiB-window greedy LZ4
/// and avoids scanning tens of MiB twice.
const LZ4_TRIAL_MAX: usize = 1 << 20;
pub(crate) const SEED: &[u8] = br#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
xmlns:tiff="http://ns.adobe.com/tiff/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/">
<dc:creator><rdf:Seq><rdf:li></rdf:li></rdf:Seq></dc:creator>
<dc:description><rdf:Alt><rdf:li xml:lang="x-default"></rdf:li></rdf:Alt></dc:description>
xmp:CreateDate xmp:ModifyDate xmp:MetadataDate xmp:CreatorTool photoshop:ICCProfile
tiff:ImageWidth tiff:ImageLength tiff:Orientation tiff:Make tiff:Model
exif:PixelXDimension exif:PixelYDimension exif:ColorSpace exif:DateTimeOriginal
</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>
acspmntrRGB XYZ descwtptbkptrXYZgXYZbXYZrTRCgTRCbTRCcprtchadmlucparaXYZ curv
channels sample width height stride offset length dataWindow displayWindow
alpha depth confidence selection normal velocity object_id color_primaries
transfer_characteristics matrix_coefficients full_range orientation
"#;

fn append(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Error> {
    out.try_reserve(bytes.len()).map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(bytes);
    Ok(())
}

fn put_len(out: &mut Vec<u8>, len: usize) -> Result<(), Error> {
    out.try_reserve(10).map_err(|_| Error::TooLarge)?;
    crate::put_varint(out, len as u64);
    Ok(())
}

/// A reusable packer for independent MinLZ byte records.
///
/// Each record starts with empty match history. The enclosing format selects
/// this method explicitly and supplies its own record boundaries and limits.
#[derive(Default)]
pub struct MinlzPacker {
    encoder: Encoder,
}

impl MinlzPacker {
    /// Pack one record, returning `None` if the complete pack would not shrink.
    pub fn pack(&mut self, input: &[u8]) -> Result<Option<Vec<u8>>, At<Error>> {
        self.pack_inner(input).map_err(Error::traced)
    }

    fn pack_inner(&mut self, input: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        let mut best: Option<Vec<u8>> = None;
        for level in [
            minlz::encode::Level::Fastest,
            minlz::encode::Level::FastestSimd,
        ] {
            let mut packed = Vec::new();
            append(&mut packed, &[MODE_MINLZ])?;
            put_len(&mut packed, input.len())?;
            self.encoder
                .encode_block_tight(&mut packed, input, level, || Ok(()))?;
            if packed.len() < input.len()
                && best.as_ref().is_none_or(|prior| packed.len() < prior.len())
            {
                best = Some(packed);
            }
        }
        Ok(best)
    }
}

/// A reusable decoder for independent MinLZ byte records.
///
/// Retains SIMD stream scratch across calls so repeated packed-record reads
/// allocate only the returned output buffer.
#[derive(Default)]
pub struct MinlzUnpacker {
    decoder: minlz::Decoder,
}

impl MinlzUnpacker {
    /// Create an empty reusable MinLZ byte-pack decoder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Expand one complete MinLZ byte pack under `max_len`, reusing internal
    /// decoder scratch across calls.
    pub fn unpack(&mut self, bytes: &[u8], max_len: usize) -> Result<Vec<u8>, At<Error>> {
        unpack_minlz_with(&mut self.decoder, bytes, max_len).map_err(Error::traced)
    }
}

/// Expand a complete MinLZ byte pack under the enclosing record's decoded limit.
///
/// The outer and block lengths must agree before output allocation. This
/// entry point admits the MinLZ method assigned to packed archive pages.
/// Prefer [`MinlzUnpacker`] when unpacking multiple records.
pub fn unpack_minlz(bytes: &[u8], max_len: usize) -> Result<Vec<u8>, At<Error>> {
    MinlzUnpacker::default().unpack(bytes, max_len)
}

fn unpack_minlz_with(
    decoder: &mut minlz::Decoder,
    bytes: &[u8],
    max_len: usize,
) -> Result<Vec<u8>, Error> {
    let (_, expected, pos) = unpack_header(bytes, Profile::Minlz)?;
    if expected > max_len || expected > minlz::MAX_BLOCK_SIZE {
        return Err(Error::TooLarge);
    }
    let block = &bytes[pos..];
    if minlz::decoded_len(block).map_err(minlz_error)? != expected {
        return Err(Error::Corrupt("MinLZ byte pack length mismatch"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| Error::TooLarge)?;
    out.resize(expected, 0);
    if decoder.decode_into(&mut out, block).map_err(minlz_error)? != expected {
        return Err(Error::Corrupt("MinLZ byte pack output mismatch"));
    }
    Ok(out)
}

fn minlz_error(error: minlz::Error) -> Error {
    match error {
        minlz::Error::TooLarge => Error::TooLarge,
        _ => Error::Corrupt("MinLZ byte pack block"),
    }
}

fn take_byte(bytes: &[u8], pos: &mut usize) -> Result<u8, Error> {
    let value = *bytes
        .get(*pos)
        .ok_or(Error::Corrupt("short metadata pack"))?;
    *pos += 1;
    Ok(value)
}

fn decoded_len(bytes: &[u8], pos: &mut usize) -> Result<usize, Error> {
    let mut value = 0u64;
    for index in 0..10 {
        let byte = take_byte(bytes, pos)?;
        if index == 9 && byte > 1 {
            return Err(Error::Corrupt("metadata pack length overflow"));
        }
        value |= u64::from(byte & 127) << (index * 7);
        if byte < 128 {
            if index != 0 && byte == 0 {
                return Err(Error::Corrupt("noncanonical metadata pack length"));
            }
            return usize::try_from(value).map_err(|_| Error::TooLarge);
        }
    }
    Err(Error::Corrupt("metadata pack length overflow"))
}

fn length(bytes: &[u8], pos: &mut usize, nibble: u8, limit: usize) -> Result<usize, Error> {
    let mut n = usize::from(nibble);
    if n > limit {
        return Err(Error::Corrupt("metadata pack output length"));
    }
    if nibble == 15 {
        loop {
            let extra = take_byte(bytes, pos)?;
            n = n.checked_add(usize::from(extra)).ok_or(Error::TooLarge)?;
            if n > limit {
                return Err(Error::Corrupt("metadata pack output length"));
            }
            if extra != 255 {
                break;
            }
        }
    }
    Ok(n)
}

/// Validates every sequence before invoking its output callback. Running once
/// with a no-op checks the complete stream before any declared-size allocation.
fn walk(
    block: &[u8],
    expected: usize,
    mut emit: impl FnMut(&[u8], Option<(usize, usize)>),
) -> Result<(), Error> {
    let mut pos = 0;
    let mut produced = 0usize;
    let mut had_match = false;
    loop {
        let token = take_byte(block, &mut pos)?;
        let literals = length(block, &mut pos, token >> 4, expected - produced)?;
        let end = pos.checked_add(literals).ok_or(Error::TooLarge)?;
        let literal_bytes = block
            .get(pos..end)
            .ok_or(Error::Corrupt("short metadata literals"))?;
        pos = end;
        produced += literals;
        if pos == block.len() {
            if produced != expected
                || token & 15 != 0
                || (literals < 5 && (had_match || expected >= 5))
            {
                return Err(Error::Corrupt("metadata pack terminal sequence"));
            }
            emit(literal_bytes, None);
            return Ok(());
        }
        let lo = take_byte(block, &mut pos)?;
        let hi = take_byte(block, &mut pos)?;
        let offset = usize::from(u16::from_le_bytes([lo, hi]));
        let history = SEED.len().checked_add(produced).ok_or(Error::TooLarge)?;
        if offset == 0 || offset > history {
            return Err(Error::Corrupt("metadata pack match offset"));
        }
        let remaining = expected - produced;
        if remaining < 12 {
            return Err(Error::Corrupt("metadata pack match near end"));
        }
        let matched = length(block, &mut pos, token & 15, remaining - 4)? + 4;
        produced += matched;
        had_match = true;
        emit(literal_bytes, Some((offset, matched)));
    }
}

fn zstd_header(frame: &[u8], expected: usize, max_window: u64) -> Result<ByteReader<'_>, Error> {
    let eof = |_| Error::Corrupt("metadata pack zstd truncated");
    let mut r = ByteReader::new(frame);
    if r.u32().map_err(eof)? != ZSTD_MAGIC {
        return Err(Error::Corrupt("metadata pack zstd magic"));
    }
    let descriptor = r.u8().map_err(eof)?;
    // No dictionary (bits 0..2), no checksum (bit 2), reserved/unused bits 3..5 zero.
    if (descriptor & 0x1f) != 0 {
        return Err(Error::Corrupt("metadata pack zstd frame flags"));
    }
    let single_segment = (descriptor & 0x20) != 0;
    let fcs_flag = descriptor >> 6;
    let window = if single_segment {
        expected as u64
    } else {
        let wd = r.u8().map_err(eof)?;
        if fcs_flag == 0 {
            return Err(Error::Corrupt("metadata pack zstd missing content size"));
        }
        let base = 1u64 << (10 + (wd >> 3));
        base + (base / 8) * u64::from(wd & 7)
    };
    if window > max_window.min(128 << 20) {
        return Err(Error::TooLarge);
    }
    let fcs = match fcs_flag {
        0 => u64::from(r.u8().map_err(eof)?),
        1 => u64::from(r.u16().map_err(eof)?) + 256,
        2 => u64::from(r.u32().map_err(eof)?),
        _ => u64::from_le_bytes(r.bytes(8).map_err(eof)?.try_into().unwrap()),
    };
    if fcs != expected as u64 {
        return Err(Error::Corrupt("metadata pack zstd content size mismatch"));
    }
    Ok(r)
}

fn validate_zstd_frame(frame: &[u8], expected: usize, max_window: u64) -> Result<(), Error> {
    let eof = |_| Error::Corrupt("metadata pack zstd truncated");
    let mut r = zstd_header(frame, expected, max_window)?;
    loop {
        let [lo, mid, hi] = r.bytes(3).map_err(eof)?.try_into().unwrap();
        let header = u32::from_le_bytes([lo, mid, hi, 0]);
        let last = (header & 1) != 0;
        let kind = (header >> 1) & 3;
        let span = (header >> 3) as usize;
        if kind == 3 || span > ZSTD_MAX_BLOCK {
            return Err(Error::Corrupt("metadata pack zstd block"));
        }
        let body_len = if kind == 1 { 1 } else { span };
        r.bytes(body_len).map_err(eof)?;
        if last {
            break;
        }
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("metadata pack zstd trailing bytes"));
    }
    Ok(())
}

enum Profile {
    Metadata,
    Minlz,
}

fn unpack_header(bytes: &[u8], profile: Profile) -> Result<(u8, usize, usize), Error> {
    let mut pos = 0;
    let method = take_byte(bytes, &mut pos)?;
    match (profile, method) {
        (Profile::Metadata, MODE_RAW | MODE_ZSTD) | (Profile::Minlz, MODE_MINLZ) => {}
        (Profile::Metadata, MODE_LZ4) if take_byte(bytes, &mut pos)? == SEED_ID => {}
        (Profile::Metadata, MODE_LZ4) => {
            return Err(Error::Unsupported("metadata pack dictionary"));
        }
        (Profile::Metadata, _) => return Err(Error::Unsupported("metadata pack method")),
        (Profile::Minlz, _) => return Err(Error::Unsupported("MinLZ byte pack method")),
    }
    let expected = decoded_len(bytes, &mut pos)?;
    Ok((method, expected, pos))
}

/// Enough for the metadata method, decoded length, and complete Zstd frame header.
#[cfg(feature = "std")]
pub(crate) const ADMISSION_PREFIX: u64 = 1 + 1 + 10 + 14;

#[cfg(feature = "std")]
pub(crate) fn admit_prefix(
    bytes: &[u8],
    packed_len: u64,
    limits: Option<crate::MetadataLimits>,
) -> Result<usize, Error> {
    let (method, expected, pos) = unpack_header(bytes, Profile::Metadata)?;
    let max_len = limits.map_or(crate::parse::chunks::MAX_PACKED_METADATA as u64, |l| {
        l.max_single_chunk_bytes()
    });
    if let Some(limits) = limits {
        limits.check_expansion(
            usize::try_from(packed_len).map_err(|_| Error::TooLarge)?,
            expected,
        )?;
    }
    if expected as u64 > max_len {
        return Err(Error::TooLarge);
    }
    if method == MODE_ZSTD {
        zstd_header(&bytes[pos..], expected, max_len)?;
    }
    Ok(expected)
}

/// Declared expansion for admission; grammar validation still occurs in unpack.
pub(crate) fn unpacked_len(bytes: &[u8]) -> Result<usize, Error> {
    Ok(unpack_header(bytes, Profile::Metadata)?.1)
}

/// Validates one complete packed record under a decoded cap without
/// expanding it: every check [`unpack`] makes.
pub(crate) fn check(bytes: &[u8], max_len: usize) -> Result<(), Error> {
    checked(bytes, max_len, None).map(drop)
}

/// Validates one complete packed record under caller [`MetadataLimits`]
/// (including `max_single_chunk_bytes` and `max_expansion_ratio`) without
/// allocating output memory.
pub(crate) fn check_with_limits(bytes: &[u8], limits: MetadataLimits) -> Result<(), Error> {
    let max_len = usize::try_from(limits.max_single_chunk_bytes()).unwrap_or(usize::MAX);
    checked(bytes, max_len, Some(limits)).map(drop)
}

/// The record's method, decoded length and block, once its syntax is valid.
fn checked(
    bytes: &[u8],
    max_len: usize,
    limits: Option<MetadataLimits>,
) -> Result<(u8, usize, &[u8]), Error> {
    let (method, expected, pos) = unpack_header(bytes, Profile::Metadata)?;
    if let Some(lim) = limits {
        lim.check_expansion(bytes.len(), expected)?;
    }
    if expected > max_len || (method == MODE_LZ4 && expected > usize::MAX - SEED.len()) {
        return Err(Error::TooLarge);
    }
    let block = &bytes[pos..];
    match method {
        MODE_RAW => {
            if block.len() != expected {
                return Err(Error::Corrupt("metadata raw length"));
            }
        }
        MODE_LZ4 => {
            walk(block, expected, |_, _| {})?;
        }
        MODE_ZSTD => {
            validate_zstd_frame(block, expected, max_len as u64)?;
        }
        _ => return Err(Error::Unsupported("metadata pack method")),
    }
    Ok((method, expected, block))
}

#[cfg(all(test, feature = "std", feature = "encode"))]
std::thread_local! {
    /// Records this thread expanded (tests of readers that must not).
    pub(crate) static UNPACKED: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Decodes one complete packed record, enforcing a caller-owned decoded cap.
/// Invalid compressed syntax is rejected before output allocation.
pub(crate) fn unpack(bytes: &[u8], max_len: usize) -> Result<Vec<u8>, Error> {
    let (method, expected, block) = checked(bytes, max_len, None)?;
    expand_block(method, expected, block)
}

/// Decodes one complete packed record, enforcing caller [`MetadataLimits`]
/// (single-chunk byte cap and expansion-ratio bomb guard) before allocation.
pub(crate) fn unpack_with_limits(bytes: &[u8], limits: MetadataLimits) -> Result<Vec<u8>, Error> {
    let max_len = usize::try_from(limits.max_single_chunk_bytes()).unwrap_or(usize::MAX);
    let (method, expected, block) = checked(bytes, max_len, Some(limits))?;
    expand_block(method, expected, block)
}

/// [`unpack`] of a record whose syntax [`check`] already accepted (the
/// chunk rules check every `mCMP` record a decoder reads): one walk, the
/// expansion, instead of a second validation first.
pub(crate) fn expand(bytes: &[u8], max_len: usize) -> Result<Vec<u8>, Error> {
    debug_assert!(
        check(bytes, max_len).is_ok(),
        "expand needs a checked record"
    );
    let (method, expected, pos) = unpack_header(bytes, Profile::Metadata)?;
    if expected > max_len || (method == MODE_LZ4 && expected > usize::MAX - SEED.len()) {
        return Err(Error::TooLarge);
    }
    let block = &bytes[pos..];
    if method == MODE_RAW && block.len() != expected {
        return Err(Error::Corrupt("metadata raw length"));
    }
    expand_block(method, expected, block)
}

/// Expands a record's block (`method`, `expected` decoded bytes).
fn expand_block(method: u8, expected: usize, block: &[u8]) -> Result<Vec<u8>, Error> {
    #[cfg(all(test, feature = "std", feature = "encode"))]
    UNPACKED.with(|n| n.set(n.get() + 1));
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| Error::TooLarge)?;
    match method {
        MODE_RAW => {
            out.extend_from_slice(block);
        }
        MODE_LZ4 => {
            walk(block, expected, |literals, matched| {
                out.extend_from_slice(literals);
                if let Some((offset, count)) = matched {
                    // Sequential copies deliberately permit overlapping matches,
                    // including a match that crosses from dictionary into output.
                    let start = SEED.len() + out.len() - offset;
                    for source in start..start + count {
                        let byte = if source < SEED.len() {
                            SEED[source]
                        } else {
                            out[source - SEED.len()]
                        };
                        out.push(byte);
                    }
                }
            })?;
        }
        MODE_ZSTD => {
            out.resize(expected, 0);
            let mut decoder = zenzstd::Decompressor::new().with_max_output_size(Some(expected));
            let outcome = decoder
                .decompress(block, &mut out[..], zenzstd::Unstoppable)
                .map_err(|_| Error::Corrupt("metadata pack zstd decode"))?;
            if outcome.input_consumed() != block.len() || outcome.output_written() != expected {
                return Err(Error::Corrupt("metadata pack zstd output mismatch"));
            }
        }
        _ => return Err(Error::Unsupported("metadata pack method")),
    }
    Ok(out)
}

fn extend_length(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}

fn emit_sequence(
    out: &mut Vec<u8>,
    literals: &[u8],
    matched: Option<(usize, usize)>,
    limit: usize,
) -> Result<bool, Error> {
    let lit_extra = if literals.len() >= 15 {
        (literals.len() - 15) / 255 + 1
    } else {
        0
    };
    let match_len = matched.map_or(0, |(_, n)| n - 4);
    let match_extra = if match_len >= 15 {
        (match_len - 15) / 255 + 1
    } else {
        0
    };
    let size = 1usize
        .checked_add(lit_extra)
        .and_then(|v| v.checked_add(literals.len()))
        .and_then(|v| {
            v.checked_add(if matched.is_some() {
                2 + match_extra
            } else {
                0
            })
        })
        .ok_or(Error::TooLarge)?;
    if out.len().checked_add(size).ok_or(Error::TooLarge)? >= limit {
        return Ok(false);
    }
    out.try_reserve(size).map_err(|_| Error::TooLarge)?;
    out.push((literals.len().min(15) as u8) << 4 | match_len.min(15) as u8);
    if literals.len() >= 15 {
        extend_length(out, literals.len() - 15);
    }
    out.extend_from_slice(literals);
    if let Some((offset, _)) = matched {
        out.extend_from_slice(&(offset as u16).to_le_bytes());
        if match_len >= 15 {
            extend_length(out, match_len - 15);
        }
    }
    Ok(true)
}

fn history(input: &[u8], at: usize) -> u8 {
    if at < SEED.len() {
        SEED[at]
    } else {
        input[at - SEED.len()]
    }
}

fn hash(input: &[u8], at: usize) -> usize {
    let word = u32::from_le_bytes(core::array::from_fn(|i| history(input, at + i)));
    (word.wrapping_mul(2_654_435_761) >> 23) as usize
}

fn insert(table: &mut [[u32; 4]; 512], input: &[u8], at: usize) {
    let bucket = &mut table[hash(input, at)];
    bucket.copy_within(..3, 1);
    bucket[0] = at as u32;
}

fn compressed(input: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    let mut table = [[u32::MAX; 4]; 512];
    for at in 0..SEED.len() - 3 {
        insert(&mut table, input, at);
    }
    let mut out = Vec::new();
    append(&mut out, &[1, SEED_ID])?;
    put_len(&mut out, input.len())?;
    let (mut at, mut anchor) = (0usize, 0usize);
    while at <= input.len() - 12 {
        let absolute = SEED.len() + at;
        let candidates = table[hash(input, absolute)];
        let (mut best_len, mut best_offset) = (0, 0);
        for previous in candidates {
            if previous == u32::MAX {
                continue;
            }
            let previous = previous as usize;
            let offset = absolute - previous;
            if offset > u16::MAX as usize {
                continue;
            }
            let mut n = 0;
            while n < input.len() - at - 5 && history(input, previous + n) == input[at + n] {
                n += 1;
            }
            if n >= 4 && n > best_len {
                best_len = n;
                best_offset = offset;
            }
        }
        if best_len < 4 {
            insert(&mut table, input, absolute);
            at += 1;
            continue;
        }
        if !emit_sequence(
            &mut out,
            &input[anchor..at],
            Some((best_offset, best_len)),
            input.len(),
        )? {
            return Ok(None);
        }
        let end = at + best_len;
        for p in at..end {
            insert(&mut table, input, SEED.len() + p);
        }
        at = end;
        anchor = end;
    }
    if !emit_sequence(&mut out, &input[anchor..], None, input.len())? {
        return Ok(None);
    }
    Ok(Some(out))
}

fn pack_zstd(input: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    if input.len() < 32 {
        return Ok(None);
    }
    let mut comp = zenzstd::Compressor::new(zenzstd::CompressionLevel::Level(3));
    let mut raw_frame = Vec::new();
    comp.compress_into(input, &mut raw_frame, zenzstd::Unstoppable)
        .map_err(|_| Error::TooLarge)?;

    let mut r = ByteReader::new(&raw_frame);
    if r.u32()? != ZSTD_MAGIC {
        return Ok(None);
    }
    let flags = r.u8()?;
    if (flags & 0x0b) != 0 {
        return Ok(None);
    }
    let orig_single = (flags & 0x20) != 0;
    let orig_window_desc = if !orig_single { Some(r.u8()?) } else { None };
    let orig_fcs_len = match flags >> 6 {
        0 => usize::from(orig_single),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if orig_fcs_len != 0 {
        r.bytes(orig_fcs_len)?;
    }
    let has_checksum = (flags & 0x04) != 0;
    let rest = r.bytes(r.remaining())?;
    let blocks = if has_checksum {
        let Some(b) = rest.get(..rest.len().saturating_sub(4)) else {
            return Ok(None);
        };
        b
    } else {
        rest
    };

    let len_u64 = input.len() as u64;
    let single_segment = input.len() <= ZSTD_SINGLE_SEGMENT_MAX;
    let (fcs_flag, fcs_val, fcs_len) = if single_segment && len_u64 < 256 {
        (0u8, len_u64, 1usize)
    } else if len_u64 < 65_792 {
        (1u8, len_u64 - 256, 2usize)
    } else if len_u64 <= u64::from(u32::MAX) {
        (2u8, len_u64, 4usize)
    } else {
        (3u8, len_u64, 8usize)
    };
    let mut header = [0u8; 14];
    header[..4].copy_from_slice(&ZSTD_MAGIC.to_le_bytes());
    let mut hpos = 5usize;
    if single_segment {
        header[4] = 0x20 | (fcs_flag << 6);
    } else {
        header[4] = fcs_flag << 6;
        // Preserve compressor's window descriptor (default 8 MiB if absent).
        header[hpos] = orig_window_desc.unwrap_or(13 << 3);
        hpos += 1;
    }
    header[hpos..hpos + fcs_len].copy_from_slice(&fcs_val.to_le_bytes()[..fcs_len]);
    hpos += fcs_len;

    let mut out = Vec::new();
    let total = 1usize
        .checked_add(crate::varint_len(len_u64))
        .and_then(|v| v.checked_add(hpos))
        .and_then(|v| v.checked_add(blocks.len()))
        .ok_or(Error::TooLarge)?;
    if total >= input.len() {
        return Ok(None);
    }
    out.try_reserve_exact(total).map_err(|_| Error::TooLarge)?;
    out.push(MODE_ZSTD);
    crate::put_varint(&mut out, len_u64);
    out.extend_from_slice(&header[..hpos]);
    out.extend_from_slice(blocks);
    Ok(Some(out))
}

/// Deterministic auto-selected packing across Mode 0 (raw), Mode 1 (seeded LZ4),
/// and Mode 2 (bounded single-frame Zstd). Selects the strictly smallest
/// complete record, falling back to Mode 0 when compression does not shrink.
pub(crate) fn pack(input: &[u8]) -> Result<Vec<u8>, Error> {
    let lz4 = if input.len() >= 12 && input.len() <= LZ4_TRIAL_MAX {
        compressed(input)?
    } else {
        None
    };
    let zstd = pack_zstd(input)?;
    match (lz4, zstd) {
        (Some(a), Some(b)) => Ok(if b.len() < a.len() { b } else { a }),
        (Some(a), None) => Ok(a),
        (None, Some(b)) => Ok(b),
        (None, None) => pack_stored(input),
    }
}

/// [`pack`]'s stored form: its size depends only on the input's length.
pub(crate) fn pack_stored(input: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    append(&mut out, &[MODE_RAW])?;
    put_len(&mut out, input.len())?;
    append(&mut out, input)?;
    Ok(out)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;

    fn compressed_record(expected: usize, block: &[u8]) -> Vec<u8> {
        let mut out = vec![1, SEED_ID];
        put_len(&mut out, expected).unwrap();
        out.extend_from_slice(block);
        out
    }

    fn check(input: &[u8]) -> Vec<u8> {
        let encoded = pack(input).unwrap();
        assert_eq!(unpack(&encoded, input.len()).unwrap(), input);
        assert_eq!(pack(input).unwrap(), encoded);
        if !input.is_empty() {
            assert_eq!(unpack(&encoded, input.len() - 1), Err(Error::TooLarge));
        }
        if encoded[0] == 1 || encoded[0] == 2 {
            assert!(encoded.len() < input.len());
        }
        encoded
    }

    #[test]
    fn mode2_zstd_beats_lz4_and_enforces_expansion_ratio_before_allocation() {
        // Structured text with varied tokens > 64 KiB: Zstd Mode 2 dominates Mode 1.
        let mut big_json = Vec::with_capacity(200_000);
        for i in 0..4000u32 {
            let line = alloc::format!(
                "{{\"id\":{i},\"name\":\"specimen_{:04}\",\"metric\":{:.4}}},\n",
                i % 97,
                (i as f64) * 0.125
            );
            big_json.extend_from_slice(line.as_bytes());
        }
        let packed = check(&big_json);
        assert_eq!(packed[0], MODE_ZSTD);
        let lz4 = compressed(&big_json).unwrap().unwrap();
        assert!(packed.len() < lz4.len());

        // Zip-bomb: 2 MiB of zeroes compresses to < 100 bytes (> 20,000x ratio).
        let bomb_raw = vec![0u8; 2 << 20];
        let bomb = pack(&bomb_raw).unwrap();
        assert_eq!(bomb[0], MODE_ZSTD);
        assert!(bomb.len() < 256);
        // WebUntrusted rejects via max_expansion_ratio (100x) BEFORE allocation!
        assert_eq!(
            unpack_with_limits(
                &bomb,
                crate::SecurityProfile::WebUntrusted.metadata_limits()
            ),
            Err(Error::TooLarge)
        );
        // LocalTrusted (no expansion ratio cap) unpacks cleanly.
        assert_eq!(
            unpack_with_limits(
                &bomb,
                crate::SecurityProfile::LocalTrusted.metadata_limits()
            )
            .unwrap()
            .len(),
            bomb_raw.len()
        );
        // Unknown method 3 rejected as Unsupported.
        assert!(matches!(unpack(&[3, 0], 100), Err(Error::Unsupported(_))));
    }

    #[test]
    fn binary_text_float_and_window_roundtrips() {
        for size in [
            0, 1, 4, 5, 11, 12, 13, 15, 19, 255, 270, 4096, 65535, 65536, 131073,
        ] {
            check(&vec![0; size]);
            check(&(0..size).map(|i| (i % 251) as u8).collect::<Vec<_>>());
            let mut state = 0x3141_5926u32;
            let random: Vec<_> = (0..size)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect();
            let packed = check(&random);
            if size < 4096 {
                assert_eq!(packed[0], 0);
            }
        }
        let floats: Vec<_> = [
            0u32,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0001,
            0x7fff_ffff,
            0x3f80_0000,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .cycle()
        .take(8192)
        .collect();
        check(&floats);
        let xmp = SEED.repeat(3);
        assert_eq!(check(&xmp)[0], 1);
    }

    #[test]
    fn independently_constructed_seed_and_overlap_blocks() {
        let mut block = vec![0x0f];
        block.extend_from_slice(&(SEED.len() as u16).to_le_bytes());
        block.extend_from_slice(&[45, 0x50]);
        block.extend_from_slice(b"tail!");
        let mut expected = SEED[..64].to_vec();
        expected.extend_from_slice(b"tail!");
        assert_eq!(
            unpack(&compressed_record(69, &block), 69).unwrap(),
            expected
        );
        let block = [0x1c, b'A', 1, 0, 0x50, b't', b'a', b'i', b'l', b'!'];
        let mut expected = vec![b'A'; 17];
        expected.extend_from_slice(b"tail!");
        assert_eq!(
            unpack(&compressed_record(22, &block), 22).unwrap(),
            expected
        );
        // A dictionary match can cross its end into output already produced by
        // the same overlapping match. Seed ends in newline, so offset1 repeats it.
        let block = [0x0f, 1, 0, 1, 0x50, b't', b'a', b'i', b'l', b'!'];
        let mut expected = vec![b'\n'; 20];
        expected.extend_from_slice(b"tail!");
        assert_eq!(
            unpack(&compressed_record(25, &block), 25).unwrap(),
            expected
        );
    }

    #[test]
    fn every_truncation_and_appended_junk_is_rejected() {
        for original in [b"short raw".to_vec(), SEED.repeat(2), vec![0; 8192]] {
            let packed = check(&original);
            for end in 0..packed.len() {
                assert!(unpack(&packed[..end], original.len()).is_err(), "cut {end}");
            }
            for suffix in [&[0][..], &[1, 2][..], &[0x50, 1, 2, 3, 4, 5][..]] {
                let mut extra = packed.clone();
                extra.extend_from_slice(suffix);
                assert!(unpack(&extra, original.len()).is_err());
            }
        }
    }

    #[test]
    fn rejects_bad_ids_lengths_offsets_and_terminal_rules() {
        for bytes in [
            vec![],
            vec![2, 0],
            vec![1, 2, 0, 0],
            vec![1, 0, 0, 0],
            vec![0, 0x80, 0],
            vec![0, 0x81, 0, 7],
            vec![0, 1],
            vec![0, 0, 7],
            vec![1, 1, 0],
        ] {
            assert!(unpack(&bytes, 100).is_err(), "{bytes:?}");
        }
        let mut overflow = vec![0];
        overflow.extend_from_slice(&[255; 10]);
        assert!(unpack(&overflow, usize::MAX).is_err());
        for block in [
            &[0, 0, 0, 0x50, 1, 2, 3, 4, 5][..],     // zero offset
            &[0, 255, 255, 0x50, 1, 2, 3, 4, 5][..], // before dictionary
            &[0x0f, 1, 0, 255, 0][..],               // output expansion past declared length
            &[0xf0, 255, 255][..],                   // unterminated/excessive literals
            &[0, 1][..],                             // truncated offset
            &[0x0f, 1, 0][..],                       // missing match extension
            &[0x01][..],                             // final token has unused match bits
        ] {
            assert!(
                unpack(&compressed_record(32, block), 32).is_err(),
                "{block:?}"
            );
        }
        assert!(unpack(&compressed_record(9, &[0, 1, 0, 0x50, 1, 2, 3, 4, 5]), 9).is_err());
        assert!(unpack(&compressed_record(0, &[0x01]), 0).is_err());
        assert_eq!(unpack(&compressed_record(0, &[0]), 0).unwrap(), [0u8; 0]);
        for n in 1..=5 {
            let mut block = vec![(n as u8) << 4];
            block.extend_from_slice(&b"hello"[..n]);
            assert_eq!(
                unpack(&compressed_record(n, &block), n).unwrap(),
                &b"hello"[..n]
            );
        }
    }

    #[test]
    fn mutated_records_stay_bounded_without_panics() {
        let input = SEED.repeat(2);
        let packed = pack(&input).unwrap();
        for at in 0..packed.len() {
            for bit in 0..8 {
                let mut bytes = packed.clone();
                bytes[at] ^= 1 << bit;
                if let Ok(output) = unpack(&bytes, input.len()) {
                    // Valid mutations need not preserve bytes: this format
                    // promises bounded decoding, not an integrity checksum.
                    assert!(output.len() <= input.len());
                }
            }
        }
    }

    #[test]
    fn minlz_unpacker_reuses_simd_scratch_across_records() {
        let mut payload = Vec::with_capacity(64 * 1024);
        for i in 0..2048u32 {
            payload.extend_from_slice(b"imij-set/page/entry-key-");
            payload.extend_from_slice(&i.to_le_bytes());
            payload.extend_from_slice(b":payload-value;");
        }
        let mut packer = MinlzPacker::default();
        let packed = packer.pack(&payload).unwrap().unwrap();
        assert_eq!(packed[0], MODE_MINLZ, "expected MinLZ record");

        let mut unpacker = MinlzUnpacker::new();
        let first = unpacker.unpack(&packed, payload.len()).unwrap();
        assert_eq!(first, payload);

        let stats = allocation_counter::measure(|| {
            let second = unpacker.unpack(&packed, payload.len()).unwrap();
            assert_eq!(second, payload);
        });
        assert_eq!(
            stats.count_total, 1,
            "expected only the single output Vec allocation on warm MinlzUnpacker, got {stats:?}"
        );
        assert_eq!(
            stats.bytes_total as usize,
            payload.len(),
            "expected warm MinlzUnpacker to allocate only the output buffer, got {stats:?}"
        );
    }
}
