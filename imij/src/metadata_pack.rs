//! Bounded byte packing for metadata, directories, and archive index pages.
//! The shared wire definition is in `docs/BYTE_PACK.md`.
//!
//! This is a length-delimited IMI record:
//! - `0, decoded_len:canonical_ULEB128, raw_bytes` (stored uncompressed).
//! - `2, decoded_len:canonical_ULEB128, Zstd_frame` (bounded single-frame Zstd,
//!   checksum-free, dictionary-free, exact `Frame_Content_Size == decoded_len`).
//! - `3, decoded_len:canonical_ULEB128, MinLZ_block` (archive packed pages).
//!
//! Method 2 carries one dictionary-free, checksum-free RFC 8878 Zstd frame
//! whose explicit `Frame_Content_Size` matches `decoded_len`. Decoder
//! validation checks the declared `decoded_len` against caller limits and
//! expansion-ratio policy and walks the frame's block framing BEFORE allocating
//! output memory.
//!
//! Encoding auto-selects the smallest complete record across Mode 0 and Mode 2.
//! Compressed output is selected only when its COMPLETE record is smaller than
//! the original unwrapped input. Otherwise method 0 preserves bytes. No
//! arbitrary wire-level size cap exists; callers bound expansion via
//! [`crate::MetadataLimits`].

use alloc::vec::Vec;

use crate::v4::minlz::{self, encode::Encoder};
use crate::{At, ByteReader, Error, MetadataLimits};

const MODE_RAW: u8 = 0;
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
    if expected > max_len {
        return Err(Error::TooLarge);
    }
    let block = &bytes[pos..];
    match method {
        MODE_RAW => {
            if block.len() != expected {
                return Err(Error::Corrupt("metadata raw length"));
            }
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
    if expected > max_len {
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

/// Deterministic auto-selected packing across Mode 0 (raw) and Mode 2
/// (bounded single-frame Zstd). Selects Zstd only when its complete record is
/// strictly smaller than the raw input; otherwise stores Mode 0.
pub(crate) fn pack(input: &[u8]) -> Result<Vec<u8>, Error> {
    if let Some(zstd) = pack_zstd(input)? {
        return Ok(zstd);
    }
    pack_stored(input)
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

    const SAMPLE_XML: &[u8] = br#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/">
<exif:PixelXDimension>4096</exif:PixelXDimension><exif:PixelYDimension>3072</exif:PixelYDimension>
</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>"#;

    fn check(input: &[u8]) -> Vec<u8> {
        let encoded = pack(input).unwrap();
        assert_eq!(unpack(&encoded, input.len()).unwrap(), input);
        assert_eq!(pack(input).unwrap(), encoded);
        if !input.is_empty() {
            assert_eq!(unpack(&encoded, input.len() - 1), Err(Error::TooLarge));
        }
        if encoded[0] == MODE_ZSTD {
            assert!(encoded.len() < input.len());
        }
        encoded
    }

    #[test]
    fn mode2_zstd_compresses_and_enforces_expansion_ratio_before_allocation() {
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

        // Zip-bomb: 2 MiB of zeroes compresses to < 100 bytes (> 20,000x ratio).
        let bomb_raw = vec![0u8; 2 << 20];
        let bomb = pack(&bomb_raw).unwrap();
        assert_eq!(bomb[0], MODE_ZSTD);
        assert!(bomb.len() < 256);
        assert_eq!(
            unpack_with_limits(
                &bomb,
                crate::SecurityProfile::WebUntrusted.metadata_limits()
            ),
            Err(Error::TooLarge)
        );
        assert_eq!(
            unpack_with_limits(
                &bomb,
                crate::SecurityProfile::LocalTrusted.metadata_limits()
            )
            .unwrap()
            .len(),
            bomb_raw.len()
        );
        // Retired method 1 and unknown method 3 rejected as Unsupported for Metadata.
        assert!(matches!(
            unpack(&[1, 1, 0, 0], 100),
            Err(Error::Unsupported(_))
        ));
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
        let xmp = SAMPLE_XML.repeat(3);
        assert_eq!(check(&xmp)[0], MODE_ZSTD);
    }

    #[test]
    fn every_truncation_and_appended_junk_is_rejected() {
        for original in [b"short raw".to_vec(), SAMPLE_XML.repeat(2), vec![0; 8192]] {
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
    fn rejects_bad_ids_and_lengths() {
        for bytes in [
            vec![],
            vec![1, 1, 0, 0],
            vec![2, 0],
            vec![3, 0],
            vec![0, 0x80, 0],
            vec![0, 0x81, 0, 7],
            vec![0, 1],
            vec![0, 0, 7],
        ] {
            assert!(unpack(&bytes, 100).is_err(), "{bytes:?}");
        }
        let mut overflow = vec![0];
        overflow.extend_from_slice(&[255; 10]);
        assert!(unpack(&overflow, usize::MAX).is_err());
    }

    #[test]
    fn mutated_records_stay_bounded_without_panics() {
        let input = SAMPLE_XML.repeat(2);
        let packed = pack(&input).unwrap();
        for at in 0..packed.len() {
            for bit in 0..8 {
                let mut bytes = packed.clone();
                bytes[at] ^= 1 << bit;
                if let Ok(output) = unpack(&bytes, input.len()) {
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
