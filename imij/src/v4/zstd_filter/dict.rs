//! Bounded single-segment Zstd frames and raw shared dictionary bytes.

use super::MAX_ZSTD_GROUP_RAW_BYTES;
use crate::{ByteReader, Error};
use alloc::vec::Vec;

const BAD_FRAME: Error = Error::Corrupt("V4 Zstd filter frame");
const BAD_SHARED: Error = Error::Corrupt("V4 Zstd filter dictionary");
const MAX_BLOCK: usize = 128 * 1024;
pub(crate) const MAX_SHARED_DICT_BYTES: usize = 64 * 1024;
/// Maximum serialized `SharedZstdContext` payload (flags byte + varint length + dict).
pub(crate) const MAX_SHARED_BLOB_BYTES: usize = MAX_SHARED_DICT_BYTES + 16;
/// `SharedZstdContext` flag bit 0: formatted RFC 8878 Zstd dictionary follows.
/// Bit 1 (`0x02`) is reserved for an optional global palette extension.
const SHARED_FLAG_ZSTD_DICT: u8 = 0x01;

pub(crate) struct SharedZstdContext {
    bytes: Vec<u8>,
    dict_id: u32,
    dict_tag: u128,
}

impl SharedZstdContext {
    /// Parse a V4 shared Zstd context blob (`flags: u8`, followed by
    /// `varint(dict_len)` + formatted RFC 8878 dictionary when `0x01` is set).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        let flags = r.u8()?;
        if flags == 0 || (flags & !SHARED_FLAG_ZSTD_DICT) != 0 {
            return Err(BAD_SHARED);
        }
        let dict_len = r.var_usize()?;
        if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict_len) {
            return Err(BAD_SHARED);
        }
        let dict = r.bytes(dict_len)?;
        if r.remaining() != 0 || dict[..4] != [0x37, 0xa4, 0x30, 0xec] {
            return Err(BAD_SHARED);
        }
        let dict_id = u32::from_le_bytes(dict[4..8].try_into().unwrap());
        if dict_id == 0 {
            return Err(BAD_SHARED);
        }
        // Validate the formatted Zstd dictionary eagerly so corrupt headers
        // fail at open() instead of mid-decode.
        zenzstd::Decompressor::new()
            .with_dictionary_bytes(dict)
            .map_err(|_| BAD_SHARED)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(dict.len())
            .map_err(|_| Error::TooLarge)?;
        owned.extend_from_slice(dict);
        Ok(Self {
            bytes: owned,
            dict_id,
            dict_tag: zenhash::xxh3_128(dict),
        })
    }

    /// Encode a framed V4 `SharedZstdContext` head field (`varint(blob.len())` +
    /// `flags = 0x01` + `varint(dict.len())` + formatted RFC 8878 dictionary).
    #[cfg(feature = "encode")]
    pub(crate) fn encode_dict_field(dict: &[u8]) -> Result<Vec<u8>, Error> {
        if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict.len())
            || dict[..4] != [0x37, 0xa4, 0x30, 0xec]
            || u32::from_le_bytes(dict[4..8].try_into().unwrap()) == 0
        {
            return Err(BAD_SHARED);
        }
        let inner_len = 1 + crate::varint_len(dict.len() as u64) + dict.len();
        let mut out = Vec::with_capacity(crate::varint_len(inner_len as u64) + inner_len);
        crate::put_varint(&mut out, inner_len as u64);
        out.push(SHARED_FLAG_ZSTD_DICT);
        crate::put_varint(&mut out, dict.len() as u64);
        out.extend_from_slice(dict);
        Ok(out)
    }
}

#[cfg(feature = "encode")]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "encode")]
use zenzstd::{CompressionLevel, Compressor};

#[cfg(feature = "encode")]
struct PulseStop<'a> {
    pulse: &'a dyn how_far::Pulse,
    stopped: &'a core::sync::atomic::AtomicBool,
}

#[cfg(feature = "encode")]
impl misa77::Stop for PulseStop<'_> {
    fn check(&self) -> Result<(), misa77::StopReason> {
        if self.stopped.load(Ordering::Relaxed) {
            return Err(misa77::StopReason::Cancelled);
        }
        if self.pulse.check().is_err() {
            self.stopped.store(true, Ordering::Relaxed);
            return Err(misa77::StopReason::Cancelled);
        }
        Ok(())
    }
}

/// Minimum Zstd compression level verified by round-trip decode before emit.
/// Guards against high-level encoder bugs (e.g. `zenzstd 0.2.1` at L19) without
/// changing the wire format.
#[cfg(feature = "encode")]
const VERIFY_MIN_LEVEL: i32 = 12;

/// Descending verified fallback levels tried when a `level >= 12` frame fails
/// round-trip verification. For L16..=19, L15 is tried first.
#[cfg(feature = "encode")]
const VERIFY_FALLBACK_LEVELS: [i32; 4] = [15, 9, 3, 1];

#[cfg(feature = "encode")]
static ZSTD_VERIFY_CHECKED: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "encode")]
static ZSTD_VERIFY_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// Diagnostic counters for the Zstd `level >= 12` encoder verify-and-fallback guard.
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct ZstdVerifyStats {
    /// Total Zstd group frames verified at `level >= 12`.
    pub checked: u64,
    /// Group frames that failed verification and were re-encoded at a lower verified level.
    pub fallbacks: u64,
}

/// Snapshot the process-wide Zstd `level >= 12` verify-and-fallback counters.
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub fn zstd_verify_stats() -> ZstdVerifyStats {
    ZstdVerifyStats {
        checked: ZSTD_VERIFY_CHECKED.load(Ordering::Relaxed) as u64,
        fallbacks: ZSTD_VERIFY_FALLBACKS.load(Ordering::Relaxed) as u64,
    }
}

/// Reset the process-wide Zstd `level >= 12` verify-and-fallback counters to zero.
#[cfg(all(feature = "encode", feature = "lab"))]
pub fn reset_zstd_verify_stats() {
    ZSTD_VERIFY_CHECKED.store(0, Ordering::Relaxed);
    ZSTD_VERIFY_FALLBACKS.store(0, Ordering::Relaxed);
}

impl SharedZstdContext {
    #[cfg(feature = "encode")]
    fn from_dict_bytes(dict: &[u8]) -> Result<Self, Error> {
        if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict.len())
            || dict[..4] != [0x37, 0xa4, 0x30, 0xec]
        {
            return Err(BAD_SHARED);
        }
        let dict_id = u32::from_le_bytes(dict[4..8].try_into().unwrap());
        if dict_id == 0 {
            return Err(BAD_SHARED);
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(dict.len())
            .map_err(|_| Error::TooLarge)?;
        owned.extend_from_slice(dict);
        Ok(Self {
            bytes: owned,
            dict_id,
            dict_tag: zenhash::xxh3_128(dict),
        })
    }
}

#[cfg(feature = "encode")]
pub(super) struct GroupCompressor {
    level: i32,
    compressor: Compressor,
    frame: Vec<u8>,
    shared: Option<SharedZstdContext>,
    verify_scratch: Option<ZstdFilterScratch>,
    fallback: Option<(i32, bool, Compressor)>,
}

#[cfg(feature = "encode")]
impl GroupCompressor {
    pub(super) fn new(level: i32) -> Self {
        Self {
            level,
            compressor: Compressor::new(CompressionLevel::Level(level)),
            frame: Vec::new(),
            shared: None,
            verify_scratch: None,
            fallback: None,
        }
    }

    pub(super) fn with_dictionary(level: i32, dict: &[u8]) -> Result<Self, Error> {
        if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict.len())
            || dict[..4] != [0x37, 0xa4, 0x30, 0xec]
            || u32::from_le_bytes(dict[4..8].try_into().unwrap()) == 0
        {
            return Err(BAD_SHARED);
        }
        let compressor = Compressor::new(CompressionLevel::Level(level))
            .with_formatted_dictionary(dict)
            .map_err(|_| BAD_SHARED)?;
        let shared = if level >= VERIFY_MIN_LEVEL {
            Some(SharedZstdContext::from_dict_bytes(dict)?)
        } else {
            None
        };
        Ok(Self {
            level,
            compressor,
            frame: Vec::new(),
            shared,
            verify_scratch: None,
            fallback: None,
        })
    }

    #[cfg(test)]
    pub(super) fn compress(&mut self, out: &mut Vec<u8>, data: &[u8]) -> Result<(), Error> {
        self.compress_with_pulse(out, data, &how_far::NoPulse)
    }

    pub(super) fn compress_with_pulse(
        &mut self,
        out: &mut Vec<u8>,
        data: &[u8],
        pulse: &dyn how_far::Pulse,
    ) -> Result<(), Error> {
        if data.is_empty() || data.len() > MAX_ZSTD_GROUP_RAW_BYTES {
            return Err(Error::TooLarge);
        }
        pulse.check().map_err(|_| Error::Cancelled)?;
        let frame_start = out.len();
        if self.level < VERIFY_MIN_LEVEL {
            return Self::emit_with_compressor(
                &mut self.compressor,
                &mut self.frame,
                out,
                data,
                pulse,
            );
        }

        ZSTD_VERIFY_CHECKED.fetch_add(1, Ordering::Relaxed);
        let primary_res =
            Self::emit_with_compressor(&mut self.compressor, &mut self.frame, out, data, pulse);
        if matches!(primary_res, Err(Error::Cancelled)) {
            out.truncate(frame_start);
            return Err(Error::Cancelled);
        }
        let primary_ok = primary_res.is_ok() && self.verify_emitted(&out[frame_start..], data);
        if primary_ok {
            return Ok(());
        }

        out.truncate(frame_start);
        self.emit_verified_fallback_with_pulse(out, data, pulse)
    }

    pub(super) fn compressed_len_with_pulse(
        &mut self,
        data: &[u8],
        pulse: &dyn how_far::Pulse,
    ) -> Result<usize, Error> {
        let (_, len, blocks) =
            Self::single_segment(&mut self.compressor, &mut self.frame, data, pulse)?;
        Ok(len + blocks.len())
    }

    fn emit_with_compressor(
        compressor: &mut Compressor,
        scratch_frame: &mut Vec<u8>,
        out: &mut Vec<u8>,
        data: &[u8],
        pulse: &dyn how_far::Pulse,
    ) -> Result<(), Error> {
        let (header, len, blocks) = Self::single_segment(compressor, scratch_frame, data, pulse)?;
        out.try_reserve(len + blocks.len())
            .map_err(|_| Error::TooLarge)?;
        out.extend_from_slice(&header[..len]);
        out.extend_from_slice(blocks);
        Ok(())
    }

    fn verify_emitted(&mut self, frame: &[u8], expected: &[u8]) -> bool {
        let scratch = self
            .verify_scratch
            .get_or_insert_with(ZstdFilterScratch::default);
        matches!(
            scratch.decompress_exact(frame, expected.len(), self.shared.as_ref()),
            Ok(restored) if restored == expected
        )
    }

    #[cfg(test)]
    pub(super) fn emit_verified_fallback(
        &mut self,
        out: &mut Vec<u8>,
        data: &[u8],
    ) -> Result<(), Error> {
        self.emit_verified_fallback_with_pulse(out, data, &how_far::NoPulse)
    }

    pub(super) fn emit_verified_fallback_with_pulse(
        &mut self,
        out: &mut Vec<u8>,
        data: &[u8],
        pulse: &dyn how_far::Pulse,
    ) -> Result<(), Error> {
        let frame_start = out.len();
        let dict_passes: &[bool] = if self.shared.is_some() {
            &[true, false]
        } else {
            &[false]
        };
        for &use_dict in dict_passes {
            for &fb_level in &VERIFY_FALLBACK_LEVELS {
                pulse.check().map_err(|_| Error::Cancelled)?;
                if fb_level >= self.level {
                    continue;
                }
                let need_rebuild = !matches!(
                    self.fallback,
                    Some((lvl, d, _)) if lvl == fb_level && d == use_dict
                );
                if need_rebuild {
                    let mut comp = Compressor::new(CompressionLevel::Level(fb_level));
                    if use_dict && let Some(ctx) = self.shared.as_ref() {
                        match comp.with_formatted_dictionary(&ctx.bytes) {
                            Ok(c) => comp = c,
                            Err(_) => continue,
                        }
                    }
                    self.fallback = Some((fb_level, use_dict, comp));
                }
                let res = {
                    let (_, _, fb_comp) = self.fallback.as_mut().unwrap();
                    Self::emit_with_compressor(fb_comp, &mut self.frame, out, data, pulse)
                };
                if matches!(res, Err(Error::Cancelled)) {
                    out.truncate(frame_start);
                    return Err(Error::Cancelled);
                }
                if res.is_ok() && self.verify_emitted(&out[frame_start..], data) {
                    ZSTD_VERIFY_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                out.truncate(frame_start);
            }
        }
        // Final mathematical safety net: canonical single-segment raw Zstd frame
        // (128 KiB uncompressed blocks, block_type = 0). Always valid and exact.
        write_raw_single_segment(out, data)?;
        debug_assert!(self.verify_emitted(&out[frame_start..], data));
        ZSTD_VERIFY_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn single_segment<'a>(
        compressor: &mut Compressor,
        frame: &'a mut Vec<u8>,
        data: &[u8],
        pulse: &dyn how_far::Pulse,
    ) -> Result<([u8; 13], usize, &'a [u8]), Error> {
        if data.is_empty() || data.len() > MAX_ZSTD_GROUP_RAW_BYTES {
            return Err(Error::TooLarge);
        }
        pulse.check().map_err(|_| Error::Cancelled)?;
        frame.clear();
        let stopped = core::sync::atomic::AtomicBool::new(false);
        if compressor
            .compress_into(
                data,
                frame,
                PulseStop {
                    pulse,
                    stopped: &stopped,
                },
            )
            .is_err()
        {
            if stopped.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            return Err(Error::TooLarge);
        }
        rewrite_single_segment(frame, data.len())
    }
}

/// Emit a canonical single-segment, checksum-free RFC 8878 Zstd frame composed
/// of raw uncompressed blocks (`block_type = 0`, max 128 KiB per block).
#[cfg(feature = "encode")]
pub(super) fn write_raw_single_segment(out: &mut Vec<u8>, data: &[u8]) -> Result<(), Error> {
    if data.is_empty() || data.len() > MAX_ZSTD_GROUP_RAW_BYTES {
        return Err(Error::TooLarge);
    }
    let size = data.len() as u32;
    let (fcs_flag, fcs, fcs_len) = if size < 256 {
        (0u8, size, 1usize)
    } else if size < 65_792 {
        (1u8, size - 256, 2usize)
    } else {
        (2u8, size, 4usize)
    };
    let nblocks = data.len().div_ceil(MAX_BLOCK);
    out.try_reserve(5 + fcs_len + nblocks * 3 + data.len())
        .map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(&0xfd2f_b528u32.to_le_bytes());
    out.push(0x20 | (fcs_flag << 6));
    out.extend_from_slice(&fcs.to_le_bytes()[..fcs_len]);
    let mut off = 0usize;
    while off < data.len() {
        let take = MAX_BLOCK.min(data.len() - off);
        let last = u32::from(off + take == data.len());
        let hdr = ((take as u32) << 3) | last;
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
        out.extend_from_slice(&data[off..off + take]);
        off += take;
    }
    Ok(())
}

/// Rewrite any valid RFC 8878 Zstd frame emitted by `zenzstd` into a canonical
/// single-segment, checksum-free frame with exact `Frame_Content_Size = raw_len`.
/// Safely handles optional `Content_Checksum_flag` (4-byte trailer) if another
/// crate in the build graph unifies `zenzstd/hash`.
#[cfg(feature = "encode")]
pub(super) fn rewrite_single_segment(
    raw_frame: &[u8],
    raw_len: usize,
) -> Result<([u8; 13], usize, &[u8]), Error> {
    if raw_len == 0 || raw_len > MAX_ZSTD_GROUP_RAW_BYTES {
        return Err(Error::TooLarge);
    }
    let mut reader = ByteReader::new(raw_frame);
    if reader.u32()? != 0xfd2fb528 {
        return Err(BAD_FRAME);
    }
    let flags = reader.u8()?;
    if (flags & 0x08) != 0 {
        return Err(BAD_FRAME);
    }
    let single = (flags & 0x20) != 0;
    if !single {
        reader.u8()?; // Window descriptor.
    }
    let dict_id = reader.bytes(dictionary_id_bytes(flags))?;
    if !dict_id.is_empty() && dict_id.iter().all(|&b| b == 0) {
        return Err(BAD_FRAME);
    }
    let orig_fcs_len = match flags >> 6 {
        0 => usize::from(single),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if orig_fcs_len != 0 {
        reader.bytes(orig_fcs_len)?;
    }
    let has_checksum = (flags & 0x04) != 0;
    let rest = reader.bytes(reader.remaining())?;
    let blocks = if has_checksum {
        rest.get(..rest.len().checked_sub(4).ok_or(BAD_FRAME)?)
            .ok_or(BAD_FRAME)?
    } else {
        rest
    };
    let size = raw_len as u32;
    let (fcs_flag, fcs, fcs_len) = if size < 256 {
        (0, size, 1)
    } else if size < 65_792 {
        (1, size - 256, 2)
    } else {
        (2, size, 4)
    };
    let mut header = [0; 13];
    header[..4].copy_from_slice(&0xfd2fb528u32.to_le_bytes());
    header[4] = (flags & 0x03) | 0x20 | (fcs_flag << 6);
    let fcs_offset = 5 + dict_id.len();
    header[5..fcs_offset].copy_from_slice(dict_id);
    header[fcs_offset..fcs_offset + fcs_len].copy_from_slice(&fcs.to_le_bytes()[..fcs_len]);
    Ok((header, fcs_offset + fcs_len, blocks))
}

#[cfg(feature = "encode")]
pub(super) fn train_dictionary(samples: &[&[u8]], max_size: usize) -> Option<Vec<u8>> {
    let dict =
        zenzstd::dict::train_from_samples(samples, max_size.min(MAX_SHARED_DICT_BYTES)).ok()?;
    ((8..=MAX_SHARED_DICT_BYTES).contains(&dict.len())
        && dict[..4] == [0x37, 0xa4, 0x30, 0xec]
        && u32::from_le_bytes(dict[4..8].try_into().unwrap()) != 0)
        .then_some(dict)
}

fn dictionary_id_bytes(descriptor: u8) -> usize {
    match descriptor & 3 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    }
}

fn frame_size(
    frame: &[u8],
    lower: usize,
    upper: usize,
    expected_dict_id: Option<u32>,
) -> Result<usize, Error> {
    // Single segment makes the frame's content size its entire window. Zero
    // checksum bits restrict the lab grammar to one frame without a checksum.
    let mut r = ByteReader::new(frame);
    if r.u32()? != 0xfd2fb528 {
        return Err(BAD_FRAME);
    }
    let descriptor = r.u8()?;
    let dict_id_flag = descriptor & 3;
    if (descriptor & 0x3c) != 0x20 {
        return Err(BAD_FRAME);
    }
    let did_bytes = r.bytes(dictionary_id_bytes(descriptor))?;
    if dict_id_flag != 0 {
        let mut frame_dict_id = 0u32;
        for (i, &b) in did_bytes.iter().enumerate() {
            frame_dict_id |= u32::from(b) << (8 * i);
        }
        if frame_dict_id == 0 || expected_dict_id != Some(frame_dict_id) {
            return Err(BAD_FRAME);
        }
    }
    let size = match descriptor >> 6 {
        0 => u64::from(r.u8()?),
        1 => u64::from(r.u16()?) + 256,
        2 => u64::from(r.u32()?),
        _ => u64::from_le_bytes(r.bytes(8)?.try_into().unwrap()),
    };
    if size < lower as u64 || size > upper as u64 || size > MAX_ZSTD_GROUP_RAW_BYTES as u64 {
        return Err(BAD_FRAME);
    }
    let size = size as usize;
    if frame.len() > size + size / 256 + 96 {
        return Err(BAD_FRAME);
    }
    let max_block = size.min(MAX_BLOCK);
    loop {
        let [lo, mid, hi] = r.bytes(3)?.try_into().unwrap();
        let header = u32::from_le_bytes([lo, mid, hi, 0]);
        let span = (header >> 3) as usize;
        let kind = (header >> 1) & 3;
        if span > max_block || kind == 3 {
            return Err(BAD_FRAME);
        }
        r.bytes(if kind == 1 { 1 } else { span })?;
        if header & 1 != 0 {
            break;
        }
    }
    if r.remaining() != 0 {
        return Err(BAD_FRAME);
    }
    Ok(size)
}

#[derive(Default)]
pub(crate) struct ZstdFilterScratch {
    pub(super) data: Vec<u8>,
    pub(super) filter: super::registry::FilterScratch,
    decoder: Option<zenzstd::Decompressor>,
    dict_decoder: Option<(u128, zenzstd::Decompressor)>,
}

impl ZstdFilterScratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        if self.decoder.is_some() || self.dict_decoder.is_some() {
            // External zstd decompressors retain opaque history state; signal
            // unbounded so ROI caches evict zstd scratch between requests.
            return usize::MAX;
        }
        self.data
            .capacity()
            .saturating_add(self.filter.retained_bytes())
    }

    #[cfg(feature = "encode")]
    pub(super) fn decompress_exact(
        &mut self,
        frame: &[u8],
        expected: usize,
        shared: Option<&SharedZstdContext>,
    ) -> Result<&mut [u8], Error> {
        self.decompress_bounded(frame, expected, expected, shared)
    }

    pub(super) fn decompress_bounded(
        &mut self,
        frame: &[u8],
        lower: usize,
        upper: usize,
        shared: Option<&SharedZstdContext>,
    ) -> Result<&mut [u8], Error> {
        let expected_dict_id = shared.map(|ctx| ctx.dict_id);
        let size = frame_size(frame, lower, upper, expected_dict_id)?;
        if self.data.capacity() < size {
            self.data = Vec::new();
        }
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| Error::TooLarge)?;
        self.data.resize(size, 0);
        let actual = self.decompress_into_data(frame, shared)?;
        if actual != size {
            return Err(BAD_FRAME);
        }
        Ok(&mut self.data[..size])
    }

    fn decompress_into_data(
        &mut self,
        frame: &[u8],
        shared: Option<&SharedZstdContext>,
    ) -> Result<usize, Error> {
        let decoder = if frame[4] & 3 == 0 {
            self.decoder.get_or_insert_with(zenzstd::Decompressor::new)
        } else {
            let ctx = shared.ok_or(BAD_FRAME)?;
            if !matches!(&self.dict_decoder, Some((tag, _)) if *tag == ctx.dict_tag) {
                let decoder = zenzstd::Decompressor::new()
                    .with_dictionary_bytes(&ctx.bytes)
                    .map_err(|_| BAD_SHARED)?;
                self.dict_decoder = Some((ctx.dict_tag, decoder));
            }
            &mut self.dict_decoder.as_mut().unwrap().1
        };
        // The group record holds exactly one frame: reject trailing or
        // concatenated frames, which the decompressor would otherwise accept.
        let out = decoder
            .decompress(frame, &mut self.data[..], zenzstd::Unstoppable)
            .map_err(|_| BAD_FRAME)?;
        if out.input_consumed() != frame.len() {
            return Err(BAD_FRAME);
        }
        Ok(out.output_written())
    }
}
