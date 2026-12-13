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
            dict_tag: zenhash::xxh3_128(dict),
        })
    }

    /// Encode a framed V4 `SharedZstdContext` head field (`varint(blob.len())` +
    /// `flags = 0x01` + `varint(dict.len())` + formatted RFC 8878 dictionary).
    #[cfg(feature = "encode")]
    pub(crate) fn encode_dict_field(dict: &[u8]) -> Result<Vec<u8>, Error> {
        if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict.len())
            || dict[..4] != [0x37, 0xa4, 0x30, 0xec]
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
use zenzstd::{CompressionLevel, Compressor, Unstoppable};

#[cfg(feature = "encode")]
pub(super) struct GroupCompressor {
    compressor: Compressor,
    frame: Vec<u8>,
}

#[cfg(feature = "encode")]
impl GroupCompressor {
    pub(super) fn new(level: i32) -> Self {
        Self {
            compressor: Compressor::new(CompressionLevel::Level(level)),
            frame: Vec::new(),
        }
    }

    pub(super) fn with_dictionary(level: i32, dict: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            compressor: Compressor::new(CompressionLevel::Level(level))
                .with_formatted_dictionary(dict)
                .map_err(|_| BAD_SHARED)?,
            frame: Vec::new(),
        })
    }

    pub(super) fn compress(&mut self, out: &mut Vec<u8>, data: &[u8]) -> Result<(), Error> {
        let (header, len, blocks) = self.single_segment(data)?;
        out.try_reserve(len + blocks.len())
            .map_err(|_| Error::TooLarge)?;
        out.extend_from_slice(&header[..len]);
        out.extend_from_slice(blocks);
        Ok(())
    }

    pub(super) fn compressed_len(&mut self, data: &[u8]) -> Result<usize, Error> {
        let (_, len, blocks) = self.single_segment(data)?;
        Ok(len + blocks.len())
    }

    fn single_segment(&mut self, data: &[u8]) -> Result<([u8; 13], usize, &[u8]), Error> {
        if data.is_empty() || data.len() > MAX_ZSTD_GROUP_RAW_BYTES {
            return Err(Error::TooLarge);
        }
        self.frame.clear();
        self.compressor
            .compress_into(data, &mut self.frame, Unstoppable)
            .map_err(|_| Error::TooLarge)?;
        rewrite_single_segment(&self.frame, data.len())
    }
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
    (dict.len() <= MAX_SHARED_DICT_BYTES).then_some(dict)
}

fn dictionary_id_bytes(descriptor: u8) -> usize {
    match descriptor & 3 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    }
}

fn frame_size(frame: &[u8], lower: usize, upper: usize, allow_dict: bool) -> Result<usize, Error> {
    // Single segment makes the frame's content size its entire window. Zero
    // checksum bits restrict the lab grammar to one frame without a checksum.
    let mut r = ByteReader::new(frame);
    if r.u32()? != 0xfd2fb528 {
        return Err(BAD_FRAME);
    }
    let descriptor = r.u8()?;
    let dict_id_flag = descriptor & 3;
    if (descriptor & 0x3c) != 0x20 || (!allow_dict && dict_id_flag != 0) {
        return Err(BAD_FRAME);
    }
    r.bytes(dictionary_id_bytes(descriptor))?;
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
    data: Vec<u8>,
    row_ring: Vec<u8>,
    decoder: Option<zenzstd::Decompressor>,
    dict_decoder: Option<(u128, zenzstd::Decompressor)>,
}

impl ZstdFilterScratch {
    pub(super) fn decompress_exact(
        &mut self,
        frame: &[u8],
        expected: usize,
        shared: Option<&SharedZstdContext>,
    ) -> Result<&mut [u8], Error> {
        self.decompress_bounded(frame, expected, expected, shared)
    }

    pub(super) fn decompress_exact_with_ring(
        &mut self,
        frame: &[u8],
        expected: usize,
        ring_len: usize,
        shared: Option<&SharedZstdContext>,
    ) -> Result<(&mut [u8], &mut [u8]), Error> {
        let allow_dict = shared.is_some();
        let size = frame_size(frame, expected, expected, allow_dict)?;
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| Error::TooLarge)?;
        self.data.resize(size, 0);
        self.row_ring
            .try_reserve_exact(ring_len.saturating_sub(self.row_ring.len()))
            .map_err(|_| Error::TooLarge)?;
        self.row_ring.resize(ring_len, 0);
        self.row_ring.fill(0);
        let actual = self.decompress_into_data(frame, shared)?;
        if actual != size {
            return Err(BAD_FRAME);
        }
        Ok((&mut self.data[..size], &mut self.row_ring[..ring_len]))
    }

    fn decompress_bounded(
        &mut self,
        frame: &[u8],
        lower: usize,
        upper: usize,
        shared: Option<&SharedZstdContext>,
    ) -> Result<&mut [u8], Error> {
        let allow_dict = shared.is_some();
        let size = frame_size(frame, lower, upper, allow_dict)?;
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
