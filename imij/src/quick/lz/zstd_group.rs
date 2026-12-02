//! Bounded single-segment Zstd group frames and optional shared V4 dictionary
//! / global-palette context.

use alloc::vec::Vec;

use super::entropy::MAX_TABLES;
#[cfg(feature = "lab-zstd")]
use super::entropy::{Histogram, Symbol, TABLES_PER_GROUP};
#[cfg(feature = "lab-zstd")]
use crate::put_varint;
use crate::{ByteReader, Error};

const BAD_FRAME: Error = Error::Corrupt("experimental LZ Zstd frame");
const BAD_STREAM: Error = Error::Corrupt("experimental LZ Zstd symbol stream");
const BAD_SHARED: Error = Error::Corrupt("experimental LZ Zstd shared context");
const MAX_BLOCK: usize = 128 * 1024;
pub(crate) const MAX_SHARED_DICT_BYTES: usize = 64 * 1024;

const SHARED_FLAG_PALETTE: u8 = 1;
const SHARED_FLAG_DICT: u8 = 2;

/// Immutable file-level Zstd context carried in the V4 numeric setup head
/// (`H_ZSTD_DICT_LAB`) and shared across parallel group decoders.
pub(crate) struct SharedZstdContext {
    pub(crate) palette: Option<([[u8; 3]; 256], usize)>,
    pub(crate) dict_bytes: Option<Vec<u8>>,
    pub(crate) dict_tag: u64,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl SharedZstdContext {
    pub(crate) fn parse(r: &mut ByteReader<'_>) -> Result<Self, Error> {
        let flags = r.u8()?;
        if flags == 0 || (flags & !(SHARED_FLAG_PALETTE | SHARED_FLAG_DICT)) != 0 {
            return Err(BAD_SHARED);
        }
        let palette = if flags & SHARED_FLAG_PALETTE != 0 {
            let pal_len = r.u8()? as usize + 1;
            let raw = r.bytes(pal_len * 3)?;
            let mut pal = [[0u8; 3]; 256];
            for (dst, &src) in pal[..pal_len].iter_mut().zip(raw.as_chunks::<3>().0) {
                *dst = src;
            }
            Some((pal, pal_len))
        } else {
            None
        };
        let (dict_bytes, dict_tag) = if flags & SHARED_FLAG_DICT != 0 {
            let raw_len = r.var_usize()?;
            if !(8..=MAX_SHARED_DICT_BYTES).contains(&raw_len) {
                return Err(BAD_SHARED);
            }
            let zstd_len = r.var_usize()?;
            let frame = r.bytes(zstd_len)?;
            let mut scratch = Scratch::default();
            let raw = scratch.decompress_exact(frame, raw_len, None)?;
            // Formatted Zstd dictionary magic (0xEC30A437 LE) required for
            // interop between C libzstd and pure-Rust zenzstd.
            if raw.len() < 8 || raw[..4] != [0x37, 0xa4, 0x30, 0xec] {
                return Err(BAD_SHARED);
            }
            let dict = raw.to_vec();
            let tag = fnv1a_64(&dict) ^ ((dict.len() as u64) << 32);
            (Some(dict), tag)
        } else {
            (None, 0)
        };
        Ok(Self {
            palette,
            dict_bytes,
            dict_tag,
        })
    }

    #[cfg(feature = "lab-zstd")]
    pub(crate) fn encode(
        out: &mut Vec<u8>,
        palette: Option<&[[u8; 3]]>,
        dict_bytes: Option<&[u8]>,
        level: i32,
    ) -> Result<(), Error> {
        let mut flags = 0u8;
        if palette.is_some() {
            flags |= SHARED_FLAG_PALETTE;
        }
        if dict_bytes.is_some() {
            flags |= SHARED_FLAG_DICT;
        }
        if flags == 0 {
            return Err(Error::InvalidInput("empty shared Zstd context"));
        }
        out.push(flags);
        if let Some(pal) = palette {
            if pal.is_empty() || pal.len() > 256 {
                return Err(Error::InvalidInput("shared palette length"));
            }
            out.push((pal.len() - 1) as u8);
            for &[r, g, b] in pal {
                out.extend_from_slice(&[r, g, b]);
            }
        }
        if let Some(dict) = dict_bytes {
            if !(8..=MAX_SHARED_DICT_BYTES).contains(&dict.len()) {
                return Err(Error::InvalidInput("shared Zstd dict size"));
            }
            let mut comp = GroupCompressor::new(level.clamp(1, 15))?;
            let mut zstd_frame = Vec::new();
            comp.compress(&mut zstd_frame, dict)?;
            put_varint(out, dict.len() as u64);
            put_varint(out, zstd_frame.len() as u64);
            out.extend_from_slice(&zstd_frame);
        }
        Ok(())
    }
}

#[cfg(feature = "lab-zstd")]
pub(super) fn write(
    out: &mut Vec<u8>,
    symbols: &[Symbol],
    hist: &[Histogram],
    literals: bool,
    level: i32,
) -> Result<(), Error> {
    let mut lengths = [0; MAX_TABLES];
    for (table, (count, bins)) in lengths.iter_mut().zip(hist).enumerate() {
        if !(literals && table.is_multiple_of(TABLES_PER_GROUP)) {
            *count = bins.iter().sum::<u64>() as usize;
        }
    }
    let mut data = Vec::new();
    let mut positions = [0; MAX_TABLES];
    let mut size = 0;
    for (&count, position) in lengths[..hist.len()].iter().zip(&mut positions) {
        put_varint(&mut data, count as u64);
        *position = size;
        size += count;
    }
    let header = data.len();
    data.resize(header + size, 0);
    for &Symbol { table, value } in symbols {
        if lengths[table] != 0 {
            data[header + positions[table]] = value;
            positions[table] += 1;
        }
    }
    compress_raw(out, &data, level)
}

#[cfg(feature = "lab-zstd")]
pub(super) struct GroupCompressor {
    encoder: zstd::bulk::Compressor<'static>,
    uses_dict: bool,
}

#[cfg(feature = "lab-zstd")]
impl GroupCompressor {
    pub(super) fn new(level: i32) -> Result<Self, Error> {
        let mut encoder = zstd::bulk::Compressor::new(level).map_err(|_| Error::TooLarge)?;
        encoder
            .set_parameter(zstd::zstd_safe::CParameter::WindowLog(21))
            .map_err(|_| Error::InvalidInput("experimental LZ Zstd window"))?;
        Ok(Self {
            encoder,
            uses_dict: false,
        })
    }

    pub(super) fn with_dictionary(level: i32, dict: &[u8]) -> Result<Self, Error> {
        let mut encoder =
            zstd::bulk::Compressor::with_dictionary(level, dict).map_err(|_| Error::TooLarge)?;
        encoder
            .set_parameter(zstd::zstd_safe::CParameter::WindowLog(21))
            .map_err(|_| Error::InvalidInput("experimental LZ Zstd window"))?;
        Ok(Self {
            encoder,
            uses_dict: true,
        })
    }

    pub(super) fn compress(&mut self, out: &mut Vec<u8>, data: &[u8]) -> Result<(), Error> {
        let frame = self.encoder.compress(data).map_err(|_| Error::TooLarge)?;
        frame_size(&frame, data.len(), data.len(), self.uses_dict)?;
        out.extend_from_slice(&frame);
        Ok(())
    }

    pub(super) fn compressed_len(&mut self, data: &[u8]) -> Result<usize, Error> {
        let frame = self.encoder.compress(data).map_err(|_| Error::TooLarge)?;
        frame_size(&frame, data.len(), data.len(), self.uses_dict)?;
        Ok(frame.len())
    }
}

#[cfg(feature = "lab-zstd")]
pub(super) fn train_dictionary(samples: &[&[u8]], max_size: usize) -> Option<Vec<u8>> {
    if samples.len() < 4 || max_size < 1024 {
        return None;
    }
    let dict = zstd::dict::from_samples(samples, max_size.min(MAX_SHARED_DICT_BYTES)).ok()?;
    if dict.len() < 8 || dict.len() > MAX_SHARED_DICT_BYTES || dict[..4] != [0x37, 0xa4, 0x30, 0xec]
    {
        return None;
    }
    // Verify zenzstd compatibility when compiled with lab-zenzstd (and ensure
    // well-formed dictionary tables unconditionally).
    #[cfg(feature = "lab-zenzstd")]
    if zenzstd::decoding::dictionary::Dictionary::decode_dict(&dict).is_err() {
        return None;
    }
    Some(dict)
}

#[cfg(feature = "lab-zstd")]
pub(super) fn compress_raw(out: &mut Vec<u8>, data: &[u8], level: i32) -> Result<(), Error> {
    let mut comp = GroupCompressor::new(level)?;
    comp.compress(out, data)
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
    let dict_id_bytes = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    if dict_id_bytes != 0 {
        r.bytes(dict_id_bytes)?;
    }
    let size = match descriptor >> 6 {
        0 => u64::from(r.u8()?),
        1 => u64::from(r.u16()?) + 256,
        2 => u64::from(r.u32()?),
        _ => u64::from_le_bytes(r.bytes(8)?.try_into().unwrap()),
    };
    if size < lower as u64 || size > upper as u64 {
        return Err(BAD_FRAME);
    }
    let size = size as usize;
    if frame.len() > size + size / 256 + 96 {
        return Err(BAD_FRAME);
    }
    loop {
        let [lo, mid, hi] = r.bytes(3)?.try_into().unwrap();
        let header = u32::from_le_bytes([lo, mid, hi, 0]);
        let span = (header >> 3) as usize;
        let kind = (header >> 1) & 3;
        if span > MAX_BLOCK || kind == 3 {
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
pub(crate) struct Scratch {
    data: Vec<u8>,
    row_ring: Vec<u8>,
    #[cfg(not(feature = "lab-zenzstd"))]
    decoder: Option<zstd::bulk::Decompressor<'static>>,
    #[cfg(not(feature = "lab-zenzstd"))]
    dict_decoder: Option<(u64, zstd::bulk::Decompressor<'static>)>,
    #[cfg(feature = "lab-zenzstd")]
    decoder: Option<zenzstd::decoding::FrameDecoder>,
    #[cfg(feature = "lab-zenzstd")]
    dict_decoder: Option<(u64, zenzstd::decoding::FrameDecoder)>,
}

impl Scratch {
    pub(super) fn read(
        &mut self,
        input: &mut ByteReader<'_>,
        tables: usize,
        pixels: usize,
    ) -> Result<Reader<'_>, Error> {
        let frame = input.bytes(input.remaining())?;
        let data = self.decompress_bounded(frame, tables, 4 * pixels + 3 * tables, None)?;
        Reader::new(data, tables, pixels)
    }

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
        let allow_dict = shared.and_then(|s| s.dict_bytes.as_ref()).is_some();
        let size = frame_size(frame, expected, expected, allow_dict)?;
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| Error::TooLarge)?;
        self.data.resize(size, 0);
        self.row_ring
            .try_reserve_exact(ring_len.saturating_sub(self.row_ring.len()))
            .map_err(|_| Error::TooLarge)?;
        self.row_ring.resize(ring_len, 0);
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
        let allow_dict = shared.and_then(|s| s.dict_bytes.as_ref()).is_some();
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
        let frame_has_dict = frame.get(4).is_some_and(|&d| (d & 3) != 0);
        if frame_has_dict {
            let ctx = shared.ok_or(BAD_FRAME)?;
            let dict = ctx.dict_bytes.as_deref().ok_or(BAD_FRAME)?;
            let tag = ctx.dict_tag;
            #[cfg(not(feature = "lab-zenzstd"))]
            {
                let need_new = !matches!(&self.dict_decoder, Some((t, _)) if *t == tag);
                if need_new {
                    let dec =
                        zstd::bulk::Decompressor::with_dictionary(dict).map_err(|_| BAD_FRAME)?;
                    self.dict_decoder = Some((tag, dec));
                }
                return self
                    .dict_decoder
                    .as_mut()
                    .unwrap()
                    .1
                    .decompress_to_buffer(frame, &mut self.data[..])
                    .map_err(|_| BAD_FRAME);
            }
            #[cfg(feature = "lab-zenzstd")]
            {
                let need_new = !matches!(&self.dict_decoder, Some((t, _)) if *t == tag);
                if need_new {
                    let parsed = zenzstd::decoding::dictionary::Dictionary::decode_dict(dict)
                        .map_err(|_| BAD_FRAME)?;
                    let mut dec = zenzstd::decoding::FrameDecoder::new();
                    dec.add_dict(parsed).map_err(|_| BAD_FRAME)?;
                    self.dict_decoder = Some((tag, dec));
                }
                return self
                    .dict_decoder
                    .as_mut()
                    .unwrap()
                    .1
                    .decode_all(frame, &mut self.data[..])
                    .map_err(|_| BAD_FRAME);
            }
        }
        #[cfg(not(feature = "lab-zenzstd"))]
        {
            if self.decoder.is_none() {
                self.decoder = Some(zstd::bulk::Decompressor::new().map_err(|_| Error::TooLarge)?);
            }
            self.decoder
                .as_mut()
                .unwrap()
                .decompress_to_buffer(frame, &mut self.data[..])
                .map_err(|_| BAD_FRAME)
        }
        #[cfg(feature = "lab-zenzstd")]
        {
            self.decoder
                .get_or_insert_with(zenzstd::decoding::FrameDecoder::new)
                .decode_all(frame, &mut self.data[..])
                .map_err(|_| BAD_FRAME)
        }
    }
}

pub(super) struct Reader<'a> {
    streams: [&'a [u8]; MAX_TABLES],
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8], tables: usize, pixels: usize) -> Result<Self, Error> {
        let mut reader = ByteReader::new(data);
        let mut counts = [0; MAX_TABLES];
        for count in &mut counts[..tables] {
            *count = reader.var_usize()?;
            if *count > pixels {
                return Err(BAD_STREAM);
            }
        }
        let mut streams = [&[][..]; MAX_TABLES];
        for (stream, count) in streams[..tables].iter_mut().zip(counts) {
            *stream = reader.bytes(count)?;
        }
        if reader.remaining() != 0 {
            return Err(BAD_STREAM);
        }
        Ok(Self { streams })
    }

    pub(super) fn read(&mut self, table: usize) -> Result<u8, Error> {
        let stream = &mut self.streams[table];
        let (&next, rest) = stream.split_first().ok_or(BAD_STREAM)?;
        *stream = rest;
        Ok(next)
    }

    pub(super) fn take_plane(&mut self, table: usize, pixels: usize) -> Result<&'a [u8], Error> {
        let plane = core::mem::take(&mut self.streams[table]);
        if plane.len() != pixels {
            return Err(BAD_STREAM);
        }
        Ok(plane)
    }

    pub(super) fn finish(&self) -> Result<(), Error> {
        if self.streams.iter().any(|stream| !stream.is_empty()) {
            return Err(BAD_STREAM);
        }
        Ok(())
    }
}
