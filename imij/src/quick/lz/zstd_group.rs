//! A bounded Zstd frame over the native group's byte-symbol streams.

use alloc::vec::Vec;

use super::entropy::MAX_TABLES;
#[cfg(feature = "lab-zstd")]
use super::entropy::{Histogram, Symbol, TABLES_PER_GROUP};
#[cfg(feature = "lab-zstd")]
use crate::put_varint;
use crate::{ByteReader, Error};

const BAD_FRAME: Error = Error::Corrupt("experimental LZ Zstd frame");
const BAD_STREAM: Error = Error::Corrupt("experimental LZ Zstd symbol stream");
const MAX_BLOCK: usize = 128 * 1024;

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
}

#[cfg(feature = "lab-zstd")]
impl GroupCompressor {
    pub(super) fn new(level: i32) -> Result<Self, Error> {
        let mut encoder = zstd::bulk::Compressor::new(level).map_err(|_| Error::TooLarge)?;
        encoder
            .set_parameter(zstd::zstd_safe::CParameter::WindowLog(21))
            .map_err(|_| Error::InvalidInput("experimental LZ Zstd window"))?;
        Ok(Self { encoder })
    }

    pub(super) fn compress(&mut self, out: &mut Vec<u8>, data: &[u8]) -> Result<(), Error> {
        let frame = self.encoder.compress(data).map_err(|_| Error::TooLarge)?;
        frame_size(&frame, data.len(), data.len())?;
        out.extend_from_slice(&frame);
        Ok(())
    }

    pub(super) fn compressed_len(&mut self, data: &[u8]) -> Result<usize, Error> {
        let frame = self.encoder.compress(data).map_err(|_| Error::TooLarge)?;
        frame_size(&frame, data.len(), data.len())?;
        Ok(frame.len())
    }
}

#[cfg(feature = "lab-zstd")]
pub(super) fn compress_raw(out: &mut Vec<u8>, data: &[u8], level: i32) -> Result<(), Error> {
    let mut comp = GroupCompressor::new(level)?;
    comp.compress(out, data)
}

fn frame_size(frame: &[u8], lower: usize, upper: usize) -> Result<usize, Error> {
    // Single segment makes the frame's content size its entire window. Zero
    // dictionary-id and checksum bits restrict the lab grammar to one frame
    // without an external dictionary or a checksum.
    let mut r = ByteReader::new(frame);
    if r.u32()? != 0xfd2fb528 {
        return Err(BAD_FRAME);
    }
    let descriptor = r.u8()?;
    if descriptor & 0x3f != 0x20 {
        return Err(BAD_FRAME);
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
    #[cfg(feature = "lab-zenzstd")]
    decoder: Option<zenzstd::decoding::FrameDecoder>,
}

impl Scratch {
    pub(super) fn read(
        &mut self,
        input: &mut ByteReader<'_>,
        tables: usize,
        pixels: usize,
    ) -> Result<Reader<'_>, Error> {
        let frame = input.bytes(input.remaining())?;
        let data = self.decompress_bounded(frame, tables, 4 * pixels + 3 * tables)?;
        Reader::new(data, tables, pixels)
    }

    pub(super) fn decompress_exact(
        &mut self,
        frame: &[u8],
        expected: usize,
    ) -> Result<&mut [u8], Error> {
        self.decompress_bounded(frame, expected, expected)
    }

    pub(super) fn decompress_exact_with_ring(
        &mut self,
        frame: &[u8],
        expected: usize,
        ring_len: usize,
    ) -> Result<(&mut [u8], &mut [u8]), Error> {
        let size = frame_size(frame, expected, expected)?;
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| Error::TooLarge)?;
        self.data.resize(size, 0);
        self.row_ring
            .try_reserve_exact(ring_len.saturating_sub(self.row_ring.len()))
            .map_err(|_| Error::TooLarge)?;
        self.row_ring.resize(ring_len, 0);
        #[cfg(not(feature = "lab-zenzstd"))]
        let actual = {
            if self.decoder.is_none() {
                self.decoder = Some(zstd::bulk::Decompressor::new().map_err(|_| Error::TooLarge)?);
            }
            self.decoder
                .as_mut()
                .unwrap()
                .decompress_to_buffer(frame, &mut self.data[..])
                .map_err(|_| BAD_FRAME)?
        };
        #[cfg(feature = "lab-zenzstd")]
        let actual = self
            .decoder
            .get_or_insert_with(zenzstd::decoding::FrameDecoder::new)
            .decode_all(frame, &mut self.data[..])
            .map_err(|_| BAD_FRAME)?;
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
    ) -> Result<&mut [u8], Error> {
        let size = frame_size(frame, lower, upper)?;
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| Error::TooLarge)?;
        self.data.resize(size, 0);
        #[cfg(not(feature = "lab-zenzstd"))]
        let actual = {
            if self.decoder.is_none() {
                self.decoder = Some(zstd::bulk::Decompressor::new().map_err(|_| Error::TooLarge)?);
            }
            self.decoder
                .as_mut()
                .unwrap()
                .decompress_to_buffer(frame, &mut self.data[..])
                .map_err(|_| BAD_FRAME)?
        };
        #[cfg(feature = "lab-zenzstd")]
        let actual = self
            .decoder
            .get_or_insert_with(zenzstd::decoding::FrameDecoder::new)
            .decode_all(frame, &mut self.data[..])
            .map_err(|_| BAD_FRAME)?;
        if actual != size {
            return Err(BAD_FRAME);
        }
        Ok(&mut self.data[..size])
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
