//! A V4 trailing unit directory backed by caller-owned seekable scratch.

use super::spool::{REPLAY_BYTES, Spool};
use super::{
    GroupEncodeConfig, GroupRect, NativeGroupEncodeSession as GroupEncodeSession, StreamEncodeError,
};
use crate::v4::object::{append_object_parts, object_len};
use crate::v4::{DirectoryPlacement, Entry, EntryKind, ObjectIntegrity, SetupContext, TileOrder};
use crate::{ByteReader, Coding, DecodeSpeed, Error, HashAlgorithm, ImageInfo, Metadata};
use std::io::{Read, Seek, Write};

const TILE_BEGIN: u64 = crate::registry::TILE_BEGIN;
const TILE_END: u64 = crate::registry::TILE_END;
const UNIT_STRIPE: u64 = crate::registry::UNIT_STRIPE;
const OBJECT_TRAILER: u64 = ObjectIntegrity::Objects.trailer_len() as u64;

pub(super) fn encode_varint_arr(mut value: u64) -> ([u8; 10], usize) {
    let mut out = [0u8; 10];
    let mut used = 0;
    loop {
        out[used] = (value & 127) as u8;
        value >>= 7;
        if value != 0 {
            out[used] |= 128;
        }
        used += 1;
        if value == 0 {
            break;
        }
    }
    (out, used)
}

pub(super) fn v4_object_len_u64(kind: u64, body_len: u64) -> Result<u64, Error> {
    let length = body_len
        .checked_add(OBJECT_TRAILER)
        .ok_or(Error::TooLarge)?;
    (crate::varint_len(kind) as u64)
        .checked_add(crate::varint_len(length) as u64)
        .and_then(|n| n.checked_add(length))
        .ok_or(Error::TooLarge)
}

pub(super) fn v4_tile_begin_len(tile_id: u64) -> Result<u64, Error> {
    v4_object_len_u64(TILE_BEGIN, crate::varint_len(tile_id) as u64)
}

pub(super) fn v4_tile_end_len(
    tile_id: u64,
    tile_bytes_before_end: u64,
    child_count: u64,
) -> Result<u64, Error> {
    let body_len = (crate::varint_len(tile_id) as u64)
        .checked_add(crate::varint_len(tile_bytes_before_end) as u64)
        .and_then(|n| n.checked_add(crate::varint_len(child_count) as u64))
        .ok_or(Error::TooLarge)?;
    v4_object_len_u64(TILE_END, body_len)
}

pub(super) fn v4_unit_len_from_entropy(group_id: u64, entropy_len: u64) -> Result<u64, Error> {
    let body_len = (crate::varint_len(group_id) as u64)
        .checked_add(entropy_len)
        .ok_or(Error::TooLarge)?;
    v4_object_len_u64(UNIT_STRIPE, body_len)
}

pub(super) fn extract_entropy_body(encoded: &[u8], start: usize) -> Result<&[u8], Error> {
    let mut r = ByteReader::new(&encoded[start..]);
    if r.varint()? != UNIT_STRIPE {
        return Err(Error::Corrupt("numeric encoder record kind"));
    }
    let length = r.var_usize()?;
    let entropy = r.bytes(length)?;
    if r.remaining() != 0 {
        return Err(Error::Corrupt("numeric encoder record extent"));
    }
    Ok(entropy)
}

pub(super) fn build_v4_prefix(
    info: ImageInfo,
    meta: &Metadata,
    cfg: GroupEncodeConfig,
    checksum: Option<(u8, HashAlgorithm)>,
) -> Result<(GroupEncodeSession, Vec<u8>, Vec<u8>, SetupContext), Error> {
    GroupEncodeSession::check_working(&info, meta, cfg)?;
    let grid_x = u64::from(info.width.div_ceil(cfg.columns));
    let (mut core, head) = GroupEncodeSession::nested(info.clone(), cfg)?;
    core.consume_output(0)?;
    if head.len() > 64 << 10 {
        return Err(Error::TooLarge);
    }
    let checks = crate::v4::OwnedChecks::from_integrity(ObjectIntegrity::Objects).unwrap();
    let mut setup_body = Vec::new();
    setup_body
        .try_reserve_exact(
            head.len()
                .checked_add(40 + checks.bytes().len())
                .ok_or(Error::TooLarge)?,
        )
        .map_err(|_| Error::TooLarge)?;
    for value in [grid_x, 1u64, TileOrder::Raster.wire_value()] {
        crate::put_varint(&mut setup_body, value);
    }
    setup_body.extend_from_slice(&head);
    setup_body.extend_from_slice(checks.bytes());
    let context = SetupContext::from_image_declaration(&info, Coding::Lossless, None, &setup_body)?;
    let mut setup = Vec::new();
    setup
        .try_reserve_exact(setup_body.len() + 12)
        .map_err(|_| Error::TooLarge)?;
    crate::put_varint(&mut setup, setup_body.len() as u64);
    setup.extend_from_slice(&setup_body);
    crate::v4::append_directory_prefix(&mut setup, DirectoryPlacement::Tail, 0, None, 1)?;
    let features = crate::v1::head_features(&info, &head);
    let mut prefix = Vec::new();
    crate::container::write_group_head_features(
        &mut prefix,
        &info,
        meta,
        Coding::Lossless,
        None,
        DecodeSpeed::default(),
        features,
        crate::parse::header::HEADER_VERSION,
    )?;
    if let Some((piece_log2, algo)) = checksum {
        prefix = crate::container::with_extension(
            prefix,
            crate::checksum::EXT_CHECKSUM,
            Some(&[piece_log2, algo.wire()]),
        )?;
    }
    prefix
        .try_reserve_exact(5usize.checked_add(setup.len()).ok_or(Error::TooLarge)?)
        .map_err(|_| Error::TooLarge)?;
    prefix.extend_from_slice(b"DATA\0");
    prefix.extend_from_slice(&setup);
    Ok((core, prefix, setup_body, context))
}

pub(super) fn append_tile_begin(
    out: &mut Vec<u8>,
    tile_id: u64,
    context: SetupContext,
) -> Result<u64, Error> {
    let (id_bytes, id_len) = encode_varint_arr(tile_id);
    let max_len = object_len(TILE_BEGIN, id_len, ObjectIntegrity::Objects)? as u64;
    append_object_parts(
        out,
        TILE_BEGIN,
        &[&id_bytes[..id_len]],
        ObjectIntegrity::Objects,
        context,
        max_len,
    )?;
    Ok(max_len)
}

pub(super) fn append_tile_end(
    out: &mut Vec<u8>,
    tile_id: u64,
    tile_bytes_before_end: u64,
    child_count: u64,
    context: SetupContext,
) -> Result<u64, Error> {
    let (id_bytes, id_len) = encode_varint_arr(tile_id);
    let (len_bytes, len_len) = encode_varint_arr(tile_bytes_before_end);
    let (cnt_bytes, cnt_len) = encode_varint_arr(child_count);
    let body_len = id_len + len_len + cnt_len;
    let max_len = object_len(TILE_END, body_len, ObjectIntegrity::Objects)? as u64;
    append_object_parts(
        out,
        TILE_END,
        &[
            &id_bytes[..id_len],
            &len_bytes[..len_len],
            &cnt_bytes[..cnt_len],
        ],
        ObjectIntegrity::Objects,
        context,
        max_len,
    )?;
    Ok(max_len)
}

pub(super) fn write_tile_begin(
    writer: &mut impl Write,
    tile_id: u64,
    context: SetupContext,
) -> Result<u64, StreamEncodeError> {
    let mut buf = Vec::new();
    let len = append_tile_begin(&mut buf, tile_id, context)?;
    writer.write_all(&buf)?;
    Ok(len)
}

pub(super) fn write_tile_end(
    writer: &mut impl Write,
    tile_id: u64,
    tile_bytes_before_end: u64,
    child_count: u64,
    context: SetupContext,
) -> Result<u64, StreamEncodeError> {
    let mut buf = Vec::new();
    let len = append_tile_end(
        &mut buf,
        tile_id,
        tile_bytes_before_end,
        child_count,
        context,
    )?;
    writer.write_all(&buf)?;
    Ok(len)
}

pub(super) fn stream_unit_object(
    writer: &mut impl Write,
    group_id: u64,
    entropy_len: u64,
    context: SetupContext,
    mut read_chunk: impl FnMut(&mut [u8]) -> Result<(), StreamEncodeError>,
) -> Result<u64, StreamEncodeError> {
    let (id_bytes, id_len) = encode_varint_arr(group_id);
    let body_len = (id_len as u64)
        .checked_add(entropy_len)
        .ok_or(Error::TooLarge)?;
    let total_len = v4_object_len_u64(UNIT_STRIPE, body_len)?;
    let payload_with_trailer = body_len
        .checked_add(OBJECT_TRAILER)
        .ok_or(Error::TooLarge)?;
    let mut head = Vec::with_capacity(30);
    crate::put_varint(&mut head, UNIT_STRIPE);
    crate::put_varint(&mut head, payload_with_trailer);
    head.extend_from_slice(&id_bytes[..id_len]);

    let mut hash = context.encoded_xxh3_128_hash();
    hash.update(&head)?;
    writer.write_all(&head)?;

    let mut remaining = entropy_len;
    let mut block = [0u8; REPLAY_BYTES];
    while remaining != 0 {
        let count = remaining.min(REPLAY_BYTES as u64) as usize;
        read_chunk(&mut block[..count])?;
        hash.update(&block[..count])?;
        writer.write_all(&block[..count])?;
        remaining -= count as u64;
    }
    writer.write_all(hash.finish()?.as_bytes())?;
    Ok(total_len)
}

struct VarintStream {
    value: u64,
    shift: u32,
}

impl VarintStream {
    const fn new() -> Self {
        Self { value: 0, shift: 0 }
    }

    fn feed(
        &mut self,
        chunk: &[u8],
        mut on_value: impl FnMut(u64) -> Result<(), StreamEncodeError>,
    ) -> Result<(), StreamEncodeError> {
        for &byte in chunk {
            if self.shift >= 64 || (self.shift == 63 && byte > 1) {
                return Err(Error::Corrupt("bad group index varint").into());
            }
            self.value |= u64::from(byte & 127) << self.shift;
            if byte < 128 {
                let v = self.value;
                self.value = 0;
                self.shift = 0;
                on_value(v)?;
            } else {
                self.shift += 7;
            }
        }
        Ok(())
    }

    fn finish(&self) -> Result<(), StreamEncodeError> {
        if self.shift != 0 {
            return Err(Error::Corrupt("truncated group index varint").into());
        }
        Ok(())
    }
}

/// Stream a canonical V4 tail `uIDX` chunk from a 1-varint-per-group spool.
/// When `stored_is_entropy_len` is true, each spooled varint is the raw entropy
/// length and `expected_entropy_total` is checked before emitting any bytes.
pub(super) fn stream_v4_tail_uidx<S: Read + Write + Seek>(
    scratch: &mut Spool<S>,
    grid_x: u64,
    grid_y: u64,
    stored_is_entropy_len: bool,
    expected_entropy_total: Option<u64>,
    mut consume: impl FnMut(&[u8]) -> Result<(), StreamEncodeError>,
) -> Result<(), StreamEncodeError> {
    let units = grid_x.checked_mul(grid_y).ok_or(Error::TooLarge)?;
    let entry_count = grid_y
        .checked_mul(grid_x.checked_add(2).ok_or(Error::TooLarge)?)
        .ok_or(Error::TooLarge)?;

    // Pass 1: verify spool integrity + compute exact objects_len & entries byte size.
    let mut decoder = VarintStream::new();
    let mut group_id = 0u64;
    let mut objects_len = 0u64;
    let mut entries_bytes = 0u64;
    let mut entropy_sum = 0u64;
    let mut tile_bytes = 0u64;
    let mut enc_buf = [0u8; 40];
    scratch.replay(|chunk| {
        decoder.feed(chunk, |val| {
            if group_id >= units {
                return Err(Error::Corrupt("extra group index entry").into());
            }
            let tile_id = group_id / grid_x;
            let gx = group_id % grid_x;
            if gx == 0 {
                let len = v4_tile_begin_len(tile_id)?;
                tile_bytes = len;
                objects_len = objects_len.checked_add(len).ok_or(Error::TooLarge)?;
                let n = Entry {
                    kind: EntryKind::TileBegin,
                    role: 0,
                    id: tile_id,
                    record_len: len,
                }
                .encode(&mut enc_buf);
                entries_bytes = entries_bytes.checked_add(n as u64).ok_or(Error::TooLarge)?;
            }
            let record_len = if stored_is_entropy_len {
                entropy_sum = entropy_sum.checked_add(val).ok_or(Error::TooLarge)?;
                v4_unit_len_from_entropy(group_id, val)?
            } else {
                val
            };
            tile_bytes = tile_bytes.checked_add(record_len).ok_or(Error::TooLarge)?;
            objects_len = objects_len.checked_add(record_len).ok_or(Error::TooLarge)?;
            let n = Entry {
                kind: EntryKind::Unit,
                role: 0,
                id: group_id,
                record_len,
            }
            .encode(&mut enc_buf);
            entries_bytes = entries_bytes.checked_add(n as u64).ok_or(Error::TooLarge)?;
            if gx + 1 == grid_x {
                let len = v4_tile_end_len(tile_id, tile_bytes, grid_x)?;
                objects_len = objects_len.checked_add(len).ok_or(Error::TooLarge)?;
                let n = Entry {
                    kind: EntryKind::TileEnd,
                    role: 0,
                    id: tile_id,
                    record_len: len,
                }
                .encode(&mut enc_buf);
                entries_bytes = entries_bytes.checked_add(n as u64).ok_or(Error::TooLarge)?;
            }
            group_id += 1;
            Ok(())
        })
    })?;
    decoder.finish()?;
    if group_id != units {
        return Err(Error::Corrupt("incomplete group index").into());
    }
    if let Some(expected) = expected_entropy_total
        && entropy_sum != expected
    {
        return Err(Error::InvalidInput("group data scratch changed").into());
    }

    let payload_len = (crate::varint_len(entry_count) as u64)
        .checked_add(entries_bytes)
        .and_then(|n| n.checked_add(20))
        .ok_or(Error::TooLarge)?;
    let length_field = payload_len.checked_add(1).ok_or(Error::TooLarge)?;
    let chunk_len = (4 + crate::varint_len(length_field) as u64)
        .checked_add(payload_len)
        .ok_or(Error::TooLarge)?;

    let mut head = Vec::with_capacity(24);
    head.extend_from_slice(&crate::parse::records::UIDX);
    crate::put_varint(&mut head, length_field);
    crate::put_varint(&mut head, entry_count);
    consume(&head)?;

    // Pass 2: stream encoded V4 directory entries in bounded chunks.
    let mut decoder = VarintStream::new();
    let mut group_id = 0u64;
    let mut out_buf = [0u8; REPLAY_BYTES];
    let mut out_used = 0usize;
    let flush_buf = |out_buf: &[u8; REPLAY_BYTES],
                     out_used: &mut usize,
                     consume: &mut dyn FnMut(&[u8]) -> Result<(), StreamEncodeError>|
     -> Result<(), StreamEncodeError> {
        if *out_used != 0 {
            consume(&out_buf[..*out_used])?;
            *out_used = 0;
        }
        Ok(())
    };
    let push_entry = |entry: Entry,
                      out_buf: &mut [u8; REPLAY_BYTES],
                      out_used: &mut usize,
                      consume: &mut dyn FnMut(&[u8]) -> Result<(), StreamEncodeError>|
     -> Result<(), StreamEncodeError> {
        let mut tmp = [0u8; 40];
        let n = entry.encode(&mut tmp);
        if *out_used + n > REPLAY_BYTES {
            consume(&out_buf[..*out_used])?;
            *out_used = 0;
        }
        out_buf[*out_used..*out_used + n].copy_from_slice(&tmp[..n]);
        *out_used += n;
        Ok(())
    };
    let mut tile_bytes = 0u64;
    scratch.replay(|chunk| {
        decoder.feed(chunk, |val| {
            let tile_id = group_id / grid_x;
            let gx = group_id % grid_x;
            if gx == 0 {
                let len = v4_tile_begin_len(tile_id)?;
                tile_bytes = len;
                push_entry(
                    Entry {
                        kind: EntryKind::TileBegin,
                        role: 0,
                        id: tile_id,
                        record_len: len,
                    },
                    &mut out_buf,
                    &mut out_used,
                    &mut consume,
                )?;
            }
            let record_len = if stored_is_entropy_len {
                v4_unit_len_from_entropy(group_id, val)?
            } else {
                val
            };
            tile_bytes = tile_bytes.checked_add(record_len).ok_or(Error::TooLarge)?;
            push_entry(
                Entry {
                    kind: EntryKind::Unit,
                    role: 0,
                    id: group_id,
                    record_len,
                },
                &mut out_buf,
                &mut out_used,
                &mut consume,
            )?;
            if gx + 1 == grid_x {
                let len = v4_tile_end_len(tile_id, tile_bytes, grid_x)?;
                push_entry(
                    Entry {
                        kind: EntryKind::TileEnd,
                        role: 0,
                        id: tile_id,
                        record_len: len,
                    },
                    &mut out_buf,
                    &mut out_used,
                    &mut consume,
                )?;
            }
            group_id += 1;
            Ok(())
        })
    })?;
    decoder.finish()?;
    flush_buf(&out_buf, &mut out_used, &mut consume)?;

    let mut footer = [0u8; 20];
    footer[..8].copy_from_slice(&objects_len.to_le_bytes());
    footer[8..16].copy_from_slice(&chunk_len.to_le_bytes());
    footer[16..].copy_from_slice(&crate::parse::records::UIDX);
    consume(&footer)
}

/// Bounded-group V4 lossless writer with a trailing directory for region access.
///
/// The output needs only `Write`. Per-group record lengths are appended to
/// caller-owned `Read + Write + Seek` scratch, then replayed in 8 KiB chunks
/// at finish to emit the canonical V4 trailing `uIDX` directory. Use
/// disk-backed scratch to keep RAM independent of image dimensions. Existing
/// scratch bytes are preserved; no file is opened, truncated or removed.
///
/// Pixel coding and tile geometry match [`super::GroupEncoder`] (one raster
/// tile per group stripe, per-object XXH3-128 integrity). No file checksum is
/// added. Any scratch/output error is sticky; invalid pixel extents leave
/// progress unchanged and may be retried.
pub struct IndexedGroupEncoder<W, S> {
    pub(super) writer: W,
    scratch: Spool<S>,
    pub(super) session: GroupEncodeSession,
    context: SetupContext,
    grid_x: u64,
    grid_y: u64,
    tile_id: u64,
    group_in_tile: u64,
    tile_bytes: u64,
    group_id: u64,
    pub(super) pending: Vec<u8>,
    pub(super) failed: bool,
}

impl<W: Write, S: Read + Write + Seek> IndexedGroupEncoder<W, S> {
    /// Admit geometry and scratch space before writing either destination.
    /// `max_index_bytes` must cover ten bytes per group (the maximum u64
    /// varint width). Actual scratch use is one varint per group. The budget
    /// excludes pre-existing scratch bytes; `max_working_bytes` additionally
    /// reserves the fixed replay buffer. Neither budget includes sink buffering
    /// or allocator overhead. Scratch remains exclusively borrowed/owned through
    /// finish; its contents must not be modified concurrently.
    pub fn new(
        writer: W,
        scratch: S,
        info: ImageInfo,
        meta: &Metadata,
        cfg: &crate::ImiEncoderConfig,
        max_index_bytes: u64,
    ) -> Result<Self, StreamEncodeError> {
        Self::with_groups(
            writer,
            scratch,
            info,
            meta,
            GroupEncodeConfig::required(cfg)?,
            max_index_bytes,
        )
    }

    pub(super) fn with_groups(
        writer: W,
        scratch: S,
        info: ImageInfo,
        meta: &Metadata,
        cfg: GroupEncodeConfig,
        max_index_bytes: u64,
    ) -> Result<Self, StreamEncodeError> {
        let mut encoder =
            Self::new_unwritten(writer, scratch, info, meta, cfg, max_index_bytes, None)?;
        encoder.drain()?;
        Ok(encoder)
    }

    pub(super) fn new_unwritten(
        writer: W,
        scratch: S,
        info: ImageInfo,
        meta: &Metadata,
        mut cfg: GroupEncodeConfig,
        max_index_bytes: u64,
        checksum: Option<(u8, HashAlgorithm)>,
    ) -> Result<Self, StreamEncodeError> {
        if cfg.columns == 0 || cfg.rows == 0 || info.width == 0 || info.height == 0 {
            return Err(Error::InvalidInput("group geometry must be nonzero").into());
        }
        let grid_x = u64::from(info.width.div_ceil(cfg.columns));
        let grid_y = u64::from(info.height.div_ceil(cfg.rows));
        let units = grid_x.checked_mul(grid_y).ok_or(Error::TooLarge)?;
        let bound = units.checked_mul(10).ok_or(Error::TooLarge)?;
        if bound > max_index_bytes || bound.checked_add(34).is_none() {
            return Err(Error::TooLarge.into());
        }
        cfg.max_working_bytes = cfg
            .max_working_bytes
            .checked_sub(REPLAY_BYTES)
            .ok_or(Error::TooLarge)?;
        let (session, pending, _, context) = build_v4_prefix(info, meta, cfg, checksum)?;
        let scratch = Spool::new(scratch, bound, "group index scratch changed")?;
        Ok(Self {
            writer,
            scratch,
            session,
            context,
            grid_x,
            grid_y,
            tile_id: 0,
            group_in_tile: 0,
            tile_bytes: 0,
            group_id: 0,
            pending,
            failed: false,
        })
    }

    pub(super) fn drain(&mut self) -> Result<(), StreamEncodeError> {
        self.failed = true;
        self.writer.write_all(&self.pending)?;
        self.pending.clear();
        self.failed = false;
        Ok(())
    }

    /// The next required source rectangle; none after completion or failure.
    pub fn next_group(&self) -> Option<GroupRect> {
        if self.failed {
            None
        } else {
            self.session.next_group()
        }
    }

    /// Encode the next strided rectangle and spool its V4 framed length.
    pub fn write_group(&mut self, pixels: &[u8], stride: usize) -> Result<(), StreamEncodeError> {
        self.prepare_group(pixels, stride)?;
        self.drain()
    }

    pub(super) fn prepare_group(
        &mut self,
        pixels: &[u8],
        stride: usize,
    ) -> Result<(), StreamEncodeError> {
        if self.failed {
            return Err(Error::InvalidInput("group encoder is finished or failed").into());
        }
        let rect = self
            .session
            .next_group()
            .ok_or(Error::InvalidInput("group encoder is finished or failed"))?;
        let (encoded, start) = self.session.encode_rectangle(rect, pixels, stride)?;
        let entropy = extract_entropy_body(&encoded, start)?;
        self.failed = true;
        self.pending.clear();
        if self.group_in_tile == 0 {
            self.tile_bytes = append_tile_begin(&mut self.pending, self.tile_id, self.context)?;
        }
        let unit_start = self.pending.len();
        let (id_bytes, id_len) = encode_varint_arr(self.group_id);
        let body_len = id_len.checked_add(entropy.len()).ok_or(Error::TooLarge)?;
        let unit_len = object_len(UNIT_STRIPE, body_len, ObjectIntegrity::Objects)? as u64;
        append_object_parts(
            &mut self.pending,
            UNIT_STRIPE,
            &[&id_bytes[..id_len], entropy],
            ObjectIntegrity::Objects,
            self.context,
            unit_len,
        )?;
        debug_assert_eq!((self.pending.len() - unit_start) as u64, unit_len);
        self.append_span(unit_len)?;
        self.tile_bytes = self
            .tile_bytes
            .checked_add(unit_len)
            .ok_or(Error::TooLarge)?;
        self.group_id += 1;
        self.group_in_tile += 1;
        if self.group_in_tile == self.grid_x {
            append_tile_end(
                &mut self.pending,
                self.tile_id,
                self.tile_bytes,
                self.grid_x,
                self.context,
            )?;
            self.tile_bytes = 0;
            self.group_in_tile = 0;
            self.tile_id += 1;
        }
        self.session.advance_group(rect);
        Ok(())
    }

    fn append_span(&mut self, size: u64) -> Result<(), StreamEncodeError> {
        let (encoded, count) = encode_varint_arr(size);
        self.scratch.append(&encoded[..count])?;
        Ok(())
    }

    /// Stream an already-compressed V4 group payload directly from `source`
    /// without recoding pixels, re-binding its V4 object integrity trailer to
    /// this file's `SetupContext` and advancing the tile/group cursor.
    pub(super) fn import_v4_group<R: Read>(
        &mut self,
        source: &mut R,
        expected_id: u64,
        entropy_len: u64,
    ) -> Result<(), StreamEncodeError> {
        let group = self
            .next_group()
            .ok_or(Error::InvalidInput("no group left for imported record"))?;
        if self.group_id != expected_id {
            return Err(Error::Corrupt("imported group identity mismatch").into());
        }
        self.failed = true;
        if self.group_in_tile == 0 {
            self.tile_bytes = write_tile_begin(&mut self.writer, self.tile_id, self.context)?;
        }
        let unit_len = stream_unit_object(
            &mut self.writer,
            self.group_id,
            entropy_len,
            self.context,
            |buf| source.read_exact(buf).map_err(|_| Error::Read.into()),
        )?;
        self.append_span(unit_len)?;
        self.tile_bytes = self
            .tile_bytes
            .checked_add(unit_len)
            .ok_or(Error::TooLarge)?;
        self.group_id += 1;
        self.group_in_tile += 1;
        if self.group_in_tile == self.grid_x {
            write_tile_end(
                &mut self.writer,
                self.tile_id,
                self.tile_bytes,
                self.grid_x,
                self.context,
            )?;
            self.tile_bytes = 0;
            self.group_in_tile = 0;
            self.tile_id += 1;
        }
        self.session.advance_group(group);
        self.failed = false;
        Ok(())
    }

    pub(super) fn visit_index(
        &mut self,
        consume: impl FnMut(&[u8]) -> Result<(), StreamEncodeError>,
    ) -> Result<(), StreamEncodeError> {
        stream_v4_tail_uidx(
            &mut self.scratch,
            self.grid_x,
            self.grid_y,
            false,
            None,
            consume,
        )
    }

    /// Replay the index, emit the V4 trailing `uIDX`, flush output and return
    /// both caller objects. Scratch is left at the end of the appended entries.
    pub fn finish(mut self) -> Result<(W, S), StreamEncodeError> {
        if self.failed || !self.session.is_finished() {
            return Err(Error::InvalidInput("incomplete group image").into());
        }
        let (writer, scratch, grid_x, grid_y) = (
            &mut self.writer,
            &mut self.scratch,
            self.grid_x,
            self.grid_y,
        );
        stream_v4_tail_uidx(scratch, grid_x, grid_y, false, None, |bytes| {
            writer.write_all(bytes)?;
            Ok(())
        })?;
        self.writer.flush()?;
        Ok((self.writer, self.scratch.into_inner()))
    }
}
