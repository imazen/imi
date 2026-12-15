//! Extend a canonical V4 indexed group image without recoding its old groups.

use super::indexed::{build_v4_prefix, v4_tile_begin_len, v4_tile_end_len};
use super::{GroupEncodeConfig, GroupRect, IndexedGroupEncoder, StreamEncodeError};
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::v4::{EntryKind, ObjectIntegrity};
use crate::{ByteReader, Error};
use std::io::{Read, Seek, SeekFrom, Write};

const TILE_BEGIN: u64 = crate::registry::TILE_BEGIN;
const TILE_END: u64 = crate::registry::TILE_END;
const UNIT_STRIPE: u64 = crate::registry::UNIT_STRIPE;
const OBJECT_TRAILER: u64 = ObjectIntegrity::Objects.trailer_len() as u64;

/// Writes a new V4 indexed lossless file with additional bottom rows.
///
/// The old image must be a standalone V4 file written by [`IndexedGroupEncoder`]
/// with the same group geometry and metadata serialization as this build. Its
/// height must end on a group-stripe boundary. Construction validates the
/// complete old file under `decode_policy`, retains its metadata, matches its
/// exact V4 header and setup bytes, checks every V4 directory entry and object
/// head, and streams its compressed group payloads into `writer` in fixed-size
/// blocks while re-binding per-object XXH3-128 integrity trailers to the new
/// height. Later groups are encoded normally. The old source is never modified;
/// `writer` must be a distinct destination.
///
/// A file checksum, pixel checksum, animation/page item, noncanonical header,
/// or different group geometry is rejected before the destination is written.
/// Caller-owned index scratch grows with the number of groups. A source or
/// destination failure after output begins leaves a partial file to discard.
pub struct AppendRowsEncoder<R, W, S> {
    source: R,
    writer: IndexedGroupEncoder<W, S>,
}

impl<R: Read + Seek, W: Write, S: Read + Write + Seek> AppendRowsEncoder<R, W, S> {
    /// Copy validated old compressed groups, then accept `added_rows` more.
    /// `cfg` must match the old file's group geometry. `decode_policy` bounds
    /// the full source-validation pass, including metadata and working state.
    /// No destination bytes are written until that pass and the exact prefix,
    /// setup, directory and object checks have succeeded.
    pub fn new(
        mut source: R,
        destination: W,
        index_scratch: S,
        added_rows: u32,
        cfg: &crate::ImiEncoderConfig,
        max_index_bytes: u64,
        decode_policy: DecodePolicy,
    ) -> Result<Self, StreamEncodeError> {
        let cfg = GroupEncodeConfig::required(cfg)?;
        if added_rows == 0 || cfg.rows == 0 || cfg.columns == 0 {
            return Err(
                Error::InvalidInput("append rows and group geometry must be nonzero").into(),
            );
        }
        let file_len = source.seek(SeekFrom::End(0)).map_err(|_| Error::Read)?;
        source.seek(SeekFrom::Start(0)).map_err(|_| Error::Read)?;
        let mut validation = DecodeSession::new(decode_policy);
        let (old_info, metadata) = validation.decode_reader_raw(&mut source, |_, _, _| Ok(()))?;
        if source.seek(SeekFrom::End(0)).map_err(|_| Error::Read)? != file_len {
            return Err(Error::Corrupt("append source length changed").into());
        }
        if old_info.height < cfg.rows || old_info.height % cfg.rows != 0 {
            return Err(Error::InvalidInput("old height must end on a group stripe").into());
        }
        let mut new_info = old_info.clone();
        new_info.height = new_info
            .height
            .checked_add(added_rows)
            .ok_or(Error::TooLarge)?;

        let (_, old_prefix, old_setup_body, _) =
            build_v4_prefix(old_info.clone(), &metadata, cfg, None)?;
        if old_prefix.len() as u64 > file_len {
            return Err(Error::Corrupt("short indexed append source").into());
        }
        let mut block = [0u8; 8192];
        let mut prefix_at = 0u64;
        for expected in old_prefix.chunks(block.len()) {
            read_at(&mut source, prefix_at, &mut block[..expected.len()])?;
            if block[..expected.len()] != *expected {
                return Err(Error::Unsupported(
                    "append source is not a canonical indexed group file",
                )
                .into());
            }
            prefix_at += expected.len() as u64;
        }
        let (_, _, new_setup_body, _) = build_v4_prefix(new_info.clone(), &metadata, cfg, None)?;
        if old_setup_body != new_setup_body {
            return Err(Error::Unsupported("append group model or geometry differs").into());
        }

        let grid_x = u64::from(old_info.width.div_ceil(cfg.columns));
        let old_grid_y = u64::from(old_info.height / cfg.rows);
        let index = V4IndexLayout::read(
            &mut source,
            file_len,
            old_prefix.len() as u64,
            grid_x,
            old_grid_y,
        )?;
        // Validate every directory entry and object head before destination receives any byte.
        validate_old_directory(
            &mut source,
            &index,
            old_prefix.len() as u64,
            grid_x,
            old_grid_y,
        )?;

        let mut writer = IndexedGroupEncoder::with_groups(
            destination,
            index_scratch,
            new_info,
            &metadata,
            cfg,
            max_index_bytes,
        )?;

        let mut index_cursor = index.entries_at;
        let mut data_cursor = old_prefix.len() as u64;
        let mut group_id = 0u64;
        for tile_id in 0..old_grid_y {
            let begin = read_entry(&mut source, &mut index_cursor, index.entries_end)?;
            if begin.kind != EntryKind::TileBegin || begin.id != tile_id {
                return Err(Error::Corrupt("append source directory tile begin").into());
            }
            data_cursor = data_cursor
                .checked_add(begin.record_len)
                .ok_or(Error::Corrupt("append source extent overflow"))?;
            for _ in 0..grid_x {
                let unit = read_entry(&mut source, &mut index_cursor, index.entries_end)?;
                if unit.kind != EntryKind::Unit || unit.id != group_id {
                    return Err(Error::Corrupt("append source directory unit").into());
                }
                let (entropy_offset, entropy_len) =
                    inspect_unit_object(&mut source, data_cursor, unit.record_len, group_id)?;
                source
                    .seek(SeekFrom::Start(data_cursor + entropy_offset))
                    .map_err(|_| Error::Read)?;
                writer.import_v4_group(&mut source, group_id, entropy_len)?;
                data_cursor = data_cursor
                    .checked_add(unit.record_len)
                    .ok_or(Error::Corrupt("append source extent overflow"))?;
                group_id += 1;
            }
            let end = read_entry(&mut source, &mut index_cursor, index.entries_end)?;
            if end.kind != EntryKind::TileEnd || end.id != tile_id {
                return Err(Error::Corrupt("append source directory tile end").into());
            }
            data_cursor = data_cursor
                .checked_add(end.record_len)
                .ok_or(Error::Corrupt("append source extent overflow"))?;
        }
        if index_cursor != index.entries_end || data_cursor != index.index_at {
            return Err(Error::Corrupt("append source index coverage").into());
        }
        if !writer
            .next_group()
            .is_some_and(|g| g.x == 0 && g.y == old_info.height)
        {
            return Err(Error::Corrupt("append source group geometry").into());
        }
        Ok(Self { source, writer })
    }

    /// The next newly supplied rectangle. All old groups are already copied.
    pub fn next_group(&self) -> Option<GroupRect> {
        self.writer.next_group()
    }

    /// Encode a strided rectangle of the added rows.
    pub fn write_group(&mut self, pixels: &[u8], stride: usize) -> Result<(), StreamEncodeError> {
        self.writer.write_group(pixels, stride)
    }

    /// Write the new trailing V4 directory and return the caller-owned streams.
    pub fn finish(self) -> Result<(W, S, R), StreamEncodeError> {
        let (writer, scratch) = self.writer.finish()?;
        Ok((writer, scratch, self.source))
    }
}

fn read_at<R: Read + Seek>(source: &mut R, at: u64, bytes: &mut [u8]) -> Result<(), Error> {
    source.seek(SeekFrom::Start(at)).map_err(|_| Error::Read)?;
    source.read_exact(bytes).map_err(|_| Error::Read)
}

fn read_varint<R: Read + Seek>(source: &mut R, at: &mut u64, end: u64) -> Result<u64, Error> {
    source.seek(SeekFrom::Start(*at)).map_err(|_| Error::Read)?;
    let mut bytes = [0u8; 10];
    for i in 0..bytes.len() {
        if *at == end {
            return Err(Error::Corrupt("short append source index"));
        }
        source
            .read_exact(&mut bytes[i..i + 1])
            .map_err(|_| Error::Read)?;
        *at += 1;
        if bytes[i] < 128 {
            return ByteReader::new(&bytes[..=i]).varint();
        }
    }
    Err(Error::Corrupt("bad append source index varint"))
}

struct DirEntry {
    kind: EntryKind,
    role: u64,
    id: u64,
    record_len: u64,
}

fn read_entry<R: Read + Seek>(source: &mut R, at: &mut u64, end: u64) -> Result<DirEntry, Error> {
    let kind = EntryKind::try_from(read_varint(source, at, end)?)?;
    let role = read_varint(source, at, end)?;
    let id = read_varint(source, at, end)?;
    let record_len = read_varint(source, at, end)?;
    Ok(DirEntry {
        kind,
        role,
        id,
        record_len,
    })
}

fn check_tile_begin_object<R: Read + Seek>(
    source: &mut R,
    at: u64,
    span: u64,
    expected_id: u64,
) -> Result<(), Error> {
    let expected_len = v4_tile_begin_len(expected_id)?;
    if span != expected_len {
        return Err(Error::Corrupt("append source tile begin length"));
    }
    let head_len = usize::try_from(span.min(30)).unwrap();
    let mut buf = [0u8; 30];
    read_at(source, at, &mut buf[..head_len])?;
    let mut r = ByteReader::new(&buf[..head_len]);
    let kind = r.varint()?;
    let payload_with_trailer = r.varint()?;
    let id = r.varint()?;
    if kind != TILE_BEGIN
        || id != expected_id
        || (r.pos as u64)
            .checked_add(OBJECT_TRAILER)
            .is_none_or(|n| n != span)
        || payload_with_trailer != (crate::varint_len(expected_id) as u64) + OBJECT_TRAILER
    {
        return Err(Error::Corrupt("append source tile begin head"));
    }
    Ok(())
}

fn check_tile_end_object<R: Read + Seek>(
    source: &mut R,
    at: u64,
    span: u64,
    expected_id: u64,
    expected_tile_bytes: u64,
    expected_children: u64,
) -> Result<(), Error> {
    let expected_len = v4_tile_end_len(expected_id, expected_tile_bytes, expected_children)?;
    if span != expected_len {
        return Err(Error::Corrupt("append source tile end length"));
    }
    let head_len = usize::try_from(span.min(50)).unwrap();
    let mut buf = [0u8; 50];
    read_at(source, at, &mut buf[..head_len])?;
    let mut r = ByteReader::new(&buf[..head_len]);
    let kind = r.varint()?;
    let payload_with_trailer = r.varint()?;
    let body_start = r.pos;
    let id = r.varint()?;
    let tile_bytes = r.varint()?;
    let children = r.varint()?;
    let body_len = (r.pos - body_start) as u64;
    if kind != TILE_END
        || id != expected_id
        || tile_bytes != expected_tile_bytes
        || children != expected_children
        || (r.pos as u64)
            .checked_add(OBJECT_TRAILER)
            .is_none_or(|n| n != span)
        || payload_with_trailer != body_len + OBJECT_TRAILER
    {
        return Err(Error::Corrupt("append source tile end head"));
    }
    Ok(())
}

/// Returns `(entropy_offset_from_object_start, entropy_len)`.
fn inspect_unit_object<R: Read + Seek>(
    source: &mut R,
    at: u64,
    span: u64,
    expected_id: u64,
) -> Result<(u64, u64), Error> {
    let first_len = usize::try_from(span.min(30)).unwrap();
    if first_len < 3 {
        return Err(Error::Corrupt("short append source group record"));
    }
    let mut first = [0u8; 30];
    read_at(source, at, &mut first[..first_len])?;
    let mut r = ByteReader::new(&first[..first_len]);
    let kind = r.varint()?;
    let payload_with_trailer = r.varint()?;
    let header_len = r.pos as u64;
    if kind != UNIT_STRIPE
        || header_len.checked_add(payload_with_trailer) != Some(span)
        || payload_with_trailer < OBJECT_TRAILER
    {
        return Err(Error::Corrupt("append source group record head"));
    }
    let body_len = payload_with_trailer - OBJECT_TRAILER;
    let id = r.varint()?;
    let id_len = (r.pos as u64) - header_len;
    if id != expected_id || id_len > body_len {
        return Err(Error::Corrupt("append source group identity"));
    }
    Ok((r.pos as u64, body_len - id_len))
}

fn validate_old_directory<R: Read + Seek>(
    source: &mut R,
    index: &V4IndexLayout,
    objects_start: u64,
    grid_x: u64,
    old_grid_y: u64,
) -> Result<(), Error> {
    let mut index_cursor = index.entries_at;
    let mut data_cursor = objects_start;
    let mut group_id = 0u64;
    for tile_id in 0..old_grid_y {
        let begin = read_entry(source, &mut index_cursor, index.entries_end)?;
        if begin.kind != EntryKind::TileBegin || begin.role != 0 || begin.id != tile_id {
            return Err(Error::Corrupt("append source directory tile begin"));
        }
        let end_at = data_cursor
            .checked_add(begin.record_len)
            .filter(|&end| end <= index.index_at)
            .ok_or(Error::Corrupt("append source tile marker exceeds DATA"))?;
        check_tile_begin_object(source, data_cursor, begin.record_len, tile_id)?;
        let mut tile_bytes = begin.record_len;
        data_cursor = end_at;

        for _ in 0..grid_x {
            let unit = read_entry(source, &mut index_cursor, index.entries_end)?;
            if unit.kind != EntryKind::Unit || unit.role != 0 || unit.id != group_id {
                return Err(Error::Corrupt("append source directory unit"));
            }
            let end_at = data_cursor
                .checked_add(unit.record_len)
                .filter(|&end| unit.record_len != 0 && end <= index.index_at)
                .ok_or(Error::Corrupt("append source group span exceeds DATA"))?;
            let _ = inspect_unit_object(source, data_cursor, unit.record_len, group_id)?;
            tile_bytes = tile_bytes
                .checked_add(unit.record_len)
                .ok_or(Error::TooLarge)?;
            data_cursor = end_at;
            group_id += 1;
        }

        let end = read_entry(source, &mut index_cursor, index.entries_end)?;
        if end.kind != EntryKind::TileEnd || end.role != 0 || end.id != tile_id {
            return Err(Error::Corrupt("append source directory tile end"));
        }
        let end_at = data_cursor
            .checked_add(end.record_len)
            .filter(|&end| end <= index.index_at)
            .ok_or(Error::Corrupt("append source tile marker exceeds DATA"))?;
        check_tile_end_object(
            source,
            data_cursor,
            end.record_len,
            tile_id,
            tile_bytes,
            grid_x,
        )?;
        data_cursor = end_at;
    }
    if index_cursor != index.entries_end || data_cursor != index.index_at {
        return Err(Error::Corrupt("append source index coverage"));
    }
    Ok(())
}

struct V4IndexLayout {
    index_at: u64,
    entries_at: u64,
    entries_end: u64,
}

impl V4IndexLayout {
    fn read<R: Read + Seek>(
        source: &mut R,
        file_len: u64,
        objects_start: u64,
        grid_x: u64,
        old_grid_y: u64,
    ) -> Result<Self, Error> {
        if file_len < 25 {
            return Err(Error::Corrupt("short append source index"));
        }
        let mut footer = [0u8; 20];
        read_at(source, file_len - 20, &mut footer)?;
        if &footer[16..] != b"uIDX" {
            return Err(Error::Unsupported(
                "append source lacks trailing unit index",
            ));
        }
        let objects_len = u64::from_le_bytes(footer[..8].try_into().unwrap());
        let index_len = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let index_at = file_len
            .checked_sub(index_len)
            .ok_or(Error::Corrupt("append index length"))?;
        if index_at
            != objects_start
                .checked_add(objects_len)
                .ok_or(Error::TooLarge)?
            || index_len < 25
        {
            return Err(Error::Corrupt("append index/data boundary"));
        }
        let mut head = [0u8; 24];
        let read_len = usize::try_from(index_len.min(head.len() as u64)).unwrap();
        read_at(source, index_at, &mut head[..read_len])?;
        if &head[..4] != b"uIDX" {
            return Err(Error::Corrupt("append index tag"));
        }
        let mut r = ByteReader::new(&head[4..read_len]);
        let encoded_len = r.varint()?;
        let payload_len = encoded_len
            .checked_sub(1)
            .ok_or(Error::Corrupt("append index payload"))?;
        let chunk_head_len = 4 + r.pos as u64;
        if payload_len < 20 || chunk_head_len.checked_add(payload_len) != Some(index_len) {
            return Err(Error::Corrupt("append index payload length"));
        }
        let entry_count = r.varint()?;
        let expected_entries = old_grid_y
            .checked_mul(grid_x.checked_add(2).ok_or(Error::TooLarge)?)
            .ok_or(Error::TooLarge)?;
        if entry_count != expected_entries {
            return Err(Error::Corrupt("append index entry count"));
        }
        let entries_at = index_at + 4 + r.pos as u64;
        let entries_end = file_len - 20;
        if entries_at > entries_end {
            return Err(Error::Corrupt("append index entry bounds"));
        }
        Ok(Self {
            index_at,
            entries_at,
            entries_end,
        })
    }
}
