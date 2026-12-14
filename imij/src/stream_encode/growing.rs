//! Encode V4 lossless groups before the final image height is known.

use super::indexed::{
    build_v4_prefix, encode_varint_arr, extract_entropy_body, stream_unit_object,
    stream_v4_tail_uidx, write_tile_begin, write_tile_end,
};
use super::spool::{REPLAY_BYTES, Spool};
use super::{
    GroupEncodeConfig, GroupRect, NativeGroupEncodeSession as GroupEncodeSession, StreamEncodeError,
};
use crate::{Error, ImageInfo, Metadata};
use std::io::{Read, Seek, Write};

/// Bounded-memory V4 lossless group encoder for a height learned at finish.
///
/// `info.height` must be zero at construction. The width and every other image
/// declaration are final. Groups are encoded as input arrives, in the same
/// stripe-major order as [`super::IndexedGroupEncoder`]. Compressed group
/// entropy payloads and their varint lengths go to separate caller-owned
/// `Read + Write + Seek` scratch objects. `finish` writes a valid canonical V4
/// indexed file to `writer`: final header, V4 setup, framed objects with
/// per-object XXH3-128 integrity bound to the final height, then trailing
/// `uIDX`. No output is written to `writer` before finish, and an incomplete
/// writer is not a valid image.
///
/// Call [`Self::set_final_height`] at a stripe boundary before supplying a
/// final partial stripe. Complete stripes may be written before the height is
/// known. The two scratch limits are explicit byte caps, not preallocation;
/// neither scratch object is truncated or deleted.
pub struct GrowingHeightGroupEncoder<W, D, I> {
    writer: W,
    data: Spool<D>,
    index: Spool<I>,
    session: GroupEncodeSession,
    info: ImageInfo,
    meta: Metadata,
    cfg: GroupEncodeConfig,
    final_height: Option<u32>,
    failed: bool,
}

impl<W: Write, D: Read + Write + Seek, I: Read + Write + Seek> GrowingHeightGroupEncoder<W, D, I> {
    /// Validate the fixed image declaration and scratch limits before input.
    ///
    /// `info.height == 0` denotes the height to be supplied later. Working
    /// storage admits the full configured group height, even if the final image
    /// later ends in a shorter stripe. The byte caps exclude existing scratch
    /// bytes and caller-owned sink buffering.
    pub fn new(
        writer: W,
        data_scratch: D,
        index_scratch: I,
        info: ImageInfo,
        meta: &Metadata,
        cfg: &crate::ImiEncoderConfig,
        max_data_bytes: u64,
        max_index_bytes: u64,
    ) -> Result<Self, StreamEncodeError> {
        let mut cfg = GroupEncodeConfig::required(cfg)?;
        if info.height != 0 {
            return Err(Error::InvalidInput("growing image height must be zero").into());
        }
        if max_data_bytes == 0 || max_index_bytes < 10 {
            return Err(Error::TooLarge.into());
        }
        cfg.max_working_bytes = cfg
            .max_working_bytes
            .checked_sub(REPLAY_BYTES)
            .ok_or(Error::TooLarge)?;
        // Height is unknown, but a complete configured group may arrive first.
        // Check that geometry before constructing the smaller provisional model
        // or touching either caller-owned scratch stream.
        let mut group_info = info.clone();
        group_info.height = cfg.rows;
        GroupEncodeSession::check_working(&group_info, meta, cfg)?;
        // Build the fixed model with a one-row placeholder. A maximal
        // placeholder would make an otherwise representable final image fail
        // checked_buffer_len admission before any input.
        let mut provisional = info.clone();
        provisional.height = 1;
        let (mut session, _) = GroupEncodeSession::nested(provisional, cfg)?;
        session.consume_output(0)?;
        session.info.height = cfg.rows;
        Ok(Self {
            writer,
            data: Spool::new(data_scratch, max_data_bytes, "group data scratch changed")?,
            index: Spool::new(
                index_scratch,
                max_index_bytes,
                "group index scratch changed",
            )?,
            session,
            info,
            meta: meta.clone(),
            cfg,
            final_height: None,
            failed: false,
        })
    }

    /// Next required rectangle. Before the final height is known, only full
    /// stripes are exposed. After [`Self::set_final_height`], the final stripe
    /// is clipped to the supplied height.
    pub fn next_group(&self) -> Option<GroupRect> {
        if self.failed {
            return None;
        }
        let rect = self.session.next_group()?;
        if self.final_height.is_none() && rect.height != self.cfg.rows {
            None
        } else {
            Some(rect)
        }
    }

    /// Record the actual height at a stripe boundary. Invalid heights leave
    /// the encoder unchanged, so the caller may retry. A positive height equal
    /// to the number of complete rows already written finishes without a
    /// partial stripe.
    pub fn set_final_height(&mut self, height: u32) -> Result<(), StreamEncodeError> {
        if self.failed || self.final_height.is_some() {
            return Err(Error::InvalidInput("growing height already set or writer failed").into());
        }
        if height == 0 || self.session.x != 0 || height < self.session.y {
            return Err(Error::InvalidInput("final height needs a stripe boundary").into());
        }
        self.session.info.height = height;
        self.final_height = Some(height);
        Ok(())
    }

    /// Encode the next strided rectangle to caller-owned compressed scratch.
    /// Invalid pixel extents can be corrected and retried; a scratch I/O or
    /// capacity error makes the writer permanently failed.
    pub fn write_group(&mut self, pixels: &[u8], stride: usize) -> Result<(), StreamEncodeError> {
        let Some(rect) = self.next_group() else {
            return Err(Error::InvalidInput("growing encoder has no next group").into());
        };
        let (encoded, start) = self.session.encode_rectangle(rect, pixels, stride)?;
        let entropy = extract_entropy_body(&encoded, start)?;
        self.failed = true;
        self.data.append(entropy)?;
        let (span, used) = encode_varint_arr(entropy.len() as u64);
        self.index.append(&span[..used])?;
        self.session.advance_group(rect);
        if self.final_height.is_none() && self.session.y == self.session.info.height {
            self.session.info.height = self.session.info.height.saturating_add(self.cfg.rows);
        }
        self.failed = false;
        Ok(())
    }

    /// Finalize the canonical V4 header, DATA setup, framed objects and
    /// trailing `uIDX`. Any scratch mutation or output failure makes the
    /// partial destination unusable.
    pub fn finish(mut self) -> Result<(W, D, I), StreamEncodeError> {
        let Some(height) = self.final_height else {
            return Err(Error::InvalidInput("final height not set").into());
        };
        if self.failed || !self.session.is_finished() {
            return Err(Error::InvalidInput("incomplete growing image").into());
        }
        drop(self.session);
        self.info.height = height;
        let grid_x = u64::from(self.info.width.div_ceil(self.cfg.columns));
        let grid_y = u64::from(height.div_ceil(self.cfg.rows));
        let (_, prefix, _, context) = build_v4_prefix(self.info, &self.meta, self.cfg, None)?;

        // Stream objects from data + index spools with zero pixel re-encoding.
        let (mut idx_rem, mut idx_hash) = self.index.begin_read()?;
        let (mut data_rem, mut data_hash) = self.data.begin_read()?;
        self.writer.write_all(&prefix)?;

        let mut group_id = 0u64;
        for tile_id in 0..grid_y {
            let mut tile_bytes = write_tile_begin(&mut self.writer, tile_id, context)?;
            for _ in 0..grid_x {
                let entropy_len = read_spool_varint(&mut self.index, &mut idx_rem, &mut idx_hash)?;
                let unit_len =
                    stream_unit_object(&mut self.writer, group_id, entropy_len, context, |buf| {
                        self.data
                            .read_exact_checked(buf, &mut data_rem, &mut data_hash)
                    })?;
                tile_bytes = tile_bytes.checked_add(unit_len).ok_or(Error::TooLarge)?;
                group_id += 1;
            }
            write_tile_end(&mut self.writer, tile_id, tile_bytes, grid_x, context)?;
        }
        self.index.finish_read(idx_rem, idx_hash)?;
        self.data.finish_read(data_rem, data_hash)?;

        let expected_data = self.data.len();
        let (writer, index) = (&mut self.writer, &mut self.index);
        stream_v4_tail_uidx(index, grid_x, grid_y, true, Some(expected_data), |bytes| {
            writer.write_all(bytes)?;
            Ok(())
        })?;
        self.writer.flush()?;
        Ok((self.writer, self.data.into_inner(), self.index.into_inner()))
    }
}

fn read_spool_varint<S: Read + Write + Seek>(
    spool: &mut Spool<S>,
    remaining: &mut u64,
    hash: &mut zenhash::Xxh3,
) -> Result<u64, StreamEncodeError> {
    let mut value = 0u64;
    let mut shift = 0u32;
    let mut byte = [0u8; 1];
    for _ in 0..10 {
        spool.read_exact_checked(&mut byte, remaining, hash)?;
        let b = byte[0];
        if shift == 63 && b > 1 {
            return Err(Error::Corrupt("bad growing index varint").into());
        }
        value |= u64::from(b & 127) << shift;
        if b < 128 {
            return Ok(value);
        }
        shift += 7;
    }
    Err(Error::Corrupt("bad growing index varint").into())
}
