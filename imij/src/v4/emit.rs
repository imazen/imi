//! Allocating V4 object and container assembly.

#[cfg(feature = "encode")]
use super::{
    DirectoryWriter, Entry, EntryKind, ObjectIntegrity, SetupContext, TileLayout, TileLimits,
    TileWriter,
};
use crate::Error;
use alloc::vec::Vec;

#[cfg(feature = "encode")]
pub(crate) struct Converted {
    pub data: Vec<u8>,
    pub index: Vec<u8>,
    pub extra_features: crate::Features,
}

#[cfg(feature = "encode")]
pub(crate) struct PayloadWriter {
    layout: TileLayout,
    frames: TileWriter,
    directory: DirectoryWriter,
    data: Vec<u8>,
    entries: Vec<u8>,
    max_bytes: usize,
}

pub(crate) fn extend(output: &mut Vec<u8>, bytes: &[u8], max: usize) -> Result<(), Error> {
    if output
        .len()
        .checked_add(bytes.len())
        .ok_or(Error::TooLarge)?
        > max
    {
        return Err(Error::TooLarge);
    }
    output
        .try_reserve(bytes.len())
        .map_err(|_| Error::TooLarge)?;
    output.extend_from_slice(bytes);
    Ok(())
}

pub(crate) fn extend_chunk(
    output: &mut Vec<u8>,
    tag: &[u8; 4],
    body: &[u8],
    max: usize,
) -> Result<(), Error> {
    let mut head = Vec::new();
    head.extend_from_slice(tag);
    crate::put_varint(&mut head, body.len() as u64 + 1);
    extend(output, &head, max)?;
    extend(output, body, max)
}

#[cfg(feature = "encode")]
impl PayloadWriter {
    pub(crate) fn new(
        layout: TileLayout,
        mode: ObjectIntegrity,
        context: SetupContext,
        setup: &[u8],
        max_bytes: usize,
    ) -> Result<Self, Error> {
        let mut data = Vec::new();
        data.try_reserve_exact(setup.len().checked_add(11).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        crate::put_varint(&mut data, setup.len() as u64);
        extend(&mut data, setup, max_bytes)?;
        crate::put_varint(&mut data, 1);
        Ok(Self {
            layout,
            frames: TileWriter::new(
                layout,
                mode,
                context,
                TileLimits {
                    max_object_bytes: max_bytes as u64,
                    max_tile_bytes: max_bytes as u64,
                },
            ),
            directory: DirectoryWriter::new(layout, mode),
            data,
            entries: Vec::new(),
            max_bytes,
        })
    }
    #[cfg(feature = "encode")]
    pub(crate) fn with_checks(
        mut self,
        checks: alloc::sync::Arc<super::OwnedChecks>,
        group_kind: u64,
    ) -> Self {
        let trailer = checks.width(super::CheckScope::EncodedObject);
        self.directory = DirectoryWriter::with_trailer_len(self.layout, trailer);
        self.frames = self.frames.with_checks(Some(checks), group_kind);
        self
    }
    #[cfg(feature = "encode")]
    pub(crate) fn with_hash_provider(
        mut self,
        provider: Option<alloc::sync::Arc<dyn crate::HashProvider>>,
    ) -> Self {
        self.frames = self.frames.with_hash_provider(provider);
        self
    }
    #[cfg(feature = "encode")]
    pub(crate) fn object_checked(
        &mut self,
        tag: u64,
        kind: EntryKind,
        role: u8,
        id: u64,
        body: &[u8],
        tags: &[u8],
    ) -> Result<(), Error> {
        self.frames.append_parts_checked(tag, &[body], tags)?;
        self.publish(kind, role, id)
    }
    #[cfg(feature = "encode")]
    pub(crate) fn end_checked(&mut self, id: u64, tags: &[u8]) -> Result<(), Error> {
        self.frames.end_checked(tags)?;
        self.publish(EntryKind::TileEnd, 0, id)
    }
    fn publish(&mut self, kind: EntryKind, role: u8, id: u64) -> Result<(), Error> {
        let entry = Entry {
            kind,
            role,
            id,
            record_len: self.frames.output().len() as u64,
        };
        let mut bytes = [0; 40];
        let n = self.directory.push(entry, &mut bytes)?;
        let total = self
            .data
            .len()
            .checked_add(self.frames.output().len())
            .and_then(|v| v.checked_add(self.entries.len()))
            .and_then(|v| v.checked_add(n))
            .ok_or(Error::TooLarge)?;
        if total > self.max_bytes {
            return Err(Error::TooLarge);
        }
        extend(&mut self.entries, &bytes[..n], self.max_bytes)?;
        extend(&mut self.data, self.frames.output(), self.max_bytes)?;
        self.frames.consume_output(self.frames.output().len())
    }
    pub(crate) fn object(
        &mut self,
        tag: u64,
        kind: EntryKind,
        role: u8,
        id: u64,
        body: &[u8],
    ) -> Result<(), Error> {
        self.frames.append(tag, body)?;
        self.publish(kind, role, id)
    }
    pub(crate) fn begin(&mut self, id: u64, plan: &[u8]) -> Result<(), Error> {
        self.frames.begin(plan)?;
        self.publish(EntryKind::TileBegin, 0, id)
    }
    pub(crate) fn end(&mut self, id: u64) -> Result<(), Error> {
        self.frames.end()?;
        self.publish(EntryKind::TileEnd, 0, id)
    }
    #[cfg(all(feature = "encode", feature = "std"))]
    pub(crate) fn take_output(&mut self) -> (Vec<u8>, Vec<u8>) {
        (
            core::mem::take(&mut self.data),
            core::mem::take(&mut self.entries),
        )
    }
    #[cfg(all(feature = "encode", feature = "std"))]
    pub(crate) fn restore_output(&mut self, mut data: Vec<u8>, mut entries: Vec<u8>) {
        data.clear();
        entries.clear();
        self.data = data;
        self.entries = entries;
    }
    #[cfg(all(feature = "encode", feature = "std"))]
    pub(crate) fn complete(&self) -> Result<(u64, u64), Error> {
        self.frames.finish()?;
        self.directory.finish()
    }
    pub(crate) fn finish(self) -> Result<Converted, Error> {
        self.frames.finish()?;
        let (count, objects_len) = self.directory.finish()?;
        let mut index = Vec::new();
        index
            .try_reserve_exact(self.entries.len().checked_add(30).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        crate::put_varint(&mut index, count);
        extend(&mut index, &self.entries, self.max_bytes)?;
        index.extend_from_slice(&objects_len.to_le_bytes());
        let payload = index.len().checked_add(12).ok_or(Error::TooLarge)?;
        let chunk = 4usize
            .checked_add(crate::varint_len(payload as u64 + 1))
            .and_then(|n| n.checked_add(payload))
            .ok_or(Error::TooLarge)?;
        index.extend_from_slice(&(chunk as u64).to_le_bytes());
        index.extend_from_slice(b"uIDX");
        if self
            .data
            .len()
            .checked_add(index.len())
            .ok_or(Error::TooLarge)?
            > self.max_bytes
        {
            return Err(Error::TooLarge);
        }
        Ok(Converted {
            data: self.data,
            index,
            extra_features: crate::Features::EMPTY,
        })
    }
}

/// Assembles a complete V4 image container directly from a `Converted` V4
/// payload, placing the directory at the front of `DATA`, writing optional
/// `pRVW` chunks before `DATA`, and appending an optional `cSUM` checksum.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_v4_image(
    info: &crate::ImageInfo,
    meta: &crate::Metadata,
    coding: crate::Coding,
    color: Option<crate::LossyColor>,
    speed: crate::DecodeSpeed,
    features: crate::Features,
    converted: Converted,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
) -> Result<Vec<u8>, Error> {
    let chunk_len = 4usize
        .checked_add(crate::varint_len(converted.index.len() as u64 + 1))
        .and_then(|n| n.checked_add(converted.index.len()))
        .ok_or(Error::TooLarge)?;
    let body = super::file::check_tail_locator(
        &converted.index,
        u64::try_from(chunk_len).map_err(|_| Error::TooLarge)?,
    )?;
    let data = super::reframe::front_payload(&converted.data, body, usize::MAX)?;
    let preview_bytes: usize = previews
        .iter()
        .try_fold(0usize, |acc, p| acc.checked_add(p.len())?.checked_add(16))
        .ok_or(Error::TooLarge)?;
    let mut out = Vec::new();
    out.try_reserve(
        data.len()
            .checked_add(preview_bytes)
            .and_then(|n| n.checked_add(256))
            .ok_or(Error::TooLarge)?,
    )
    .map_err(|_| Error::TooLarge)?;
    crate::container::write_head_v4_features(
        &mut out,
        info,
        meta,
        coding,
        color,
        speed,
        features.union(converted.extra_features),
    )?;
    for preview in previews {
        crate::container::put_chunk(&mut out, &crate::parse::chunks::PRVW, preview);
    }
    crate::container::put_data(&mut out, &data);
    crate::checksum::finish_file(out, checksum)
}

/// Emits a standalone V4 numeric (lossless or quick) image directly from its
/// model head (without legacy unit-table/ordinal head records) and unit
/// payloads, without assembling or parsing a V3 container.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_numeric_v4_file(
    info: &crate::ImageInfo,
    meta: &crate::Metadata,
    head: &[u8],
    stripes: &[Vec<u8>],
    features: crate::Features,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn how_far::Pulse,
) -> Result<Vec<u8>, Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    let mut r = crate::ByteReader::new(head);
    let present = r.varint()?;
    if present & crate::v1::H_LAB_BANK != 0 {
        return Err(Error::Unsupported("V4 standalone experimental model bank"));
    }
    let _lanes = r.u8()?;
    let hs = r.var_usize()?;
    let gcols = r.var_usize()?;
    let ngroups = if gcols == 0 {
        1
    } else {
        (info.width as usize).div_ceil(gcols)
    };
    let stripe_count = (info.height as usize).div_ceil(hs);
    let tile_rows = 64usize.div_ceil(hs).max(1) as u32;
    let layout = TileLayout::new(
        ngroups as u32,
        stripe_count as u32,
        1,
        tile_rows,
        super::TileOrder::Raster,
    )?;
    let checks = super::OwnedChecks::from_integrity(ObjectIntegrity::Objects).unwrap();
    let mut setup = Vec::new();
    setup
        .try_reserve_exact(
            head.len()
                .checked_add(22 + checks.bytes().len())
                .ok_or(Error::TooLarge)?,
        )
        .map_err(|_| Error::TooLarge)?;
    for value in [1, u64::from(tile_rows), 0] {
        crate::put_varint(&mut setup, value);
    }
    extend(&mut setup, head, usize::MAX)?;
    extend(&mut setup, checks.bytes(), usize::MAX)?;
    let context =
        SetupContext::from_image_declaration(info, crate::Coding::Lossless, None, &setup)?;
    let mut writer = PayloadWriter::new(
        layout,
        ObjectIntegrity::Objects,
        context,
        &setup,
        usize::MAX,
    )?;
    for ordinal in 0..layout.tile_count() {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let tile = layout.tile_at(ordinal)?;
        writer.begin(tile.id, &[])?;
        for group in layout.groups(tile.id)? {
            let id = group.id;
            let entropy = &stripes[usize::try_from(id).map_err(|_| Error::TooLarge)?];
            let mut unit = Vec::new();
            unit.try_reserve_exact(entropy.len().checked_add(10).ok_or(Error::TooLarge)?)
                .map_err(|_| Error::TooLarge)?;
            crate::put_varint(&mut unit, id);
            extend(&mut unit, entropy, usize::MAX)?;
            writer.object(crate::registry::UNIT_STRIPE, EntryKind::Unit, 0, id, &unit)?;
        }
        writer.end(tile.id)?;
    }
    let converted = writer.finish()?;
    write_v4_image(
        info,
        meta,
        crate::Coding::Lossless,
        None,
        crate::DecodeSpeed::Balanced,
        features,
        converted,
        previews,
        checksum,
    )
}

/// Finalizes a newly encoded V4 sequence (animation or pages).
///
/// Collects required feature bits across every nested V4 frame/page, inserts
/// `before_data` chunks (`aNIM`, optional `sDEF`), appends all `fRAM` chunks
/// into an exact-capacity output buffer, optionally attaches `cSUM`, and
/// structurally validates the resulting V4 container.
#[cfg(feature = "encode")]
pub(crate) fn finish_sequence(
    first: Vec<u8>,
    frames: Vec<Vec<u8>>,
    before_data: &[([u8; 4], &[u8])],
    extra_features: crate::Features,
    checksum: Option<crate::HashAlgorithm>,
    provider: Option<&dyn crate::HashProvider>,
    stop: &dyn how_far::Stop,
) -> Result<Vec<u8>, Error> {
    use crate::decode_resources::DecodeSession;
    use crate::parse::{header, limits::Structure};

    stop.check().map_err(|_| Error::Cancelled)?;
    let source = header::read_versioned(&mut crate::ByteReader::new(&first), u64::MAX)?;
    if source.header.version != crate::parse::header::HEADER_VERSION {
        return Err(Error::Unsupported("only V4 sequences are supported"));
    }
    let mut needed = extra_features;
    for frame in &frames {
        stop.check().map_err(|_| Error::Cancelled)?;
        if let Some(image) = crate::frames::frame_file(frame, 4)? {
            let h = header::read_versioned(&mut crate::ByteReader::new(image), u64::MAX)?;
            needed = needed.union(h.declared);
        }
    }
    let first_v4 = crate::container::require_features(first, needed)?;
    let mut out = crate::container::insert_before_data(&first_v4, before_data)?;
    drop(first_v4);
    let extra = frames
        .iter()
        .try_fold(0usize, |acc, f| {
            let chunk = 4usize
                .checked_add(crate::varint_len(f.len() as u64 + 1))?
                .checked_add(f.len())?;
            acc.checked_add(chunk)
        })
        .ok_or(Error::TooLarge)?;
    out.try_reserve_exact(extra).map_err(|_| Error::TooLarge)?;
    for f in frames {
        stop.check().map_err(|_| Error::Cancelled)?;
        crate::container::put_chunk(&mut out, b"fRAM", &f);
    }
    let out = crate::checksum::finish_file_with_provider(out, checksum, provider)?;
    stop.check().map_err(|_| Error::Cancelled)?;
    let session = DecodeSession::new(producer_policy());
    let parsed = super::file::parse_file(&out, &session)?;
    crate::frames::admit_headers(&parsed, &Structure)?;
    stop.check().map_err(|_| Error::Cancelled)?;
    Ok(out)
}

#[cfg(feature = "encode")]
fn producer_policy() -> crate::decode_resources::DecodePolicy {
    crate::decode_resources::DecodePolicy::default()
        .with_output_limits(crate::Limits::NONE)
        .for_structure()
        .with_max_input_bytes(u64::MAX)
        .with_max_header_bytes(u64::MAX)
        .with_max_metadata_bytes(u64::MAX)
        .with_max_chunks(u64::MAX)
        .with_max_units(u64::MAX)
        .with_max_work_units(u64::MAX)
        .with_max_working_bytes(u64::MAX)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use crate::decode_resources::{DecodePolicy, DecodeSession};
    use crate::{ByteReader, Channels, ImageInfo, ImiEncoderConfig, SampleType};
    use alloc::{vec, vec::Vec};

    #[test]
    fn completed_sequences_put_the_primary_directory_before_pixels() {
        for checksum in [false, true] {
            let info = ImageInfo::new(65, 33, Channels::Gray, SampleType::U8);
            let config = ImiEncoderConfig::lossless()
                .with_threads(1)
                .with_checksum(checksum);
            let mut encoder = crate::FrameEncoder::pages(crate::FrameConfig::new(config));
            let frames: Vec<Vec<u8>> = (0..3)
                .map(|frame| {
                    (0..info.checked_buffer_len().unwrap())
                        .map(|at| (at * 37 + frame * 91) as u8)
                        .collect()
                })
                .collect();
            for pixels in &frames {
                encoder.push_page(pixels, info.row_bytes(), &info).unwrap();
            }
            let file = encoder.finish().unwrap();
            let session = DecodeSession::new(DecodePolicy::default());
            let parsed = super::super::file::parse_file(&file, &session).unwrap();
            let mut data = ByteReader::new(parsed.data);
            let setup = data.var_usize().unwrap();
            data.bytes(setup).unwrap();
            assert_eq!(
                super::super::DirectoryPlacement::try_from(data.varint().unwrap()).unwrap(),
                super::super::DirectoryPlacement::Front
            );
            assert!(parsed.trailing_index.is_none());
            let mut decoder = crate::FrameDecoder::new(&file).unwrap();
            for (ordinal, expected) in frames.iter().enumerate() {
                decoder.seek_frame(ordinal).unwrap();
                let mut pixels = vec![0; expected.len()];
                decoder
                    .decode_into(&mut pixels, info.row_bytes(), 1)
                    .unwrap();
                assert_eq!(&pixels, expected);
            }
        }
    }
}
