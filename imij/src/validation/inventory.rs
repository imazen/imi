//! Structural byte inventory for V4 still images and their embedded images.
//! Use [strict validation](super::validate) to check pixel reconstruction.
use super::{
    gain_image,
    traversal::{self, RangeSource, Scan, ScanLimits},
};
use crate::{
    At, Error,
    decode_resources::DecodePolicy,
    parse::{chunks::*, header, records::head_records_at},
    planes::ReadAt,
    registry,
};
use core::ops::Range;
use zencodec::inventory::Disposition::{Metadata, Structure};
use zencodec::{
    ImageFormat,
    inventory::{Disposition, Inventory, MetadataKind, Part, PartId, PartKind, PartTag},
};

/// Bound file input and the CLI's stdin spool.
pub const MAX_FILE: u64 = 256 << 20;
const MAX_PARTS: u32 = 65_536;
const MAX_METADATA: usize = 16 << 20;

struct Walk {
    map: Inventory,
    images: usize,
    metadata_left: usize,
}

/// Account for every byte of one immutable V4 still, including previews and gain maps.
///
/// Inspect [`Inventory::unconsumed`] for unknown parts and trailing bytes even on
/// success. Sequences and plane sets are unsupported. Files above [`MAX_FILE`],
/// more than 32 images or 4 levels of embedding return [`Error::TooLarge`].
pub fn inspect(source: &mut dyn ReadAt) -> Result<Inventory, At<Error>> {
    inventory(source).map_err(|error| error.traced())
}

fn inventory(source: &mut dyn ReadAt) -> Result<Inventory, Error> {
    let len = source.len()?;
    if len > MAX_FILE {
        return Err(Error::TooLarge);
    }
    let mut walk = Walk {
        map: Inventory::new(ImageFormat::Custom(&crate::codec::FORMAT), len)
            .with_max_parts(MAX_PARTS),
        images: 0,
        metadata_left: MAX_METADATA,
    };
    walk.image(
        &mut RangeSource {
            source,
            range: 0..len,
        },
        0,
        None,
        0,
    )?;
    walk.map
        .validate()
        .map_err(|_| Error::Corrupt("incomplete inventory"))?;
    Ok(walk.map)
}

impl Walk {
    fn add(&mut self, parent: Option<PartId>, part: Part) -> Result<PartId, Error> {
        self.map.push(parent, part).map_err(|_| Error::TooLarge)
    }

    fn header(&mut self, s: &Scan, base: u64, parent: Option<PartId>) -> Result<(), Error> {
        let end = base + s.header_bytes.len() as u64;
        let header = Some(
            self.add(
                parent,
                Part::new(PartKind::Header, PartTag::None, base..end, Structure)
                    .with_body(base..end)
                    .with_label("V4 header"),
            )?,
        );
        let (present, fields_at) = s.header.fields;
        let mut at = base + fields_at as u64;
        self.add(
            header,
            Part::new(PartKind::Field, PartTag::None, base..at, Structure)
                .with_label("signature and features"),
        )?;
        for (flag, label, size, d) in [
            (header::F_CODING, "coding", 1, Structure),
            (header::F_SAMPLE, "sample", 1, Structure),
            (header::F_CHANNELS, "channels", 1, Structure),
            (
                header::F_ORIENT,
                "orientation",
                1,
                Metadata(MetadataKind::Orientation),
            ),
            (header::F_SPEED, "speed", 1, Structure),
            (header::F_CICP, "CICP", 4, Metadata(MetadataKind::Cicp)),
        ] {
            if present & flag != 0 {
                self.add(
                    header,
                    Part::new(PartKind::Field, PartTag::None, at..at + size, d).with_label(label),
                )?;
                at += size;
            }
        }
        let ext = base + s.header.ext_at as u64;
        self.add(
            header,
            Part::new(PartKind::Field, PartTag::None, at..ext, Structure)
                .with_label("layout and dimensions"),
        )?;
        at = ext;
        head_records_at(&s.header_bytes[s.header.ext_at..], |id, bytes, payload| {
            let end = ext + (payload + bytes.len()) as u64;
            let record = registry::RECORDS
                .iter()
                .find(|r| r.lists == "header" && r.id == id);
            let (tag, label, d) = match record {
                Some(r) => (
                    PartTag::Code(id as u32),
                    r.meaning,
                    if id == registry::HEADER_PARAMETRIC_CICP {
                        Metadata(MetadataKind::Cicp)
                    } else {
                        Structure
                    },
                ),
                None => (PartTag::None, "unknown header record", Disposition::Unknown),
            };
            self.add(
                header,
                Part::new(PartKind::Field, tag, at..end, d).with_label(label),
            )?;
            at = end;
            Ok(())
        })
    }

    fn data(&mut self, s: &Scan, base: u64, parent: PartId, body: Range<u64>) -> Result<(), Error> {
        let objects = body.start + s.data_head;
        self.add(
            Some(parent),
            Part::new(
                PartKind::Header,
                PartTag::None,
                body.start..objects,
                Structure,
            )
            .with_label("image setup and directory"),
        )?;
        for (&(offset, id), &end) in s.data_units.iter().zip(&s.spans) {
            let (kind, d, label) = match id {
                registry::MODEL_DEFINITION => (PartKind::Block, Structure, "model"),
                registry::TILE_BEGIN => (PartKind::Block, Structure, "tile start"),
                registry::TILE_END => (PartKind::Block, Structure, "tile end"),
                _ => (PartKind::CodedUnit, Disposition::ImageData, "image group"),
            };
            let code = u32::try_from(id).map_err(|_| Error::Unsupported("object id"))?;
            self.add(
                Some(parent),
                Part::new(kind, PartTag::Code(code), base + offset..objects + end, d)
                    .with_label(label),
            )?;
        }
        Ok(())
    }

    fn image(
        &mut self,
        source: &mut dyn ReadAt,
        base: u64,
        parent: Option<PartId>,
        depth: usize,
    ) -> Result<(), Error> {
        if depth > 4 || self.images >= 32 {
            return Err(Error::TooLarge);
        }
        self.images += 1;
        let limits = ScanLimits {
            file: MAX_FILE,
            head: 64 << 10,
            metadata: MAX_METADATA,
            chunks: 4096,
            units: 32768,
            decode: DecodePolicy::default().with_max_working_bytes(128 << 20),
        };
        let s = traversal::scan_inventory(source, limits)?;
        self.header(&s, base, parent)?;
        for chunk in &s.chunks {
            let tag = chunk.tag;
            let range = base + chunk.start..base + chunk.body.end;
            let body = base + chunk.body.start..range.end;
            if matches!(tag, ANIM | FRAM) || is_plane_chunk(&tag) {
                return Err(Error::Unsupported("still images only"));
            }
            if !matches!(tag, DATA | GMAP | PRVW) {
                self.metadata(source, chunk, range, parent)?;
                continue;
            }

            let container = Part::new(PartKind::Chunk, PartTag::FourCc(tag), range, Structure)
                .with_body(body.clone());
            let id = self.add(parent, container)?;
            if tag == DATA {
                self.data(&s, base, id, body)?;
                continue;
            }
            let nested = if tag == GMAP {
                self.gain_fields(source, chunk, base, id)?
            } else {
                chunk.body.clone()
            };
            let start = base + nested.start;
            let image = start..body.end;
            let child = self.add(
                Some(id),
                Part::new(
                    PartKind::EmbeddedImage,
                    PartTag::None,
                    image.clone(),
                    Structure,
                )
                .with_body(image),
            )?;
            self.image(
                &mut RangeSource {
                    source,
                    range: nested,
                },
                start,
                Some(child),
                depth + 1,
            )?;
        }
        let used = s
            .chunks
            .last()
            .ok_or(Error::Corrupt("missing DATA"))?
            .body
            .end;
        let len = source.len()?;
        if used < len {
            self.add(
                parent,
                Part::new(
                    PartKind::Trailer,
                    PartTag::None,
                    base + used..base + len,
                    Disposition::Trailing,
                ),
            )?;
        }
        Ok(())
    }

    fn gain_fields(
        &mut self,
        source: &mut dyn ReadAt,
        chunk: &traversal::Chunk,
        base: u64,
        parent: PartId,
    ) -> Result<Range<u64>, Error> {
        let (image, [color, icc]) = gain_image(source, chunk, self.metadata_left)?;
        self.charge(image.start - chunk.body.start)?;
        for (field, kind, label) in [
            (
                chunk.body.start..color,
                MetadataKind::GainMap,
                "gain parameters",
            ),
            (color..icc, MetadataKind::Cicp, "alternate CICP"),
            (icc..image.start, MetadataKind::Icc, "alternate ICC"),
        ] {
            if !field.is_empty() {
                let range = base + field.start..base + field.end;
                self.add(
                    Some(parent),
                    Part::new(PartKind::Field, PartTag::None, range, Metadata(kind))
                        .with_label(label),
                )?;
            }
        }
        Ok(image)
    }

    fn metadata(
        &mut self,
        source: &mut dyn ReadAt,
        chunk: &traversal::Chunk,
        range: Range<u64>,
        parent: Option<PartId>,
    ) -> Result<(), Error> {
        let tag = chunk.tag;
        let mut inner = tag;
        if tag == MCMP {
            source.read_exact_at(chunk.body.start, &mut inner)?;
        }
        let disposition = match inner {
            ICCP => Metadata(MetadataKind::Icc),
            EXIF => Metadata(MetadataKind::Exif),
            XMP => Metadata(MetadataKind::Xmp),
            MDCV | CLLI | DWHI => Metadata(MetadataKind::HdrStatic),
            UIDX | CSUM | crate::pixelsum::PSUM => Structure,
            _ if crate::science::is_science_tag(&tag)
                || crate::item_metadata::is_tag(&tag)
                || &tag == b"cORg" =>
            {
                Metadata(MetadataKind::Supplement)
            }
            _ => Disposition::Unknown,
        };
        if disposition != Structure {
            self.charge(chunk.body.end - chunk.body.start)?;
        }
        let p = if disposition == Disposition::Unknown {
            Part::new(PartKind::Chunk, PartTag::None, range, Disposition::Unknown)
                .with_label("unknown ancillary")
        } else {
            Part::new(PartKind::Chunk, PartTag::FourCc(tag), range, disposition)
        };
        self.add(parent, p)?;
        Ok(())
    }

    fn charge(&mut self, bytes: u64) -> Result<(), Error> {
        self.metadata_left = self
            .metadata_left
            .checked_sub(bytes as usize)
            .ok_or(Error::TooLarge)?;
        Ok(())
    }
}
