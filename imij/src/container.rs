//! Chunks (SPEC 1.1): writing the header and the chunks before `DATA`,
//! editing finished files (the DATA locator, header extensions, inserted
//! chunks), and the chunk walk of in-memory files. The header itself is
//! read in [`crate::parse::header`].
//!
//! A chunk is a tag (4 bytes), `varint(len + 1)` and the payload. Length 0
//! marks an open chunk whose payload delimits itself (only critical chunks
//! may be open; `DATA` is one, so a writer can stream the pixel data without
//! knowing its size). Tag letter case, as PNG: first letter upper =
//! critical (a decoder that does not know it must fail), lower = ancillary
//! (skipped when unknown); second letter lower = private; fourth letter
//! lower = safe to copy into an edited file whose pixels changed.

use alloc::vec::Vec;

use crate::parse::header::{
    Coding, DecodeSpeed, EXT_LOCATOR, F_ALL, F_ALPHA, F_BITS, F_CHANNELS, F_CICP, F_CODING,
    F_FEATURES, F_ORIENT, F_SAMPLE, F_SPEED, Features, HEADER_VERSION, Header, ParsedHeader,
    SIGNATURE, implied_features, read_header, read_header_sized,
};
use crate::{ByteReader, Channels, Cicp, Error, ImageInfo, SampleType, put_varint};

/// An ISO 21496-1 gain map (`gMAP` chunk): the base image is the `DATA`
/// image; `image` turns it into the alternate rendition.
#[derive(Clone, Debug, PartialEq)]
pub struct GainMap {
    /// ISO 21496-1 gain map metadata (stored in its binary form, the bare
    /// payload JXL's `jhgm` also carries; zenmeta parses and writes it).
    pub params: zenpixels::GainMapMetadata,
    /// Color of the alternate rendition, when it differs from the base.
    pub alt_cicp: Option<Cicp>,
    /// Optional parametric CICP extension for the alternate rendition (`gMAP` flags bit 2).
    /// Requires `alt_cicp.is_some()` and forbids `perceptual_space`.
    pub alt_parametric_cicp: Option<crate::ParametricCicp>,
    pub alt_icc: Option<Vec<u8>>,
    /// The gain map image: a complete IMI file (any size, lossless or lossy).
    pub image: Vec<u8>,
}

/// Authoritative color for a gain map's reconstructed alternate rendition.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum GainMapColor<'a> {
    Cicp(Cicp, Option<&'a crate::ParametricCicp>),
    Icc(&'a [u8]),
}

impl GainMap {
    /// Resolve alternate color, including the base inheritance rule.
    /// Ancillary carriers remain available for exact remuxing.
    pub fn alternate_color<'a>(
        &'a self,
        base: &'a ImageInfo,
        metadata: &'a crate::Metadata,
    ) -> GainMapColor<'a> {
        match self.alt_cicp {
            Some(Cicp::UNSPECIFIED) if self.alt_parametric_cicp.is_none() => {
                if let Some(icc) = self.alt_icc.as_deref() {
                    GainMapColor::Icc(icc)
                } else {
                    GainMapColor::Cicp(Cicp::UNSPECIFIED, None)
                }
            }
            Some(cicp) => GainMapColor::Cicp(cicp, self.alt_parametric_cicp.as_ref()),
            None => match &metadata.icc {
                Some(icc) if base.is_icc_authoritative(true) => GainMapColor::Icc(icc),
                _ => GainMapColor::Cicp(base.cicp, base.parametric_cicp()),
            },
        }
    }
}

/// A chunk the library does not interpret (written and read back as is).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Ancillary tag: first letter lower case (see the module docs).
    pub tag: [u8; 4],
    pub data: Vec<u8>,
}

use crate::parse::chunks::{
    ANIM, CLLI, CSUM, DATA, DWHI, EXIF, FRAM, GMAP, ICCP, Kind, MAX_PACKED_METADATA, MCMP, MDCV,
    PRVW, Rules, SDEF, UIDX, XMP, is_critical,
};
// The science records (`cALB`, `aXES`, `cORD`, `sMDT`, `cATG`, SPEC 1.5) are not
// listed: the container carries them as ordinary ancillary chunks in
// `Metadata::chunks`, and `science::ScienceRecords` reads and writes them.
#[cfg_attr(not(any(feature = "encode", feature = "std")), allow(dead_code))]
const KNOWN: [[u8; 4]; 21] = [
    DATA,
    ICCP,
    EXIF,
    XMP,
    MDCV,
    CLLI,
    DWHI,
    PRVW,
    GMAP,
    ANIM,
    FRAM,
    MCMP,
    CSUM,
    SDEF,
    UIDX,
    *b"pDAT",
    *b"pIPG",
    *b"pREC",
    *b"pIDX",
    *b"sLOC",
    crate::pixelsum::PSUM,
];

/// A file's `cSUM` chunk, found by [`parse_checked`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChecksumChunk<'a> {
    /// File offset and length of the whole chunk.
    pub at: usize,
    pub len: usize,
    /// The pieces to check; None for an algorithm this decoder does not know.
    pub pieces: Option<crate::checksum::Pieces<'a>>,
}

impl ChecksumChunk<'_> {
    /// Whether a rewriter can recompute this checksum; rewriters refuse one
    /// they cannot rather than drop or copy it.
    pub(crate) fn rewritable(c: Option<ChecksumChunk<'_>>) -> Result<bool, Error> {
        match c {
            None => Ok(false),
            Some(ChecksumChunk { pieces: None, .. }) => {
                Err(Error::Unsupported("unknown file checksum algorithm"))
            }
            Some(_) => Ok(true),
        }
    }
}

pub(crate) fn put_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(tag);
    put_varint(out, data.len() as u64 + 1);
    out.extend_from_slice(data);
}

/// Auto-compute an upfront `HEADER_RESOURCE_HINT = 8` when the caller did not
/// supply one explicitly and the file's expanded metadata exceeds 16 MiB
/// (`WebCompact` tier). Small files (`<= 16 MiB`) omit the record and stay
/// byte-identical.
fn effective_resource_hint(meta: &crate::Metadata) -> Option<crate::ResourceHint> {
    if let Some(hint) = meta.resource_hint {
        return Some(hint);
    }
    const WEB_COMPACT_CAP: u64 = 16 << 20;
    const EXTENDED_CAP: u64 = 256 << 20;
    let mut total = 0u64;
    let mut single = 0u64;
    let mut add = |len: u64| {
        total = total.saturating_add(len);
        if len > single {
            single = len;
        }
    };
    if let Some(x) = &meta.icc {
        add(x.len() as u64);
    }
    if let Some(x) = &meta.exif {
        add(x.len() as u64);
    }
    if let Some(x) = &meta.xmp {
        add(x.len() as u64);
    }
    if meta.mastering_display.is_some() {
        add(24);
    }
    if meta.content_light_level.is_some() {
        add(8);
    }
    if meta.diffuse_white.is_some() {
        add(4);
    }
    for c in &meta.chunks {
        let len = match &c.tag {
            b"mCMP" => c
                .data
                .get(4..)
                .and_then(|p| crate::metadata_pack::unpacked_len(p).ok())
                .map_or(c.data.len() as u64, |n| n as u64),
            b"sMDT" => crate::science::wire::structured_head(&c.data)
                .ok()
                .flatten()
                .and_then(|(_, b)| crate::metadata_pack::unpacked_len(b).ok())
                .map_or(c.data.len() as u64, |n| n as u64),
            b"cATG" if c.data.first() == Some(&2) => c
                .data
                .get(2..)
                .and_then(|b| crate::metadata_pack::unpacked_len(b).ok())
                .map_or(c.data.len() as u64, |n| n as u64),
            _ => c.data.len() as u64,
        };
        add(len);
    }
    if total > WEB_COMPACT_CAP || single > WEB_COMPACT_CAP {
        let tier = if total <= EXTENDED_CAP && single <= EXTENDED_CAP {
            crate::ResourceProfileTier::Extended
        } else {
            crate::ResourceProfileTier::Large
        };
        Some(
            crate::ResourceHint::new()
                .with_total_metadata_raw_bytes(total)
                .with_max_single_metadata_raw_bytes(single)
                .with_profile_tier(tier),
        )
    } else {
        None
    }
}

/// Writes signature, header (masked form: only fields that differ from
/// their defaults) and the metadata chunks; the caller appends the `DATA`
/// chunk (see [`put_data`]). `color` is the lossy internal color space and
/// must be `Some` exactly for lossy coding. Encoders write through
/// [`write_head_features`]; this form serves tests and lab tools.
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) fn write_head(
    out: &mut Vec<u8>,
    info: &ImageInfo,
    meta: &crate::Metadata,
    coding: Coding,
    color: Option<crate::LossyColor>,
    speed: DecodeSpeed,
) -> Result<(), Error> {
    write_head_form(
        out,
        info,
        meta,
        coding,
        color,
        speed,
        Features::EMPTY,
        false,
        4,
        false,
    )
}

/// [`write_head_features`] emitting header version 4 directly (dropping
/// legacy-only syntax feature bits 26..32 absorbed by V4).
#[cfg(feature = "encode")]
pub(crate) fn write_head_v4_features(
    out: &mut Vec<u8>,
    info: &ImageInfo,
    meta: &crate::Metadata,
    coding: Coding,
    color: Option<crate::LossyColor>,
    speed: DecodeSpeed,
    features: Features,
) -> Result<(), Error> {
    use crate::parse::header::Feature;
    let features = features
        .without(Feature::UnitOrdinals)
        .without(Feature::LocalAnsContexts)
        .without(Feature::SeedBankIds)
        .without(Feature::CodingDefaults)
        .without(Feature::ModelReferences)
        .without(Feature::DcCoverage);
    write_head_form(
        out, info, meta, coding, color, speed, features, false, 4, false,
    )
}

/// Bounded group producers do not require a resident whole-image raster.
/// Version 4 remains an explicit adapter, never the default.
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) fn write_group_head_features(
    out: &mut Vec<u8>,
    info: &ImageInfo,
    meta: &crate::Metadata,
    coding: Coding,
    color: Option<crate::LossyColor>,
    speed: DecodeSpeed,
    features: Features,
    version: u8,
) -> Result<(), Error> {
    if version != HEADER_VERSION && version != 4 {
        return Err(Error::Unsupported("group header version"));
    }
    if version == 4 && features.bits() & (0x3f << 26) != 0 {
        return Err(Error::InvalidInput("reserved V4 syntax features"));
    }
    write_head_form(
        out, info, meta, coding, color, speed, features, false, version, true,
    )
}

fn write_head_form(
    out: &mut Vec<u8>,
    info: &ImageInfo,
    meta: &crate::Metadata,
    coding: Coding,
    color: Option<crate::LossyColor>,
    speed: DecodeSpeed,
    features: Features,
    full: bool,
    version: u8,
    bounded: bool,
) -> Result<(), Error> {
    // The sample type's feature (i8/i16, 64-bit) joins the declared ones;
    // what the coding and sample type imply needs no mask bit (SPEC 0.1).
    let features = match info.sample.required_feature() {
        Some(need) => features.with(need),
        None => features,
    }
    .difference(implied_features(coding, info.sample));
    if info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("dimensions must be nonzero"));
    }
    // Native band producers do not allocate a whole-image pixel buffer.
    if bounded {
        if info.checked_buffer_len_u64().is_none() {
            return Err(Error::TooLarge);
        }
    } else if info.checked_buffer_len().is_none() {
        return Err(Error::TooLarge);
    }
    info.validate_precision()?;
    if info.channels == crate::Channels::Scalar {
        if version < 3 {
            return Err(Error::Unsupported(
                "scalar channels require header version 3 or later",
            ));
        }
        if info.cicp != crate::Cicp::UNSPECIFIED {
            return Err(Error::InvalidInput("CICP on scalar channels"));
        }
    }
    let features = if info.channels.is_native_model() {
        if coding != Coding::Lossless {
            return Err(Error::Unsupported("pixel model requires lossless coding"));
        }
        features.with(crate::Feature::PixelModels)
    } else {
        features
    };
    let alpha_mode = info.alpha_wire()?;
    let features = if alpha_mode >= 2 {
        features.with(crate::Feature::AlphaInterpretation)
    } else {
        features
    };
    let parametric_record = if let Some(pc) = info.parametric_cicp() {
        pc.validate_for_packed(info.cicp, info.channels, coding)
            .map_err(|e| match e {
                Error::Corrupt(m) => Error::InvalidInput(m),
                other => other,
            })?;
        let mut buf = Vec::with_capacity(48);
        pc.encode(&mut buf)?;
        Some(buf)
    } else if matches!(
        info.channels,
        Channels::Perceptual | Channels::PerceptualAlpha
    ) {
        return Err(Error::InvalidInput(
            "Perceptual channels require ParametricCicp with perceptual_space",
        ));
    } else {
        None
    };
    let features = if parametric_record.is_some() {
        features.with(crate::Feature::ParametricCicp)
    } else {
        features
    };
    let resource_hint_record = if let Some(hint) = effective_resource_hint(meta) {
        let mut buf = Vec::with_capacity(24);
        hint.encode(&mut buf)?;
        Some(buf)
    } else {
        None
    };
    let coding_byte = match (coding, color) {
        (Coding::Lossless, None) => 0u8,
        (Coding::Lossy, Some(crate::LossyColor::Xyb)) => 1,
        (Coding::Lossy, Some(crate::LossyColor::YCoCg)) => 2,
        _ => {
            return Err(Error::InvalidInput(
                "lossy color must be given exactly for lossy coding",
            ));
        }
    };
    let orient = match meta.orientation {
        0 => 1,
        o @ 1..=8 => o,
        _ => return Err(Error::InvalidInput("orientation must be 1..=8")),
    };
    // SPEC 1.0: the feature mask right after `present`, then the present
    // fields in bit order, then the dimensions.
    let present = if full {
        F_ALL
    } else {
        let mut p = 0;
        p |= u64::from(coding_byte != 0) * F_CODING;
        p |= u64::from(info.sample != SampleType::U8) * F_SAMPLE;
        p |= u64::from(!features.is_empty()) * F_FEATURES;
        p |= u64::from(info.channels != Channels::Rgb) * F_CHANNELS;
        p |= u64::from(orient != 1) * F_ORIENT;
        p |= u64::from(speed != DecodeSpeed::Balanced) * F_SPEED;
        p |= u64::from(info.cicp != info.channels.default_cicp()) * F_CICP;
        p |= u64::from(info.has_custom_precision()) * F_BITS;
        p |= u64::from(alpha_mode != 0) * F_ALPHA;
        p
    };
    out.extend_from_slice(&SIGNATURE);
    let mut h = Vec::with_capacity(24);
    h.push(version);
    put_varint(&mut h, present);
    if present & F_FEATURES != 0 {
        put_varint(&mut h, features.bits());
    }
    if present & F_CODING != 0 {
        h.push(coding_byte);
    }
    if present & F_SAMPLE != 0 {
        h.push(info.sample as u8);
    }
    if present & F_CHANNELS != 0 {
        h.push(info.channels as u8);
    }
    if present & F_ORIENT != 0 {
        h.push(orient);
    }
    if present & F_SPEED != 0 {
        h.push(speed as u8);
    }
    if present & F_CICP != 0 {
        h.extend_from_slice(&[
            info.cicp.color_primaries,
            info.cicp.transfer_characteristics,
            info.cicp.matrix_coefficients,
            info.cicp.full_range as u8,
        ]);
    }
    if present & F_BITS != 0 {
        for c in 0..info.channels.count() {
            h.push(info.channel_bits(c).unwrap());
        }
    }
    if present & F_ALPHA != 0 {
        h.push(alpha_mode);
    }
    put_varint(&mut h, info.width as u64);
    put_varint(&mut h, info.height as u64);
    // Header records in strictly increasing ID order:
    //   8  = HEADER_RESOURCE_HINT
    //   31 = HEADER_PARAMETRIC_CICP
    if let Some(rec) = &resource_hint_record {
        put_varint(&mut h, crate::registry::HEADER_RESOURCE_HINT);
        put_varint(&mut h, rec.len() as u64);
        h.extend_from_slice(rec);
    }
    if let Some(rec) = &parametric_record {
        put_varint(&mut h, crate::registry::HEADER_PARAMETRIC_CICP);
        put_varint(&mut h, rec.len() as u64);
        h.extend_from_slice(rec);
    }
    put_varint(out, h.len() as u64);
    out.extend_from_slice(&h);
    if let Some(x) = &meta.icc {
        put_chunk(out, &ICCP, x);
    }
    if let Some(x) = &meta.mastering_display {
        put_chunk(out, &MDCV, x);
    }
    if let Some(x) = &meta.content_light_level {
        put_chunk(out, &CLLI, x);
    }
    if let Some(x) = meta.diffuse_white {
        put_chunk(out, &DWHI, &x.nits().to_be_bytes());
    }
    if let Some(x) = &meta.exif {
        put_chunk(out, &EXIF, x);
    }
    if let Some(x) = &meta.xmp {
        put_chunk(out, &XMP, x);
    }
    if let Some(g) = &meta.gain_map {
        if zenmeta::gainmap::IsoGainMapRecord::from_metadata(&g.params)
            .validate()
            .is_err()
        {
            return Err(Error::InvalidInput("invalid gain map parameters"));
        }
        if g.image.get(..8) != Some(&SIGNATURE[..]) {
            return Err(Error::InvalidInput("gain map image must be an IMI file"));
        }
        let encoded = gain_map_bytes(g)?;
        put_chunk(out, &GMAP, &encoded);
    }
    for c in &meta.chunks {
        if is_critical(&c.tag)
            || KNOWN.contains(&c.tag)
            || !c.tag.iter().all(u8::is_ascii_alphabetic)
        {
            return Err(Error::InvalidInput(
                "extra chunks need an unused ancillary tag (four letters, first lower case)",
            ));
        }
        let tag = if crate::item_metadata::is_tag(&c.tag) {
            if version >= 4 {
                crate::item_metadata::TAG
            } else {
                crate::item_metadata::LEGACY_TAG
            }
        } else {
            c.tag
        };
        put_chunk(out, &tag, &c.data);
    }
    Ok(())
}

/// Write a V4 planar header (`Feature::Planar = 38`, `HEADER_PLANAR = 33`) and
/// pre-`DATA` metadata chunks. `F_SAMPLE`, `F_CHANNELS`, and `F_BITS` are always 0.
#[cfg(feature = "encode")]
pub(crate) fn write_planar_head(
    out: &mut Vec<u8>,
    planar: &crate::PlanarInfo,
    meta: &crate::Metadata,
    outer_coding: Coding,
    speed: DecodeSpeed,
    features: Features,
) -> Result<(), Error> {
    use crate::parse::header::Feature;
    planar.validate(outer_coding).map_err(|e| match e {
        Error::Corrupt(m) => Error::InvalidInput(m),
        other => other,
    })?;
    let alpha_mode = match planar.alpha_mode() {
        crate::AlphaMode::Straight => 0u8,
        crate::AlphaMode::Premultiplied => 1,
        crate::AlphaMode::Opaque => 2,
        crate::AlphaMode::Undefined => 3,
        _ => return Err(Error::Unsupported("alpha interpretation")),
    };
    if alpha_mode != 0 && !planar.has_alpha() {
        return Err(Error::InvalidInput(
            "planar alpha mode requires Alpha plane",
        ));
    }
    let mut features = features
        .without(Feature::UnitOrdinals)
        .without(Feature::LocalAnsContexts)
        .without(Feature::SeedBankIds)
        .without(Feature::CodingDefaults)
        .without(Feature::ModelReferences)
        .without(Feature::DcCoverage)
        .union(planar.required_sample_features(outer_coding));
    if alpha_mode >= 2 {
        features = features.with(Feature::AlphaInterpretation);
    }
    if outer_coding == Coding::Lossy {
        features = features.without(Feature::Lossy);
    }
    let coding_byte = match outer_coding {
        Coding::Lossless => 0u8,
        Coding::Lossy => 1u8,
    };
    let orient = match meta.orientation {
        0 => 1,
        o @ 1..=8 => o,
        _ => return Err(Error::InvalidInput("orientation must be 1..=8")),
    };
    let resource_hint_record = if let Some(hint) = effective_resource_hint(meta) {
        let mut buf = Vec::with_capacity(24);
        hint.encode(&mut buf)?;
        Some(buf)
    } else {
        None
    };
    let parametric_record = if let Some(pc) = planar.parametric_cicp() {
        let mut buf = Vec::with_capacity(48);
        pc.encode(&mut buf)?;
        Some(buf)
    } else {
        None
    };
    let mut planar_record = Vec::with_capacity(32);
    planar.encode_header_record(outer_coding, &mut planar_record)?;

    let mut present = 0u64;
    present |= u64::from(coding_byte != 0) * F_CODING;
    // F_SAMPLE = 0, F_CHANNELS = 0, F_BITS = 0 strictly enforced on planar headers.
    present |= u64::from(!features.is_empty()) * F_FEATURES;
    present |= u64::from(orient != 1) * F_ORIENT;
    present |= u64::from(speed != DecodeSpeed::Balanced) * F_SPEED;
    present |= u64::from(planar.cicp() != planar.default_cicp()) * F_CICP;
    present |= u64::from(alpha_mode != 0) * F_ALPHA;

    out.extend_from_slice(&SIGNATURE);
    let mut h = Vec::with_capacity(64);
    h.push(HEADER_VERSION);
    put_varint(&mut h, present);
    if present & F_FEATURES != 0 {
        put_varint(&mut h, features.bits());
    }
    if present & F_CODING != 0 {
        h.push(coding_byte);
    }
    if present & F_ORIENT != 0 {
        h.push(orient);
    }
    if present & F_SPEED != 0 {
        h.push(speed as u8);
    }
    if present & F_CICP != 0 {
        let c = planar.cicp();
        h.extend_from_slice(&[
            c.color_primaries,
            c.transfer_characteristics,
            c.matrix_coefficients,
            c.full_range as u8,
        ]);
    }
    if present & F_ALPHA != 0 {
        h.push(alpha_mode);
    }
    put_varint(&mut h, u64::from(planar.width()));
    put_varint(&mut h, u64::from(planar.height()));
    // Header records in strictly increasing ID order: 8, 31, 33.
    if let Some(rec) = &resource_hint_record {
        put_varint(&mut h, crate::registry::HEADER_RESOURCE_HINT);
        put_varint(&mut h, rec.len() as u64);
        h.extend_from_slice(rec);
    }
    if let Some(rec) = &parametric_record {
        put_varint(&mut h, crate::registry::HEADER_PARAMETRIC_CICP);
        put_varint(&mut h, rec.len() as u64);
        h.extend_from_slice(rec);
    }
    put_varint(&mut h, crate::registry::HEADER_PLANAR);
    put_varint(&mut h, planar_record.len() as u64);
    h.extend_from_slice(&planar_record);
    put_varint(out, h.len() as u64);
    out.extend_from_slice(&h);

    if let Some(x) = &meta.icc {
        put_chunk(out, &ICCP, x);
    }
    if let Some(x) = &meta.mastering_display {
        put_chunk(out, &MDCV, x);
    }
    if let Some(x) = &meta.content_light_level {
        put_chunk(out, &CLLI, x);
    }
    if let Some(x) = meta.diffuse_white {
        put_chunk(out, &DWHI, &x.nits().to_be_bytes());
    }
    if let Some(x) = &meta.exif {
        put_chunk(out, &EXIF, x);
    }
    if let Some(x) = &meta.xmp {
        put_chunk(out, &XMP, x);
    }
    if let Some(g) = &meta.gain_map {
        if zenmeta::gainmap::IsoGainMapRecord::from_metadata(&g.params)
            .validate()
            .is_err()
        {
            return Err(Error::InvalidInput("invalid gain map parameters"));
        }
        if g.image.get(..8) != Some(&SIGNATURE[..]) {
            return Err(Error::InvalidInput("gain map image must be an IMI file"));
        }
        let encoded = gain_map_bytes(g)?;
        put_chunk(out, &GMAP, &encoded);
    }
    for c in &meta.chunks {
        if is_critical(&c.tag)
            || KNOWN.contains(&c.tag)
            || !c.tag.iter().all(u8::is_ascii_alphabetic)
        {
            return Err(Error::InvalidInput(
                "extra chunks need an unused ancillary tag (four letters, first lower case)",
            ));
        }
        let tag = if crate::item_metadata::is_tag(&c.tag) {
            crate::item_metadata::TAG
        } else {
            c.tag
        };
        put_chunk(out, &tag, &c.data);
    }
    Ok(())
}

/// Appends the `DATA` chunk with its length.
#[cfg(feature = "encode")]
pub(crate) fn put_data(out: &mut Vec<u8>, payload: &[u8]) {
    begin_data(out, payload.len());
    out.extend_from_slice(payload);
}

/// Start a bounded DATA chunk when the caller already has independently framed units.
#[cfg(feature = "encode")]
pub(crate) fn begin_data(out: &mut Vec<u8>, payload_len: usize) {
    out.extend_from_slice(&DATA);
    put_varint(out, payload_len as u64 + 1);
}

#[cfg_attr(not(any(feature = "encode", feature = "std")), allow(dead_code))]
fn gain_map_bytes(g: &GainMap) -> Result<Vec<u8>, Error> {
    let alt_param_bytes = if let Some(pc) = &g.alt_parametric_cicp {
        let Some(alt_cicp) = g.alt_cicp else {
            return Err(Error::InvalidInput(
                "gain map alt_parametric_cicp requires alt_cicp",
            ));
        };
        pc.validate_color_fields(alt_cicp, true)
            .map_err(|e| match e {
                Error::Corrupt(m) => Error::InvalidInput(m),
                other => other,
            })?;
        let mut buf = Vec::with_capacity(48);
        pc.encode(&mut buf)?;
        Some(buf)
    } else {
        None
    };
    let mut b = Vec::with_capacity(g.image.len() + 128);
    b.push(0); // version
    let meta = zenmeta::gainmap::serialize_iso21496_metadata(
        &g.params,
        zenmeta::gainmap::Iso21496Format::JxlJhgm,
    )
    .map_err(|_| Error::InvalidInput("gain map parameters"))?;
    put_varint(&mut b, meta.len() as u64);
    b.extend_from_slice(&meta);
    put_varint(
        &mut b,
        u64::from(g.alt_cicp.is_some())
            | (u64::from(g.alt_icc.is_some()) << 1)
            | (u64::from(alt_param_bytes.is_some()) << 2),
    );
    if let Some(c) = &g.alt_cicp {
        b.extend_from_slice(&[
            c.color_primaries,
            c.transfer_characteristics,
            c.matrix_coefficients,
            c.full_range as u8,
        ]);
    }
    if let Some(pb) = &alt_param_bytes {
        put_varint(&mut b, pb.len() as u64);
        b.extend_from_slice(pb);
    }
    if let Some(icc) = &g.alt_icc {
        put_varint(&mut b, icc.len() as u64);
        b.extend_from_slice(icc);
    }
    b.extend_from_slice(&g.image);
    Ok(b)
}

/// A gain map chunk; `Ok(None)` for a version this decoder does not know or
/// metadata it cannot parse (the chunk is ancillary: the base image still
/// decodes, and the bytes are kept as a raw chunk). Explicit `alt_parametric_cicp`
/// wire violations (e.g. bit 2 without bit 0, or invalid parametric payload) return
/// `Err(Error::Corrupt)`.
fn parse_gain_map(body: &[u8]) -> Result<Option<GainMap>, Error> {
    let mut r = ByteReader::new(body);
    let Ok(version) = r.u8() else {
        return Ok(None);
    };
    if version != 0 {
        return Ok(None);
    }
    let Ok(n) = r.var_usize() else {
        return Ok(None);
    };
    let Ok(meta_bytes) = r.bytes(n) else {
        return Ok(None);
    };
    let Ok(params) = zenmeta::gainmap::parse_iso21496_metadata(
        meta_bytes,
        zenmeta::gainmap::Iso21496Format::JxlJhgm,
    ) else {
        return Ok(None);
    };
    let Ok(flags) = r.varint() else {
        return Ok(None);
    };
    if flags & !7 != 0 {
        return Ok(None);
    }
    if flags & 4 != 0 && flags & 1 == 0 {
        return Err(Error::Corrupt("gMAP alt_parametric_cicp requires alt_cicp"));
    }
    let alt_cicp = if flags & 1 != 0 {
        let Ok(c) = r.bytes(4) else {
            return Ok(None);
        };
        if c[3] > 1 {
            return Err(Error::Corrupt("gMAP alt_cicp range"));
        }
        Some(Cicp {
            color_primaries: c[0],
            transfer_characteristics: c[1],
            matrix_coefficients: c[2],
            full_range: c[3] != 0,
        })
    } else {
        None
    };
    let alt_parametric_cicp = if flags & 4 != 0 {
        let len = r.var_usize()?;
        let pc = crate::ParametricCicp::parse(r.bytes(len)?)?;
        pc.validate_color_fields(alt_cicp.unwrap(), true)?;
        Some(pc)
    } else {
        None
    };
    let alt_icc = if flags & 2 != 0 {
        let Ok(n) = r.var_usize() else {
            return Ok(None);
        };
        let Ok(bytes) = r.bytes(n) else {
            return Ok(None);
        };
        Some(bytes.to_vec())
    } else {
        None
    };
    let Ok(img_bytes) = r.bytes(r.remaining()) else {
        return Ok(None);
    };
    if img_bytes.get(..8) != Some(&SIGNATURE[..]) {
        return Ok(None);
    }
    Ok(Some(GainMap {
        params,
        alt_cicp,
        alt_parametric_cicp,
        alt_icc,
        image: img_bytes.to_vec(),
    }))
}

/// `file` with `add` merged into its header's feature mask (SPEC 0.1),
/// except what its own fields imply; every other byte is kept. Returns
/// `file` unchanged when its feature set already covers them.
#[cfg(feature = "encode")]
pub(crate) fn require_features(file: Vec<u8>, add: Features) -> Result<Vec<u8>, Error> {
    let mut r = ByteReader::new(&file);
    let hp = read_header_sized(&mut r)?;
    if hp.declared.covers(add) {
        return Ok(file);
    }
    let header_end = r.pos;
    let head_at = header_end - hp.len;
    // Version, `present`, then the mask when bit 2 is set (SPEC 1.0).
    let mut h = ByteReader::new(&file[head_at..header_end]);
    // The file keeps its own header version: its records are numbered for it.
    let version = h.u8()?;
    let present = h.varint()?;
    if present & F_FEATURES != 0 {
        crate::parse::header::read_feature_mask(&mut h)?;
    }
    let mut head = Vec::with_capacity(hp.len + 4);
    head.push(version);
    put_varint(&mut head, present | F_FEATURES);
    put_varint(&mut head, hp.mask.union(add.difference(hp.declared)).bits());
    head.extend_from_slice(&file[head_at + h.pos..header_end]);
    let mut out = Vec::new();
    out.try_reserve_exact(file.len() + 4)
        .map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(&SIGNATURE);
    put_varint(&mut out, head.len() as u64);
    out.extend_from_slice(&head);
    out.extend_from_slice(&file[header_end..]);
    Ok(out)
}

/// A parsed file: header, its metadata chunks (borrowed: [`File::metadata`]
/// copies them out for the routes that return metadata; pixel routes never
/// copy or expand them), and the `DATA` payload (to the end of the file when
/// the chunk is open).
pub(crate) struct File<'a> {
    pub encoded_len: usize,
    pub header: Header,
    /// Metadata chunks ([`Kind::Meta`]), checked by the chunk rules, in file
    /// order (a prefix read keeps none).
    pub metadata: Vec<([u8; 4], &'a [u8])>,
    pub data: &'a [u8],
    /// Open V4 DATA terminates at the last geometry-declared tile end.
    pub data_open: bool,
    /// Preview files (`pRVW`), in file order.
    pub previews: Vec<&'a [u8]>,
    /// Animation / pages control (`aNIM`).
    pub anim: Option<&'a [u8]>,
    /// Further frames or pages (`fRAM`), in file order.
    pub frames: Vec<&'a [u8]>,
    /// The header's declared features: what the payload may use.
    pub declared: Features,
    /// The `cSUM` chunk (None when absent or ignored with [`Verify::Off`]).
    /// Its pieces were checked unless parsed with [`Verify::Defer`].
    pub checksum: Option<ChecksumChunk<'a>>,
    pub pixelsum: crate::pixelsum::Table<'a>,
    /// Final directory chunk and complete chunk length. V4 interprets its body;
    /// legacy routes retain their existing hint validation.
    pub trailing_index: Option<(&'a [u8], u64)>,
    pub metadata_limits: Option<crate::MetadataLimits>,
}

use crate::checksum::Verify;
use crate::parse::chunks;

pub(crate) fn parse_v4_prefix<'a>(data: &'a [u8], verify: Verify) -> Result<File<'a>, Error> {
    let unused_open = |_: &Header, _: Features, _: &'a [u8]| -> Result<usize, Error> {
        Err(Error::Corrupt("open DATA in prefix parse"))
    };
    parse_checked_version::<true>(
        data,
        true,
        &unused_open,
        &crate::parse::limits::Unrestricted,
        verify,
        u64::MAX,
    )
}

pub(crate) fn parse_v4_checked<'a>(
    data: &'a [u8],
    data_len: &dyn Fn(&Header, Features, &'a [u8]) -> Result<usize, Error>,
    admission: &impl crate::parse::limits::Admission,
    verify: Verify,
    max_header_bytes: u64,
) -> Result<File<'a>, Error> {
    parse_checked_version::<true>(data, false, data_len, admission, verify, max_header_bytes)
}

fn parse_checked_version<'a, const V4: bool>(
    data: &'a [u8],
    prefix: bool,
    data_len: &dyn Fn(&Header, Features, &'a [u8]) -> Result<usize, Error>,
    admission: &impl crate::parse::limits::Admission,
    verify: Verify,
    max_header_bytes: u64,
) -> Result<File<'a>, Error> {
    admission.check()?;
    let mut r = ByteReader::new(data);
    let hp = crate::parse::header::read_header_v4(&mut r, max_header_bytes)?;
    if V4 && !prefix && admission.decodes() {
        crate::parse::header::check_decodable(&hp.header, hp.declared)?;
    }
    let is_v4 = true;
    let mixed_pages = hp.mixed_pages();
    let ParsedHeader {
        header,
        declared,
        len: header_bytes,
        checksum: announced,
        ..
    } = hp;
    let announced = if verify == Verify::Off {
        None
    } else {
        announced.map(|a| a.announced)
    };
    admission.coding_profile(&header)?;
    admission.header(&header.info, header_bytes)?;
    if let Some(hint) = header.resource_hint {
        admission.resource_hint(&hint)?;
    }
    let mut hint_total_raw: u64 = 0;
    // The checksum record is read with the header: a malformed one is
    // corrupt whatever follows (SPEC 1.4).
    if let Some(a) = announced {
        a.log2()?;
    }
    let metadata_limits = admission.metadata_limits();
    let mut rules = Rules::new(mixed_pages, verify != Verify::Off)
        .with_sequence_items(declared.contains(crate::parse::header::Feature::SequenceItems))
        .with_metadata_limits(metadata_limits);
    let mut metadata = Vec::new();
    let mut pixelsum = crate::pixelsum::Table::Absent;
    let mut previews = Vec::new();
    let (mut anim, mut frames) = (None, Vec::new());
    let mut body: Option<&'a [u8]> = None;
    let mut data_open = false;
    let mut chunk: Option<(usize, usize, &'a [u8])> = None;
    // The last chunk when it is a trailing unit index: its payload and whole
    // length (SPEC 2.7).
    let mut index: Option<(&'a [u8], u64)> = None;
    let mut index_seen = false;
    let mut data_at = data.len();
    // A rule or parse error with the table read before it: a mismatching
    // piece under the bytes read explains it (SPEC 1.4).
    let walked = (|| -> Result<(), Error> {
        while r.remaining() > 0 {
            let at = r.pos;
            let tracing = is_v4 && crate::trace::on();
            let trace_labels =
                tracing.then(|| match r.data.get(at..).and_then(|tail| tail.get(..4)) {
                    Some(b"pREC") => (
                        "V4:1.3",
                        "pREC bound native record",
                        "bound record ID and native payload",
                    ),
                    Some(b"pIPG") => (
                        "V4:1.3",
                        "pIPG native record page",
                        "packed native record lengths",
                    ),
                    Some(b"pIDX") => (
                        "V4:1.2",
                        "pIDX native directory",
                        "packed native directory metadata",
                    ),
                    Some(b"sLOC") => (
                        "V4:1.1",
                        "sLOC plane directory locator",
                        "plane directory locator",
                    ),
                    _ => ("1.1", "container chunk", "chunk payload"),
                });
            if let Some((section, label, _)) = trace_labels {
                crate::trace::trace_enter_addr("chunk", section, label, r.mark());
            }
            let (tag, len) = chunks::read_head(&mut r)?;
            admission.chunk_start()?;
            let kind = rules.head(tag, len)?;
            if prefix && kind == Kind::Data {
                data_at = at;
                break;
            }
            if let Some((section, _, label)) = trace_labels {
                crate::trace::trace_enter_addr("payload", section, label, r.mark());
            }
            let payload = match len {
                Some(n) => chunks::payload(&mut r, n)?,
                None => {
                    let n = data_len(&header, declared, &data[r.pos..])?;
                    r.bytes(n)?
                }
            };
            if tracing {
                #[cfg(all(feature = "lab", feature = "std"))]
                match &tag {
                    b"pREC" => {
                        let mut record = ByteReader::new(payload);
                        if let Ok(id) = record.varint() {
                            crate::trace::tnote!("native record ID", alloc::format!("{id}"));
                        }
                    }
                    b"pIPG" => {
                        let _ = trace_native_page(payload);
                    }
                    b"pIDX" => {
                        let _ = trace_native_directory(payload);
                    }
                    _ => {}
                }
                crate::trace::exit_addr(r.mark());
                crate::trace::exit_addr(r.mark());
            }
            // The rules a payload's first bytes show come before the
            // admission charges it (every route reports them alike); a
            // prefix read (`header`, `previews`) returns no metadata, so it
            // does not check an `mCMP` record's syntax (SPEC 1.1).
            if kind.has_body_rules(&tag) {
                rules.identity(tag, payload)?;
            }
            if let Some(hint) = header.resource_hint {
                check_resource_hint_bytes(hint, tag, payload, &mut hint_total_raw)?;
            }
            admission.chunk(tag, payload)?;
            if !prefix {
                chunks::record_with_limits(tag, payload, metadata_limits)?;
                if let Some(hint) = header.resource_hint {
                    check_resource_hint_cbor(hint, tag, payload, metadata_limits)?;
                }
            }
            index = (kind == Kind::UnitIndex).then(|| (payload, (r.pos - at) as u64));
            index_seen |= kind == Kind::UnitIndex;
            if kind == Kind::UnitIndex && header.planar.is_some() {
                return Err(Error::Corrupt("uIDX forbidden on planar file"));
            }
            if tag == crate::pixelsum::PSUM {
                pixelsum = crate::pixelsum::parse(payload)?;
                continue;
            }
            match kind {
                Kind::Data => {
                    body = Some(payload);
                    data_open = len.is_none();
                }
                Kind::Preview => previews.push(payload),
                Kind::Anim => anim = Some(payload),
                Kind::Frame => frames.push(payload),
                Kind::Checksum => chunk = Some((at, r.pos - at, payload)),
                // A prefix read (`header`, `previews`) returns no metadata.
                Kind::Meta if !prefix => {
                    metadata.try_reserve(1).map_err(|_| Error::TooLarge)?;
                    metadata.push((tag, payload));
                }
                Kind::Meta | Kind::Ignored | Kind::Plane | Kind::UnitIndex => {}
            }
        }
        Ok(())
    })();
    walked?;
    if is_v4 && index_seen && index.is_none() {
        return Err(Error::Corrupt("V4 directory is not the final chunk"));
    }
    let checksum = if prefix {
        prefix_checksum(data, data_at, announced, chunk)?
    } else {
        let pieces = crate::checksum::pieces(data, announced, chunk)?;
        if let (Some(p), Verify::Now(threads)) = (&pieces, verify) {
            p.verify_all(threads)?;
        }
        chunk.map(|(at, len, _)| ChecksumChunk { at, len, pieces })
    };
    let finished = if prefix {
        rules.finish_prefix()
    } else {
        rules.finish()
    };
    finished?;
    // A trailing unit index is checked against the records as a hint is
    // (SPEC 2.7), by every route that parses the whole file.
    if let (Some((payload, len)), false) = (index, prefix) {
        let checked = admission
            .hint(payload.len())
            .and_then(|()| crate::v4::file::check_tail_locator(payload, len).map(|_| ()));
        checked?;
    }
    if matches!(pixelsum, crate::pixelsum::Table::Known(..)) {
        pixelsum.check_count(crate::pixelsum::image_count(anim)?)?;
        if !prefix {
            pixelsum.check_count(frames.len() as u64 + 1)?;
        }
    }
    let encoded_len = data.len();
    let data = if prefix { &[][..] } else { body.unwrap() };
    Ok(File {
        encoded_len,
        header,
        metadata,
        data,
        data_open,
        previews,
        anim,
        frames,
        declared,
        checksum,
        pixelsum,
        trailing_index: index,
        metadata_limits,
    })
}

fn check_resource_hint_bytes(
    hint: crate::ResourceHint,
    tag: [u8; 4],
    payload: &[u8],
    running_total: &mut u64,
) -> Result<(), Error> {
    if matches!(
        &tag,
        b"DATA"
            | b"uIDX"
            | b"pRVW"
            | b"aNIM"
            | b"fRAM"
            | b"pDAT"
            | b"pIPG"
            | b"pREC"
            | b"pIDX"
            | b"sLOC"
            | b"cSUM"
            | b"pSUM"
    ) {
        return Ok(());
    }
    let raw_len: u64 = match &tag {
        b"mCMP" => {
            let packed = payload
                .get(4..)
                .ok_or(Error::Corrupt("short compressed metadata"))?;
            crate::metadata_pack::unpacked_len(packed)? as u64
        }
        b"sMDT" => {
            if let Ok(Some((_, body))) = crate::science::wire::structured_head(payload)
                && let Ok(unpacked) = crate::metadata_pack::unpacked_len(body)
            {
                unpacked as u64
            } else {
                payload.len() as u64
            }
        }
        b"cATG" if payload.first() == Some(&2) => {
            if let Some(body) = payload.get(2..)
                && let Ok(unpacked) = crate::metadata_pack::unpacked_len(body)
            {
                unpacked as u64
            } else {
                payload.len() as u64
            }
        }
        _ => payload.len() as u64,
    };
    check_resource_hint_extent(hint, raw_len, *running_total)?;
    *running_total = running_total.saturating_add(raw_len);
    Ok(())
}

pub(crate) fn check_resource_hint_extent(
    hint: crate::ResourceHint,
    raw_len: u64,
    running_total: u64,
) -> Result<(), Error> {
    if let Some(single_limit) = hint.max_single_metadata_raw_bytes()
        && raw_len > single_limit
    {
        return Err(Error::Corrupt("metadata exceeds header resource hint"));
    }
    if let Some(total_limit) = hint.total_metadata_raw_bytes()
        && running_total.saturating_add(raw_len) > total_limit
    {
        return Err(Error::Corrupt("metadata exceeds header resource hint"));
    }
    Ok(())
}

#[cfg(feature = "std")]
pub(crate) fn check_resource_hint_bytes_pub(
    hint: crate::ResourceHint,
    tag: [u8; 4],
    payload: &[u8],
    running_total: &mut u64,
) -> Result<(), Error> {
    check_resource_hint_bytes(hint, tag, payload, running_total)
}

pub(crate) fn check_resource_hint_cbor(
    hint: crate::ResourceHint,
    tag: [u8; 4],
    payload: &[u8],
    metadata_limits: Option<crate::MetadataLimits>,
) -> Result<(), Error> {
    let Some(max_depth) = hint.max_cbor_depth() else {
        return Ok(());
    };
    if tag != *b"sMDT" {
        return Ok(());
    }
    let Some((identity, body)) = crate::science::wire::structured_head(payload)? else {
        return Ok(());
    };
    if identity.format != crate::science::StructuredFormat::Cbor {
        return Ok(());
    }
    let raw = match metadata_limits {
        Some(lim) => crate::metadata_pack::unpack_with_limits(body, lim)?,
        None => crate::metadata_pack::unpack(body, usize::MAX)?,
    };
    let limits = crate::science::CborLimits {
        max_bytes: raw.len(),
        max_depth: max_depth as usize,
        max_items: usize::MAX,
        max_string_bytes: raw.len(),
    };
    let mut reader = crate::science::CborReader::new(&raw, limits)?;
    while reader
        .next_event()
        .map_err(|e| match e {
            Error::TooLarge => Error::Corrupt("metadata exceeds header resource hint"),
            other => other,
        })?
        .is_some()
    {}
    Ok(())
}

#[cfg(all(feature = "lab", feature = "std"))]
fn trace_native_page(payload: &[u8]) -> Result<(), Error> {
    let raw = crate::metadata_pack::unpack(payload, 64 << 10)?;
    let mut r = ByteReader::new(&raw);
    let first = r.varint()?;
    let count = r.varint()?;
    let first_len = r.varint()?;
    crate::trace::tnote!("first native record", alloc::format!("{first}"));
    crate::trace::tnote!("records in page", alloc::format!("{count}"));
    if first_len == 0 {
        let base = r.varint()?;
        let width = r.u8()?;
        crate::trace::tnote!("length encoding", "base plus packed residuals".into());
        crate::trace::tnote!("base record bytes", alloc::format!("{base}"));
        crate::trace::tnote!("length residual bits", alloc::format!("{width}"));
    } else {
        crate::trace::tnote!("length encoding", "varints".into());
    }
    Ok(())
}

#[cfg(all(feature = "lab", feature = "std"))]
fn trace_native_directory(payload: &[u8]) -> Result<(), Error> {
    let raw = crate::metadata_pack::unpack(payload, 4 << 20)?;
    crate::parse::records::head_records(&raw, |id, payload| {
        if id == crate::registry::DIRECTORY_RECORD_PAGES {
            let mut r = ByteReader::new(payload);
            let schema = r.varint()?;
            let count = r.varint()?;
            let size = r.varint()?;
            crate::trace::tnote!("native page schema", alloc::format!("{schema}"));
            crate::trace::tnote!("native directory records", alloc::format!("{count}"));
            crate::trace::tnote!("nominal records per page", alloc::format!("{size}"));
        }
        Ok(())
    })
}

impl<'a> File<'a> {
    /// Borrow only one image's compressed span and directory. The surrounding
    /// consumer retains sequence controls, metadata and bitmap verification.
    pub(crate) fn image_view(&self) -> Self {
        Self {
            encoded_len: self.encoded_len,
            header: self.header.clone(),
            declared: self.declared,
            data: self.data,
            data_open: self.data_open,
            trailing_index: self.trailing_index,
            metadata: Vec::new(),
            previews: Vec::new(),
            anim: None,
            frames: Vec::new(),
            checksum: None,
            pixelsum: crate::pixelsum::Table::Absent,
            metadata_limits: self.metadata_limits,
        }
    }
}

/// A prefix read: checks the pieces that lie wholly before `DATA` (at file
/// offset `data_at`) when the table precedes them; nothing is required.
fn prefix_checksum<'a>(
    data: &'a [u8],
    data_at: usize,
    announced: Option<crate::checksum::Announced>,
    chunk: Option<(usize, usize, &'a [u8])>,
) -> Result<Option<ChecksumChunk<'a>>, Error> {
    let (Some(a), Some((at, len, payload))) = (announced, chunk) else {
        return Ok(None);
    };
    crate::checksum::same_algorithm(a.algorithm_id()?, payload)?;
    let Some(table) = crate::checksum::parse_payload(payload)? else {
        return Ok(None);
    };
    table.check(a.log2()?, None)?;
    let covered = crate::checksum::Covered {
        data,
        at,
        chunk_len: len,
    };
    let end = covered.offset(data_at);
    if end > table.covered_len {
        return Err(Error::Corrupt("cSUM length does not match the file"));
    }
    let pieces = crate::checksum::Pieces { covered, table };
    pieces.verify(pieces.inside(0..end))?;
    Ok(Some(ChecksumChunk {
        at,
        len,
        pieces: Some(pieces),
    }))
}

impl File<'_> {
    /// The file's metadata, copied out of its chunks (an `mCMP` record
    /// expanded): for the routes that return it.
    pub(crate) fn metadata(&self) -> Result<crate::Metadata, Error> {
        let mut meta = crate::Metadata {
            orientation: self.header.orientation,
            resource_hint: self.header.resource_hint,
            ..Default::default()
        };
        for &(tag, payload) in &self.metadata {
            keep_metadata_with_limits(&mut meta, tag, payload, self.metadata_limits)?;
        }
        Ok(meta)
    }
}

/// Keeps a metadata chunk ([`Kind::Meta`], already checked by the chunk
/// rules) in `meta`: an `mCMP` record expanded into the chunk it
/// compresses, a gain map parsed (kept raw when it does not parse), and
/// unknown ancillary chunks as [`Chunk`]s.
pub(crate) fn keep_metadata(
    meta: &mut crate::Metadata,
    tag: [u8; 4],
    payload: &[u8],
) -> Result<(), Error> {
    keep_metadata_with_limits(meta, tag, payload, None)
}

pub(crate) fn keep_metadata_with_limits(
    meta: &mut crate::Metadata,
    tag: [u8; 4],
    payload: &[u8],
    limits: Option<crate::MetadataLimits>,
) -> Result<(), Error> {
    if tag == crate::pixelsum::PSUM {
        return Ok(());
    }
    match tag {
        MCMP => {
            // The chunk rules checked the record's syntax: expand it.
            let max_len = limits.map_or(MAX_PACKED_METADATA, |l| {
                usize::try_from(l.max_single_chunk_bytes()).unwrap_or(usize::MAX)
            });
            let decoded = crate::metadata_pack::expand(&payload[4..], max_len)?;
            // Transfer ownership; do not temporarily retain two expanded copies.
            match payload[..4].try_into().unwrap() {
                ICCP => meta.icc = Some(decoded),
                EXIF => meta.exif = Some(decoded),
                _ => meta.xmp = Some(decoded),
            }
        }
        ICCP => meta.icc = Some(payload.to_vec()),
        EXIF => meta.exif = Some(payload.to_vec()),
        XMP => meta.xmp = Some(payload.to_vec()),
        DWHI => meta.diffuse_white = Some(chunks::diffuse_white(payload)?),
        MDCV => meta.mastering_display = payload.try_into().ok(),
        CLLI => meta.content_light_level = payload.try_into().ok(),
        GMAP => match parse_gain_map(payload)? {
            Some(g) => meta.gain_map = Some(g),
            None => meta.chunks.push(Chunk {
                tag,
                data: payload.to_vec(),
            }),
        },
        t => meta.chunks.push(Chunk {
            tag: t,
            data: payload.to_vec(),
        }),
    }
    Ok(())
}

/// File offset of the `DATA` chunk; the chunks before it must be bounded.
pub(crate) fn data_at(file: &[u8]) -> Result<usize, Error> {
    let mut r = ByteReader::new(file);
    read_header(&mut r)?;
    Ok(chunks::walk_to_data(&mut r, |_, _| {})?.0)
}

/// Rewrites a file with `chunks` inserted just before `DATA`.
#[cfg(feature = "encode")]
pub(crate) fn insert_before_data(
    file: &[u8],
    chunks: &[([u8; 4], &[u8])],
) -> Result<Vec<u8>, Error> {
    let at = data_at(file)?;
    let mut out =
        Vec::with_capacity(file.len() + chunks.iter().map(|c| c.1.len() + 8).sum::<usize>());
    out.extend_from_slice(&file[..at]);
    for (t, d) in chunks {
        put_chunk(&mut out, t, d);
    }
    out.extend_from_slice(&file[at..]);
    // The chunks before DATA changed: refresh the DATA locator.
    locate(out)
}

/// Writes, refreshes or removes the DATA locator of a complete file: a file
/// whose DATA head has a unit table hint gets one, any other file loses a
/// stale one. Writers call it last, after every chunk before DATA is in
/// place.
pub(crate) fn locate(file: Vec<u8>) -> Result<Vec<u8>, Error> {
    let mut r = ByteReader::new(&file);
    read_header_sized(&mut r)?;
    with_extension(file, EXT_LOCATOR, None)
}

/// `file` with header extension `id` set to `rec` (or removed for `None`),
/// the records kept in strictly increasing id order (SPEC 1.0). Returns
/// `file` itself when nothing changes.
pub(crate) fn with_extension(file: Vec<u8>, id: u64, rec: Option<&[u8]>) -> Result<Vec<u8>, Error> {
    let mut r = ByteReader::new(&file);
    let hp = read_header_sized(&mut r)?;
    let header_end = r.pos;
    let head = &file[header_end - hp.len..header_end];
    let mut recs: Vec<(u64, &[u8])> = Vec::new();
    let mut h = ByteReader::new(&file[hp.ext_at..header_end]);
    while h.remaining() != 0 {
        let x = h.varint()?;
        let len = h.var_usize()?;
        let b = h.bytes(len)?;
        if x != id {
            recs.push((x, b));
        }
    }
    if let Some(rec) = rec {
        recs.insert(recs.partition_point(|r| r.0 < id), (id, rec));
    }
    let mut out_head = file[header_end - hp.len..hp.ext_at].to_vec();
    for (x, b) in &recs {
        put_varint(&mut out_head, *x);
        put_varint(&mut out_head, b.len() as u64);
        out_head.extend_from_slice(b);
    }
    if out_head == head {
        return Ok(file);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(file.len() - hp.len + out_head.len() + 10)
        .map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(&SIGNATURE);
    put_varint(&mut out, out_head.len() as u64);
    out.extend_from_slice(&out_head);
    out.extend_from_slice(&file[header_end..]);
    Ok(out)
}
