//! Canonical four-facet content identity for standalone IMI images:
//!
//! 1. **Raw bytes** — exact encoded `.imij` bytes (changes on any re-encode,
//!    compression level, tiling, `mCMP` change, chunk reorder, or edit).
//! 2. **Sample bits** (`pSUM`) — canonical little-endian reconstructed sample
//!    bits and geometry (invariant across lossless recompression, sample
//!    interpretation edits, and descriptive metadata edits).
//! 3. **Sample interpretation** — everything that governs how stored samples
//!    render or map to physical values: visual color management (`CICP`,
//!    `ParametricCicp`, `alpha_mode`, effective `sig_bits`, `orientation`,
//!    uncompressed `iCCP`, HDR `cLLI`/`dWHI`/`mDCv`, `gMAP` decoded pixels &
//!    interpretation), planar layout (`PlanarInfo`), **and** scientific /
//!    tabular numeric interpretation (`aXES`, `cALB`, unpacked `cATG`, `cORD`).
//!    Invariant across lossless recompression (including gain-map and `cATG`
//!    recompression), `mCMP` compression, chunk reordering, and descriptive
//!    metadata edits.
//! 4. **Descriptive & structured metadata** — uncompressed `eXIf`, `xMPp`,
//!    unpacked `sMDT`, and custom ancillary chunks, canonically sorted so
//!    `mCMP` / `sMDT` compression and chunk ordering never alter the digest.
//!
//! Combining Facets 2 and 3 yields [`ImageDigests::content`]
//! (`"IMI/v1/content\0\0"`), the canonical third-party signing target that
//! survives lossless reencoding and descriptive metadata additions (including
//! carrying the signature itself inside an `sMDT` chunk) while breaking on any
//! pixel, color-management, or scientific-interpretation change.
//!
//! Single-image scope: multi-frame animations and multi-page documents
//! (`aNIM`/`fRAM`) fail closed with [`Error::Unsupported`] rather than silently
//! hashing only frame 0.

use alloc::vec::Vec;

use crate::container::File;
use crate::hash::{Digest, HashAlgorithm, HashProvider, Hasher};
use crate::{Error, ImageInfo, Limits, Metadata, PlanarInfo, put_varint};

const DOMAIN_INTERP: &[u8; 16] = b"IMI/v1/interp\0\0\0";
const DOMAIN_META: &[u8; 16] = b"IMI/v1/meta\0\0\0\0\0";
const DOMAIN_CONTENT: &[u8; 16] = b"IMI/v1/content\0\0";
const IMI_MAGIC: &[u8; 8] = b"\x89IMI\r\n\x1a\n";
const MAX_CANONICAL_META_BYTES: usize = 16 * 1024 * 1024;

/// Scientific/numeric sample-interpretation chunk tags included in Facet 3.
const INTERP_CHUNKS: [[u8; 4]; 4] = [*b"aXES", *b"cALB", *b"cATG", *b"cORD"];

/// Four orthogonal content digests (plus the combined `content` binding over
/// `samples + interpretation`) for one standalone IMI image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageDigests {
    raw: Digest,
    samples: Option<Digest>,
    interpretation: Digest,
    metadata: Digest,
    content: Option<Digest>,
}

impl ImageDigests {
    /// Digest of the exact encoded `.imij` bytes.
    pub const fn raw(&self) -> Digest {
        self.raw
    }

    /// Canonical reconstructed sample-bit digest (`pSUM` domain), when decoded.
    pub const fn samples(&self) -> Option<Digest> {
        self.samples
    }

    /// Canonical sample-interpretation digest (color management + planar roles
    /// + scientific calibration/axes/categories/coordinates).
    pub const fn interpretation(&self) -> Digest {
        self.interpretation
    }

    /// Canonical descriptive/structured metadata digest (`eXIf`, `xMPp`,
    /// unpacked `sMDT`, and other non-interpretation ancillary chunks).
    pub const fn metadata(&self) -> Digest {
        self.metadata
    }

    /// Canonical combined `(samples + interpretation)` content identity
    /// (`"IMI/v1/content\0\0"`), present when `samples()` was computed.
    ///
    /// Suitable as a third-party MAC/signature payload: survives lossless
    /// reencoding, `mCMP`/`sMDT`/`cATG` compression changes, and adding
    /// descriptive metadata (including storing the signature in `sMDT`), while
    /// changing on any pixel, color, or scientific-interpretation modification.
    pub const fn content(&self) -> Option<Digest> {
        self.content
    }
}

/// Compute the canonical combined `(samples + interpretation)` content binding
/// digest (`"IMI/v1/content\0\0"`). Both component digests must share the same
/// [`HashAlgorithm`].
pub fn content_digest_from_parts(
    samples: Digest,
    interpretation: Digest,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    let algo = samples.algorithm();
    if interpretation.algorithm() != algo {
        return Err(Error::InvalidInput(
            "samples and interpretation digests must use the same algorithm",
        ));
    }
    let mut h = Hasher::try_new(algo, provider)?;
    h.update(DOMAIN_CONTENT)?;
    h.update(&[algo.wire()])?;
    h.update(samples.as_bytes())?;
    h.update(interpretation.as_bytes())?;
    h.finish()
}

fn is_interp_chunk(tag: [u8; 4]) -> bool {
    INTERP_CHUNKS.contains(&tag)
}

fn feed_varint(h: &mut Hasher, n: u64) -> Result<(), Error> {
    let mut buf = Vec::new();
    put_varint(&mut buf, n);
    h.update(&buf)
}

fn feed_opt_bytes(h: &mut Hasher, bytes: Option<&[u8]>) -> Result<(), Error> {
    match bytes {
        Some(b) => {
            h.update(&[1])?;
            feed_varint(h, b.len() as u64)?;
            h.update(b)
        }
        None => h.update(&[0]),
    }
}

fn max_meta_unpack(limits: &Limits) -> usize {
    usize::try_from(limits.max_bytes)
        .unwrap_or(MAX_CANONICAL_META_BYTES)
        .min(MAX_CANONICAL_META_BYTES)
}

fn canonical_catg_payload(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    if raw.len() >= 2 && raw[0] == 1 {
        let unpacked = crate::metadata_pack::unpack(&raw[2..], max_bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(3 + unpacked.len())
            .map_err(|_| Error::TooLarge)?;
        out.push(1);
        out.push(raw[0]);
        out.push(raw[1]);
        out.extend_from_slice(&unpacked);
        Ok(out)
    } else {
        let mut out = Vec::new();
        out.try_reserve_exact(1 + raw.len())
            .map_err(|_| Error::TooLarge)?;
        out.push(0);
        out.extend_from_slice(raw);
        Ok(out)
    }
}

fn canonical_smdt_payload(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    if let Ok(Some((_, body))) = crate::science::wire::structured_head(raw) {
        let prefix = &raw[..raw.len() - body.len()];
        let unpacked = crate::metadata_pack::unpack(body, max_bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(1 + prefix.len() + unpacked.len())
            .map_err(|_| Error::TooLarge)?;
        out.push(1);
        out.extend_from_slice(prefix);
        out.extend_from_slice(&unpacked);
        Ok(out)
    } else {
        let mut out = Vec::new();
        out.try_reserve_exact(1 + raw.len())
            .map_err(|_| Error::TooLarge)?;
        out.push(0);
        out.extend_from_slice(raw);
        Ok(out)
    }
}

fn parse_still_file<'a>(
    file: &'a [u8],
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<File<'a>, Error> {
    let session = crate::decode_resources::DecodeSession::new(
        crate::decode_resources::DecodePolicy::default().with_output_limits(*limits),
    );
    let admission = session.v4_models();
    let parsed = crate::v4::admitted::parse_structure(file, &admission, limits.verify_checksum)?;
    if parsed.anim.is_some() || !parsed.frames.is_empty() {
        return Err(Error::Unsupported(
            "multi-frame and multi-page sequences are not supported by single-image facets",
        ));
    }
    if limits.verify_checksum
        && provider.is_some()
        && let Some(pieces) = parsed.checksum.and_then(|c| c.pieces)
    {
        pieces.verify_all_with_provider(1, provider)?;
    }
    Ok(parsed)
}

fn decode_samples_digest(
    file: &[u8],
    parsed: &File<'_>,
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    if parsed.header.planar.is_some() {
        let planar = crate::decode_planar_with_limits(file, limits).map_err(|e| e.decompose().0)?;
        let slices = planar.plane_slices();
        crate::pixelsum::digest_planar_with_provider(algo, planar.info(), 0, &slices, provider)
    } else {
        let (dec_info, pixels) = crate::v1::decode_with_limits(file, limits)?;
        crate::pixelsum::digest_packed_with_provider(
            algo,
            &dec_info,
            0,
            &pixels,
            dec_info.row_bytes(),
            provider,
        )
    }
}

/// Compute the canonical **Sample Interpretation** digest (Facet 3) from an
/// already-probed packed [`ImageInfo`] and [`Metadata`].
///
/// Covers visual color/rendering state (`CICP`, `ParametricCicp`, `alpha_mode`,
/// normalized `sig_bits`, normalized `orientation`, uncompressed `iCCP`,
/// `cLLI`, `dWHI`, `mDCv`, `gMAP`) and scientific/tabular numeric semantics
/// (`aXES`, `cALB`, unpacked `cATG`, `cORD`).
pub fn interpretation_digest_from_parts(
    info: &ImageInfo,
    meta: &Metadata,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    interpretation_digest_inner(info, None, meta, algo, &Limits::DEFAULT, provider, 0)
}

fn interpretation_digest_inner(
    info: &ImageInfo,
    planar: Option<&PlanarInfo>,
    meta: &Metadata,
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
    depth: u8,
) -> Result<Digest, Error> {
    info.validate_precision()?;
    let max_meta = max_meta_unpack(limits);
    let mut h = Hasher::try_new(algo, provider)?;
    h.update(DOMAIN_INTERP)?;

    // 1. Authoritative header color / alpha / precision / orientation.
    h.update(&[
        info.cicp.color_primaries,
        info.cicp.transfer_characteristics,
        info.cicp.matrix_coefficients,
        info.cicp.full_range as u8,
        info.alpha_wire()?,
    ])?;
    let mut sig = [0u8; 4];
    for c in 0..4 {
        sig[c] = info.channel_bits(c).unwrap_or(0);
    }
    h.update(&sig)?;
    let orientation = if (1..=8).contains(&meta.orientation) {
        meta.orientation
    } else {
        1
    };
    h.update(&[orientation])?;

    // 1b. Native planar layout semantics (roles, subsampling, per-plane bit depth).
    if let Some(pinfo) = planar {
        h.update(&[1])?;
        feed_varint(&mut h, pinfo.plane_count() as u64)?;
        for spec in pinfo.planes() {
            h.update(&[spec.role().wire_kind()])?;
            h.update(&spec.role().generic_id().to_le_bytes())?;
            h.update(&[
                spec.sample() as u8,
                spec.significant_bits(),
                spec.hx(),
                spec.vy(),
            ])?;
        }
    } else {
        h.update(&[0])?;
    }

    // 2. Parametric CICP (header record 31 canonical bytes).
    if let Some(pc) = info.parametric_cicp() {
        let mut buf = Vec::new();
        pc.encode(&mut buf)?;
        feed_opt_bytes(&mut h, Some(&buf))?;
    } else {
        feed_opt_bytes(&mut h, None)?;
    }

    // 3. Uncompressed ICC profile (invariant to mCMP compression).
    feed_opt_bytes(&mut h, meta.icc())?;

    // 4. HDR rendering metadata in fixed tag order: cLLI, dWHI, mDCv.
    let clli = meta.content_light_level();
    feed_opt_bytes(&mut h, clli.as_ref().map(|b| b.as_slice()))?;
    let dwhi_bytes = meta
        .diffuse_white()
        .map(|w| w.nits().to_bits().to_le_bytes());
    feed_opt_bytes(&mut h, dwhi_bytes.as_ref().map(|b| b.as_slice()))?;
    let mdcv = meta.mastering_display();
    feed_opt_bytes(&mut h, mdcv.as_ref().map(|b| b.as_slice()))?;

    // 5. Gain map: canonical ISO 21496-1 params, alt color, and nested gain-map
    //    decoded pixels + interpretation (invariant to lossless gain-map recompression;
    //    bounded recursion depth 1).
    if let Some(gm) = meta.gain_map() {
        h.update(&[1])?;
        let params = zenmeta::gainmap::serialize_iso21496_metadata(
            &gm.params,
            zenmeta::gainmap::Iso21496Format::JxlJhgm,
        )
        .map_err(|_| Error::InvalidInput("gain map parameters"))?;
        feed_varint(&mut h, params.len() as u64)?;
        h.update(&params)?;
        if let Some(c) = &gm.alt_cicp {
            h.update(&[
                1,
                c.color_primaries,
                c.transfer_characteristics,
                c.matrix_coefficients,
                c.full_range as u8,
            ])?;
        } else {
            h.update(&[0])?;
        }
        if let Some(pc) = &gm.alt_parametric_cicp {
            let mut buf = Vec::new();
            pc.encode(&mut buf)?;
            feed_opt_bytes(&mut h, Some(&buf))?;
        } else {
            feed_opt_bytes(&mut h, None)?;
        }
        feed_opt_bytes(&mut h, gm.alt_icc.as_deref())?;
        if depth == 0 && gm.image.starts_with(IMI_MAGIC) {
            let gm_file = parse_still_file(&gm.image, limits, provider)?;
            let gm_meta = gm_file.metadata()?;
            let gm_interp = interpretation_digest_inner(
                &gm_file.header.info,
                gm_file.header.planar.as_ref(),
                &gm_meta,
                algo,
                limits,
                provider,
                1,
            )?;
            let gm_samples = decode_samples_digest(&gm.image, &gm_file, algo, limits, provider)?;
            h.update(&[1])?;
            h.update(gm_interp.as_bytes())?;
            h.update(gm_samples.as_bytes())?;
        } else {
            h.update(&[0])?;
            let gm_raw = algo.try_digest(&gm.image, provider)?;
            h.update(gm_raw.as_bytes())?;
        }
    } else {
        h.update(&[0])?;
    }

    // 6. Scientific / numeric sample-interpretation chunks in canonical order
    //    (aXES, cALB, cATG, cORD), unpacking cATG internal metadata_pack bodies
    //    before sorting so chunk order and internal compression never alter the digest.
    for tag in INTERP_CHUNKS {
        let mut payloads: Vec<Vec<u8>> = Vec::new();
        for chunk in meta.chunks.iter().filter(|c| c.tag == tag) {
            if tag == *b"cATG" {
                payloads.push(canonical_catg_payload(&chunk.data, max_meta)?);
            } else {
                payloads.push(chunk.data.clone());
            }
        }
        payloads.sort_unstable();
        feed_varint(&mut h, payloads.len() as u64)?;
        for p in &payloads {
            feed_varint(&mut h, p.len() as u64)?;
            h.update(p)?;
        }
    }

    h.finish()
}

/// Compute the canonical **Descriptive & Structured Metadata** digest (Facet 4)
/// from an already-probed [`Metadata`].
///
/// Covers uncompressed `eXIf`, `xMPp`, unpacked `sMDT`, and custom ancillary
/// chunks in canonical sorted `(tag, payload)` order, so `mCMP` compression,
/// `sMDT` internal packing, and chunk reordering never alter the digest.
pub fn metadata_digest_from_parts(
    meta: &Metadata,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    metadata_digest_inner(meta, algo, &Limits::DEFAULT, provider)
}

fn metadata_digest_inner(
    meta: &Metadata,
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    let max_meta = max_meta_unpack(limits);
    let mut entries: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    if let Some(exif) = meta.exif() {
        entries.push((*b"eXIf", exif.to_vec()));
    }
    if let Some(xmp) = meta.xmp() {
        entries.push((*b"xMPp", xmp.to_vec()));
    }
    for chunk in &meta.chunks {
        if !is_interp_chunk(chunk.tag) {
            if chunk.tag == *b"sMDT" {
                entries.push((chunk.tag, canonical_smdt_payload(&chunk.data, max_meta)?));
            } else {
                entries.push((chunk.tag, chunk.data.clone()));
            }
        }
    }
    entries.sort_unstable();

    let mut h = Hasher::try_new(algo, provider)?;
    h.update(DOMAIN_META)?;
    feed_varint(&mut h, entries.len() as u64)?;
    for (tag, payload) in &entries {
        h.update(tag)?;
        feed_varint(&mut h, payload.len() as u64)?;
        h.update(payload)?;
    }
    h.finish()
}

/// Compute `raw`, `interpretation`, and `metadata` digests for a standalone
/// `.imij` file under `limits` without decoding primary image pixels
/// (`samples()` and `content()` are `None`).
///
/// If an embedded IMI gain map (`gMAP`) is present, its pixels are decoded
/// under `limits` so `interpretation()` remains identical to [`image_digests`].
/// Multi-frame animations and multi-page sequences fail closed with
/// [`Error::Unsupported`].
pub fn probe_digests(
    file: &[u8],
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<ImageDigests, Error> {
    let raw = algo.try_digest(file, provider)?;
    let parsed = parse_still_file(file, limits, provider)?;
    let meta = parsed.metadata()?;
    let interpretation = interpretation_digest_inner(
        &parsed.header.info,
        parsed.header.planar.as_ref(),
        &meta,
        algo,
        limits,
        provider,
        0,
    )?;
    let metadata = metadata_digest_inner(&meta, algo, limits, provider)?;
    Ok(ImageDigests {
        raw,
        samples: None,
        interpretation,
        metadata,
        content: None,
    })
}

/// Compute all four canonical digests (`raw`, `samples` via `pSUM` domain,
/// `interpretation`, and `metadata`) plus the combined `content` binding
/// (`samples + interpretation`) for a standalone packed or native planar
/// `.imij` file under `limits`.
///
/// Multi-frame animations and multi-page sequences fail closed with
/// [`Error::Unsupported`].
pub fn image_digests(
    file: &[u8],
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<ImageDigests, Error> {
    let raw = algo.try_digest(file, provider)?;
    let parsed = parse_still_file(file, limits, provider)?;
    let meta = parsed.metadata()?;
    let interpretation = interpretation_digest_inner(
        &parsed.header.info,
        parsed.header.planar.as_ref(),
        &meta,
        algo,
        limits,
        provider,
        0,
    )?;
    let metadata = metadata_digest_inner(&meta, algo, limits, provider)?;
    let samples = decode_samples_digest(file, &parsed, algo, limits, provider)?;
    let content = content_digest_from_parts(samples, interpretation, provider)?;

    Ok(ImageDigests {
        raw,
        samples: Some(samples),
        interpretation,
        metadata,
        content: Some(content),
    })
}

#[cfg(all(test, feature = "encode", feature = "std"))]
mod tests {
    use super::*;
    use crate::hash::{HashProvider, HashStream};
    use crate::science::{Category, ScienceRecords, StructuredFormat, StructuredMetadata};
    use crate::v4::CheckDescriptor;
    use crate::{
        AlphaMode, Channels, Chunk, Cicp, DecodeSpeed, FrameConfig, GainMap, ImageRef,
        ImiEncoderConfig, Metadata, PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, SampleType,
        SequenceEncoder, SequenceItem, SequenceKind,
    };
    use alloc::{boxed::Box, sync::Arc, vec};

    struct SyntheticShaProvider;

    struct SyntheticStream {
        buf: Vec<u8>,
        suite_id: u64,
        width: usize,
    }

    impl HashStream for SyntheticStream {
        fn update(&mut self, data: &[u8]) -> Result<(), Error> {
            self.buf.extend_from_slice(data);
            Ok(())
        }
        fn finish_into(&self, out: &mut [u8]) -> Result<usize, Error> {
            let mut seed = Digest::blake3_256(&self.buf);
            let mut off = 0usize;
            let mut ctr = 0u8;
            while off < self.width {
                let mut inp = [0u8; 41];
                inp[..32].copy_from_slice(seed.as_bytes());
                inp[32..40].copy_from_slice(&self.suite_id.to_le_bytes());
                inp[40] = ctr;
                seed = Digest::blake3_256(&inp);
                let take = (self.width - off).min(32);
                out[off..off + take].copy_from_slice(&seed.as_bytes()[..take]);
                off += take;
                ctr = ctr.wrapping_add(1);
            }
            Ok(self.width)
        }
        fn reset(&mut self) -> Result<(), Error> {
            self.buf.clear();
            Ok(())
        }
    }

    impl HashProvider for SyntheticShaProvider {
        fn start(&self, desc: CheckDescriptor<'_>) -> Result<Option<Box<dyn HashStream>>, Error> {
            match desc.suite_id {
                3..=5 => Ok(Some(Box::new(SyntheticStream {
                    buf: Vec::new(),
                    suite_id: desc.suite_id,
                    width: desc.result_bytes,
                }))),
                _ => Ok(None),
            }
        }
    }

    fn base_image_and_meta() -> (ImageInfo, Vec<u8>, Metadata) {
        let info = ImageInfo::new(16, 12, Channels::Rgba, SampleType::U8)
            .with_cicp(Cicp::SRGB)
            .with_alpha_mode(AlphaMode::Straight);
        let pixels: Vec<u8> = (0..16 * 12 * 4)
            .map(|i| ((i * 53 + 17) & 0xff) as u8)
            .collect();
        let mut meta = Metadata::default()
            .with_exif(
                b"Exif\0\0camera=test-sensor-01-padding-for-mcmp-compression-test-aaaa".to_vec(),
            )
            .with_xmp(
                b"<x:xmpmeta>author=imazen-test-padding-for-mcmp-compression-bbbb</x:xmpmeta>"
                    .to_vec(),
            )
            .with_orientation(1);
        meta.push_chunk(Chunk {
            tag: *b"cALB",
            data: b"scale=0.01;unit=K".to_vec(),
        });
        meta.push_chunk(Chunk {
            tag: *b"cATG",
            data: b"0=clear;1=cloud".to_vec(),
        });
        meta.push_chunk(Chunk {
            tag: *b"sMDT",
            data: b"dataset=sentinel-test".to_vec(),
        });
        meta.push_chunk(Chunk {
            tag: *b"tEXt",
            data: b"note=ancillary-custom".to_vec(),
        });
        (info, pixels, meta)
    }

    #[test]
    fn four_facets_and_content_binding_survive_reencode_and_metadata_additions() {
        let (info, pixels, meta) = base_image_and_meta();
        let algo = HashAlgorithm::Blake3_256;

        let compact = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Compact)
            .encode_samples(ImageRef::packed(&pixels, &info), &meta)
            .unwrap();
        let fastest = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Fastest)
            .encode_samples(ImageRef::packed(&pixels, &info), &meta)
            .unwrap();
        assert_ne!(compact, fastest);

        let d_compact = image_digests(&compact, algo, &Limits::DEFAULT, None).unwrap();
        let d_fastest = image_digests(&fastest, algo, &Limits::DEFAULT, None).unwrap();
        let probed = probe_digests(&compact, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(probed.raw(), d_compact.raw());
        assert_eq!(probed.samples(), None);
        assert_eq!(probed.content(), None);
        assert_eq!(probed.interpretation(), d_compact.interpretation());
        assert_eq!(probed.metadata(), d_compact.metadata());
        assert_eq!(
            d_compact.content().unwrap(),
            content_digest_from_parts(
                d_compact.samples().unwrap(),
                d_compact.interpretation(),
                None
            )
            .unwrap()
        );

        // 1. Lossless recompression: ONLY raw changes; content() stays identical.
        assert_ne!(d_compact.raw(), d_fastest.raw());
        assert_eq!(d_compact.samples(), d_fastest.samples());
        assert_eq!(d_compact.interpretation(), d_fastest.interpretation());
        assert_eq!(d_compact.metadata(), d_fastest.metadata());
        assert_eq!(d_compact.content(), d_fastest.content());

        // 2. Third-party signed sMDT attestation + reencode + adding EXIF/XMP/mCMP:
        //    content() stays 100% IDENTICAL so the third-party signature stays valid!
        let mut with_attestation = meta.clone();
        let mut sci = ScienceRecords::default();
        sci.structured.push(
            StructuredMetadata::new(
                "imij.attestation/v1",
                StructuredFormat::Json,
                alloc::format!(
                    r#"{{"content":"{:x}","sig":"third-party-sig"}}"#,
                    d_compact.content().unwrap()
                )
                .into_bytes(),
            )
            .with_instance_key("issuer-1"),
        );
        let mut att_meta = Metadata::default();
        sci.write_metadata(&info, &mut att_meta).unwrap();
        with_attestation.chunks.extend(att_meta.chunks);
        with_attestation.set_exif(Some(b"Exif\0\0added-later-by-editor".to_vec()));
        let attested = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Fastest)
            .encode_samples(ImageRef::packed(&pixels, &info), &with_attestation)
            .unwrap();
        let attested_mcmp = crate::compress_metadata(&attested, 1 << 20).unwrap();
        let d_attested = image_digests(&attested_mcmp, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_attested.content(), d_compact.content());
        assert_eq!(d_attested.samples(), d_compact.samples());
        assert_eq!(d_attested.interpretation(), d_compact.interpretation());
        assert_ne!(d_attested.metadata(), d_compact.metadata());

        // 3. Visual color/rendering edit (CICP / orientation): breaks content() & interpretation!
        let bt2100_info = info.clone().with_cicp(Cicp::BT2100_PQ);
        let f_cicp = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &bt2100_info), &meta)
            .unwrap();
        let d_cicp = image_digests(&f_cicp, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_cicp.samples(), d_compact.samples());
        assert_ne!(d_cicp.interpretation(), d_compact.interpretation());
        assert_ne!(d_cicp.content(), d_compact.content());

        // 4. Scientific cALB edit: breaks content() & interpretation!
        let mut calb_edited = meta.clone();
        calb_edited.chunks[0] = Chunk {
            tag: *b"cALB",
            data: b"scale=0.02;unit=K".to_vec(),
        };
        let f_calb = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &calb_edited)
            .unwrap();
        let d_calb = image_digests(&f_calb, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_calb.samples(), d_compact.samples());
        assert_ne!(d_calb.interpretation(), d_compact.interpretation());
        assert_ne!(d_calb.content(), d_compact.content());

        // 5. Pixel edit: breaks content() & samples!
        let mut px_edited = pixels.clone();
        px_edited[0] ^= 1;
        let f_px = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&px_edited, &info), &meta)
            .unwrap();
        let d_px = image_digests(&f_px, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_px.samples(), d_compact.samples());
        assert_eq!(d_px.interpretation(), d_compact.interpretation());
        assert_ne!(d_px.content(), d_compact.content());
    }

    #[test]
    fn facets_are_invariant_to_gain_map_recompression_and_smdt_catg_packing() {
        let algo = HashAlgorithm::Blake3_256;
        let info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U8).with_cicp(Cicp::SRGB);
        let pixels: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 31) & 0xff) as u8).collect();

        // Build identical gain-map pixels encoded at two different lossless settings.
        let gm_info = ImageInfo::new(8, 8, Channels::Gray, SampleType::U8);
        let gm_pixels: Vec<u8> = (0..64).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        let gm_fast = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Fastest)
            .encode_samples(ImageRef::packed(&gm_pixels, &gm_info), &Metadata::default())
            .unwrap();
        let gm_compact = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Compact)
            .encode_samples(ImageRef::packed(&gm_pixels, &gm_info), &Metadata::default())
            .unwrap();
        assert_ne!(gm_fast, gm_compact);

        let make_gm = |image: Vec<u8>| GainMap {
            params: zenpixels::GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            alt_cicp: None,
            alt_parametric_cicp: None,
            alt_icc: None,
            image,
        };
        let mut meta_a = Metadata::default().with_gain_map(make_gm(gm_fast));
        let mut meta_b = Metadata::default().with_gain_map(make_gm(gm_compact));

        // Add compressible sMDT + cATG records, then compare packed vs Mode-0 raw packing!
        let mut sci = ScienceRecords::default();
        sci.structured.push(StructuredMetadata::new(
            "test.schema/v1",
            StructuredFormat::Text,
            alloc::vec![b'A'; 512],
        ));
        let cats: Vec<Category> = (0..32)
            .map(|i| Category::new(i).with_name(alloc::format!("repeated-category-label-{i:04}")))
            .collect();
        sci.categories = vec![cats, vec![], vec![]];
        sci.write_metadata(&info, &mut meta_a).unwrap();
        sci.write_metadata(&info, &mut meta_b).unwrap();

        // Repack meta_b's sMDT and cATG bodies with Mode 0 (uncompressed) so raw chunk bytes differ!
        for chunk in &mut meta_b.chunks {
            if chunk.tag == *b"sMDT" {
                let (_, body) = crate::science::wire::structured_head(&chunk.data)
                    .unwrap()
                    .unwrap();
                let prefix_len = chunk.data.len() - body.len();
                let unpacked = crate::metadata_pack::unpack(body, 1 << 20).unwrap();
                let mut mode0 = chunk.data[..prefix_len].to_vec();
                mode0.push(0); // metadata_pack mode 0 = raw
                put_varint(&mut mode0, unpacked.len() as u64);
                mode0.extend_from_slice(&unpacked);
                assert_ne!(mode0, chunk.data);
                chunk.data = mode0;
            } else if chunk.tag == *b"cATG" {
                let unpacked = crate::metadata_pack::unpack(&chunk.data[2..], 1 << 20).unwrap();
                let mut mode0 = chunk.data[..2].to_vec();
                mode0.push(0); // metadata_pack mode 0 = raw
                put_varint(&mut mode0, unpacked.len() as u64);
                mode0.extend_from_slice(&unpacked);
                assert_ne!(mode0, chunk.data);
                chunk.data = mode0;
            }
        }

        let file_a = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &meta_a)
            .unwrap();
        let file_b = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &meta_b)
            .unwrap();
        assert_ne!(file_a, file_b);

        let da = image_digests(&file_a, algo, &Limits::DEFAULT, None).unwrap();
        let db = image_digests(&file_b, algo, &Limits::DEFAULT, None).unwrap();
        let pa = probe_digests(&file_a, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(da.samples(), db.samples());
        assert_eq!(da.interpretation(), db.interpretation());
        assert_eq!(da.metadata(), db.metadata());
        assert_eq!(da.content(), db.content());
        assert_eq!(pa.interpretation(), da.interpretation());
        assert_eq!(pa.metadata(), da.metadata());

        // Modifying 1 pixel in the gain map MUST change interpretation() and content()!
        let mut gm_px_mod = gm_pixels.clone();
        gm_px_mod[0] ^= 1;
        let gm_mod = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&gm_px_mod, &gm_info), &Metadata::default())
            .unwrap();
        let meta_mod = Metadata::default().with_gain_map(make_gm(gm_mod));
        let file_mod = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &meta_mod)
            .unwrap();
        let dm = image_digests(&file_mod, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(dm.samples(), da.samples());
        assert_ne!(dm.interpretation(), da.interpretation());
        assert_ne!(dm.content(), da.content());
    }

    #[test]
    fn multiframe_sequences_fail_closed_on_single_image_facets() {
        let info = ImageInfo::new(4, 4, Channels::Rgb, SampleType::U8);
        let f0 = vec![10u8; 4 * 4 * 3];
        let f1 = vec![20u8; 4 * 4 * 3];
        let cfg = FrameConfig::new(ImiEncoderConfig::lossless());
        let mut enc = SequenceEncoder::new(SequenceKind::Pages, cfg);
        enc.push(SequenceItem::new(&f0, info.row_bytes(), &info))
            .unwrap();
        enc.push(SequenceItem::new(&f1, info.row_bytes(), &info))
            .unwrap();
        let seq = enc.finish().unwrap();
        assert!(matches!(
            probe_digests(&seq, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            image_digests(&seq, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn facets_support_planar_images_and_di_sha384_sha512() {
        let pinfo = PlanarInfo::new(
            4,
            4,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cb, SampleType::U8),
            ],
        )
        .with_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: 13,
            matrix_coefficients: 1,
            full_range: true,
        });
        let pinfo_diff_role = PlanarInfo::new(
            4,
            4,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cr, SampleType::U8),
            ],
        )
        .with_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: 13,
            matrix_coefficients: 1,
            full_range: true,
        });
        let y = [10u8; 16];
        let cb = [128u8; 16];
        let meta = Metadata::default().with_exif(b"planar-exif".to_vec());
        let file = crate::encode_planar(
            &pinfo,
            &[PlaneSlice::packed(&y, 4), PlaneSlice::packed(&cb, 4)],
            &meta,
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();
        let file_diff_role = crate::encode_planar(
            &pinfo_diff_role,
            &[PlaneSlice::packed(&y, 4), PlaneSlice::packed(&cb, 4)],
            &meta,
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();

        // Changing plane role (Cb -> Cr) changes interpretation even in probe_digests!
        let p1 = probe_digests(&file, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None).unwrap();
        let p2 = probe_digests(
            &file_diff_role,
            HashAlgorithm::Blake3_256,
            &Limits::DEFAULT,
            None,
        )
        .unwrap();
        assert_ne!(p1.interpretation(), p2.interpretation());

        // Without provider, SHA-384 fails closed with Unsupported.
        assert!(matches!(
            probe_digests(&file, HashAlgorithm::Sha384, &Limits::DEFAULT, None),
            Err(Error::Unsupported(_))
        ));

        let provider: Arc<dyn HashProvider> = Arc::new(SyntheticShaProvider);
        for algo in [
            HashAlgorithm::Xxh3_128,
            HashAlgorithm::Blake3_256,
            HashAlgorithm::Sha256,
            HashAlgorithm::Sha384,
            HashAlgorithm::Sha512,
        ] {
            let d = image_digests(&file, algo, &Limits::DEFAULT, Some(&*provider)).unwrap();
            assert_eq!(d.raw().as_bytes().len(), algo.width());
            assert_eq!(d.samples().unwrap().as_bytes().len(), algo.width());
            assert_eq!(d.interpretation().as_bytes().len(), algo.width());
            assert_eq!(d.metadata().as_bytes().len(), algo.width());
            assert_eq!(d.content().unwrap().as_bytes().len(), algo.width());
        }
    }
}
