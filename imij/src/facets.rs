//! Canonical four-facet content identity for IMI images:
//!
//! 1. **Raw bytes** — exact encoded `.imij` bytes (changes on any re-encode,
//!    compression level, tiling, `mCMP` change, chunk reorder, or edit).
//! 2. **Sample bits** (`pSUM`) — canonical little-endian reconstructed sample
//!    bits and geometry (invariant across lossless recompression, sample
//!    interpretation edits, and descriptive metadata edits).
//! 3. **Sample interpretation** — everything that governs how stored samples
//!    render or map to physical values: visual color management (`CICP`,
//!    `ParametricCicp`, `alpha_mode`, effective `sig_bits`, `orientation`,
//!    uncompressed `iCCP`, HDR `cLLI`/`dWHI`/`mDCv`, `gMAP`) **and** scientific
//!    / tabular numeric interpretation (`aXES`, `cALB`, `cATG`, `cORD`).
//!    Invariant across lossless recompression, `mCMP` compression, chunk
//!    reordering, and descriptive metadata edits.
//! 4. **Descriptive & structured metadata** — uncompressed `eXIf`, `xMPp`,
//!    `sMDT`, and custom ancillary chunks, canonically sorted so `mCMP`
//!    compression and chunk ordering never alter the digest.

use alloc::vec::Vec;

use crate::hash::{Digest, HashAlgorithm, HashProvider, Hasher};
use crate::{Error, ImageInfo, Limits, Metadata, put_varint};

const DOMAIN_INTERP: &[u8; 16] = b"IMI/v1/interp\0\0\0";
const DOMAIN_META: &[u8; 16] = b"IMI/v1/meta\0\0\0\0\0";

/// Scientific/numeric sample-interpretation chunk tags included in Facet 3.
const INTERP_CHUNKS: [[u8; 4]; 4] = [*b"aXES", *b"cALB", *b"cATG", *b"cORD"];

/// Four orthogonal content digests for one IMI image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageDigests {
    raw: Digest,
    samples: Option<Digest>,
    interpretation: Digest,
    metadata: Digest,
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

    /// Canonical sample-interpretation digest (color management + scientific
    /// calibration/axes/categories/coordinates).
    pub const fn interpretation(&self) -> Digest {
        self.interpretation
    }

    /// Canonical descriptive/structured metadata digest (`eXIf`, `xMPp`, `sMDT`,
    /// and other non-interpretation ancillary chunks).
    pub const fn metadata(&self) -> Digest {
        self.metadata
    }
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

/// Compute the canonical **Sample Interpretation** digest (Facet 3) from an
/// already-probed [`ImageInfo`] and [`Metadata`].
///
/// Covers visual color/rendering state (`CICP`, `ParametricCicp`, `alpha_mode`,
/// normalized `sig_bits`, normalized `orientation`, uncompressed `iCCP`,
/// `cLLI`, `dWHI`, `mDCv`, `gMAP`) and scientific/tabular numeric semantics
/// (`aXES`, `cALB`, `cATG`, `cORD`).
pub fn interpretation_digest_from_parts(
    info: &ImageInfo,
    meta: &Metadata,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    interpretation_digest_inner(info, meta, algo, provider, 0)
}

fn interpretation_digest_inner(
    info: &ImageInfo,
    meta: &Metadata,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
    depth: u8,
) -> Result<Digest, Error> {
    info.validate_precision()?;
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
    //    image interpretation + raw identity (bounded recursion depth 1).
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
        if depth == 0
            && let Ok((gm_info, gm_meta)) = crate::v1::probe(&gm.image)
        {
            h.update(&[1])?;
            let sub = interpretation_digest_inner(&gm_info, &gm_meta, algo, provider, 1)?;
            h.update(sub.as_bytes())?;
            let gm_raw = algo.try_digest(&gm.image, provider)?;
            h.update(gm_raw.as_bytes())?;
        } else {
            h.update(&[0])?;
            let gm_raw = algo.try_digest(&gm.image, provider)?;
            h.update(gm_raw.as_bytes())?;
        }
    } else {
        h.update(&[0])?;
    }

    // 6. Scientific / numeric sample-interpretation chunks in canonical order
    //    (aXES, cALB, cATG, cORD), sorting multiple chunks of the same tag by
    //    payload so chunk order never changes the digest.
    for tag in INTERP_CHUNKS {
        let mut payloads: Vec<&[u8]> = meta
            .chunks
            .iter()
            .filter(|c| c.tag == tag)
            .map(|c| c.data.as_slice())
            .collect();
        payloads.sort_unstable();
        feed_varint(&mut h, payloads.len() as u64)?;
        for p in payloads {
            feed_varint(&mut h, p.len() as u64)?;
            h.update(p)?;
        }
    }

    h.finish()
}

/// Compute the canonical **Descriptive & Structured Metadata** digest (Facet 4)
/// from an already-probed [`Metadata`].
///
/// Covers uncompressed `eXIf`, `xMPp`, `sMDT`, and custom ancillary chunks in
/// canonical sorted `(tag, payload)` order, so `mCMP` compression and chunk
/// reordering never alter the digest.
pub fn metadata_digest_from_parts(
    meta: &Metadata,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    let mut entries: Vec<([u8; 4], &[u8])> = Vec::new();
    if let Some(exif) = meta.exif() {
        entries.push((*b"eXIf", exif));
    }
    if let Some(xmp) = meta.xmp() {
        entries.push((*b"xMPp", xmp));
    }
    for chunk in &meta.chunks {
        if !is_interp_chunk(chunk.tag) {
            entries.push((chunk.tag, chunk.data.as_slice()));
        }
    }
    entries.sort_unstable();

    let mut h = Hasher::try_new(algo, provider)?;
    h.update(DOMAIN_META)?;
    feed_varint(&mut h, entries.len() as u64)?;
    for (tag, payload) in entries {
        h.update(&tag)?;
        feed_varint(&mut h, payload.len() as u64)?;
        h.update(payload)?;
    }
    h.finish()
}

/// Compute the canonical **Sample Interpretation** digest (Facet 3) of an
/// encoded `.imij` file without decoding pixels.
pub fn interpretation_digest(
    file: &[u8],
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    let (info, meta) = crate::v1::probe(file)?;
    interpretation_digest_from_parts(&info, &meta, algo, provider)
}

/// Compute the canonical **Descriptive Metadata** digest (Facet 4) of an
/// encoded `.imij` file without decoding pixels.
pub fn metadata_digest(
    file: &[u8],
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    let (_info, meta) = crate::v1::probe(file)?;
    metadata_digest_from_parts(&meta, algo, provider)
}

/// Compute `raw`, `interpretation`, and `metadata` digests without decoding
/// pixels (`samples()` is `None`).
pub fn probe_digests(
    file: &[u8],
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<ImageDigests, Error> {
    let raw = algo.try_digest(file, provider)?;
    let (info, meta) = crate::v1::probe(file)?;
    let interpretation = interpretation_digest_from_parts(&info, &meta, algo, provider)?;
    let metadata = metadata_digest_from_parts(&meta, algo, provider)?;
    Ok(ImageDigests {
        raw,
        samples: None,
        interpretation,
        metadata,
    })
}

/// Compute all four canonical digests (`raw`, `samples` via `pSUM` domain,
/// `interpretation`, and `metadata`) for a packed or native planar `.imij`
/// file under `limits`.
pub fn image_digests(
    file: &[u8],
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<ImageDigests, Error> {
    let raw = algo.try_digest(file, provider)?;
    let hdr = crate::v1::header(file)?;
    let (info, meta) = crate::v1::probe(file)?;
    let interpretation = interpretation_digest_from_parts(&info, &meta, algo, provider)?;
    let metadata = metadata_digest_from_parts(&meta, algo, provider)?;

    let samples = if hdr.planar.is_some() {
        let planar = crate::decode_planar_with_limits(file, limits).map_err(|e| e.decompose().0)?;
        let slices = planar.plane_slices();
        crate::pixelsum::digest_planar_with_provider(algo, planar.info(), 0, &slices, provider)?
    } else {
        let (dec_info, pixels) = crate::v1::decode_with_limits(file, limits)?;
        crate::pixelsum::digest_packed_with_provider(
            algo,
            &dec_info,
            0,
            &pixels,
            dec_info.row_bytes(),
            provider,
        )?
    };

    Ok(ImageDigests {
        raw,
        samples: Some(samples),
        interpretation,
        metadata,
    })
}

#[cfg(all(test, feature = "encode", feature = "std"))]
mod tests {
    use super::*;
    use crate::hash::{HashProvider, HashStream};
    use crate::v4::CheckDescriptor;
    use crate::{
        AlphaMode, Channels, Chunk, Cicp, DecodeSpeed, ImageRef, ImiEncoderConfig, Metadata,
        PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, SampleType,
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
    fn four_facets_are_orthogonal_across_reencode_mcmp_metadata_interp_and_pixel_edits() {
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
        let probed = probe_digests(&compact, algo, None).unwrap();
        assert_eq!(probed.raw(), d_compact.raw());
        assert_eq!(probed.samples(), None);
        assert_eq!(probed.interpretation(), d_compact.interpretation());
        assert_eq!(probed.metadata(), d_compact.metadata());
        assert_eq!(
            interpretation_digest(&compact, algo, None).unwrap(),
            d_compact.interpretation()
        );
        assert_eq!(
            metadata_digest(&compact, algo, None).unwrap(),
            d_compact.metadata()
        );

        // 1. Lossless recompression: ONLY raw changes.
        assert_ne!(d_compact.raw(), d_fastest.raw());
        assert_eq!(d_compact.samples(), d_fastest.samples());
        assert_eq!(d_compact.interpretation(), d_fastest.interpretation());
        assert_eq!(d_compact.metadata(), d_fastest.metadata());

        // 2. mCMP compression & chunk reordering: ONLY raw changes.
        let mcmp = crate::compress_metadata(&compact, 1 << 20).unwrap();
        let d_mcmp = image_digests(&mcmp, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_mcmp.samples(), d_compact.samples());
        assert_eq!(d_mcmp.interpretation(), d_compact.interpretation());
        assert_eq!(d_mcmp.metadata(), d_compact.metadata());

        let mut reordered_meta = meta.clone();
        reordered_meta.chunks.reverse();
        let reordered = ImiEncoderConfig::lossless()
            .with_decode_speed(DecodeSpeed::Compact)
            .encode_samples(ImageRef::packed(&pixels, &info), &reordered_meta)
            .unwrap();
        let d_reordered = image_digests(&reordered, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_reordered.raw(), d_compact.raw());
        assert_eq!(d_reordered.samples(), d_compact.samples());
        assert_eq!(d_reordered.interpretation(), d_compact.interpretation());
        assert_eq!(d_reordered.metadata(), d_compact.metadata());

        // 3. Descriptive metadata edit (eXIf / sMDT): ONLY raw + metadata change.
        let mut exif_edited = meta.clone();
        exif_edited.set_exif(Some(b"Exif\0\0camera=edited".to_vec()));
        let f_exif = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &exif_edited)
            .unwrap();
        let d_exif = image_digests(&f_exif, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_exif.raw(), d_compact.raw());
        assert_eq!(d_exif.samples(), d_compact.samples());
        assert_eq!(d_exif.interpretation(), d_compact.interpretation());
        assert_ne!(d_exif.metadata(), d_compact.metadata());

        // 4a. Visual color/rendering edit (CICP / orientation / alpha_mode / HDR):
        //     ONLY raw + interpretation change.
        let bt2100_info = info.clone().with_cicp(Cicp::BT2100_PQ);
        let f_cicp = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &bt2100_info), &meta)
            .unwrap();
        let d_cicp = image_digests(&f_cicp, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_cicp.raw(), d_compact.raw());
        assert_eq!(d_cicp.samples(), d_compact.samples());
        assert_ne!(d_cicp.interpretation(), d_compact.interpretation());
        assert_eq!(d_cicp.metadata(), d_compact.metadata());

        let mut rotated_meta = meta.clone();
        rotated_meta.set_orientation(6);
        let f_rot = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &rotated_meta)
            .unwrap();
        let d_rot = image_digests(&f_rot, algo, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_rot.samples(), d_compact.samples());
        assert_ne!(d_rot.interpretation(), d_compact.interpretation());
        assert_eq!(d_rot.metadata(), d_compact.metadata());

        // 4b. Scientific sample-interpretation edit (cALB / cATG / aXES / cORD):
        //     ONLY raw + interpretation change (samples & metadata stay identical).
        let mut calb_edited = meta.clone();
        calb_edited.chunks[0] = Chunk {
            tag: *b"cALB",
            data: b"scale=0.02;unit=K".to_vec(),
        };
        let f_calb = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &calb_edited)
            .unwrap();
        let d_calb = image_digests(&f_calb, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_calb.raw(), d_compact.raw());
        assert_eq!(d_calb.samples(), d_compact.samples());
        assert_ne!(d_calb.interpretation(), d_compact.interpretation());
        assert_eq!(d_calb.metadata(), d_compact.metadata());

        // 5. Sample-bit edit: ONLY raw + samples change.
        let mut px_edited = pixels.clone();
        px_edited[0] ^= 1;
        let f_px = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&px_edited, &info), &meta)
            .unwrap();
        let d_px = image_digests(&f_px, algo, &Limits::DEFAULT, None).unwrap();
        assert_ne!(d_px.raw(), d_compact.raw());
        assert_ne!(d_px.samples(), d_compact.samples());
        assert_eq!(d_px.interpretation(), d_compact.interpretation());
        assert_eq!(d_px.metadata(), d_compact.metadata());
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

        // Without provider, SHA-384 fails closed with Unsupported.
        assert!(matches!(
            probe_digests(&file, HashAlgorithm::Sha384, None),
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
        }
    }
}
