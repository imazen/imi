//! Canonical four-facet content identity for standalone IMI images:
//!
//! 1. **Raw bytes** — exact encoded `.imij` bytes (changes on any re-encode,
//!    compression level, tiling, `mCMP` change, chunk reorder, or edit).
//! 2. **Sample bits** (`pSUM` v2) — canonical little-endian reconstructed sample
//!    bits and geometry hashed as a fixed 64 KiB ParallelHash-style flat tree
//!    (invariant across lossless recompression, sample interpretation edits,
//!    and descriptive metadata edits).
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
//! (`"IMI/v1/content\0\0"`) and its detached signing payload
//! [`ImageDigests::content_binding`], suitable for external COSE (`cose.sign1`,
//! `cose.sign`) or C2PA (`org.c2pa.jumbf`) signatures carried inside `sMDT`
//! chunks (inserted or updated without re-encoding pixels via [`attach_smdt`]
//! and [`replace_smdt`]).
//!
//! Single-image scope: multi-frame animations and multi-page documents
//! (`aNIM`/`fRAM`) fail closed with [`Error::Unsupported`] rather than silently
//! hashing only frame 0.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::ops::Range;

use crate::container::File;
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::hash::{Digest, HashAlgorithm, HashProvider, Hasher};
use crate::pixelsum::Version as PixelSumVersion;
use crate::science::StructuredMetadata;
use crate::{ByteReader, Error, ImageInfo, Limits, Metadata, PlanarInfo, put_varint};

const DOMAIN_INTERP: &[u8; 16] = b"IMI/v1/interp\0\0\0";
const DOMAIN_META: &[u8; 16] = b"IMI/v1/meta\0\0\0\0\0";
const DOMAIN_CONTENT: &[u8; 16] = b"IMI/v1/content\0\0";
const IMI_MAGIC: &[u8; 8] = b"\x89IMI\r\n\x1a\n";
const MAX_CANONICAL_META_BYTES: usize = 16 * 1024 * 1024;

/// Scientific/numeric sample-interpretation chunk tags included in Facet 3.
const INTERP_CHUNKS: [[u8; 4]; 4] = [*b"aXES", *b"cALB", *b"cATG", *b"cORD"];

fn default_threads() -> usize {
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }
    #[cfg(all(
        feature = "std",
        feature = "rayon",
        target_arch = "wasm32",
        target_os = "unknown"
    ))]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(any(
        all(feature = "std", not(target_family = "wasm")),
        all(
            feature = "std",
            feature = "rayon",
            target_arch = "wasm32",
            target_os = "unknown"
        )
    )))]
    {
        1
    }
}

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

    /// Canonical reconstructed sample-bit digest (`pSUM` v2 domain), when decoded.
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

    /// Canonical detached payload bytes for external cryptographic signing
    /// (`"IMI/v1/content\0\0" || algo_wire || content_digest`), suitable as the
    /// detached payload for COSE (`cose.sign1`, `cose.sign`) or C2PA assertions.
    ///
    /// Returns `Ok(None)` when `content()` is absent (from [`probe_digests`]).
    /// Refuses non-cryptographic digest algorithms (such as `XXH3-128`) with
    /// [`Error::InvalidInput`] so callers cannot accidentally sign a
    /// non-cryptographic checksum.
    pub fn content_binding(&self) -> Result<Option<Vec<u8>>, Error> {
        let Some(content) = self.content else {
            return Ok(None);
        };
        let algo = content.algorithm();
        if !algo.is_cryptographic() {
            return Err(Error::InvalidInput(
                "content_binding requires a cryptographic digest algorithm",
            ));
        }
        let bytes = content.as_bytes();
        let mut out = Vec::new();
        out.try_reserve_exact(DOMAIN_CONTENT.len() + 1 + bytes.len())
            .map_err(|_| Error::TooLarge)?;
        out.extend_from_slice(DOMAIN_CONTENT);
        out.push(algo.wire());
        out.extend_from_slice(bytes);
        Ok(Some(out))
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

/// Compute the canonical Facet 2 (`samples`, `pSUM` v2 64 KiB flat tree) digest
/// directly from already-decoded packed pixels without re-decoding the file.
pub fn samples_digest_from_pixels(
    info: &ImageInfo,
    pixels: &[u8],
    stride: usize,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    crate::pixelsum::digest_packed_with_provider_threads(
        algo,
        info,
        0,
        pixels,
        stride,
        default_threads(),
        provider,
    )
}

/// Compute all four canonical digests (`raw`, `samples`, `interpretation`,
/// `metadata`) plus `content` directly from already-decoded packed pixels and
/// metadata — zero redundant decode or parse.
///
/// Intended to pair with [`DecodeSession::decode_with_metadata`]:
/// decode once, display or inspect the pixels, and verify/sign the canonical
/// content identity from the same decoded buffer.
#[allow(clippy::too_many_arguments)]
pub fn image_digests_from_decoded(
    raw_file: &[u8],
    info: &ImageInfo,
    pixels: &[u8],
    stride: usize,
    meta: &Metadata,
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
) -> Result<ImageDigests, Error> {
    let threads = default_threads();
    let raw = algo.try_digest_parallel(raw_file, threads, provider)?;
    let samples = crate::pixelsum::digest_packed_with_provider_threads(
        algo, info, 0, pixels, stride, threads, provider,
    )?;
    let interpretation = interpretation_digest_inner(info, None, meta, algo, limits, provider, 0)?;
    let metadata = metadata_digest_inner(meta, algo, limits, provider)?;
    let content = content_digest_from_parts(samples, interpretation, provider)?;
    Ok(ImageDigests {
        raw,
        samples: Some(samples),
        interpretation,
        metadata,
        content: Some(content),
    })
}

fn is_interp_chunk(tag: [u8; 4]) -> bool {
    INTERP_CHUNKS.contains(&tag)
}

trait Sink {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error>;
}

impl Sink for Hasher {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.update(bytes)
    }
}

impl Sink for Vec<u8> {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.try_reserve(bytes.len()).map_err(|_| Error::TooLarge)?;
        self.extend_from_slice(bytes);
        Ok(())
    }
}

fn feed_varint(sink: &mut impl Sink, n: u64) -> Result<(), Error> {
    let mut buf = Vec::new();
    put_varint(&mut buf, n);
    sink.write(&buf)
}

fn feed_opt_bytes(sink: &mut impl Sink, bytes: Option<&[u8]>) -> Result<(), Error> {
    match bytes {
        Some(b) => {
            sink.write(&[1])?;
            feed_varint(sink, b.len() as u64)?;
            sink.write(b)
        }
        None => sink.write(&[0]),
    }
}

fn max_meta_unpack(limits: &Limits) -> usize {
    usize::try_from(limits.max_bytes)
        .unwrap_or(MAX_CANONICAL_META_BYTES)
        .min(MAX_CANONICAL_META_BYTES)
}

fn canonical_catg_payload(raw: &[u8], remaining: &mut usize) -> Result<Vec<u8>, Error> {
    if raw.len() >= 2 && raw[0] == 1 {
        let cap = *remaining as u64;
        let meta_limits = crate::MetadataLimits::default()
            .with_max_metadata_bytes(cap)
            .with_max_single_chunk_bytes(cap);
        let unpacked = crate::metadata_pack::unpack_with_limits(&raw[2..], meta_limits)?;
        *remaining = remaining
            .checked_sub(unpacked.len())
            .ok_or(Error::TooLarge)?;
        let mut out = Vec::new();
        out.try_reserve_exact(3usize.checked_add(unpacked.len()).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        out.push(1);
        out.push(raw[0]);
        out.push(raw[1]);
        out.extend_from_slice(&unpacked);
        Ok(out)
    } else {
        *remaining = remaining.checked_sub(raw.len()).ok_or(Error::TooLarge)?;
        let mut out = Vec::new();
        out.try_reserve_exact(1usize.checked_add(raw.len()).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        out.push(0);
        out.extend_from_slice(raw);
        Ok(out)
    }
}

fn canonical_smdt_payload(raw: &[u8], remaining: &mut usize) -> Result<Vec<u8>, Error> {
    if let Ok(Some((_, body))) = crate::science::wire::structured_head(raw) {
        let prefix = &raw[..raw.len() - body.len()];
        let cap = *remaining as u64;
        let meta_limits = crate::MetadataLimits::default()
            .with_max_metadata_bytes(cap)
            .with_max_single_chunk_bytes(cap);
        let unpacked = crate::metadata_pack::unpack_with_limits(body, meta_limits)?;
        let total = prefix
            .len()
            .checked_add(unpacked.len())
            .ok_or(Error::TooLarge)?;
        *remaining = remaining.checked_sub(total).ok_or(Error::TooLarge)?;
        let mut out = Vec::new();
        out.try_reserve_exact(1usize.checked_add(total).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        out.push(1);
        out.extend_from_slice(prefix);
        out.extend_from_slice(&unpacked);
        Ok(out)
    } else {
        *remaining = remaining.checked_sub(raw.len()).ok_or(Error::TooLarge)?;
        let mut out = Vec::new();
        out.try_reserve_exact(1usize.checked_add(raw.len()).ok_or(Error::TooLarge)?)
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
    threads: usize,
) -> Result<File<'a>, Error> {
    let session = DecodeSession::new(DecodePolicy::default().with_output_limits(*limits));
    let admission = session.v4_models();
    let parsed = crate::v4::admitted::parse_structure(file, &admission, limits.verify_checksum)?;
    if parsed.anim.is_some() || !parsed.frames.is_empty() {
        return Err(Error::Unsupported(
            "multi-frame and multi-page sequences are not supported by single-image facets",
        ));
    }
    if limits.verify_checksum
        && let Some(pieces) = parsed.checksum.and_then(|c| c.pieces)
        && !pieces.table.algo.is_builtin()
    {
        pieces.verify_all_with_provider(threads, provider)?;
    }
    Ok(parsed)
}

fn decode_samples_digest(
    file: &[u8],
    parsed: &File<'_>,
    algo: HashAlgorithm,
    limits: &Limits,
    provider: Option<&dyn HashProvider>,
    threads: usize,
) -> Result<Digest, Error> {
    // Outer cSUM was already verified in `parse_still_file`; disable redundant
    // cSUM and pSUM passes inside the inner decode and verify pSUM once below.
    let inner_policy = DecodePolicy::default()
        .with_output_limits((*limits).with_checksum_verification(false))
        .with_bitmap_checks(false);
    let mut session = DecodeSession::new(inner_policy);
    if parsed.header.planar.is_some() {
        let planar =
            crate::decode_planar_with_session(file, &mut session).map_err(|e| e.decompose().0)?;
        let slices = planar.plane_slices();
        let samples = crate::pixelsum::digest_planar_version_checked(
            PixelSumVersion::V2,
            algo,
            planar.info(),
            0,
            &slices,
            threads,
            provider,
            &mut || Ok(()),
        )?;
        if let Some(expected) = parsed.pixelsum.expected(0)? {
            if parsed.pixelsum.version() == Some(PixelSumVersion::V2)
                && expected.algorithm() == algo
            {
                if samples != expected {
                    return Err(crate::pixelsum::MISMATCH);
                }
            } else {
                parsed.pixelsum.verify_planar_checked_with_provider(
                    0,
                    planar.info(),
                    &slices,
                    threads,
                    provider,
                    || Ok(()),
                )?;
            }
        }
        Ok(samples)
    } else {
        let (dec_info, pixels) = session.decode(file).map_err(|e| e.decompose().0)?;
        let stride = dec_info.row_bytes();
        let samples = crate::pixelsum::digest_packed_with_provider_threads(
            algo, &dec_info, 0, &pixels, stride, threads, provider,
        )?;
        if let Some(expected) = parsed.pixelsum.expected(0)? {
            if parsed.pixelsum.version() == Some(PixelSumVersion::V2)
                && expected.algorithm() == algo
            {
                if samples != expected {
                    return Err(crate::pixelsum::MISMATCH);
                }
            } else {
                parsed.pixelsum.verify_checked_with_provider_threads(
                    0,
                    &dec_info,
                    &pixels,
                    stride,
                    threads,
                    provider,
                    || Ok(()),
                )?;
            }
        }
        Ok(samples)
    }
}

enum GainMapLeaf {
    ImiDigests(Digest, Digest),
    RawDigest(Digest),
}

fn write_interpretation_preimage(
    sink: &mut impl Sink,
    info: &ImageInfo,
    planar: Option<&PlanarInfo>,
    meta: &Metadata,
    limits: &Limits,
    gain_map_leaf: Option<GainMapLeaf>,
) -> Result<(), Error> {
    info.validate_precision()?;
    let max_meta = max_meta_unpack(limits);
    sink.write(DOMAIN_INTERP)?;

    // 1. Authoritative header color / alpha / precision / orientation.
    sink.write(&[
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
    sink.write(&sig)?;
    let orientation = if (1..=8).contains(&meta.orientation) {
        meta.orientation
    } else {
        1
    };
    sink.write(&[orientation])?;

    // 1b. Native planar layout semantics (roles, subsampling, per-plane bit depth).
    if let Some(pinfo) = planar {
        sink.write(&[1])?;
        feed_varint(sink, pinfo.plane_count() as u64)?;
        for spec in pinfo.planes() {
            sink.write(&[spec.role().wire_kind()])?;
            sink.write(&spec.role().generic_id().to_le_bytes())?;
            sink.write(&[
                spec.sample() as u8,
                spec.significant_bits(),
                spec.hx(),
                spec.vy(),
            ])?;
        }
    } else {
        sink.write(&[0])?;
    }

    // 2. Parametric CICP (header record 31 canonical bytes).
    if let Some(pc) = info.parametric_cicp() {
        let mut buf = Vec::new();
        pc.encode(&mut buf)?;
        feed_opt_bytes(sink, Some(&buf))?;
    } else {
        feed_opt_bytes(sink, None)?;
    }

    // 3. Uncompressed ICC profile (invariant to mCMP compression).
    feed_opt_bytes(sink, meta.icc())?;

    // 4. HDR rendering metadata in fixed tag order: cLLI, dWHI, mDCv.
    let clli = meta.content_light_level();
    feed_opt_bytes(sink, clli.as_ref().map(|b| b.as_slice()))?;
    let dwhi_bytes = meta
        .diffuse_white()
        .map(|w| w.nits().to_bits().to_le_bytes());
    feed_opt_bytes(sink, dwhi_bytes.as_ref().map(|b| b.as_slice()))?;
    let mdcv = meta.mastering_display();
    feed_opt_bytes(sink, mdcv.as_ref().map(|b| b.as_slice()))?;

    // 5. Gain map: canonical ISO 21496-1 params, alt color, and nested gain-map
    //    decoded pixels + interpretation (invariant to lossless gain-map recompression).
    if let Some(gm) = meta.gain_map() {
        sink.write(&[1])?;
        let params = zenmeta::gainmap::serialize_iso21496_metadata(
            &gm.params,
            zenmeta::gainmap::Iso21496Format::JxlJhgm,
        )
        .map_err(|_| Error::InvalidInput("gain map parameters"))?;
        feed_varint(sink, params.len() as u64)?;
        sink.write(&params)?;
        if let Some(c) = &gm.alt_cicp {
            sink.write(&[
                1,
                c.color_primaries,
                c.transfer_characteristics,
                c.matrix_coefficients,
                c.full_range as u8,
            ])?;
        } else {
            sink.write(&[0])?;
        }
        if let Some(pc) = &gm.alt_parametric_cicp {
            let mut buf = Vec::new();
            pc.encode(&mut buf)?;
            feed_opt_bytes(sink, Some(&buf))?;
        } else {
            feed_opt_bytes(sink, None)?;
        }
        feed_opt_bytes(sink, gm.alt_icc.as_deref())?;
        match gain_map_leaf {
            Some(GainMapLeaf::ImiDigests(gm_interp, gm_samples)) => {
                sink.write(&[1])?;
                sink.write(gm_interp.as_bytes())?;
                sink.write(gm_samples.as_bytes())?;
            }
            Some(GainMapLeaf::RawDigest(gm_raw)) => {
                sink.write(&[0])?;
                sink.write(gm_raw.as_bytes())?;
            }
            None => {
                return Err(Error::InvalidInput(
                    "gain map digests required to serialize interpretation preimage",
                ));
            }
        }
    } else {
        sink.write(&[0])?;
    }

    // 6. Scientific / numeric sample-interpretation chunks in canonical order
    //    (aXES, cALB, cATG, cORD), unpacking cATG internal metadata_pack bodies
    //    under a cumulative budget before sorting so chunk order and internal
    //    compression never alter the digest.
    let mut remaining = max_meta;
    for tag in INTERP_CHUNKS {
        let mut payloads: Vec<Cow<'_, [u8]>> = Vec::new();
        for chunk in meta.chunks.iter().filter(|c| c.tag == tag) {
            payloads.try_reserve(1).map_err(|_| Error::TooLarge)?;
            if tag == *b"cATG" {
                payloads.push(Cow::Owned(canonical_catg_payload(
                    &chunk.data,
                    &mut remaining,
                )?));
            } else {
                payloads.push(Cow::Borrowed(chunk.data.as_slice()));
            }
        }
        payloads.sort_unstable();
        feed_varint(sink, payloads.len() as u64)?;
        for p in &payloads {
            feed_varint(sink, p.len() as u64)?;
            sink.write(p)?;
        }
    }
    Ok(())
}

/// Serialize the exact byte preimage hashed by [`interpretation_digest_from_parts`]
/// and [`image_digests`] for Facet 3 (`interpretation`).
///
/// Enables asynchronous verifiers (for example browser `crypto.subtle.digest`
/// or async KMS/HSM backends) to hash the canonical interpretation bytes
/// directly without re-implementing IMI's metadata canonicalization rules.
///
/// When `meta.gain_map()` is present and embeds an IMI gain map, pass its
/// precomputed `(gm_interpretation, gm_samples)` digests in `gain_map_digests`
/// (both must share the same algorithm). Non-IMI embedded gain maps require a
/// raw-byte hash and return [`Error::Unsupported`].
pub fn canonical_interpretation_preimage(
    info: &ImageInfo,
    planar: Option<&PlanarInfo>,
    meta: &Metadata,
    limits: &Limits,
    gain_map_digests: Option<(Digest, Digest)>,
) -> Result<Vec<u8>, Error> {
    let leaf = if let Some(gm) = meta.gain_map() {
        if !gm.image.starts_with(IMI_MAGIC) {
            return Err(Error::Unsupported(
                "non-IMI gain map requires sync interpretation_digest_from_parts",
            ));
        }
        let Some((gm_interp, gm_samples)) = gain_map_digests else {
            return Err(Error::InvalidInput(
                "embedded IMI gain map requires gain_map_digests",
            ));
        };
        if gm_interp.algorithm() != gm_samples.algorithm() {
            return Err(Error::InvalidInput(
                "gain map digests must use the same algorithm",
            ));
        }
        Some(GainMapLeaf::ImiDigests(gm_interp, gm_samples))
    } else {
        if gain_map_digests.is_some() {
            return Err(Error::InvalidInput(
                "gain_map_digests provided for metadata without a gain map",
            ));
        }
        None
    };
    let mut preimage = Vec::new();
    write_interpretation_preimage(&mut preimage, info, planar, meta, limits, leaf)?;
    Ok(preimage)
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
    let threads = default_threads();
    let gain_map_leaf = if let Some(gm) = meta.gain_map() {
        if depth == 0 && gm.image.starts_with(IMI_MAGIC) {
            let gm_file = parse_still_file(&gm.image, limits, provider, threads)?;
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
            let gm_samples =
                decode_samples_digest(&gm.image, &gm_file, algo, limits, provider, threads)?;
            Some(GainMapLeaf::ImiDigests(gm_interp, gm_samples))
        } else {
            let gm_raw = algo.try_digest(&gm.image, provider)?;
            Some(GainMapLeaf::RawDigest(gm_raw))
        }
    } else {
        None
    };
    let mut h = Hasher::try_new(algo, provider)?;
    write_interpretation_preimage(&mut h, info, planar, meta, limits, gain_map_leaf)?;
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
    let mut remaining = max_meta_unpack(limits);
    let mut entries: Vec<([u8; 4], Cow<'_, [u8]>)> = Vec::new();
    if let Some(exif) = meta.exif() {
        entries.try_reserve(1).map_err(|_| Error::TooLarge)?;
        entries.push((*b"eXIf", Cow::Borrowed(exif)));
    }
    if let Some(xmp) = meta.xmp() {
        entries.try_reserve(1).map_err(|_| Error::TooLarge)?;
        entries.push((*b"xMPp", Cow::Borrowed(xmp)));
    }
    for chunk in &meta.chunks {
        if !is_interp_chunk(chunk.tag) {
            entries.try_reserve(1).map_err(|_| Error::TooLarge)?;
            if chunk.tag == *b"sMDT" {
                entries.push((
                    chunk.tag,
                    Cow::Owned(canonical_smdt_payload(&chunk.data, &mut remaining)?),
                ));
            } else {
                entries.push((chunk.tag, Cow::Borrowed(chunk.data.as_slice())));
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
    let threads = default_threads();
    let raw = algo.try_digest_parallel(file, threads, provider)?;
    let parsed = parse_still_file(file, limits, provider, threads)?;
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

/// Compute all four canonical digests (`raw`, `samples` via `pSUM` v2 domain,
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
    let threads = default_threads();
    let raw = algo.try_digest_parallel(file, threads, provider)?;
    let parsed = parse_still_file(file, limits, provider, threads)?;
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
    let samples = decode_samples_digest(file, &parsed, algo, limits, provider, threads)?;
    let content = content_digest_from_parts(samples, interpretation, provider)?;

    Ok(ImageDigests {
        raw,
        samples: Some(samples),
        interpretation,
        metadata,
        content: Some(content),
    })
}

/// Splice a new `sMDT` structured-metadata chunk into an encoded `.imij` file
/// before `DATA` without re-encoding pixels, `pSUM`, or `uIDX`.
///
/// Ideal for attaching detached cryptographic attestations (such as COSE
/// `cose.sign1` / `cose.sign` or C2PA `org.c2pa.jumbf`) after encoding or
/// signing [`ImageDigests::content_binding`]. Refuses plane sets (whose
/// absolute offsets would shift), refuses files that already carry an `sMDT`
/// chunk with the same `(schema, instance_key)` identity (use [`replace_smdt`]
/// to update in place), and verifies and recomputes any outer `cSUM` chunk
/// using `provider`.
pub fn attach_smdt(
    file: Vec<u8>,
    record: &StructuredMetadata,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    splice_smdt(file, record, provider, false)
}

/// Insert or replace an `sMDT` structured-metadata chunk matching
/// `(record.schema, record.instance_key)` without re-encoding pixels, `pSUM`,
/// or `uIDX`.
///
/// Replaces an existing matching `sMDT` chunk in place (preserving chunk
/// order) or inserts before `DATA` when absent. Refuses plane sets and
/// verifies and recomputes any outer `cSUM` chunk using `provider`.
pub fn replace_smdt(
    file: Vec<u8>,
    record: &StructuredMetadata,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    splice_smdt(file, record, provider, true)
}

fn splice_smdt(
    file: Vec<u8>,
    record: &StructuredMetadata,
    provider: Option<&dyn HashProvider>,
    replace: bool,
) -> Result<Vec<u8>, Error> {
    let payload = crate::science::wire::encode_structured_payload(record)?;
    let mut r = ByteReader::new(&file);
    let parsed_header = crate::parse::header::read_header_sized(&mut r)?;
    let head_end = r.pos;
    let announced = parsed_header.checksum.map(|c| c.announced);

    let mut rules = crate::parse::chunks::Rules::new(true);
    let v4_session = DecodeSession::new(DecodePolicy::default().with_output_limits(Limits::NONE));
    let mut csum_chunk: Option<(usize, usize, &[u8])> = None;
    let mut spans: Vec<([u8; 4], Range<usize>, bool)> = Vec::new();
    let mut saw_data = false;

    while r.remaining() > 0 {
        let start = r.pos;
        let (tag, len) = crate::parse::chunks::read_head(&mut r)?;
        if crate::parse::chunks::is_plane_chunk(&tag) {
            return Err(Error::Unsupported(
                "sMDT splice requires rebuilding plane indexes",
            ));
        }
        let kind = rules.head(tag, len)?;
        if kind == crate::parse::chunks::Kind::Data {
            saw_data = true;
            if let Some(n) = len {
                let _ = crate::parse::chunks::payload(&mut r, n)?;
            } else {
                let size = crate::v4::file::open_data_len(
                    &parsed_header.header,
                    parsed_header.declared,
                    &file[r.pos..],
                    &v4_session,
                )?;
                r.bytes(size)?;
            }
            spans.try_reserve(1).map_err(|_| Error::TooLarge)?;
            spans.push((tag, start..r.pos, false));
            continue;
        }
        let body = crate::parse::chunks::payload(
            &mut r,
            len.ok_or(Error::Corrupt("open non-DATA chunk"))?,
        )?;
        if kind.has_body_rules(&tag) {
            rules.body(tag, body)?;
        }
        if kind == crate::parse::chunks::Kind::Checksum {
            csum_chunk = Some((start, r.pos - start, body));
        }
        let mut is_match = false;
        if tag == *b"sMDT"
            && let Some(id) = crate::science::wire::structured_identity(body)?
            && id.schema == record.schema
            && id.instance_key == record.instance_key.as_deref()
        {
            if !replace {
                return Err(Error::InvalidInput(
                    "structured metadata identity already exists",
                ));
            }
            is_match = true;
        }
        spans.try_reserve(1).map_err(|_| Error::TooLarge)?;
        spans.push((tag, start..r.pos, is_match));
    }
    rules.finish()?;
    if !saw_data {
        return Err(Error::Corrupt("missing DATA chunk"));
    }

    let pieces = crate::checksum::pieces(&file, announced, csum_chunk)?;
    let has_csum = crate::container::ChecksumChunk::rewritable(
        csum_chunk.map(|(at, len, _)| crate::container::ChecksumChunk { at, len, pieces }),
    )?;
    if has_csum && let Some(p) = &pieces {
        if !p.table.algo.is_supported(provider)? {
            return Err(Error::Unsupported(
                "file checksum algorithm requires a HashProvider",
            ));
        }
        p.verify_all_with_provider(default_threads(), provider)?;
    }

    let mut new_chunk = Vec::new();
    new_chunk
        .try_reserve_exact(payload.len() + 14)
        .map_err(|_| Error::TooLarge)?;
    crate::container::put_chunk(&mut new_chunk, b"sMDT", &payload);

    let mut out = Vec::new();
    out.try_reserve_exact(file.len().saturating_add(new_chunk.len()))
        .map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(&file[..head_end]);
    let mut emitted = false;
    for (tag, span, is_match) in spans {
        if tag == *b"cSUM" {
            continue;
        }
        if replace && is_match {
            if !emitted {
                out.extend_from_slice(&new_chunk);
                emitted = true;
            }
            continue;
        }
        if tag == *b"DATA" && !emitted {
            out.extend_from_slice(&new_chunk);
            emitted = true;
        }
        out.extend_from_slice(&file[span]);
    }
    if has_csum {
        crate::checksum::refinish_with_provider(out, provider)
    } else {
        Ok(out)
    }
}

#[cfg(all(test, feature = "encode", feature = "std"))]
mod tests {
    use super::*;
    use crate::hash::{HashProvider, HashStream};
    use crate::science::{Category, ScienceRecords, StructuredFormat, StructuredMetadata};
    use crate::v4::CheckDescriptor;
    use crate::{
        AlphaMode, Channels, Chunk, Cicp, DecodeSpeed, FrameConfig, GainMap, ImageRef,
        ImiEncoderConfig, Metadata, PIXEL_CHUNK_BYTES, PlanarInfo, PlanarRole, PlaneSlice,
        PlaneSpec, SampleType, SequenceEncoder, SequenceItem, SequenceKind, samples_root_header,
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
        assert_eq!(probed.content_binding().unwrap(), None);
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
        assert_eq!(
            d_compact.content_binding().unwrap(),
            d_fastest.content_binding().unwrap()
        );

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
    fn single_pass_decode_with_metadata_and_async_preimage_match_image_digests() {
        // 256x200 RGBA = 204,800 bytes (> 3 full 64 KiB leaves + partial 4th leaf).
        let info = ImageInfo::new(256, 200, Channels::Rgba, SampleType::U8)
            .with_cicp(Cicp::SRGB)
            .with_alpha_mode(AlphaMode::Straight);
        let pixels: Vec<u8> = (0..256 * 200 * 4)
            .map(|i| ((i * 29 + (i >> 8) * 13) & 0xff) as u8)
            .collect();
        let meta = Metadata::default()
            .with_exif(b"Exif\0\0single-pass-test".to_vec())
            .with_orientation(6);
        let provider: Arc<dyn HashProvider> = Arc::new(SyntheticShaProvider);

        for algo in [HashAlgorithm::Blake3_256, HashAlgorithm::Sha256] {
            let mut cfg = ImiEncoderConfig::lossless()
                .with_checksum(true)
                .with_hash_algorithm(algo);
            if !algo.is_builtin() {
                cfg = cfg.with_hash_provider(provider.clone());
            }
            let raw_file = cfg
                .encode_samples(ImageRef::packed(&pixels, &info), &meta)
                .unwrap();
            let raw_file = crate::add_pixel_checksum_with_provider(
                raw_file,
                algo,
                (!algo.is_builtin()).then_some(&*provider),
            )
            .unwrap();

            // 1. Single-pass DecodeSession::decode_with_metadata + probe parity.
            let mut session = DecodeSession::new(DecodePolicy::default());
            if !algo.is_builtin() {
                session = session.with_hash_provider(provider.clone());
            }
            let (p_info, p_meta) = session.probe(&raw_file).unwrap();
            let (d_info, d_pixels, d_meta) = session.decode_with_metadata(&raw_file).unwrap();
            assert_eq!(p_info, info);
            assert_eq!(d_info, info);
            assert_eq!(d_pixels, pixels);
            assert_eq!(p_meta.exif(), meta.exif());
            assert_eq!(d_meta.exif(), meta.exif());
            assert_eq!(d_meta.orientation, 6);

            let prov_ref = (!algo.is_builtin()).then_some(&*provider);
            let from_decoded = image_digests_from_decoded(
                &raw_file,
                &d_info,
                &d_pixels,
                d_info.row_bytes(),
                &d_meta,
                algo,
                &Limits::DEFAULT,
                prov_ref,
            )
            .unwrap();
            let from_file = image_digests(&raw_file, algo, &Limits::DEFAULT, prov_ref).unwrap();
            assert_eq!(from_decoded, from_file);

            // 2. Async WebCrypto-style verification using only samples_root_header
            //    + raw 64 KiB leaves + canonical_interpretation_preimage.
            let root_hdr = samples_root_header(&d_info, 0).unwrap();
            let mut root_buf = root_hdr.to_vec();
            for leaf_chunk in d_pixels.chunks(PIXEL_CHUNK_BYTES) {
                let leaf_digest = algo.try_digest(leaf_chunk, prov_ref).unwrap();
                root_buf.extend_from_slice(leaf_digest.as_bytes());
            }
            let async_samples = algo.try_digest(&root_buf, prov_ref).unwrap();
            assert_eq!(async_samples, from_file.samples().unwrap());

            let interp_preimage =
                canonical_interpretation_preimage(&d_info, None, &d_meta, &Limits::DEFAULT, None)
                    .unwrap();
            let async_interp = algo.try_digest(&interp_preimage, prov_ref).unwrap();
            assert_eq!(async_interp, from_file.interpretation());

            let async_content =
                content_digest_from_parts(async_samples, async_interp, prov_ref).unwrap();
            assert_eq!(async_content, from_file.content().unwrap());

            // 3. content_binding() structure: domain (16) || wire (1) || content.
            let binding = from_file.content_binding().unwrap().unwrap();
            assert_eq!(&binding[..16], DOMAIN_CONTENT);
            assert_eq!(binding[16], algo.wire());
            assert_eq!(&binding[17..], async_content.as_bytes());
        }

        // Non-cryptographic XXH3-128 MUST be refused by content_binding().
        let simple = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&pixels, &info), &meta)
            .unwrap();
        let d_xxh =
            image_digests(&simple, HashAlgorithm::Xxh3_128, &Limits::DEFAULT, None).unwrap();
        assert!(matches!(
            d_xxh.content_binding(),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn zero_reencode_attach_and_replace_smdt_preserves_data_updates_csum_and_content_binding() {
        let (info, pixels, meta) = base_image_and_meta();
        let provider: Arc<dyn HashProvider> = Arc::new(SyntheticShaProvider);

        for (algo, prov_opt) in [
            (HashAlgorithm::Blake3_256, None),
            (HashAlgorithm::Sha256, Some(provider.clone())),
        ] {
            let mut cfg = ImiEncoderConfig::lossless()
                .with_checksum(true)
                .with_hash_algorithm(algo);
            if let Some(p) = &prov_opt {
                cfg = cfg.with_hash_provider(p.clone());
            }
            let base = cfg
                .encode_samples(ImageRef::packed(&pixels, &info), &meta)
                .unwrap();
            let prov_ref = prov_opt.as_deref();
            let base = crate::add_pixel_checksum_with_provider(base, algo, prov_ref).unwrap();
            let d_base = image_digests(&base, algo, &Limits::DEFAULT, prov_ref).unwrap();
            let binding = d_base.content_binding().unwrap().unwrap();

            // Locate DATA + pSUM spans in original file to prove zero re-encode.
            let extract_chunk = |bytes: &[u8], want: [u8; 4]| -> Vec<u8> {
                let mut r = ByteReader::new(bytes);
                crate::parse::header::read_header_sized(&mut r).unwrap();
                while r.remaining() > 0 {
                    let (tag, len) = crate::parse::chunks::read_head(&mut r).unwrap();
                    let body = match len {
                        Some(n) => crate::parse::chunks::payload(&mut r, n).unwrap(),
                        None => {
                            let rest = &bytes[r.pos..];
                            r.pos = bytes.len();
                            rest
                        }
                    };
                    if tag == want {
                        return body.to_vec();
                    }
                }
                panic!("missing chunk {:?}", core::str::from_utf8(&want));
            };
            let orig_data = extract_chunk(&base, *b"DATA");
            let orig_psum = extract_chunk(&base, *b"pSUM");

            // Attach first entity COSE_Sign1 attestation via zero-reencode splice.
            let sig_a = StructuredMetadata::new(
                "cose.sign1",
                StructuredFormat::Cbor,
                binding.clone(), // placeholder CBOR payload for test
            )
            .with_instance_key("camera-oem");
            let with_a = attach_smdt(base.clone(), &sig_a, prov_ref).unwrap();

            // DATA and pSUM bytes MUST be bit-for-bit identical (zero pixel re-encode)!
            assert_eq!(extract_chunk(&with_a, *b"DATA"), orig_data);
            assert_eq!(extract_chunk(&with_a, *b"pSUM"), orig_psum);

            // Outer cSUM MUST be valid under the provider, and content_binding unchanged!
            let d_a = image_digests(&with_a, algo, &Limits::DEFAULT, prov_ref).unwrap();
            assert_eq!(d_a.samples(), d_base.samples());
            assert_eq!(d_a.interpretation(), d_base.interpretation());
            assert_eq!(d_a.content(), d_base.content());
            assert_eq!(d_a.content_binding().unwrap(), Some(binding.clone()));
            assert_ne!(d_a.metadata(), d_base.metadata());

            // Duplicate (schema, instance_key) MUST be rejected by attach_smdt.
            assert!(matches!(
                attach_smdt(with_a.clone(), &sig_a, prov_ref),
                Err(Error::InvalidInput(_))
            ));

            // Second independent entity stacks cleanly via distinct instance_key.
            let sig_b = StructuredMetadata::new(
                "cose.sign1",
                StructuredFormat::Cbor,
                b"second-entity-sig".to_vec(),
            )
            .with_instance_key("newsroom-archive");
            let with_ab = attach_smdt(with_a, &sig_b, prov_ref).unwrap();

            // Replace first entity's signature in place via replace_smdt.
            let sig_a_v2 = StructuredMetadata::new(
                "cose.sign1",
                StructuredFormat::Cbor,
                b"rotated-oem-sig".to_vec(),
            )
            .with_instance_key("camera-oem");
            let replaced = replace_smdt(with_ab, &sig_a_v2, prov_ref).unwrap();
            assert_eq!(extract_chunk(&replaced, *b"DATA"), orig_data);
            assert_eq!(extract_chunk(&replaced, *b"pSUM"), orig_psum);

            // Verify both records decode back cleanly via ScienceRecords!
            let mut session = DecodeSession::new(DecodePolicy::default());
            if let Some(p) = &prov_opt {
                session = session.with_hash_provider(p.clone());
            }
            let (_, dec_px, dec_meta) = session.decode_with_metadata(&replaced).unwrap();
            assert_eq!(dec_px, pixels);
            let sci = ScienceRecords::from_metadata(&info, &dec_meta).unwrap();
            let cose: Vec<_> = sci
                .structured
                .iter()
                .filter(|s| s.schema == "cose.sign1")
                .collect();
            assert_eq!(cose.len(), 2);
            assert!(cose.iter().any(|s| {
                s.instance_key.as_deref() == Some("camera-oem") && s.data == b"rotated-oem-sig"
            }));
            assert!(cose.iter().any(|s| {
                s.instance_key.as_deref() == Some("newsroom-archive")
                    && s.data == b"second-entity-sig"
            }));

            // Without provider on a SHA-256 cSUM file, attach_smdt MUST fail closed.
            if !algo.is_builtin() {
                assert!(matches!(
                    attach_smdt(base, &sig_a, None),
                    Err(Error::Unsupported(_))
                ));
            }
        }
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

        // Async preimage with embedded IMI gain-map digests matches sync interpretation()!
        let gm_d = image_digests(
            &meta_a.gain_map().unwrap().image,
            algo,
            &Limits::DEFAULT,
            None,
        )
        .unwrap();
        let preimage = canonical_interpretation_preimage(
            &info,
            None,
            &meta_a,
            &Limits::DEFAULT,
            Some((gm_d.interpretation(), gm_d.samples().unwrap())),
        )
        .unwrap();
        assert_eq!(
            algo.try_digest(&preimage, None).unwrap(),
            da.interpretation()
        );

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

    #[test]
    fn attach_and_replace_smdt_handle_open_data_with_trailing_csum_and_uidx() {
        use crate::stream_encode::{ChecksummedGroupConfig, ChecksummedGroupEncoder};
        use std::io::Cursor;

        let info = ImageInfo::new(32, 32, Channels::Rgb, SampleType::U8).with_cicp(Cicp::SRGB);
        let pixels: Vec<u8> = (0..32 * 32 * 3)
            .map(|i| ((i * 19 + 7) & 0xff) as u8)
            .collect();
        let encoder = ImiEncoderConfig::lossless()
            .with_row_groups(Some(crate::RowGroups::new(16, 16, 32 << 20)))
            .with_checksum(true)
            .with_hash_algorithm(HashAlgorithm::Blake3_256);
        let cfg = ChecksummedGroupConfig::new(encoder, 1 << 20, 16, 1 << 20);
        let mut enc = ChecksummedGroupEncoder::new(
            Vec::new(),
            Cursor::new(Vec::new()),
            Cursor::new(Vec::new()),
            info.clone(),
            &Metadata::default(),
            cfg,
        )
        .unwrap();
        while let Some(g) = enc.next_group() {
            let start = g.y as usize * info.row_bytes() + g.x as usize * info.bytes_per_pixel();
            enc.write_group(&pixels[start..], info.row_bytes()).unwrap();
        }
        let (out, _, _) = enc.finish().unwrap();

        let d_base =
            image_digests(&out, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None).unwrap();
        let sig = StructuredMetadata::new(
            "cose.sign1",
            StructuredFormat::Cbor,
            d_base.content_binding().unwrap().unwrap(),
        )
        .with_instance_key("stream-issuer");
        let attached = attach_smdt(out, &sig, None).unwrap();
        let d_att =
            image_digests(&attached, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_att.content(), d_base.content());
        assert_eq!(d_att.samples(), d_base.samples());
        assert_eq!(d_att.interpretation(), d_base.interpretation());

        let sig2 = StructuredMetadata::new(
            "cose.sign1",
            StructuredFormat::Cbor,
            b"updated-open-data-sig".to_vec(),
        )
        .with_instance_key("stream-issuer");
        let replaced = replace_smdt(attached, &sig2, None).unwrap();
        let d_rep =
            image_digests(&replaced, HashAlgorithm::Blake3_256, &Limits::DEFAULT, None).unwrap();
        assert_eq!(d_rep.content(), d_base.content());
    }

    #[test]
    fn facets_enforce_cumulative_metadata_unpack_budget() {
        let info = ImageInfo::new(4, 4, Channels::Gray, SampleType::U8);
        let mut meta = Metadata::default();
        let mut sci = ScienceRecords::default();
        for i in 0..8 {
            sci.structured.push(
                StructuredMetadata::new(
                    "budget.test/v1",
                    StructuredFormat::Text,
                    alloc::vec![b'X'; 4096],
                )
                .with_instance_key(alloc::format!("k{i}")),
            );
        }
        sci.write_metadata(&info, &mut meta).unwrap();
        // 8 * 4096 = 32 KiB unpacked exceeds an 8 KiB cumulative limit!
        let mut tight = Limits::DEFAULT;
        tight.max_bytes = 8192;
        assert!(matches!(
            metadata_digest_inner(&meta, HashAlgorithm::Blake3_256, &tight, None),
            Err(Error::TooLarge)
        ));
    }
}
