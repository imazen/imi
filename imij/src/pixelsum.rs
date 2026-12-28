//! Canonical reconstructed bitmap checksums (SPEC 1.4.1).
//!
//! `pSUM` version 2 hashes the canonical little-endian row-major pixel stream
//! as a fixed-depth 2-level ParallelHash-style flat tree over frozen 64 KiB
//! (`65_536`-byte) unprefixed leaves folded into a domain-separated root
//! (`"IMI/v1/pSUM/t\0\0\0"` packed, `"IMI/v1/pSUM/pt\0\0"` planar). This
//! preserves full collision resistance under FIPS 180-4 (`SHA-256`/`384`/`512`)
//! while unlocking multi-core, multi-buffer SIMD, and parallel browser WebCrypto
//! verification, and streams row-by-row in O(1) memory without a 64 KiB pixel
//! buffer.
//!
//! Legacy `pSUM` version 1 (linear stream) remains readable for existing v1
//! files; all writers, `ImageDigests::samples`, and `FRAME_REFERENCE` emit
//! version 2.

use crate::hash::{Digest, HashAlgorithm, HashProvider, Hasher};
use crate::{ByteReader, Error, ImageInfo};
use alloc::{boxed::Box, vec::Vec};

pub(crate) const PSUM: [u8; 4] = *b"pSUM";
pub(crate) const MAX_COUNT: u64 = 1_000_000;
pub(crate) const MAX_PAYLOAD: u64 = 14 + Digest::MAX_RESULT_WIDTH as u64 * MAX_COUNT;
pub(crate) const PREFIX_BYTES: usize = 14 + Digest::MAX_RESULT_WIDTH;

/// Frozen `log2` chunk size for `pSUM` version 2 canonical pixel trees (`64 KiB`).
pub const PIXEL_CHUNK_LOG2: u8 = 16;
/// Frozen chunk size in bytes for `pSUM` version 2 canonical pixel trees (`65_536`).
pub const PIXEL_CHUNK_BYTES: usize = 1 << PIXEL_CHUNK_LOG2;

const DOMAIN_V1_PACKED: &[u8; 16] = b"IMI/v1/pSUM\0\0\0\0\0";
const DOMAIN_V1_PLANAR: &[u8; 16] = b"IMI/v1/pSUM/pl\0\0";
const DOMAIN_V2_PACKED: &[u8; 16] = b"IMI/v1/pSUM/t\0\0\0";
const DOMAIN_V2_PLANAR: &[u8; 16] = b"IMI/v1/pSUM/pt\0\0";

pub(crate) fn width_of(algo: HashAlgorithm) -> usize {
    algo.width()
}
pub(crate) const MISMATCH: Error = Error::Corrupt("pixel checksum mismatch");

/// `pSUM` digest framing version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Version {
    /// Legacy linear stream (read-only compatibility for existing v1 files).
    V1 = 1,
    /// Canonical 64 KiB unprefixed-leaf flat tree (emitted by all writers).
    V2 = 2,
}

impl Version {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::V1),
            2 => Some(Self::V2),
            _ => None,
        }
    }
}

/// Verification of decoded pixels, independently of compressed-file checksums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelChecksumStatus {
    /// The file has no decoded bitmap checksum.
    Absent,
    /// The version or algorithm is unknown; no pixels were verified.
    Unsupported,
    /// A supported checksum exists, but the complete image has not been checked.
    Pending,
    /// The complete image or current full animation canvas matched its digest.
    Verified,
    /// The caller disabled verification of the declared bitmap checksum.
    Skipped,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Table<'a> {
    Absent,
    Unknown,
    Skipped,
    /// The digests, their algorithm, and their `pSUM` framing version.
    Known(&'a [u8], HashAlgorithm, Version),
}

/// Bounded source location of the digest array, learned from the pSUM prefix.
#[derive(Clone, Copy)]
pub(crate) struct LocatedTable {
    pub(crate) first: u64,
    pub(crate) count: u64,
    pub(crate) algo: HashAlgorithm,
    pub(crate) version: Version,
}

impl LocatedTable {
    pub(crate) fn expected(
        self,
        ordinal: usize,
        max_bytes: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<Digest>, Error> {
        let ordinal = ordinal as u64;
        if ordinal >= self.count {
            return Err(Error::Corrupt("pSUM ordinal"));
        }
        let width = self.algo.width();
        if width as u64 > max_bytes {
            return Err(Error::TooLarge);
        }
        let at = self
            .first
            .checked_add(ordinal * width as u64)
            .ok_or(Error::TooLarge)?;
        let mut bytes = [0; Digest::MAX_RESULT_WIDTH];
        read(at, &mut bytes[..width])?;
        Table::Known(&bytes[..width], self.algo, self.version).expected(0)
    }
}

impl Table<'_> {
    pub(crate) fn status(self) -> PixelChecksumStatus {
        self.status_with_provider(None)
    }
    pub(crate) fn status_with_provider(
        self,
        provider: Option<&dyn HashProvider>,
    ) -> PixelChecksumStatus {
        match self {
            Self::Absent => PixelChecksumStatus::Absent,
            Self::Unknown => PixelChecksumStatus::Unsupported,
            Self::Skipped => PixelChecksumStatus::Skipped,
            Self::Known(_, algo, _) => {
                if algo.is_supported(provider).unwrap_or(false) {
                    PixelChecksumStatus::Pending
                } else {
                    PixelChecksumStatus::Unsupported
                }
            }
        }
    }
    pub(crate) fn skip(self) -> Self {
        match self {
            Self::Absent => Self::Absent,
            _ => Self::Skipped,
        }
    }
    pub(crate) fn check_count(self, count: u64) -> Result<(), Error> {
        if let Self::Known(d, algo, _) = self
            && d.len() as u64 / width_of(algo) as u64 != count
        {
            return Err(Error::Corrupt("pSUM image count"));
        }
        Ok(())
    }
    pub(crate) fn version(self) -> Option<Version> {
        match self {
            Self::Known(_, _, v) => Some(v),
            _ => None,
        }
    }
    /// The stored digest of image `ordinal`.
    pub(crate) fn expected(self, ordinal: usize) -> Result<Option<Digest>, Error> {
        match self {
            Self::Known(d, algo, _) => {
                let w = algo.width();
                let at = ordinal
                    .checked_mul(w)
                    .ok_or(Error::Corrupt("pSUM ordinal"))?;
                let bytes = d
                    .get(at..at.checked_add(w).ok_or(Error::Corrupt("pSUM ordinal"))?)
                    .ok_or(Error::Corrupt("pSUM ordinal"))?;
                Ok(Digest::from_bytes(algo, bytes))
            }
            _ => Ok(None),
        }
    }
    #[cfg(test)]
    pub(crate) fn verify(
        self,
        ordinal: usize,
        info: &ImageInfo,
        pixels: &[u8],
        stride: usize,
    ) -> Result<(), Error> {
        self.verify_checked_with_provider(ordinal, info, pixels, stride, None, || Ok(()))
            .map(|_| ())
    }
    #[cfg(test)]
    pub(crate) fn verify_checked(
        self,
        ordinal: usize,
        info: &ImageInfo,
        pixels: &[u8],
        stride: usize,
        check: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.verify_checked_with_provider(ordinal, info, pixels, stride, None, check)
            .map(|_| ())
    }
    /// Verify ordinal `ordinal` using `provider` when supplied; returns `Ok(true)`
    /// when a digest was verified, `Ok(false)` when absent/skipped/unprovided.
    pub(crate) fn verify_checked_with_provider(
        self,
        ordinal: usize,
        info: &ImageInfo,
        pixels: &[u8],
        stride: usize,
        provider: Option<&dyn HashProvider>,
        check: impl FnMut() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        self.verify_checked_with_provider_threads(ordinal, info, pixels, stride, 1, provider, check)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_checked_with_provider_threads(
        self,
        ordinal: usize,
        info: &ImageInfo,
        pixels: &[u8],
        stride: usize,
        threads: usize,
        provider: Option<&dyn HashProvider>,
        mut check: impl FnMut() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let Some(version) = self.version() else {
            return Ok(false);
        };
        if let Some(expected) = self.expected(ordinal)? {
            let Some(got) = digest_version_checked_optional(
                version,
                expected.algorithm(),
                info,
                ordinal as u64,
                pixels,
                stride,
                threads,
                provider,
                &mut check,
            )?
            else {
                return Ok(false);
            };
            check()?;
            if got != expected {
                return Err(MISMATCH);
            }
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_planar_checked_with_provider(
        self,
        ordinal: usize,
        info: &crate::PlanarInfo,
        planes: &[crate::PlaneSlice<'_>],
        threads: usize,
        provider: Option<&dyn HashProvider>,
        mut check: impl FnMut() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let Some(version) = self.version() else {
            return Ok(false);
        };
        if let Some(expected) = self.expected(ordinal)? {
            if !expected.algorithm().is_supported(provider)? {
                return Ok(false);
            }
            let got = digest_planar_version_checked(
                version,
                expected.algorithm(),
                info,
                ordinal as u64,
                planes,
                threads,
                provider,
                &mut check,
            )?;
            check()?;
            if got != expected {
                return Err(MISMATCH);
            }
            return Ok(true);
        }
        Ok(false)
    }
}

/// Validate the small table header against the whole bounded payload length.
/// Returns `(count, first digest offset, algo, version)`; callers need not retain the table.
pub(crate) fn prefix(
    payload: &[u8],
    length: u64,
) -> Result<Option<(u64, usize, HashAlgorithm, Version)>, Error> {
    let mut r = ByteReader::new(payload);
    let Some(version) = Version::from_u8(r.u8().map_err(|_| Error::Corrupt("empty pSUM"))?) else {
        return Ok(None);
    };
    let Some(algo) = HashAlgorithm::from_wire(r.u8().map_err(|_| Error::Corrupt("short pSUM"))?)
    else {
        return Ok(None);
    };
    let width = algo.width();
    if r.u8().map_err(|_| Error::Corrupt("short pSUM"))? as usize != width
        || r.varint().map_err(|_| Error::Corrupt("short pSUM"))? != 0
    {
        return Err(Error::Corrupt("pSUM digest format"));
    }
    let count = r.varint().map_err(|_| Error::Corrupt("pSUM image count"))?;
    if count == 0 || count > MAX_COUNT || length != r.pos as u64 + count * width as u64 {
        return Err(Error::Corrupt("pSUM image count"));
    }
    Ok(Some((count, r.pos, algo, version)))
}

pub(crate) fn parse(payload: &[u8]) -> Result<Table<'_>, Error> {
    match prefix(payload, payload.len() as u64)? {
        Some((_, offset, algo, version)) => Ok(Table::Known(&payload[offset..], algo, version)),
        None => Ok(Table::Unknown),
    }
}

pub(crate) fn image_count(anim: Option<&[u8]>) -> Result<u64, Error> {
    let Some(anim) = anim else {
        return Ok(1);
    };
    let mut r = ByteReader::new(anim);
    r.u8()?;
    r.varint()?; // loop count
    let count = r.varint()?;
    if count == 0 || count > MAX_COUNT {
        return Err(Error::Corrupt("pSUM image count"));
    }
    Ok(count)
}

fn descriptor_v1(info: &ImageInfo, ordinal: u64) -> [u8; 34] {
    let mut bytes = [0; 34];
    bytes[..16].copy_from_slice(DOMAIN_V1_PACKED);
    bytes[16..20].copy_from_slice(&info.width.to_le_bytes());
    bytes[20..24].copy_from_slice(&info.height.to_le_bytes());
    bytes[24] = info.channels as u8;
    bytes[25] = info.sample as u8;
    bytes[26..].copy_from_slice(&ordinal.to_le_bytes());
    bytes
}

/// Fixed 43-byte root header for `pSUM` version 2 packed pixel trees
/// (`"IMI/v1/pSUM/t\0\0\0"` || geometry || ordinal || `16u8` || `chunk_count_u64_le`).
///
/// Async verifiers (for example browser `crypto.subtle.digest`) concatenate
/// this 43-byte header with the raw per-64 KiB leaf digests `L_0 || ... || L_{m-1}`
/// and hash the result once to obtain the canonical `samples` digest.
pub fn samples_root_header(info: &ImageInfo, ordinal: u64) -> Result<[u8; 43], Error> {
    let total_bytes = u64::from(info.width)
        .checked_mul(u64::from(info.height))
        .and_then(|px| px.checked_mul(info.bytes_per_pixel() as u64))
        .ok_or(Error::TooLarge)?;
    let chunks = total_bytes.div_ceil(PIXEL_CHUNK_BYTES as u64);
    let mut bytes = [0u8; 43];
    bytes[..16].copy_from_slice(DOMAIN_V2_PACKED);
    bytes[16..20].copy_from_slice(&info.width.to_le_bytes());
    bytes[20..24].copy_from_slice(&info.height.to_le_bytes());
    bytes[24] = info.channels as u8;
    bytes[25] = info.sample as u8;
    bytes[26..34].copy_from_slice(&ordinal.to_le_bytes());
    bytes[34] = PIXEL_CHUNK_LOG2;
    bytes[35..43].copy_from_slice(&chunks.to_le_bytes());
    Ok(bytes)
}

#[allow(clippy::large_enum_variant)]
enum RasterState {
    V1 {
        hash: Hasher,
    },
    V2 {
        root: Hasher,
        leaf: Hasher,
        chunk_left: usize,
        chunk_has_bytes: bool,
    },
}

pub(crate) struct Raster {
    state: RasterState,
    width: usize,
    sample_bytes: usize,
    height: u32,
    rows: u32,
}

impl Raster {
    #[cfg(test)]
    pub(crate) fn new(algo: HashAlgorithm, info: &ImageInfo, ordinal: u64) -> Result<Self, Error> {
        Self::new_with_version(Version::V2, algo, info, ordinal, None)
    }
    pub(crate) fn new_with_version(
        version: Version,
        algo: HashAlgorithm,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        Self::try_new_optional(version, algo, info, ordinal, provider)?.ok_or(Error::Unsupported(
            "digest algorithm requires a HashProvider",
        ))
    }
    pub(crate) fn try_new_optional(
        version: Version,
        algo: HashAlgorithm,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Option<Self>, Error> {
        let width = checked_row_bytes(info.width as usize, info.bytes_per_pixel())?;
        let state = match version {
            Version::V1 => {
                let Some(mut hash) = Hasher::try_start_optional(algo, provider)? else {
                    return Ok(None);
                };
                hash.update(&descriptor_v1(info, ordinal))?;
                RasterState::V1 { hash }
            }
            Version::V2 => {
                let hdr = samples_root_header(info, ordinal)?;
                let Some(mut root) = Hasher::try_start_optional(algo, provider)? else {
                    return Ok(None);
                };
                let leaf = Hasher::try_new(algo, provider)?;
                root.update(&hdr)?;
                RasterState::V2 {
                    root,
                    leaf,
                    chunk_left: PIXEL_CHUNK_BYTES,
                    chunk_has_bytes: false,
                }
            }
        };
        Ok(Some(Self {
            state,
            width,
            sample_bytes: info.sample.bytes(),
            height: info.height,
            rows: 0,
        }))
    }
    pub(crate) fn row(&mut self, row: &[u8]) -> Result<(), Error> {
        self.row_checked(row, &mut || Ok(()))
    }
    fn row_checked(
        &mut self,
        row: &[u8],
        check: &mut impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        if row.len() < self.width || self.rows >= self.height {
            return Err(Error::Corrupt("pSUM raster rows"));
        }
        let sample_bytes = self.sample_bytes;
        match &mut self.state {
            RasterState::V1 { hash } => {
                // A bounded byte quantum also checks cancellation inside very wide rows.
                for block in row[..self.width].chunks(PIXEL_CHUNK_BYTES) {
                    check()?;
                    canonical_update(hash, block, sample_bytes, cfg!(target_endian = "big"))?;
                }
            }
            RasterState::V2 {
                root,
                leaf,
                chunk_left,
                chunk_has_bytes,
            } => {
                let mut rest = &row[..self.width];
                while !rest.is_empty() {
                    check()?;
                    let take = rest.len().min(*chunk_left);
                    canonical_update(
                        leaf,
                        &rest[..take],
                        sample_bytes,
                        cfg!(target_endian = "big"),
                    )?;
                    *chunk_left -= take;
                    *chunk_has_bytes = true;
                    rest = &rest[take..];
                    if *chunk_left == 0 {
                        let d = leaf.finish()?;
                        root.update(d.as_bytes())?;
                        leaf.reset()?;
                        *chunk_left = PIXEL_CHUNK_BYTES;
                        *chunk_has_bytes = false;
                    }
                }
            }
        }
        self.rows += 1;
        if self.rows == self.height
            && let RasterState::V2 {
                root,
                leaf,
                chunk_left,
                chunk_has_bytes,
            } = &mut self.state
            && *chunk_has_bytes
        {
            let d = leaf.finish()?;
            root.update(d.as_bytes())?;
            leaf.reset()?;
            *chunk_left = PIXEL_CHUNK_BYTES;
            *chunk_has_bytes = false;
        }
        check()
    }
    pub(crate) fn finish(&self) -> Result<Digest, Error> {
        if self.rows != self.height {
            return Err(Error::Corrupt("pSUM incomplete raster"));
        }
        match &self.state {
            RasterState::V1 { hash } => hash.finish(),
            RasterState::V2 { root, .. } => root.finish(),
        }
    }
}

fn checked_row_bytes(width: usize, pixel_bytes: usize) -> Result<usize, Error> {
    width.checked_mul(pixel_bytes).ok_or(Error::TooLarge)
}

pub(crate) fn canonical_update(
    hash: &mut Hasher,
    row: &[u8],
    sample_bytes: usize,
    big: bool,
) -> Result<(), Error> {
    if !big || sample_bytes == 1 {
        return hash.update(row);
    }
    // Byte operations alone preserve signaling NaNs and their payloads.
    let mut block = [0u8; 1024];
    for source in row.chunks(1024) {
        for (sample, dest) in source
            .chunks_exact(sample_bytes)
            .zip(block.chunks_exact_mut(sample_bytes))
        {
            for (a, b) in sample.iter().rev().zip(dest.iter_mut()) {
                *b = *a;
            }
        }
        hash.update(&block[..source.len()])?;
    }
    Ok(())
}

pub(crate) fn canonical_update_stream(
    hash: &mut crate::hash::StreamHasher,
    row: &[u8],
    sample_bytes: usize,
    big: bool,
) -> Result<(), Error> {
    if !big || sample_bytes == 1 {
        return hash.update(row);
    }
    let mut block = [0u8; 1024];
    for source in row.chunks(1024) {
        for (sample, dest) in source
            .chunks_exact(sample_bytes)
            .zip(block.chunks_exact_mut(sample_bytes))
        {
            for (a, b) in sample.iter().rev().zip(dest.iter_mut()) {
                *b = *a;
            }
        }
        hash.update(&block[..source.len()])?;
    }
    Ok(())
}

pub(crate) fn hash_work(info: &ImageInfo) -> Result<u128, Error> {
    (info.width as u128)
        .checked_mul(info.bytes_per_pixel() as u128)
        .and_then(|row| row.checked_mul(info.height as u128))
        .and_then(|bytes| bytes.checked_add(43))
        .ok_or(Error::TooLarge)
}

fn min_parallel_bytes(algo: HashAlgorithm) -> usize {
    if algo.is_cryptographic() {
        2 * PIXEL_CHUNK_BYTES
    } else {
        4 << 20
    }
}

fn hash_contiguous_chunks(
    algo: HashAlgorithm,
    pixels: &[u8],
    chunk_range: core::ops::Range<usize>,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    let width = algo.width();
    let count = chunk_range.end - chunk_range.start;
    let mut out = Vec::new();
    out.try_reserve_exact(count * width)
        .map_err(|_| Error::TooLarge)?;
    let mut batch: [&[u8]; 8] = [&[]; 8];
    let mut blen = 0usize;
    let total = pixels.len();
    for idx in chunk_range {
        let start = idx * PIXEL_CHUNK_BYTES;
        let end = (start + PIXEL_CHUNK_BYTES).min(total);
        batch[blen] = &pixels[start..end];
        blen += 1;
        if blen == 8 {
            for d in algo.try_digest_many(&batch[..blen], provider)? {
                out.extend_from_slice(d.as_bytes());
            }
            blen = 0;
        }
    }
    if blen != 0 {
        for d in algo.try_digest_many(&batch[..blen], provider)? {
            out.extend_from_slice(d.as_bytes());
        }
    }
    Ok(out)
}

fn hash_strided_chunks(
    algo: HashAlgorithm,
    pixels: &[u8],
    stride: usize,
    row_bytes: usize,
    total_bytes: usize,
    sample_bytes: usize,
    chunk_range: core::ops::Range<usize>,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    let width = algo.width();
    let count = chunk_range.end - chunk_range.start;
    let mut out = Vec::new();
    out.try_reserve_exact(count * width)
        .map_err(|_| Error::TooLarge)?;
    let mut hash = Hasher::try_new(algo, provider)?;
    for (i, idx) in chunk_range.enumerate() {
        if i != 0 {
            hash.reset()?;
        }
        let mut pos = idx * PIXEL_CHUNK_BYTES;
        let end = (pos + PIXEL_CHUNK_BYTES).min(total_bytes);
        while pos < end {
            let y = pos / row_bytes;
            let x = pos % row_bytes;
            let take = (row_bytes - x).min(end - pos);
            let slice = &pixels[y * stride + x..y * stride + x + take];
            canonical_update(&mut hash, slice, sample_bytes, cfg!(target_endian = "big"))?;
            pos += take;
        }
        out.extend_from_slice(hash.finish()?.as_bytes());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn digest_v2_packed_checked_optional(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    threads: usize,
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Option<Digest>, Error> {
    check()?;
    let extent = info
        .checked_stride_len(stride)
        .ok_or(Error::InvalidInput("invalid pSUM output layout"))?;
    if pixels.len() < extent {
        return Err(Error::InvalidInput("pSUM output buffer too small"));
    }
    if !algo.is_supported(provider)? {
        return Ok(None);
    }
    let row_bytes = checked_row_bytes(info.width as usize, info.bytes_per_pixel())?;
    let total_bytes = row_bytes
        .checked_mul(info.height as usize)
        .ok_or(Error::TooLarge)?;
    let hdr = samples_root_header(info, ordinal)?;
    let chunks = total_bytes.div_ceil(PIXEL_CHUNK_BYTES);
    let contiguous =
        stride == row_bytes && (!cfg!(target_endian = "big") || info.sample.bytes() == 1);
    let sample_bytes = info.sample.bytes();

    let workers = if threads > 1 && chunks > 1 && total_bytes >= min_parallel_bytes(algo) {
        crate::par::worker_count(threads, chunks)
    } else {
        1
    };

    let mut root = Hasher::try_new(algo, provider)?;
    root.update(&hdr)?;

    if workers > 1 {
        let blocks: Vec<core::ops::Range<usize>> = (0..workers)
            .map(|w| chunks * w / workers..chunks * (w + 1) / workers)
            .collect();
        let results: Vec<Result<Vec<u8>, Error>> = crate::par::par_map(blocks, workers, |_, r| {
            if contiguous {
                hash_contiguous_chunks(algo, &pixels[..total_bytes], r, provider)
            } else {
                hash_strided_chunks(
                    algo,
                    pixels,
                    stride,
                    row_bytes,
                    total_bytes,
                    sample_bytes,
                    r,
                    provider,
                )
            }
        });
        check()?;
        for part in results {
            root.update(&part?)?;
        }
        check()?;
        return root.finish().map(Some);
    }

    if contiguous {
        let slice = &pixels[..total_bytes];
        let mut idx = 0usize;
        while idx < chunks {
            check()?;
            let batch_end = (idx + 8).min(chunks);
            let mut batch: [&[u8]; 8] = [&[]; 8];
            let mut blen = 0usize;
            for c in idx..batch_end {
                let start = c * PIXEL_CHUNK_BYTES;
                let end = (start + PIXEL_CHUNK_BYTES).min(total_bytes);
                batch[blen] = &slice[start..end];
                blen += 1;
            }
            for d in algo.try_digest_many(&batch[..blen], provider)? {
                root.update(d.as_bytes())?;
            }
            idx = batch_end;
        }
    } else {
        let mut leaf = Hasher::try_new(algo, provider)?;
        for idx in 0..chunks {
            check()?;
            if idx != 0 {
                leaf.reset()?;
            }
            let mut pos = idx * PIXEL_CHUNK_BYTES;
            let end = (pos + PIXEL_CHUNK_BYTES).min(total_bytes);
            while pos < end {
                let y = pos / row_bytes;
                let x = pos % row_bytes;
                let take = (row_bytes - x).min(end - pos);
                let slice = &pixels[y * stride + x..y * stride + x + take];
                canonical_update(&mut leaf, slice, sample_bytes, cfg!(target_endian = "big"))?;
                pos += take;
            }
            root.update(leaf.finish()?.as_bytes())?;
        }
    }
    check()?;
    root.finish().map(Some)
}

#[allow(clippy::too_many_arguments)]
fn digest_version_checked_optional(
    version: Version,
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    threads: usize,
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Option<Digest>, Error> {
    match version {
        Version::V2 => digest_v2_packed_checked_optional(
            algo, info, ordinal, pixels, stride, threads, provider, check,
        ),
        Version::V1 => {
            check()?;
            let extent = info
                .checked_stride_len(stride)
                .ok_or(Error::InvalidInput("invalid pSUM output layout"))?;
            if pixels.len() < extent {
                return Err(Error::InvalidInput("pSUM output buffer too small"));
            }
            let Some(mut raster) =
                Raster::try_new_optional(Version::V1, algo, info, ordinal, provider)?
            else {
                return Ok(None);
            };
            for row in pixels.chunks(stride).take(info.height as usize) {
                raster.row_checked(row, check)?;
            }
            check()?;
            raster.finish().map(Some)
        }
    }
}

/// The canonical v2 raster digest under `algo`.
#[cfg(test)]
pub(crate) fn digest_with(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
) -> Result<Digest, Error> {
    digest_packed_with_provider(algo, info, ordinal, pixels, stride, None)
}

pub(crate) fn digest_with_version(
    version: Version,
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    digest_version_checked_optional(
        version,
        algo,
        info,
        ordinal,
        pixels,
        stride,
        1,
        provider,
        &mut || Ok(()),
    )?
    .ok_or(Error::Unsupported(
        "digest algorithm requires a HashProvider",
    ))
}

pub(crate) fn digest_packed_with_provider(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    digest_packed_with_provider_threads(algo, info, ordinal, pixels, stride, 1, provider)
}

pub(crate) fn digest_packed_with_provider_threads(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    threads: usize,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    digest_version_checked_optional(
        Version::V2,
        algo,
        info,
        ordinal,
        pixels,
        stride,
        threads,
        provider,
        &mut || Ok(()),
    )?
    .ok_or(Error::Unsupported(
        "digest algorithm requires a HashProvider",
    ))
}

pub(crate) fn digest_packed_checked_with_provider(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    digest_version_checked_optional(
        Version::V2,
        algo,
        info,
        ordinal,
        pixels,
        stride,
        1,
        provider,
        check,
    )?
    .ok_or(Error::Unsupported(
        "digest algorithm requires a HashProvider",
    ))
}

/// A row checksum has a sticky failure: retrying finalization cannot return EOF.
pub(crate) struct RowCheck {
    raster: Box<Raster>,
    expected: Digest,
    result: Option<Result<(), Error>>,
}

impl RowCheck {
    #[cfg(any(test, feature = "std"))]
    pub(crate) fn new(table: Table<'_>, info: &ImageInfo) -> Result<Option<Self>, Error> {
        Self::new_with_provider(table, info, None)
    }
    pub(crate) fn new_with_provider(
        table: Table<'_>,
        info: &ImageInfo,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Option<Self>, Error> {
        let Some(version) = table.version() else {
            return Ok(None);
        };
        let Some(expected) = table.expected(0)? else {
            return Ok(None);
        };
        let Some(raster) =
            Raster::try_new_optional(version, expected.algorithm(), info, 0, provider)?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            raster: Box::new(raster),
            expected,
            result: None,
        }))
    }
    #[cfg(feature = "std")]
    pub(crate) fn for_digest_with_version(
        version: Version,
        expected: Digest,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        let raster =
            Raster::new_with_version(version, expected.algorithm(), info, ordinal, provider)?;
        Ok(Self {
            raster: Box::new(raster),
            expected,
            result: None,
        })
    }
    pub(crate) fn before(&self) -> Result<(), Error> {
        self.result.clone().unwrap_or(Ok(()))
    }
    pub(crate) fn row(&mut self, row: &[u8]) -> Result<(), Error> {
        self.row_checked(row, || Ok(()))
    }
    pub(crate) fn row_checked(
        &mut self,
        row: &[u8],
        mut check: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.before()?;
        self.raster.row_checked(row, &mut check)?;
        if self.raster.rows == self.raster.height {
            let result = if self.raster.finish()? == self.expected {
                Ok(())
            } else {
                Err(MISMATCH)
            };
            check()?;
            self.result = Some(result.clone());
            result?;
        }
        Ok(())
    }
    pub(crate) fn status(&self) -> PixelChecksumStatus {
        if self.result == Some(Ok(())) {
            PixelChecksumStatus::Verified
        } else {
            PixelChecksumStatus::Pending
        }
    }
}

/// Explicitly adds a decoded bitmap checksum (`pSUM` v2, 64 KiB tree) to a complete encoded file.
///
/// Encoder defaults remain unchanged. Lossy and near-lossless checksums use
/// reconstructed output. Animations attest every full codec canvas, including
/// empty frames; pages attest their own full images. Call separately on preview
/// and gain-map files before embedding them to attest those nested images.
/// Standalone inter-frame updates need a reference and are rejected here.
/// Existing pixel checksums and indexed plane sets are refused. A known file
/// checksum is verified and recomputed; an unknown file checksum is refused.
/// Reconstruction uses row storage for stills and a reusable frame/page buffer.
/// Adds a `pSUM` table under the default algorithm; see
/// [`add_pixel_checksum_with`].
pub fn add_pixel_checksum(file: Vec<u8>) -> Result<Vec<u8>, Error> {
    add_pixel_checksum_with(file, HashAlgorithm::DEFAULT)
}

/// Canonical planar raster digest (`IMI/v1/pSUM/pt\0\0`, 64 KiB fixed-chunk tree).
pub fn digest_planar(
    algo: HashAlgorithm,
    info: &crate::PlanarInfo,
    ordinal: u64,
    planes: &[crate::PlaneSlice<'_>],
) -> Result<Digest, Error> {
    digest_planar_with_provider(algo, info, ordinal, planes, None)
}

/// Canonical planar raster digest using an optional external [`HashProvider`].
pub fn digest_planar_with_provider(
    algo: HashAlgorithm,
    info: &crate::PlanarInfo,
    ordinal: u64,
    planes: &[crate::PlaneSlice<'_>],
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    digest_planar_version_checked(
        Version::V2,
        algo,
        info,
        ordinal,
        planes,
        1,
        provider,
        &mut || Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn digest_planar_version_checked(
    version: Version,
    algo: HashAlgorithm,
    info: &crate::PlanarInfo,
    ordinal: u64,
    planes: &[crate::PlaneSlice<'_>],
    threads: usize,
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    check()?;
    if planes.len() != info.plane_count() {
        return Err(Error::InvalidInput("planar pSUM plane count mismatch"));
    }
    match version {
        Version::V1 => {
            let mut hash = Hasher::try_new(algo, provider)?;
            hash.update(DOMAIN_V1_PLANAR)?;
            hash.update(&info.width().to_le_bytes())?;
            hash.update(&info.height().to_le_bytes())?;
            hash.update(&info.crop_origin().0.to_le_bytes())?;
            hash.update(&info.crop_origin().1.to_le_bytes())?;
            hash.update(&[info.plane_count() as u8])?;
            hash.update(&ordinal.to_le_bytes())?;
            for (k, spec) in info.planes().iter().enumerate() {
                let (pw, ph) = info.plane_dimensions(k)?;
                let sb = spec.sample().bytes();
                let row_bytes = checked_row_bytes(pw as usize, sb)?;
                let slice = planes[k];
                let extent = if ph == 0 {
                    0
                } else {
                    slice
                        .stride()
                        .checked_mul(ph as usize - 1)
                        .and_then(|n| n.checked_add(row_bytes))
                        .ok_or(Error::TooLarge)?
                };
                if slice.stride() < row_bytes || slice.data().len() < extent {
                    return Err(Error::InvalidInput("planar pSUM plane buffer too small"));
                }
                hash.update(&[spec.role().wire_kind()])?;
                hash.update(&spec.role().generic_id().to_le_bytes())?;
                hash.update(&[
                    spec.sample() as u8,
                    spec.significant_bits(),
                    spec.hx(),
                    spec.vy(),
                ])?;
                hash.update(&pw.to_le_bytes())?;
                hash.update(&ph.to_le_bytes())?;
                for y in 0..ph as usize {
                    let row = &slice.data()[y * slice.stride()..y * slice.stride() + row_bytes];
                    for block in row.chunks(PIXEL_CHUNK_BYTES) {
                        check()?;
                        canonical_update(&mut hash, block, sb, cfg!(target_endian = "big"))?;
                    }
                }
            }
            check()?;
            hash.finish()
        }
        Version::V2 => {
            let mut root = Hasher::try_new(algo, provider)?;
            root.update(DOMAIN_V2_PLANAR)?;
            root.update(&info.width().to_le_bytes())?;
            root.update(&info.height().to_le_bytes())?;
            root.update(&info.crop_origin().0.to_le_bytes())?;
            root.update(&info.crop_origin().1.to_le_bytes())?;
            root.update(&[info.plane_count() as u8])?;
            root.update(&ordinal.to_le_bytes())?;
            root.update(&[PIXEL_CHUNK_LOG2])?;

            for (k, spec) in info.planes().iter().enumerate() {
                let (pw, ph) = info.plane_dimensions(k)?;
                let sb = spec.sample().bytes();
                let row_bytes = checked_row_bytes(pw as usize, sb)?;
                let total_bytes = row_bytes.checked_mul(ph as usize).ok_or(Error::TooLarge)?;
                let slice = planes[k];
                let extent = if ph == 0 {
                    0
                } else {
                    slice
                        .stride()
                        .checked_mul(ph as usize - 1)
                        .and_then(|n| n.checked_add(row_bytes))
                        .ok_or(Error::TooLarge)?
                };
                if slice.stride() < row_bytes || slice.data().len() < extent {
                    return Err(Error::InvalidInput("planar pSUM plane buffer too small"));
                }
                let chunks = total_bytes.div_ceil(PIXEL_CHUNK_BYTES);
                root.update(&[spec.role().wire_kind()])?;
                root.update(&spec.role().generic_id().to_le_bytes())?;
                root.update(&[
                    spec.sample() as u8,
                    spec.significant_bits(),
                    spec.hx(),
                    spec.vy(),
                ])?;
                root.update(&pw.to_le_bytes())?;
                root.update(&ph.to_le_bytes())?;
                root.update(&(chunks as u64).to_le_bytes())?;

                let contiguous =
                    slice.stride() == row_bytes && (!cfg!(target_endian = "big") || sb == 1);
                let workers =
                    if threads > 1 && chunks > 1 && total_bytes >= min_parallel_bytes(algo) {
                        crate::par::worker_count(threads, chunks)
                    } else {
                        1
                    };
                if workers > 1 {
                    let blocks: Vec<core::ops::Range<usize>> = (0..workers)
                        .map(|w| chunks * w / workers..chunks * (w + 1) / workers)
                        .collect();
                    let parts: Vec<Result<Vec<u8>, Error>> =
                        crate::par::par_map(blocks, workers, |_, r| {
                            if contiguous {
                                hash_contiguous_chunks(
                                    algo,
                                    &slice.data()[..total_bytes],
                                    r,
                                    provider,
                                )
                            } else {
                                hash_strided_chunks(
                                    algo,
                                    slice.data(),
                                    slice.stride(),
                                    row_bytes,
                                    total_bytes,
                                    sb,
                                    r,
                                    provider,
                                )
                            }
                        });
                    check()?;
                    for part in parts {
                        root.update(&part?)?;
                    }
                } else if contiguous {
                    let data = &slice.data()[..total_bytes];
                    let mut idx = 0usize;
                    while idx < chunks {
                        check()?;
                        let batch_end = (idx + 8).min(chunks);
                        let mut batch: [&[u8]; 8] = [&[]; 8];
                        let mut blen = 0usize;
                        for c in idx..batch_end {
                            let start = c * PIXEL_CHUNK_BYTES;
                            let end = (start + PIXEL_CHUNK_BYTES).min(total_bytes);
                            batch[blen] = &data[start..end];
                            blen += 1;
                        }
                        for d in algo.try_digest_many(&batch[..blen], provider)? {
                            root.update(d.as_bytes())?;
                        }
                        idx = batch_end;
                    }
                } else {
                    let mut leaf = Hasher::try_new(algo, provider)?;
                    for idx in 0..chunks {
                        check()?;
                        if idx != 0 {
                            leaf.reset()?;
                        }
                        let mut pos = idx * PIXEL_CHUNK_BYTES;
                        let end = (pos + PIXEL_CHUNK_BYTES).min(total_bytes);
                        while pos < end {
                            let y = pos / row_bytes;
                            let x = pos % row_bytes;
                            let take = (row_bytes - x).min(end - pos);
                            let s = &slice.data()
                                [y * slice.stride() + x..y * slice.stride() + x + take];
                            canonical_update(&mut leaf, s, sb, cfg!(target_endian = "big"))?;
                            pos += take;
                        }
                        root.update(leaf.finish()?.as_bytes())?;
                    }
                }
            }
            check()?;
            root.finish()
        }
    }
}

/// Adds a canonical planar `pSUM` v2 chunk (`IMI/v1/pSUM/pt\0\0`) under the default algorithm.
pub fn add_planar_pixel_checksum(file: Vec<u8>) -> Result<Vec<u8>, Error> {
    add_planar_pixel_checksum_with_provider(file, HashAlgorithm::DEFAULT, None)
}

/// Adds a canonical planar `pSUM` v2 chunk (`IMI/v1/pSUM/pt\0\0`) under `algo` to a complete
/// planar still image, planar animation, or unified planar sequence.
pub fn add_planar_pixel_checksum_with(
    file: Vec<u8>,
    algo: HashAlgorithm,
) -> Result<Vec<u8>, Error> {
    add_planar_pixel_checksum_with_provider(file, algo, None)
}

fn reject_plane_chunks_in_file(
    file: &[u8],
    header: &crate::Header,
    declared: crate::Features,
    session: &crate::decode_resources::DecodeSession,
) -> Result<(), Error> {
    let mut r = ByteReader::new(file);
    crate::parse::header::read_header_sized(&mut r)?;
    while r.remaining() != 0 {
        let (tag, len) = crate::parse::chunks::read_head(&mut r)?;
        if crate::parse::chunks::is_plane_chunk(&tag) {
            return Err(Error::Unsupported(
                "pSUM insertion requires rebuilding plane indexes",
            ));
        }
        let n = match len {
            Some(n) => usize::try_from(n).map_err(|_| Error::TooLarge)?,
            None => {
                crate::parse::chunks::open_chunk(&tag)?;
                crate::v4::file::open_data_len(header, declared, &file[r.pos..], session)?
            }
        };
        r.bytes(n)?;
    }
    Ok(())
}

/// Like [`add_planar_pixel_checksum_with`], using an optional external [`HashProvider`].
pub fn add_planar_pixel_checksum_with_provider(
    mut file: Vec<u8>,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    if !algo.is_supported(provider)? {
        return Err(Error::Unsupported(
            "digest algorithm requires a HashProvider",
        ));
    }
    let session = crate::decode_resources::DecodeSession::new(
        crate::decode_resources::DecodePolicy::default().with_output_limits(crate::Limits::NONE),
    );
    let f = crate::v4::file::parse_file(&file, &session)?;
    if !matches!(f.pixelsum, Table::Absent) {
        return Err(Error::InvalidInput("file already has pSUM"));
    }
    let csum = crate::container::ChecksumChunk::rewritable(f.checksum)?;
    if let Some(pieces) = f.checksum.and_then(|c| c.pieces) {
        if !pieces.table.algo.is_supported(provider)? {
            return Err(Error::Unsupported(
                "file checksum algorithm requires a HashProvider",
            ));
        }
        if !pieces.table.algo.is_builtin() {
            pieces.verify_all_with_provider(1, provider)?;
        }
    }
    reject_plane_chunks_in_file(&file, &f.header, f.declared, &session)?;
    let count = image_count(f.anim)?;
    let mut payload = Vec::new();
    let capacity =
        usize::try_from(count * algo.width() as u64 + 14).map_err(|_| Error::TooLarge)?;
    payload
        .try_reserve_exact(capacity)
        .map_err(|_| Error::TooLarge)?;
    payload.extend_from_slice(&[Version::V2 as u8, algo.wire(), algo.width() as u8, 0]);
    crate::put_varint(&mut payload, count);

    let no_csum = crate::Limits::NONE.with_checksum_verification(false);
    let mut scan = crate::PlanarFrameDecoder::with_limits(&file, no_csum)?;
    let mut last_use: alloc::collections::BTreeMap<usize, usize> =
        alloc::collections::BTreeMap::new();
    while let Some(frame) = scan.next_frame()? {
        if let Some(reference) = frame.reference_index {
            last_use.insert(reference, frame.index);
        }
    }

    let mut decoder = crate::PlanarFrameDecoder::with_limits(&file, no_csum)?;
    let mut canvas = crate::PlanarImage::zeroed(decoder.canvas_info().clone())?;
    let mut retained: alloc::collections::BTreeMap<usize, crate::PlanarImage> =
        alloc::collections::BTreeMap::new();
    while let Some(frame) = decoder.next_frame()? {
        let ref_img = frame.reference_index.and_then(|idx| retained.get(&idx));
        decoder.decode_into_with_reference_and_provider(&mut canvas, ref_img, provider)?;
        if let Some(reference) = frame.reference_index
            && last_use.get(&reference) == Some(&frame.index)
        {
            retained.remove(&reference);
        }
        let slices = canvas.plane_slices();
        let digest = digest_planar_with_provider(
            algo,
            canvas.info(),
            frame.index as u64,
            &slices,
            provider,
        )?;
        payload.extend_from_slice(digest.as_bytes());
        if last_use.contains_key(&frame.index) {
            retained.insert(frame.index, canvas.try_clone()?);
        }
    }

    let checksum_range = f.checksum.map(|c| c.at..c.at + c.len);
    if let Some(range) = checksum_range {
        file.drain(range);
    }
    let at = crate::container::data_at(&file)?;
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(payload.len() + 14)
        .map_err(|_| Error::TooLarge)?;
    crate::container::put_chunk(&mut chunk, &PSUM, &payload);
    file.try_reserve_exact(chunk.len())
        .map_err(|_| Error::TooLarge)?;
    file.splice(at..at, chunk);
    if csum {
        crate::checksum::refinish_with_provider(file, provider)
    } else {
        Ok(file)
    }
}

/// Adds a `pSUM` v2 table of `algo` digests of every decoded image to a complete
/// file without one.
pub fn add_pixel_checksum_with(file: Vec<u8>, algo: HashAlgorithm) -> Result<Vec<u8>, Error> {
    add_pixel_checksum_with_provider(file, algo, None)
}

/// Like [`add_pixel_checksum_with`], using an optional external [`HashProvider`].
pub fn add_pixel_checksum_with_provider(
    mut file: Vec<u8>,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    if !algo.is_supported(provider)? {
        return Err(Error::Unsupported(
            "digest algorithm requires a HashProvider",
        ));
    }
    let session = crate::decode_resources::DecodeSession::new(
        crate::decode_resources::DecodePolicy::default().with_output_limits(crate::Limits::NONE),
    );
    let f = crate::v4::file::parse_file(&file, &session)?;
    if f.header.planar.is_some() {
        return add_planar_pixel_checksum_with_provider(file, algo, provider);
    }
    if !matches!(f.pixelsum, Table::Absent) {
        return Err(Error::InvalidInput("file already has pSUM"));
    }
    let csum = crate::container::ChecksumChunk::rewritable(f.checksum)?;
    if let Some(pieces) = f.checksum.and_then(|c| c.pieces) {
        if !pieces.table.algo.is_supported(provider)? {
            return Err(Error::Unsupported(
                "file checksum algorithm requires a HashProvider",
            ));
        }
        if !pieces.table.algo.is_builtin() {
            pieces.verify_all_with_provider(1, provider)?;
        }
    }
    let count = image_count(f.anim)?;
    // Plane offsets cannot survive insertion into the primary.
    reject_plane_chunks_in_file(&file, &f.header, f.declared, &session)?;
    let mut payload = Vec::new();
    let capacity =
        usize::try_from(count * algo.width() as u64 + 14).map_err(|_| Error::TooLarge)?;
    payload
        .try_reserve_exact(capacity)
        .map_err(|_| Error::TooLarge)?;
    payload.extend_from_slice(&[Version::V2 as u8, algo.wire(), algo.width() as u8, 0]);
    crate::put_varint(&mut payload, count);
    if f.anim.is_none() {
        let mut decoder = crate::StreamDecoder::with_limits(
            &file,
            &crate::Limits::NONE.with_checksum_verification(false),
        )
        .map_err(|err| err.decompose().0)?;
        let info = decoder.info().clone();
        let mut raster = Raster::new_with_version(Version::V2, algo, &info, 0, provider)?;
        let mut row = Vec::new();
        row.try_reserve_exact(info.row_bytes())
            .map_err(|_| Error::TooLarge)?;
        row.resize(info.row_bytes(), 0);
        while decoder
            .next_row(&mut row)
            .map_err(|err| err.decompose().0)?
        {
            raster.row(&row)?;
        }
        payload.extend_from_slice(raster.finish()?.as_bytes());
    } else {
        let mut decoder = crate::FrameDecoder::with_limits(
            &file,
            &crate::Limits::NONE.with_checksum_verification(false),
        )?;
        let mut last_use = alloc::collections::BTreeMap::new();
        while let Some(frame) = decoder.next_frame()? {
            if decoder.has_explicit_reference()
                && let Some(reference) = decoder.reference_index()
            {
                last_use.insert(reference, frame.index);
            }
        }
        decoder = crate::FrameDecoder::with_limits(
            &file,
            &crate::Limits::NONE.with_checksum_verification(false),
        )?;
        let mut references: alloc::collections::BTreeMap<usize, Vec<u8>> =
            alloc::collections::BTreeMap::new();
        let mut pixels = Vec::new();
        while let Some(frame) = decoder.next_frame()? {
            let info = if decoder.kind() == crate::FrameKind::Animation {
                decoder.info().clone()
            } else {
                decoder
                    .frame_info()
                    .ok_or(Error::Corrupt("pSUM page info"))?
            };
            let size = info.checked_buffer_len().ok_or(Error::TooLarge)?;
            if size > pixels.len() {
                pixels
                    .try_reserve_exact(size - pixels.len())
                    .map_err(|_| Error::TooLarge)?;
            }
            pixels.resize(size, 0);
            if decoder.has_explicit_reference()
                && let Some(reference) = decoder.reference_index()
            {
                let reference_pixels = references
                    .get(&reference)
                    .ok_or(Error::Corrupt("missing checksum reference"))?;
                decoder.decode_into_with_reference_and_provider(
                    reference_pixels,
                    info.row_bytes(),
                    &mut pixels,
                    info.row_bytes(),
                    1,
                    provider,
                )?;
                if last_use.get(&reference) == Some(&frame.index) {
                    references.remove(&reference);
                }
            } else {
                decoder.decode_into_with_provider(&mut pixels, info.row_bytes(), 1, provider)?;
            }
            if last_use.contains_key(&frame.index) {
                let mut retained = Vec::new();
                retained
                    .try_reserve_exact(size)
                    .map_err(|_| Error::TooLarge)?;
                retained.extend_from_slice(&pixels);
                references.insert(frame.index, retained);
            }
            payload.extend_from_slice(
                digest_packed_with_provider(
                    algo,
                    &info,
                    frame.index as u64,
                    &pixels,
                    info.row_bytes(),
                    provider,
                )?
                .as_bytes(),
            );
        }
    }
    let checksum_range = f.checksum.map(|c| c.at..c.at + c.len);
    if let Some(range) = checksum_range {
        file.drain(range);
    }
    let at = crate::container::data_at(&file)?;
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(payload.len() + 14)
        .map_err(|_| Error::TooLarge)?;
    crate::container::put_chunk(&mut chunk, &PSUM, &payload);
    file.try_reserve_exact(chunk.len())
        .map_err(|_| Error::TooLarge)?;
    file.splice(at..at, chunk);
    if csum {
        crate::checksum::refinish_with_provider(file, provider)
    } else {
        Ok(file)
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{Channels, SampleType};

    #[test]
    fn row_size_is_checked_before_hash_state_construction() {
        for pixel_bytes in [1, 2, 3, 4, 8, 12, 16, 24, 32] {
            let width = usize::MAX / pixel_bytes;
            assert_eq!(
                checked_row_bytes(width, pixel_bytes),
                Ok(width * pixel_bytes)
            );
            if pixel_bytes > 1 {
                assert_eq!(
                    checked_row_bytes(width + 1, pixel_bytes),
                    Err(Error::TooLarge)
                );
            }
        }
        for channels in [
            Channels::Gray,
            Channels::GrayAlpha,
            Channels::Rgb,
            Channels::Rgba,
        ] {
            for sample in [
                SampleType::U8,
                SampleType::U16,
                SampleType::U32,
                SampleType::F64,
            ] {
                let info = ImageInfo::new(u32::MAX, 1, channels, sample);
                let expected = (u32::MAX as usize).checked_mul(info.bytes_per_pixel());
                let raster = Raster::new(HashAlgorithm::DEFAULT, &info, 0);
                assert_eq!(
                    raster.as_ref().map(|r| r.width).map_err(Clone::clone),
                    expected.ok_or(Error::TooLarge)
                );
                let digest = 0u128.to_be_bytes();
                assert_eq!(
                    RowCheck::new(
                        Table::Known(&digest, HashAlgorithm::Xxh3_128, Version::V2),
                        &info
                    )
                    .map(|_| ()),
                    expected.map(|_| ()).ok_or(Error::TooLarge)
                );
                assert!(RowCheck::new(Table::Absent, &info).unwrap().is_none());
                assert!(RowCheck::new(Table::Unknown, &info).unwrap().is_none());
            }
        }
    }

    #[test]
    fn verification_checks_cancellation_within_wide_rows_and_before_success() {
        // Legacy v1 cancellation checkpoints preserved.
        let info = ImageInfo::new(65537, 2, Channels::Gray, SampleType::U8);
        let pixels: Vec<_> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 37) as u8)
            .collect();
        let canonical = [&descriptor_v1(&info, 0)[..], &pixels].concat();
        let expected = xxhash_rust::xxh3::xxh3_128(&canonical).to_be_bytes();
        let table = Table::Known(&expected, HashAlgorithm::Xxh3_128, Version::V1);
        let mut checks = 0;
        table
            .verify_checked(0, &info, &pixels, info.row_bytes(), || {
                checks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(checks, 9);
        for stop in [1, 3, checks] {
            let mut calls = 0;
            assert_eq!(
                table.verify_checked(0, &info, &pixels, info.row_bytes(), || {
                    calls += 1;
                    if calls == stop {
                        Err(Error::Cancelled)
                    } else {
                        Ok(())
                    }
                }),
                Err(Error::Cancelled)
            );
            assert_eq!(calls, stop);
        }

        // Version 2 cancellation checkpoints + bit-exact parity with streaming Raster and 4-thread parallel!
        let expected_v2 = digest_with(
            HashAlgorithm::Blake3_256,
            &info,
            0,
            &pixels,
            info.row_bytes(),
        )
        .unwrap();
        let par_v2 = digest_packed_with_provider_threads(
            HashAlgorithm::Blake3_256,
            &info,
            0,
            &pixels,
            info.row_bytes(),
            4,
            None,
        )
        .unwrap();
        assert_eq!(par_v2, expected_v2);
        let mut streaming =
            Raster::new_with_version(Version::V2, HashAlgorithm::Blake3_256, &info, 0, None)
                .unwrap();
        for row in pixels.chunks_exact(info.row_bytes()) {
            streaming.row(row).unwrap();
        }
        assert_eq!(streaming.finish().unwrap(), expected_v2);

        let table_v2 = Table::Known(
            expected_v2.as_bytes(),
            HashAlgorithm::Blake3_256,
            Version::V2,
        );
        let mut v2_checks = 0;
        table_v2
            .verify_checked(0, &info, &pixels, info.row_bytes(), || {
                v2_checks += 1;
                Ok(())
            })
            .unwrap();
        assert!(v2_checks >= 3);
        let mut calls = 0;
        assert_eq!(
            table_v2.verify_checked(0, &info, &pixels, info.row_bytes(), || {
                calls += 1;
                if calls == 2 {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            }),
            Err(Error::Cancelled)
        );
    }

    fn unhex(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u8::from_str_radix(core::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect()
    }
    // Independent fixed vectors for legacy pSUM v1: Go zeebo/xxh3, XXH3_64bits, seed 0,
    // default secret; generated for frozen v1 domain "IMI/v1/pSUM\0\0\0\0\0".
    // Algorithm reference: https://github.com/Cyan4973/xxHash
    const VECTORS: &[(&str, &str, u64)] = &[
        (
            "gray-u8-zero",
            "494d492f76312f7053554d000000000001000000010000000100000000000000000000",
            0x2c79ee8442e9bdd4,
        ),
        (
            "gray-u8-full",
            "494d492f76312f7053554d0000000000010000000100000001000000000000000000ff",
            0x4f62a7a37cb78d1c,
        ),
        (
            "ga-u16-bits",
            "494d492f76312f7053554d0000000000020000000100000002010000000000000000ffff00000080ffff",
            0x1ac31aa4cc56966b,
        ),
        (
            "rgba-f16-specials",
            "494d492f76312f7053554d00000000000100000002000000040200000000000000000080007c017e003c010000fcff7f0000",
            0xbc117ad5db31df4d,
        ),
        (
            "gray-f32-specials",
            "494d492f76312f7053554d0000000000020000000100000001050000000000000000000000803412c07f",
            0x43e1487e65f4d5f2,
        ),
        (
            "gray-f64-specials",
            "494d492f76312f7053554d00000000000100000002000000010a0000000000000000341200000000f87f000000000000f0ff",
            0x786989f392524df7,
        ),
        (
            "gray-i32-min",
            "494d492f76312f7053554d000000000001000000010000000104000000000000000000000080",
            0x05e07aad4453d8e7,
        ),
        (
            "gray-u8-ordinal1",
            "494d492f76312f7053554d000000000001000000010000000100010000000000000000",
            0x525b5417b263d0b4,
        ),
        (
            "gray-u8-geometry2x1",
            "494d492f76312f7053554d00000000000200000001000000010000000000000000000102",
            0x411f020c9ba35ae5,
        ),
        (
            "gray-u8-geometry1x2",
            "494d492f76312f7053554d00000000000100000002000000010000000000000000000102",
            0x77326b20c1b82090,
        ),
    ];

    #[test]
    fn canonical_v1_vectors_and_v2_tree_match_independent_reference() {
        for &(name, hex, expected) in VECTORS {
            let bytes = unhex(hex);
            let info = ImageInfo::new(
                u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
                u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
                Channels::from_u8(bytes[24]).unwrap(),
                SampleType::from_u8(bytes[25]).unwrap(),
            );
            let ordinal = u64::from_le_bytes(bytes[26..34].try_into().unwrap());
            assert_eq!(&descriptor_v1(&info, ordinal), &bytes[..34], "{name}");
            assert_eq!(
                xxhash_rust::xxh3::xxh3_64(&bytes),
                expected,
                "independent rust {name}"
            );
            let bps = info.sample.bytes();
            let native: Vec<u8> = bytes[34..]
                .chunks_exact(bps)
                .flat_map(|sample| {
                    if cfg!(target_endian = "big") {
                        sample.iter().rev().copied().collect::<Vec<_>>()
                    } else {
                        sample.to_vec()
                    }
                })
                .collect();
            // Legacy v1 read-only path matches exact v1 vector!
            let expected128_v1 = xxhash_rust::xxh3::xxh3_128(&bytes).to_be_bytes();
            assert_eq!(
                digest_with_version(
                    Version::V1,
                    HashAlgorithm::Xxh3_128,
                    &info,
                    ordinal,
                    &native,
                    info.row_bytes(),
                    None,
                )
                .unwrap()
                .as_bytes(),
                expected128_v1,
                "v1 canonical {name}"
            );
            // Canonical v2 64 KiB flat tree matches independent 2-level reference!
            let hdr_v2 = samples_root_header(&info, ordinal).unwrap();
            let mut root_in = hdr_v2.to_vec();
            for chunk in bytes[34..].chunks(PIXEL_CHUNK_BYTES) {
                root_in.extend_from_slice(&xxhash_rust::xxh3::xxh3_128(chunk).to_be_bytes());
            }
            let expected128_v2 = xxhash_rust::xxh3::xxh3_128(&root_in).to_be_bytes();
            assert_eq!(
                digest_with(
                    HashAlgorithm::Xxh3_128,
                    &info,
                    ordinal,
                    &native,
                    info.row_bytes()
                )
                .unwrap()
                .as_bytes(),
                expected128_v2,
                "v2 canonical {name}"
            );
            let stride = info.row_bytes() + 13;
            let mut padded = alloc::vec![0xa5; stride * info.height as usize];
            for (src, dst) in native
                .chunks(info.row_bytes())
                .zip(padded.chunks_mut(stride))
            {
                dst[..src.len()].copy_from_slice(src);
            }
            assert_eq!(
                digest_with(HashAlgorithm::Xxh3_128, &info, ordinal, &padded, stride)
                    .unwrap()
                    .as_bytes(),
                expected128_v2,
                "v2 stride {name}"
            );
        }
    }

    #[test]
    fn multi_chunk_v2_tree_parity_across_streaming_strided_and_parallel() {
        // 300 x 260 RGB8 = 234,000 bytes (4 chunks: 3 full 64 KiB + 37,392 B tail).
        let info = ImageInfo::new(300, 260, Channels::Rgb, SampleType::U8);
        let row_bytes = info.row_bytes();
        let pixels: Vec<u8> = (0..row_bytes * 260)
            .map(|i| ((i * 79) ^ (i >> 7)) as u8)
            .collect();
        let stride = row_bytes + 19;
        let mut padded = alloc::vec![0x5a; stride * 260];
        for (src, dst) in pixels.chunks(row_bytes).zip(padded.chunks_mut(stride)) {
            dst[..row_bytes].copy_from_slice(src);
        }

        for algo in [HashAlgorithm::Xxh3_128, HashAlgorithm::Blake3_256] {
            // Independent reference matching the 4-line external verifier formula.
            let hdr = samples_root_header(&info, 7).unwrap();
            let mut root_in = hdr.to_vec();
            for chunk in pixels.chunks(PIXEL_CHUNK_BYTES) {
                root_in.extend_from_slice(algo.try_digest(chunk, None).unwrap().as_bytes());
            }
            let reference = algo.try_digest(&root_in, None).unwrap();

            // 1. Contiguous 1-thread
            let d1 =
                digest_packed_with_provider_threads(algo, &info, 7, &pixels, row_bytes, 1, None)
                    .unwrap();
            assert_eq!(d1, reference);
            // 2. Contiguous 4-thread parallel
            let d4 =
                digest_packed_with_provider_threads(algo, &info, 7, &pixels, row_bytes, 4, None)
                    .unwrap();
            assert_eq!(d4, reference);
            // 3. Strided 1-thread
            let ds1 = digest_packed_with_provider_threads(algo, &info, 7, &padded, stride, 1, None)
                .unwrap();
            assert_eq!(ds1, reference);
            // 4. Strided 4-thread parallel
            let ds4 = digest_packed_with_provider_threads(algo, &info, 7, &padded, stride, 4, None)
                .unwrap();
            assert_eq!(ds4, reference);
            // 5. Row-by-row streaming Raster (O(1) RAM)
            let mut raster = Raster::new_with_version(Version::V2, algo, &info, 7, None).unwrap();
            for row in padded.chunks_exact(stride) {
                raster.row(row).unwrap();
            }
            assert_eq!(raster.finish().unwrap(), reference);
        }
    }

    #[test]
    fn unchanged_encoded_file_rejects_deliberately_wrong_result() {
        let info = ImageInfo::new(17, 3, Channels::Gray, SampleType::U8);
        let pixels: Vec<_> = (0..51).collect();
        let file = crate::encode(
            &pixels,
            17,
            &info,
            &crate::Metadata::default(),
            &crate::EncodeConfig::default(),
        )
        .unwrap();
        let file = add_pixel_checksum(file).unwrap();
        let before = zenhash::xxh3_64(&file);
        let pixelsum = {
            let session = crate::decode_resources::DecodeSession::new(
                crate::decode_resources::DecodePolicy::default(),
            );
            crate::v4::file::parse_file(&file, &session)
                .unwrap()
                .pixelsum
        };
        assert_eq!(pixelsum.version(), Some(Version::V2));
        let (_, mut decoded) = crate::v1::decode(&file).unwrap();
        decoded[17] ^= 1;
        assert_eq!(pixelsum.verify(0, &info, &decoded, 17), Err(MISMATCH));
        assert_eq!(zenhash::xxh3_64(&file), before);
        assert_eq!(crate::v1::decode(&file).unwrap().1, pixels);
    }
}
