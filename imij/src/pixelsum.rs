//! Canonical reconstructed bitmap checksums (SPEC 1.4.1).
use crate::hash::{Digest, HashAlgorithm, HashProvider, Hasher};
use crate::{ByteReader, Error, ImageInfo};
use alloc::{boxed::Box, vec::Vec};

pub(crate) const PSUM: [u8; 4] = *b"pSUM";
pub(crate) const MAX_COUNT: u64 = 1_000_000;
pub(crate) const MAX_PAYLOAD: u64 = 14 + Digest::MAX_RESULT_WIDTH as u64 * MAX_COUNT;
pub(crate) const PREFIX_BYTES: usize = 14 + Digest::MAX_RESULT_WIDTH;
pub(crate) fn width_of(algo: HashAlgorithm) -> usize {
    algo.width()
}
pub(crate) const MISMATCH: Error = Error::Corrupt("pixel checksum mismatch");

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
    /// The digests and their algorithm.
    Known(&'a [u8], HashAlgorithm),
}

/// Bounded source location of the digest array, learned from the pSUM prefix.
#[derive(Clone, Copy)]
pub(crate) struct LocatedTable {
    pub(crate) first: u64,
    pub(crate) count: u64,
    pub(crate) algo: HashAlgorithm,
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
        Table::Known(&bytes[..width], self.algo).expected(0)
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
            Self::Known(_, algo) => {
                if algo.is_builtin()
                    || Hasher::try_start_optional(algo, provider)
                        .ok()
                        .flatten()
                        .is_some()
                {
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
        if let Self::Known(d, algo) = self
            && d.len() as u64 / width_of(algo) as u64 != count
        {
            return Err(Error::Corrupt("pSUM image count"));
        }
        Ok(())
    }
    /// The stored digest of image `ordinal`.
    pub(crate) fn expected(self, ordinal: usize) -> Result<Option<Digest>, Error> {
        match self {
            Self::Known(d, algo) => {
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
        mut check: impl FnMut() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        if let Some(expected) = self.expected(ordinal)? {
            let Some(got) = digest_checked_optional(
                expected.algorithm(),
                info,
                ordinal as u64,
                pixels,
                stride,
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
}

/// Validate the small table header against the whole bounded payload length.
/// Returns (count, first digest offset); callers need not retain the table.
pub(crate) fn prefix(
    payload: &[u8],
    length: u64,
) -> Result<Option<(u64, usize, HashAlgorithm)>, Error> {
    let mut r = ByteReader::new(payload);
    let version = r.u8().map_err(|_| Error::Corrupt("empty pSUM"))?;
    if version != 1 {
        return Ok(None);
    }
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
    Ok(Some((count, r.pos, algo)))
}
pub(crate) fn parse(payload: &[u8]) -> Result<Table<'_>, Error> {
    match prefix(payload, payload.len() as u64)? {
        Some((_, offset, algo)) => Ok(Table::Known(&payload[offset..], algo)),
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

fn descriptor(info: &ImageInfo, ordinal: u64) -> [u8; 34] {
    let mut bytes = [0; 34];
    bytes[..16].copy_from_slice(b"IMI/v1/pSUM\0\0\0\0\0");
    bytes[16..20].copy_from_slice(&info.width.to_le_bytes());
    bytes[20..24].copy_from_slice(&info.height.to_le_bytes());
    bytes[24] = info.channels as u8;
    bytes[25] = info.sample as u8;
    bytes[26..].copy_from_slice(&ordinal.to_le_bytes());
    bytes
}

pub(crate) struct Raster {
    hash: Hasher,
    width: usize,
    sample_bytes: usize,
    height: u32,
    rows: u32,
}
impl Raster {
    #[cfg(any(test, feature = "std"))]
    pub(crate) fn new(algo: HashAlgorithm, info: &ImageInfo, ordinal: u64) -> Result<Self, Error> {
        Self::new_with_provider(algo, info, ordinal, None)
    }
    pub(crate) fn new_with_provider(
        algo: HashAlgorithm,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        Self::try_new_optional(algo, info, ordinal, provider)?.ok_or(Error::Unsupported(
            "digest algorithm requires a HashProvider",
        ))
    }
    pub(crate) fn try_new_optional(
        algo: HashAlgorithm,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Option<Self>, Error> {
        let width = checked_row_bytes(info.width as usize, info.bytes_per_pixel())?;
        let Some(mut hash) = Hasher::try_start_optional(algo, provider)? else {
            return Ok(None);
        };
        hash.update(&descriptor(info, ordinal))?;
        Ok(Some(Self {
            hash,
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
        // A bounded byte quantum also checks cancellation inside very wide rows.
        // It is aligned to every storage sample width, without float loads.
        for block in row[..self.width].chunks(64 * 1024) {
            check()?;
            canonical_update(
                &mut self.hash,
                block,
                self.sample_bytes,
                cfg!(target_endian = "big"),
            )?;
        }
        self.rows += 1;
        check()
    }
    pub(crate) fn finish(&self) -> Result<Digest, Error> {
        if self.rows != self.height {
            return Err(Error::Corrupt("pSUM incomplete raster"));
        }
        self.hash.finish()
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
        .and_then(|bytes| bytes.checked_add(34))
        .ok_or(Error::TooLarge)
}
/// The raster digest under the default algorithm.
#[cfg(all(test, feature = "encode"))]
pub(crate) fn digest(
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
) -> Result<Digest, Error> {
    digest_checked(
        HashAlgorithm::DEFAULT,
        info,
        ordinal,
        pixels,
        stride,
        &mut || Ok(()),
    )
}
/// The raster digest under `algo`.
pub(crate) fn digest_with(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
) -> Result<Digest, Error> {
    digest_packed_with_provider(algo, info, ordinal, pixels, stride, None)
}

pub(crate) fn digest_packed_with_provider(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    provider: Option<&dyn HashProvider>,
) -> Result<Digest, Error> {
    digest_checked_with_provider(
        algo,
        info,
        ordinal,
        pixels,
        stride,
        provider,
        &mut || Ok(()),
    )
}

pub(crate) fn digest_checked(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    digest_checked_with_provider(algo, info, ordinal, pixels, stride, None, check)
}

pub(crate) fn digest_checked_with_provider(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    digest_checked_optional(algo, info, ordinal, pixels, stride, provider, check)?.ok_or(
        Error::Unsupported("digest algorithm requires a HashProvider"),
    )
}

pub(crate) fn digest_checked_optional(
    algo: HashAlgorithm,
    info: &ImageInfo,
    ordinal: u64,
    pixels: &[u8],
    stride: usize,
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
    let Some(mut raster) = Raster::try_new_optional(algo, info, ordinal, provider)? else {
        return Ok(None);
    };
    for row in pixels.chunks(stride).take(info.height as usize) {
        raster.row_checked(row, check)?;
    }
    check()?;
    raster.finish().map(Some)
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
        let Some(expected) = table.expected(0)? else {
            return Ok(None);
        };
        let Some(raster) = Raster::try_new_optional(expected.algorithm(), info, 0, provider)?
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
    pub(crate) fn for_digest(
        expected: Digest,
        info: &ImageInfo,
        ordinal: u64,
    ) -> Result<Self, Error> {
        Self::for_digest_with_provider(expected, info, ordinal, None)
    }
    #[cfg(feature = "std")]
    pub(crate) fn for_digest_with_provider(
        expected: Digest,
        info: &ImageInfo,
        ordinal: u64,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        let raster = Raster::new_with_provider(expected.algorithm(), info, ordinal, provider)?;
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

/// Explicitly adds a decoded bitmap checksum to a complete encoded file.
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

/// Canonical planar raster digest (`IMI/v1/pSUM/pl\0\0`, §3.6.4).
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
    digest_planar_checked_with_provider(algo, info, ordinal, planes, provider, &mut || Ok(()))
}

pub(crate) fn digest_planar_checked(
    algo: HashAlgorithm,
    info: &crate::PlanarInfo,
    ordinal: u64,
    planes: &[crate::PlaneSlice<'_>],
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    digest_planar_checked_with_provider(algo, info, ordinal, planes, None, check)
}

pub(crate) fn digest_planar_checked_with_provider(
    algo: HashAlgorithm,
    info: &crate::PlanarInfo,
    ordinal: u64,
    planes: &[crate::PlaneSlice<'_>],
    provider: Option<&dyn HashProvider>,
    check: &mut impl FnMut() -> Result<(), Error>,
) -> Result<Digest, Error> {
    check()?;
    if planes.len() != info.plane_count() {
        return Err(Error::InvalidInput("planar pSUM plane count mismatch"));
    }
    let mut hash = Hasher::try_new(algo, provider)?;
    hash.update(b"IMI/v1/pSUM/pl\0\0")?;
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
            for block in row.chunks(64 * 1024) {
                check()?;
                canonical_update(&mut hash, block, sb, cfg!(target_endian = "big"))?;
            }
        }
    }
    check()?;
    hash.finish()
}

/// Adds a canonical planar `pSUM` chunk (`IMI/v1/pSUM/pl\0\0`) under the default algorithm.
pub fn add_planar_pixel_checksum(file: Vec<u8>) -> Result<Vec<u8>, Error> {
    add_planar_pixel_checksum_with_provider(file, HashAlgorithm::DEFAULT, None)
}

/// Adds a canonical planar `pSUM` chunk (`IMI/v1/pSUM/pl\0\0`) under `algo` to a complete
/// planar still image, planar animation, or unified planar sequence.
pub fn add_planar_pixel_checksum_with(
    file: Vec<u8>,
    algo: HashAlgorithm,
) -> Result<Vec<u8>, Error> {
    add_planar_pixel_checksum_with_provider(file, algo, None)
}

/// Like [`add_planar_pixel_checksum_with`], using an optional external [`HashProvider`].
pub fn add_planar_pixel_checksum_with_provider(
    mut file: Vec<u8>,
    algo: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> Result<Vec<u8>, Error> {
    // Fail fast if `algo` requires a provider before decoding.
    let _ = Hasher::try_new(algo, provider)?;
    let session = crate::decode_resources::DecodeSession::new(
        crate::decode_resources::DecodePolicy::default().with_output_limits(crate::Limits::NONE),
    );
    let f = crate::v4::file::parse_file(&file, &session)?;
    if !matches!(f.pixelsum, Table::Absent) {
        return Err(Error::InvalidInput("file already has pSUM"));
    }
    let csum = crate::container::ChecksumChunk::rewritable(f.checksum)?;
    let count = image_count(f.anim)?;
    let mut payload = Vec::new();
    let capacity =
        usize::try_from(count * algo.width() as u64 + 14).map_err(|_| Error::TooLarge)?;
    payload
        .try_reserve_exact(capacity)
        .map_err(|_| Error::TooLarge)?;
    payload.extend_from_slice(&[1, algo.wire(), algo.width() as u8, 0]);
    crate::put_varint(&mut payload, count);

    let mut decoder = crate::PlanarFrameDecoder::with_limits(&file, crate::Limits::NONE)?;
    let mut canvas = crate::PlanarImage::zeroed(decoder.canvas_info().clone())?;
    let mut retained: alloc::collections::BTreeMap<usize, crate::PlanarImage> =
        alloc::collections::BTreeMap::new();
    while let Some(frame) = decoder.next_frame()? {
        let ref_img = frame
            .reference_index
            .and_then(|idx| retained.get(&idx).cloned());
        decoder.decode_into_with_reference(&mut canvas, ref_img.as_ref())?;
        let slices = canvas.plane_slices();
        let digest = digest_planar_with_provider(
            algo,
            canvas.info(),
            frame.index as u64,
            &slices,
            provider,
        )?;
        payload.extend_from_slice(digest.as_bytes());
        retained.insert(frame.index, canvas.clone());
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

/// Adds a `pSUM` table of `algo` digests of every decoded image to a complete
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
    // Fail fast if `algo` requires a provider before decoding.
    let _ = Hasher::try_new(algo, provider)?;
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
    let count = image_count(f.anim)?;
    // Plane offsets cannot survive insertion into the primary.
    let mut r = ByteReader::new(&file);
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
            None => f.data.len(),
        };
        r.bytes(n)?;
    }
    let mut payload = Vec::new();
    let capacity =
        usize::try_from(count * algo.width() as u64 + 14).map_err(|_| Error::TooLarge)?;
    payload
        .try_reserve_exact(capacity)
        .map_err(|_| Error::TooLarge)?;
    payload.extend_from_slice(&[1, algo.wire(), algo.width() as u8, 0]);
    crate::put_varint(&mut payload, count);
    if f.anim.is_none() {
        let mut decoder = crate::StreamDecoder::new(&file).map_err(|err| err.decompose().0)?;
        let mut raster = Raster::new_with_provider(algo, decoder.info(), 0, provider)?;
        let mut row = Vec::new();
        row.try_reserve_exact(raster.width)
            .map_err(|_| Error::TooLarge)?;
        row.resize(raster.width, 0);
        while decoder
            .next_row(&mut row)
            .map_err(|err| err.decompose().0)?
        {
            raster.row(&row)?;
        }
        payload.extend_from_slice(raster.finish()?.as_bytes());
    } else {
        let mut decoder = crate::FrameDecoder::new(&file)?;
        let mut last_use = alloc::collections::BTreeMap::new();
        while let Some(frame) = decoder.next_frame()? {
            if decoder.has_explicit_reference()
                && let Some(reference) = decoder.reference_index()
            {
                last_use.insert(reference, frame.index);
            }
        }
        decoder = crate::FrameDecoder::new(&file)?;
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
                let raster = references
                    .get(&reference)
                    .ok_or(Error::Corrupt("missing checksum reference"))?;
                decoder.decode_into_with_reference(
                    raster,
                    info.row_bytes(),
                    &mut pixels,
                    info.row_bytes(),
                    1,
                )?;
                if last_use.get(&reference) == Some(&frame.index) {
                    references.remove(&reference);
                }
            } else {
                decoder.decode_into(&mut pixels, info.row_bytes(), 1)?;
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
                    RowCheck::new(Table::Known(&digest, HashAlgorithm::Xxh3_128), &info)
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
        let info = ImageInfo::new(65537, 2, Channels::Gray, SampleType::U8);
        let pixels: Vec<_> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 37) as u8)
            .collect();
        let canonical = [&descriptor(&info, 0)[..], &pixels].concat();
        let expected = xxhash_rust::xxh3::xxh3_128(&canonical).to_be_bytes();
        let table = Table::Known(&expected, HashAlgorithm::Xxh3_128);
        let mut checks = 0;
        table
            .verify_checked(0, &info, &pixels, info.row_bytes(), || {
                checks += 1;
                Ok(())
            })
            .unwrap();
        // Initial + two blocks and a row boundary per row + two final checks.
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
    }

    fn unhex(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u8::from_str_radix(core::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect()
    }
    // Independent fixed vectors: Go zeebo/xxh3, XXH3_64bits, seed 0,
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
    fn canonical_vectors_match_independent_c_and_rust() {
        for &(name, hex, expected) in VECTORS {
            let bytes = unhex(hex);
            let info = ImageInfo::new(
                u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
                u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
                Channels::from_u8(bytes[24]).unwrap(),
                SampleType::from_u8(bytes[25]).unwrap(),
            );
            let ordinal = u64::from_le_bytes(bytes[26..34].try_into().unwrap());
            assert_eq!(&descriptor(&info, ordinal), &bytes[..34], "{name}");
            assert_eq!(
                xxhash_rust::xxh3::xxh3_64(&bytes),
                expected,
                "independent rust {name}"
            );
            for split in 1..=bytes.len() {
                let mut hash = zenhash::Xxh3::new();
                for piece in bytes.chunks(split) {
                    hash.update(piece);
                }
                assert_eq!(hash.digest(), expected, "fragment {split} {name}");
            }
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
            let expected128 = xxhash_rust::xxh3::xxh3_128(&bytes).to_be_bytes();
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
                expected128,
                "canonical {name}"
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
                expected128,
                "stride {name}"
            );
            let be: Vec<u8> = bytes[34..]
                .chunks_exact(bps)
                .flat_map(|p| p.iter().rev().copied())
                .collect();
            let mut hash = Hasher::xxh3_128();
            hash.update(&descriptor(&info, ordinal)).unwrap();
            canonical_update(&mut hash, &be, bps, true).unwrap();
            assert_eq!(
                hash.finish().unwrap().as_bytes(),
                expected128,
                "big endian {name}"
            );
        }
    }

    #[test]
    fn large_canonical_rows_match_reference_at_every_storage_width() {
        for sample in [
            SampleType::U8,
            SampleType::I8,
            SampleType::U16,
            SampleType::I16,
            SampleType::F16,
            SampleType::U32,
            SampleType::I32,
            SampleType::F32,
            SampleType::U64,
            SampleType::I64,
            SampleType::F64,
        ] {
            for channels in [
                Channels::Gray,
                Channels::GrayAlpha,
                Channels::Rgb,
                Channels::Rgba,
            ] {
                for width in [1, 15, 16, 17, 255, 256, 257] {
                    let info = ImageInfo::new(width, 3, channels, sample);
                    let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
                        .map(|i| (i.wrapping_mul(79) ^ (i >> 8)) as u8)
                        .collect();
                    let mut input = descriptor(&info, 0).to_vec();
                    let canonical: Vec<u8> = pixels
                        .chunks_exact(sample.bytes())
                        .flat_map(|p| {
                            if cfg!(target_endian = "big") {
                                p.iter().rev().copied().collect::<Vec<_>>()
                            } else {
                                p.to_vec()
                            }
                        })
                        .collect();
                    input.extend_from_slice(&canonical);
                    assert_eq!(
                        digest(&info, 0, &pixels, info.row_bytes())
                            .unwrap()
                            .as_bytes(),
                        xxhash_rust::xxh3::xxh3_128(&input).to_be_bytes()
                    );
                    assert_eq!(
                        digest_with(
                            HashAlgorithm::Blake3_256,
                            &info,
                            0,
                            &pixels,
                            info.row_bytes()
                        )
                        .unwrap(),
                        Digest::blake3_256(&input)
                    );
                    let be: Vec<u8> = canonical
                        .chunks_exact(sample.bytes())
                        .flat_map(|p| p.iter().rev().copied())
                        .collect();
                    let mut hash = Hasher::xxh3_128();
                    hash.update(&descriptor(&info, 0)).unwrap();
                    canonical_update(&mut hash, &be, sample.bytes(), true).unwrap();
                    assert_eq!(
                        hash.finish().unwrap().as_bytes(),
                        xxhash_rust::xxh3::xxh3_128(&input).to_be_bytes()
                    );
                }
            }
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
        let (_, mut decoded) = crate::v1::decode(&file).unwrap();
        decoded[17] ^= 1;
        assert_eq!(pixelsum.verify(0, &info, &decoded, 17), Err(MISMATCH));
        assert_eq!(zenhash::xxh3_64(&file), before);
        assert_eq!(crate::v1::decode(&file).unwrap().1, pixels);
    }
}
