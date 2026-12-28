//! Canonical group/tile sample checks, shared by buffered and row-fed paths.

use super::{CheckList, CheckScope};
use crate::decode_resources::{DecodeSession, V4Retained};
use crate::hash::{HashProvider, StreamHasher};
use crate::{Error, Hasher, ImageInfo, ImageRef};
use alloc::vec::Vec;

/// Logical identity of a local reconstructed group or tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelCheckIdentity {
    pub image: u64,
    pub id: u64,
    pub x: u32,
    pub y: u32,
}

/// Completed digest comparisons. Unsupported suites are never verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckCoverage {
    pub verified: usize,
    pub unsupported: usize,
    pub skipped: usize,
}

/// One native raster's checks. Feed complete visible rows in raster order;
/// buffers may be strided and group workers may finish in any order before
/// this traversal. Native floating values are hashed as bits, without loads.
/// A zero declared height allows a forward writer to discover the final height.
pub struct PixelChecks<'a> {
    list: CheckList<'a>,
    xxh3: Option<(usize, Hasher)>,
    extra: Vec<(usize, StreamHasher)>,
    info: ImageInfo,
    rows: u32,
    finalized: bool,
    failed: bool,
}

pub(crate) type RetainedPixelCheckState = (PixelCheckState, V4Retained);

#[cfg(test)]
#[test]
fn live_tile_check_storage_is_charged_across_suspension() {
    use super::{CheckDescriptor, CheckLimits, Checks};
    use crate::{Channels, SampleType, decode_resources::DecodePolicy};

    let descriptor = CheckDescriptor {
        suite_id: 2,
        result_bytes: 32,
        parameters: &[],
    };
    let mut declaration = Vec::new();
    Checks::append(
        &mut declaration,
        [&[], &[descriptor], &[], &[]],
        CheckLimits::default(),
    )
    .unwrap();
    let (checks, _) = Checks::read(&declaration, CheckLimits::default()).unwrap();
    let list = checks.list(CheckScope::TilePixels);
    let limit = PixelChecks::heap_bytes(list);
    assert!(limit > 0);
    let session = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(limit as u64));
    let info = ImageInfo::new(1, 2, Channels::Gray, SampleType::U8);
    let identity = PixelCheckIdentity {
        image: 0,
        id: 0,
        x: 0,
        y: 0,
    };
    let (checker, charge) = PixelChecks::tile_state(list, None, identity, &info, &session).unwrap();
    let resumed = session.v4_resume().session(|| false);
    assert!(matches!(
        PixelChecks::tile_state(list, None, identity, &info, &resumed),
        Err(Error::TooLarge)
    ));
    let (checker, charge) = PixelChecks::tile_state(
        list,
        Some((checker.into_state(), charge)),
        identity,
        &info,
        &resumed,
    )
    .unwrap();
    drop((checker, charge));
    PixelChecks::tile_state(list, None, identity, &info, &resumed).unwrap();
}

impl<'a> PixelChecks<'a> {
    pub(crate) const SCRATCH_BYTES: usize = 148;

    pub(crate) fn working_bytes(list: CheckList<'_>) -> usize {
        core::mem::size_of::<Self>() + Self::SCRATCH_BYTES + Self::heap_bytes(list)
    }

    pub(crate) fn heap_bytes(list: CheckList<'_>) -> usize {
        let mut bytes = 0usize;
        for descriptor in list.iter() {
            match descriptor.suite_id {
                1 => {}
                2 => {
                    bytes = bytes.saturating_add(
                        core::mem::size_of::<(usize, StreamHasher)>()
                            + core::mem::size_of::<crate::blake3::Blake3>(),
                    );
                }
                3..=5 | 16.. => {
                    bytes =
                        bytes.saturating_add(core::mem::size_of::<(usize, StreamHasher)>() + 512);
                }
                _ => {}
            }
        }
        bytes
    }

    pub(crate) fn active_count(&self) -> usize {
        usize::from(self.xxh3.is_some()) + self.extra.len()
    }

    pub(crate) fn tile_state<C: Fn() -> bool + Sync>(
        list: CheckList<'a>,
        state: Option<RetainedPixelCheckState>,
        identity: PixelCheckIdentity,
        info: &ImageInfo,
        session: &DecodeSession<C>,
    ) -> Result<(Self, V4Retained), Error> {
        if let Some((state, charge)) = state {
            return Ok((Self::from_state(list, state), charge));
        }
        let charge = session
            .v4_working(Self::heap_bytes(list) as u128)?
            .retain()?;
        let hash = Self::new_with_provider(
            list,
            CheckScope::TilePixels,
            identity,
            info,
            session.hash_provider(),
        )?;
        Ok((hash, charge))
    }

    pub fn new(
        list: CheckList<'a>,
        scope: CheckScope,
        identity: PixelCheckIdentity,
        info: &ImageInfo,
    ) -> Result<Self, Error> {
        Self::new_with_provider(list, scope, identity, info, None)
    }

    pub fn new_with_provider(
        list: CheckList<'a>,
        scope: CheckScope,
        identity: PixelCheckIdentity,
        info: &ImageInfo,
        provider: Option<&dyn HashProvider>,
    ) -> Result<Self, Error> {
        if info.width == 0 || matches!(scope, CheckScope::EncodedObject | CheckScope::EncodedTile) {
            return Err(Error::InvalidInput("V4 pixel check declaration"));
        }
        info.validate_precision()?;
        let mut prefix = Vec::new();
        prefix.try_reserve_exact(128).map_err(|_| Error::TooLarge)?;
        prefix.extend_from_slice(match scope {
            CheckScope::GroupPixels => b"IMI/v1/pixel-group\0",
            CheckScope::TilePixels => b"IMI/v1/pixel-tile\0",
            CheckScope::EncodedObject | CheckScope::EncodedTile => unreachable!(),
        });
        for value in [
            identity.image,
            identity.id,
            u64::from(identity.x),
            u64::from(identity.y),
            u64::from(info.width),
            info.channels as u64,
            info.sample as u64,
        ] {
            crate::put_varint(&mut prefix, value);
        }
        let mut xxh3: Option<(usize, Hasher)> = None;
        let mut extra: Vec<(usize, StreamHasher)> = Vec::new();
        for (idx, descriptor) in list.iter().enumerate() {
            if descriptor.suite_id == u64::from(crate::HashAlgorithm::Xxh3_128.wire())
                && descriptor.algorithm() == Some(crate::HashAlgorithm::Xxh3_128)
                && provider.is_none()
            {
                let mut hash = Hasher::xxh3_128();
                hash.update(&prefix)?;
                xxh3 = Some((idx, hash));
            } else if let Some(mut hash) =
                StreamHasher::try_start_optional(descriptor, provider, true)?
            {
                hash.update(&prefix)?;
                extra.try_reserve_exact(1).map_err(|_| Error::TooLarge)?;
                extra.push((idx, hash));
            }
        }
        Ok(Self {
            list,
            xxh3,
            extra,
            info: info.clone(),
            rows: 0,
            finalized: false,
            failed: false,
        })
    }

    fn finish_for_index(&self, idx: usize, out: &mut [u8]) -> Result<bool, Error> {
        if let Some((x_idx, hash)) = &self.xxh3
            && *x_idx == idx
        {
            let d = hash.finish()?;
            if out.len() != d.as_bytes().len() {
                return Err(Error::Corrupt("V4 pixel check width"));
            }
            out.copy_from_slice(d.as_bytes());
            return Ok(true);
        }
        if let Some((_, hash)) = self.extra.iter().find(|(i, _)| *i == idx) {
            hash.finish_into(out)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Feed strided native rows, excluding all padding. The last row need not
    /// contain trailing padding. Errors poison this state permanently.
    pub fn rows(&mut self, pixels: ImageRef<'_>) -> Result<(), Error> {
        self.rows_checked(pixels, || Ok(()))
    }

    /// Like rows(), checking cancellation at each 64-KiB sample boundary.
    pub fn rows_checked(
        &mut self,
        pixels: ImageRef<'_>,
        mut check: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let result = self.rows_inner(pixels, &mut check);
        self.failed |= result.is_err();
        result
    }

    fn rows_inner(
        &mut self,
        pixels: ImageRef<'_>,
        check: &mut impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.failed || self.finalized {
            return Err(Error::InvalidInput("completed or failed V4 pixel checks"));
        }
        let info = pixels.info;
        if info.width != self.info.width
            || info.channels != self.info.channels
            || info.sample != self.info.sample
            || info.height == 0
        {
            return Err(Error::InvalidInput("V4 pixel check row interpretation"));
        }
        let rows = self.rows.checked_add(info.height).ok_or(Error::TooLarge)?;
        if self.info.height != 0 && rows > self.info.height {
            return Err(Error::Corrupt("too many V4 pixel check rows"));
        }
        let row = (info.width as usize)
            .checked_mul(info.bytes_per_pixel())
            .ok_or(Error::TooLarge)?;
        let extent = info
            .checked_stride_len(pixels.stride)
            .ok_or(Error::InvalidInput("V4 pixel check stride"))?;
        if pixels.pixels.len() < extent {
            return Err(Error::InvalidInput("short V4 pixel check raster"));
        }
        if pixels.stride == row && (!cfg!(target_endian = "big") || info.sample.bytes() == 1) {
            for block in pixels.pixels[..extent].chunks(64 << 10) {
                check()?;
                if let Some((_, hash)) = &mut self.xxh3 {
                    hash.update(block)?;
                }
                for (_, hash) in &mut self.extra {
                    hash.update(block)?;
                }
            }
            self.rows = rows;
            check()?;
        } else {
            for y in 0..info.height as usize {
                let at = y.checked_mul(pixels.stride).ok_or(Error::TooLarge)?;
                for block in pixels.pixels[at..at + row].chunks(64 << 10) {
                    check()?;
                    if let Some((_, hash)) = &mut self.xxh3 {
                        crate::pixelsum::canonical_update(
                            hash,
                            block,
                            info.sample.bytes(),
                            cfg!(target_endian = "big"),
                        )?;
                    }
                    for (_, hash) in &mut self.extra {
                        crate::pixelsum::canonical_update_stream(
                            hash,
                            block,
                            info.sample.bytes(),
                            cfg!(target_endian = "big"),
                        )?;
                    }
                }
                self.rows += 1;
                check()?;
            }
        }
        Ok(())
    }

    fn finalize(&mut self) -> Result<(), Error> {
        if self.failed {
            return Err(Error::Corrupt("failed V4 pixel checks"));
        }
        if self.finalized {
            return Ok(());
        }
        if self.rows == 0 || self.info.height != 0 && self.rows != self.info.height {
            self.failed = true;
            return Err(Error::Corrupt("incomplete V4 pixel checks"));
        }
        let bytes = u64::from(self.info.width)
            .checked_mul(self.info.bytes_per_pixel() as u64)
            .and_then(|n| n.checked_mul(u64::from(self.rows)))
            .ok_or(Error::TooLarge)?;
        let mut suffix = Vec::new();
        suffix.try_reserve_exact(20).map_err(|_| Error::TooLarge)?;
        crate::put_varint(&mut suffix, u64::from(self.rows));
        crate::put_varint(&mut suffix, bytes);
        if let Some((_, hash)) = &mut self.xxh3 {
            hash.update(&suffix)?;
        }
        for (_, hash) in &mut self.extra {
            hash.update(&suffix)?;
        }
        self.finalized = true;
        Ok(())
    }

    /// Return results for all declared suites. Fails with [`Error::Unsupported`]
    /// if any suite is not implemented by built-ins or the supplied provider.
    pub fn results(&mut self) -> Result<Vec<u8>, Error> {
        self.finalize()?;
        if self.active_count() != self.list.len() {
            return Err(Error::Unsupported("V4 pixel check suite"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.list.result_bytes())
            .map_err(|_| Error::TooLarge)?;
        for (idx, descriptor) in self.list.iter().enumerate() {
            let start = bytes.len();
            bytes.resize(start + descriptor.result_bytes, 0);
            if !self.finish_for_index(idx, &mut bytes[start..])? {
                return Err(Error::Unsupported("V4 pixel check suite"));
            }
        }
        Ok(bytes)
    }

    /// Verify every supported result and explicitly count unsupported suites.
    /// A mismatch is sticky even if a caller retries with different results.
    pub fn verify(&mut self, expected: &[u8]) -> Result<CheckCoverage, Error> {
        let result = (|| {
            self.finalize()?;
            let mut coverage = CheckCoverage::default();
            let mut stack = [0u8; crate::Digest::MAX_RESULT_WIDTH];
            let mut heap = Vec::new();
            for (idx, result) in self.list.results(expected)?.enumerate() {
                let n = result.check.result_bytes;
                let out: &mut [u8] = if n <= stack.len() {
                    &mut stack[..n]
                } else {
                    heap.clear();
                    heap.try_reserve_exact(n).map_err(|_| Error::TooLarge)?;
                    heap.resize(n, 0);
                    &mut heap
                };
                if self.finish_for_index(idx, out)? {
                    if out != result.bytes {
                        return Err(Error::Corrupt("V4 pixel check mismatch"));
                    }
                    coverage.verified += 1;
                } else {
                    coverage.unsupported += 1;
                }
            }
            Ok(coverage)
        })();
        self.failed |= result.is_err();
        result
    }
}

/// Move incremental hash state between admitted row bands without borrowing a
/// descriptor stored in the same owner. The immutable list is rebound each time.
pub(crate) struct PixelCheckState {
    xxh3: Option<(usize, Hasher)>,
    extra: Vec<(usize, StreamHasher)>,
    info: ImageInfo,
    rows: u32,
    finalized: bool,
    failed: bool,
}
impl<'a> PixelChecks<'a> {
    pub(crate) fn into_state(self) -> PixelCheckState {
        PixelCheckState {
            xxh3: self.xxh3,
            extra: self.extra,
            info: self.info,
            rows: self.rows,
            finalized: self.finalized,
            failed: self.failed,
        }
    }
    pub(crate) fn from_state(list: CheckList<'a>, state: PixelCheckState) -> Self {
        Self {
            list,
            xxh3: state.xxh3,
            extra: state.extra,
            info: state.info,
            rows: state.rows,
            finalized: state.finalized,
            failed: state.failed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v4::{CheckDescriptor, CheckLimits, Checks};
    use crate::{Channels, HashAlgorithm, SampleType};
    fn declaration() -> Vec<u8> {
        let descriptors = [
            CheckDescriptor::from_hash(HashAlgorithm::Xxh3_128),
            CheckDescriptor::from_hash(HashAlgorithm::Blake3_256),
        ];
        let mut bytes = Vec::new();
        Checks::append(
            &mut bytes,
            [&descriptors, &descriptors, &[], &[]],
            CheckLimits::default(),
        )
        .unwrap();
        bytes
    }
    const ID: PixelCheckIdentity = PixelCheckIdentity {
        image: 0,
        id: 7,
        x: 2,
        y: 3,
    };

    #[test]
    fn strided_and_incremental_rows_match_packed_samples_and_independent_oracle() {
        let declaration = declaration();
        let (checks, _) = Checks::read(&declaration, CheckLimits::default()).unwrap();
        let info = ImageInfo::new(2, 2, Channels::Gray, SampleType::U16);
        let packed = [1u16, 65535, 255, 32768].map(u16::to_ne_bytes).concat();
        let mut padded = packed[..4].to_vec();
        padded.extend_from_slice(&[0xa7; 4]);
        padded.extend_from_slice(&packed[4..]);
        let mut whole = PixelChecks::new(
            checks.list(CheckScope::GroupPixels),
            CheckScope::GroupPixels,
            ID,
            &info,
        )
        .unwrap();
        whole.rows(ImageRef::new(&padded, 8, &info)).unwrap();
        let result = whole.results().unwrap();
        let mut chunks = PixelChecks::new(
            checks.list(CheckScope::GroupPixels),
            CheckScope::GroupPixels,
            ID,
            &info,
        )
        .unwrap();
        let row = ImageInfo::new(2, 1, Channels::Gray, SampleType::U16);
        for bytes in packed.as_chunks::<4>().0 {
            chunks.rows(ImageRef::packed(bytes, &row)).unwrap();
        }
        assert_eq!(chunks.results().unwrap(), result);
        assert_eq!(
            chunks.verify(&result).unwrap(),
            CheckCoverage {
                verified: 2,
                unsupported: 0,
                skipped: 0
            }
        );
        let mut preimage = b"IMI/v1/pixel-group\0".to_vec();
        preimage.extend_from_slice(&[0, 7, 2, 3, 2, Channels::Gray as u8, SampleType::U16 as u8]);
        preimage.extend_from_slice(&[1u16, 65535, 255, 32768].map(u16::to_le_bytes).concat());
        preimage.extend_from_slice(&[2, 8]);
        assert_eq!(
            &result[..16],
            &xxhash_rust::xxh3::xxh3_128(&preimage).to_be_bytes()
        );
        assert_eq!(
            &result[16..],
            crate::Digest::blake3_256(&preimage).as_bytes()
        );
    }

    #[test]
    fn scopes_and_identity_are_bound_and_failures_cannot_be_retried_away() {
        let declaration = declaration();
        let (checks, _) = Checks::read(&declaration, CheckLimits::default()).unwrap();
        let info = ImageInfo::new(2, 1, Channels::Gray, SampleType::U8);
        let pixels = ImageRef::packed(&[9, 13], &info);
        let mut group = PixelChecks::new(
            checks.list(CheckScope::GroupPixels),
            CheckScope::GroupPixels,
            ID,
            &info,
        )
        .unwrap();
        group.rows(pixels).unwrap();
        let expected = group.results().unwrap();
        let mut tile = PixelChecks::new(
            checks.list(CheckScope::TilePixels),
            CheckScope::TilePixels,
            ID,
            &info,
        )
        .unwrap();
        tile.rows(pixels).unwrap();
        assert_ne!(tile.results().unwrap(), expected);
        let mut changed = PixelChecks::new(
            checks.list(CheckScope::GroupPixels),
            CheckScope::GroupPixels,
            PixelCheckIdentity { id: 8, ..ID },
            &info,
        )
        .unwrap();
        changed.rows(pixels).unwrap();
        assert!(changed.verify(&expected).is_err());
        let own = changed.results();
        assert!(own.is_err());
        let mut invalid = PixelChecks::new(
            checks.list(CheckScope::GroupPixels),
            CheckScope::GroupPixels,
            ID,
            &info,
        )
        .unwrap();
        assert!(invalid.rows(ImageRef::new(&[9], 2, &info)).is_err());
        assert!(invalid.rows(pixels).is_err());
        assert!(invalid.verify(&expected).is_err());
    }

    #[test]
    fn discovered_height_preserves_float_bits_and_cancellation_is_sticky() {
        let declaration = declaration();
        let (checks, _) = Checks::read(&declaration, CheckLimits::default()).unwrap();
        let info = ImageInfo::new(2, 2, Channels::Gray, SampleType::F32);
        let pixels = [0x7f800001u32, 0x80000000, 0x7fc00007, 0x7f800000]
            .map(u32::to_ne_bytes)
            .concat();
        let mut fixed = PixelChecks::new(
            checks.list(CheckScope::TilePixels),
            CheckScope::TilePixels,
            ID,
            &info,
        )
        .unwrap();
        fixed.rows(ImageRef::packed(&pixels, &info)).unwrap();
        let expected = fixed.results().unwrap();
        let mut growing = info.clone();
        growing.height = 0;
        let mut unknown = PixelChecks::new(
            checks.list(CheckScope::TilePixels),
            CheckScope::TilePixels,
            ID,
            &growing,
        )
        .unwrap();
        let mut row = info.clone();
        row.height = 1;
        for bytes in pixels.as_chunks::<8>().0 {
            unknown.rows(ImageRef::packed(bytes, &row)).unwrap();
        }
        assert_eq!(unknown.results().unwrap(), expected);
        let mut cancelled = PixelChecks::new(
            checks.list(CheckScope::TilePixels),
            CheckScope::TilePixels,
            ID,
            &info,
        )
        .unwrap();
        assert!(matches!(
            cancelled.rows_checked(ImageRef::packed(&pixels, &info), || Err(Error::Cancelled)),
            Err(Error::Cancelled)
        ));
        assert!(cancelled.verify(&expected).is_err());
    }
}
