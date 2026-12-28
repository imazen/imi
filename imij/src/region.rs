//! Region decoding of the primary image.
//!
//! Version 4 uses spatial tile extents and indexed immutable models. A fetched
//! tile supplies independent group work; only selected groups and their numeric
//! dependencies reconstruct pixels. Object/dependency checks cover fetched bytes,
//! while whole-file traversal has a separate validation scope. The ordinary
//! opener retains its initial 64 KiB prefetch. The following unit-hint and
//! record-head details describe the retained V2/V3 implementation.
//!
//! A rectangle of the primary image (the `DATA` image: frame 0 or page 1)
//! decodes from the units (stripe, column group) it intersects; nothing else
//! is decoded. [`RegionReader`] reads through
//! [`ReadAt`], so a file on disk or behind HTTP range
//! requests is read only where needed: the header, the `DATA` head (models,
//! tables, the unit table hint), and the records of those units. A lossy
//! unit also needs the DC record of the DC stripe it lies in.
//!
//! Files with two or more units carry the unit table hint in their `DATA`
//! head (SPEC 2.7): the bytes of every record. The reader finds units
//! through it, and when it opens the file it checks every span against the
//! record heads there (as every full decoder checks the hint against the
//! records it walks), so a region and a full decode read the same records
//! or fail. The file header may also carry a DATA locator (SPEC 1.0, header
//! record 4) listing the length of every chunk before `DATA`; the reader
//! checks it against those chunks' headers, all requested in one batch, so
//! opening takes two batches of reads (the file's first 64 KiB, then the
//! chunk headers beyond it with the `DATA` head), then the record heads past
//! what those two returned (none for files that fit the first 64 KiB): one
//! head of up to 20 bytes per main record, in batches of 65,536, charged to
//! the byte limit (`Limits::max_bytes`); a region takes one more batch.
//! Checking the table is global, so opening's work grows with the unit count
//! whatever the region. Files without a locator are walked chunk by chunk.
//! A head whose unit table reservation (head record 4) says check tail sends
//! the reader to the end of the file for the trailing unit index (`uIDX`,
//! the file's last chunk): one batch for the last 64 KiB, one more for a
//! longer index, then the same record-head check as for the hint. Files with
//! neither (one unit, a writer that omits the table, an empty reservation, a
//! stripped index) are walked record by record when opened, one read per
//! record head, so bytes after the last record are refused as a full decode
//! refuses them.
//!
//! The reader decodes the primary image only and stops at the end of
//! `DATA` (SPEC 1.1): the chunks after it (further frames and pages, and
//! any others) are not read, so pages and animations open in the same two
//! batches, and a file whose later chunks a full decode refuses (a second
//! `DATA`, an unknown critical chunk) still yields its primary image here.
//! The chunks it does read follow the sequential rules.

use alloc::vec::Vec;

use crate::planes::{ReadAt, Rect};
use crate::{ByteReader, Error, Header, ImageInfo, Limits};

/// Bytes read at once from the start of the file and of `DATA`.
const WINDOW: u64 = 64 * 1024;

/// Reads a [`RegionReader`] made through its source, since it was opened
/// or its statistics were last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReadStats {
    /// Ranges requested.
    pub reads: u64,
    /// Bytes those requests returned.
    pub bytes: u64,
    /// [`ReadAt::read_many_at`] calls. Each depends on the previous one, so a
    /// source that serves a call's ranges concurrently needs one round trip
    /// per call.
    pub batches: u64,
}

mod v4;
use crate::v4::read_at::OpenMode;

/// Reads native pixel regions through the grammar selected by the file version.
/// V2/V3 retain their global record-head index check. V4 uses spatial tile
/// extents and verifies fetched objects and their indexed model dependencies.
pub struct RegionReader<R: ReadAt> {
    backend: Backend<R>,
}
// Fixed parser/index state stays inline; neither variant contains pixel data.
#[allow(clippy::large_enum_variant)]
enum Backend<R: ReadAt> {
    V4(v4::Reader<R>),
}
impl<R: ReadAt> RegionReader<R> {
    /// Open a primary image with [`Limits::DEFAULT`]. Limits apply to each
    /// requested crop, retained codec state, compressed reads and working buffers.
    /// The source must remain unchanged for the reader's lifetime.
    ///
    /// V2/V3 retain their global unit-hint/record-head reconciliation. V4 checks
    /// directory structure at opening and fetched tile/model bindings when used.
    /// A checksum-free V4 unified sequence opens its primary without visiting
    /// unrelated later frame headers, retaining its authoritative directory.
    /// This is a partial read; full sequence validation belongs to the complete
    /// decoder. Outer checksum and pixel-checksum routes retain their checks.
    /// Without a stored V4 directory, opening discovers spans by walking framed
    /// record headers. Shared model definitions can add metadata reads outside
    /// a selected tile. The initial 64 KiB prefetch is included in
    /// [`Self::read_stats`].
    ///
    /// Supported outer checksums verify covering pieces before reconstruction;
    /// rounded pieces can include other encoded bytes. Opening reads metadata
    /// identities and required model definitions, without expanding arbitrary
    /// metadata payloads. A full bitmap checksum remains Pending for partial crops.
    pub fn open(src: R) -> Result<Self, Error> {
        Self::open_with_limits(src, &Limits::DEFAULT)
    }
    /// [`Self::open`] with `limits` applied to each region: its output, the
    /// buffer a lossy region decodes into, the working state of the units
    /// decoding at once and the bytes it fetches (its records, and with a
    /// file checksum the table and the pieces its reads round out to), each
    /// charged against `max_bytes` before any record is fetched: a region
    /// whose records and table exceed it is [`Error::TooLarge`], and pieces
    /// that do not fit with them are hashed through a buffer the budget
    /// leaves room for, so no request of a region exceeds `max_bytes`. This is a
    /// per-region budget: the whole-image decoders charge only their output,
    /// so a region of an image they decode under the same limits can still
    /// be [`Error::TooLarge`] (its units' state or records exceed it).
    /// [`Limits::verify_checksum`] off reads the file as a decoder without
    /// checksums does.
    pub fn open_with_limits(src: R, limits: &Limits) -> Result<Self, Error> {
        Self::open_profiled(src, limits, None)
    }

    /// Open an indexed V4 primary image with a coding profile. Each decoded
    /// region validates its selected groups and models under that profile.
    /// Opening does not certify unread regions.
    pub fn open_v4_profile(
        src: R,
        limits: &Limits,
        profile: crate::v4::CodingProfile,
    ) -> Result<Self, Error> {
        Self::open_profiled(src, limits, Some(profile))
    }

    /// Open as in [`Self::open_with_limits`] and fetch the primary ICC profile
    /// only when it is authoritative (unspecified CICP, no parametric CICP).
    /// This can scan trailing chunk headers when no profile precedes DATA.
    /// Both stored and expanded sizes are bounded by `limits.max_bytes`.
    /// A declared file checksum must be available for the profile read.
    pub fn open_with_icc(src: R, limits: &Limits) -> Result<(Self, Option<Vec<u8>>), Error> {
        let mut span = None;
        let mut reader = Self::open_inner(src, limits, None, OpenMode::WithIcc(&mut span))?;
        let Some(span) = span else {
            return Ok((reader, None));
        };
        let metadata = crate::MetadataLimits::default();
        let max = limits.max_bytes.min(metadata.max_single_chunk_bytes());
        if span.len > limits.max_bytes || (!span.packed && span.len > max) {
            return Err(Error::TooLarge);
        }
        let mut bytes = buffer(usize::try_from(span.len).map_err(|_| Error::TooLarge)?)?;
        reader.read_verified_at(span.at, &mut bytes)?;
        if span.packed {
            bytes = crate::metadata_pack::unpack_with_limits(
                &bytes[4..],
                metadata.with_max_single_chunk_bytes(max),
            )?;
        }
        Ok((reader, Some(bytes)))
    }

    pub(crate) fn open_profiled(
        src: R,
        limits: &Limits,
        profile: Option<crate::v4::CodingProfile>,
    ) -> Result<Self, Error> {
        Self::open_inner(src, limits, profile, OpenMode::Regions)
    }

    fn open_inner(
        mut src: R,
        limits: &Limits,
        profile: Option<crate::v4::CodingProfile>,
        mode: OpenMode<'_>,
    ) -> Result<Self, Error> {
        let mut stats = ReadStats::default();
        let file_len = src.len()?;
        let mut win = Window::default();
        win.ensure(&mut src, &mut stats, file_len, 0, file_len.min(WINDOW))?;
        if win.buf.get(..8) != Some(&crate::parse::header::SIGNATURE[..]) {
            return Err(Error::NotImij);
        }
        let mut r = ByteReader::new(&win.buf[8..]);
        let n = r.varint().map_err(|_| Error::Corrupt("truncated header"))?;
        let header_end = 8u64
            .checked_add(r.pos as u64)
            .and_then(|v| v.checked_add(n))
            .ok_or(Error::Corrupt("bad header length"))?;
        let version = win.buf.get(8 + r.pos).copied();
        if version == Some(crate::parse::header::HEADER_VERSION) {
            if header_end > WINDOW {
                return Err(Error::TooLarge);
            }
            return v4::Reader::open(src, win, stats, *limits, profile, mode).map(|reader| Self {
                backend: Backend::V4(reader),
            });
        }
        if profile.is_some() {
            return Err(Error::Unsupported("V4 coding profile requires version 4"));
        }

        {
            crate::parse::header::check_header_version(
                version.ok_or(Error::Corrupt("truncated header"))?,
            )?;
            // Version 4 returned above and all other versions are unsupported.
            Err(Error::Unsupported("unknown header version"))
        }
    }
    /// The file's header (the primary image's coding, size, color and
    /// profiles), as parsed at open. With a file checksum it is verified
    /// with the first region, not before.
    pub fn header(&self) -> &Header {
        match &self.backend {
            Backend::V4(r) => r.file.header(),
        }
    }
    /// The primary image's dimensions, channels and sample type
    /// (`header().info`): what [`Self::decode_region`] writes.
    pub fn info(&self) -> &ImageInfo {
        match &self.backend {
            Backend::V4(r) => &r.file.header().info,
        }
    }

    pub(crate) fn region_decoded_bytes(&self, rect: Rect) -> Result<u64, Error> {
        match &self.backend {
            Backend::V4(r) => r.region_decoded_bytes(rect),
        }
    }
    /// First byte after primary DATA. A sequence index can use it to locate
    /// the first following `fRAM` control without reading earlier pixels.
    pub fn primary_end(&self) -> u64 {
        match &self.backend {
            Backend::V4(r) => r.file.primary_end(),
        }
    }
    /// True when the pre-DATA `aNIM` declares unified sequence items (kind 4).
    /// Legacy animations and pages use different reconstruction rules.
    pub fn is_unified_sequence(&self) -> bool {
        match &self.backend {
            Backend::V4(r) => r.file.is_unified_sequence(),
        }
    }
    /// Whether this file declares a supported outer file checksum. Partial
    /// sequence consumers must verify the pieces under selected later items
    /// before relying on such a checksum.
    pub fn has_file_checksum(&self) -> bool {
        match &self.backend {
            Backend::V4(r) => r.file.checksum_declared(),
        }
    }
    /// Absolute range of the complete cSUM chunk, if discovered during
    /// opening with file-checksum verification enabled.
    pub fn file_checksum_chunk(&self) -> Option<core::ops::Range<u64>> {
        match &self.backend {
            Backend::V4(r) => r.file.file_checksum_chunk(),
        }
    }

    /// Fetch a source range while checking every declared cSUM piece it uses.
    /// With a cSUM declaration this fails closed if verification is unavailable.
    /// The source must remain immutable. Discard the output after any error.
    pub fn read_verified_at(&mut self, at: u64, bytes: &mut [u8]) -> Result<(), Error> {
        match &mut self.backend {
            Backend::V4(r) => r.read_verified_at(at, bytes),
        }
    }

    /// Resolve V4 sequence defaults on demand for an item's own metadata.
    /// Beyond the ordinary opening window, the reader skips the sDEF body
    /// until this call. The caller's bound and the outer cSUM policy apply.
    pub fn resolve_sequence_metadata(
        &mut self,
        info: &ImageInfo,
        mut metadata: crate::Metadata,
        max_default_bytes: usize,
    ) -> Result<crate::Metadata, Error> {
        let Backend::V4(reader) = &mut self.backend;
        let Some(range) = reader.file.sequence_defaults_range() else {
            return Ok(metadata);
        };
        let size = usize::try_from(range.end - range.start).map_err(|_| Error::TooLarge)?;
        if size > max_default_bytes || size as u64 > reader.limits.max_bytes {
            return Err(Error::TooLarge);
        }
        let mut bytes = buffer(size)?;
        reader.read_verified_at(range.start, &mut bytes)?;
        crate::frames::defaults::resolve(
            &bytes,
            &mut metadata,
            info,
            &reader.file.header().info,
            max_default_bytes,
        )?;
        Ok(metadata)
    }

    /// Compare one complete reconstructed raster with its declared pSUM.
    /// Returns whether this item had a supported checksum. The caller supplies
    /// the item's actual decoded image descriptor, with no crop or conversion.
    pub fn verify_indexed_pixels(
        &mut self,
        ordinal: usize,
        info: &ImageInfo,
        pixels: &[u8],
        stride: usize,
    ) -> Result<bool, Error> {
        let Some((expected, version)) = self.pixel_checksum_with_version(ordinal)? else {
            return Ok(false);
        };
        if crate::pixelsum::digest_with_version(
            version,
            expected.algorithm(),
            info,
            ordinal as u64,
            pixels,
            stride,
            None,
        )? != expected
        {
            return Err(crate::pixelsum::MISMATCH);
        }
        Ok(true)
    }

    /// Stored pSUM digest for a sequence ordinal. Later ordinals may need
    /// one positional read. Use this value with the reconstructed raster.
    /// `None` covers both absence and unsupported versions or algorithms.
    /// Consult [`Self::pixel_checksum_status`] to distinguish the cases.
    pub fn pixel_checksum_for(&mut self, ordinal: usize) -> Result<Option<crate::Digest>, Error> {
        Ok(self
            .pixel_checksum_with_version(ordinal)?
            .map(|(digest, _)| digest))
    }

    fn pixel_checksum_with_version(
        &mut self,
        ordinal: usize,
    ) -> Result<Option<(crate::Digest, crate::pixelsum::Version)>, Error> {
        let (primary, version, table, max_bytes, verify) = match &self.backend {
            Backend::V4(r) => {
                let (primary, version, table) = r.file.pixel_checksum();
                (
                    primary,
                    version,
                    table,
                    r.limits.max_bytes,
                    r.limits.verify_checksum,
                )
            }
        };
        if ordinal == 0 {
            return Ok(primary.zip(version));
        }
        let Some(table) = table else {
            return Ok(None);
        };
        let digest = table.expected(ordinal, max_bytes, |at, bytes| {
            if verify {
                return self.read_verified_at(at, bytes);
            }
            match &mut self.backend {
                Backend::V4(r) => r.file.source_mut().read_exact_at(at, bytes),
            }
        })?;
        Ok(digest.map(|d| (d, table.version)))
    }
    /// Whether a V2/V3 unit hint or V4 front/tail directory is available.
    /// V2/V3 record heads are globally reconciled at opening. V4 validates
    /// directory structure at opening and binds fetched records when used.
    pub fn has_unit_table(&self) -> bool {
        match &self.backend {
            Backend::V4(r) => r.file.has_index(),
        }
    }
    /// True when the file's DATA locator matched its chunks and was used.
    pub fn used_locator(&self) -> bool {
        match &self.backend {
            Backend::V4(_) => false,
        }
    }
    /// Reads made through the source so far.
    pub fn read_stats(&self) -> ReadStats {
        match &self.backend {
            Backend::V4(r) => r.file.source().stats,
        }
    }
    /// Restarts [`Self::read_stats`] from zero.
    pub fn reset_read_stats(&mut self) {
        match &mut self.backend {
            Backend::V4(r) => r.file.source_mut().stats = ReadStats::default(),
        }
    }
    /// Returns the source, for example to reuse a connection; the reader's
    /// parsed state is dropped.
    pub fn into_inner(self) -> R {
        match self.backend {
            Backend::V4(r) => r.file.into_inner().inner,
        }
    }
    /// Decodes `rect` of the primary image into `out` (rows of `stride`
    /// bytes, `rect.width()` pixels each, native-endian samples as
    /// [`crate::decode_into`] writes them).
    pub fn decode_region(
        &mut self,
        rect: Rect,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        match &mut self.backend {
            Backend::V4(r) => r.decode(rect, out, stride, 1, None),
        }
    }
    pub(crate) fn set_scoped_pixel_verification(&mut self, verify: bool) {
        match &mut self.backend {
            Backend::V4(reader) => reader.verify_scoped_pixels = verify,
        }
    }
    pub(crate) fn set_bitmap_checksum_verification(&mut self, verify: bool) {
        match &mut self.backend {
            Backend::V4(reader) => reader.verify_bitmap_checksum = verify,
        }
    }
    /// [`Self::decode_region`] on up to `threads` threads (units decode
    /// independently). Without `std` (or on WASM) it runs on one.
    pub fn decode_region_threads(
        &mut self,
        rect: Rect,
        out: &mut [u8],
        stride: usize,
        threads: usize,
    ) -> Result<(), Error> {
        match &mut self.backend {
            Backend::V4(r) => r.decode(rect, out, stride, threads, None),
        }
    }
    /// Decode a crop and verify its declared float guarantees before returning
    /// success. The destination may have been written if verification fails.
    /// Only the returned crop is verified. Query [`Self::header`] for its
    /// declarations, including whether any guarantees are present.
    pub fn decode_region_with_float_guarantees(
        &mut self,
        rect: Rect,
        out: &mut [u8],
        stride: usize,
        threads: usize,
    ) -> Result<(), Error> {
        self.decode_region_threads(rect, out, stride, threads)?;
        let header = self.header();
        let mut info = header.info.clone();
        info.width = rect.width();
        info.height = rect.height();
        header.verify_float_guarantees(crate::ImageRef::new(out, stride, &info))
    }

    /// [`Self::decode_region_threads`], observed: each decoded unit is
    /// reported to `pulse` as a child named like the codestream trace's
    /// units (`stripe 3 group 1`), and [`Error::Cancelled`] is returned when
    /// the pulse asks to stop. Stop is checked before the reads, after them,
    /// and before each unit; rows of units not yet decoded are left as they
    /// were.
    pub fn decode_region_observed(
        &mut self,
        rect: Rect,
        out: &mut [u8],
        stride: usize,
        threads: usize,
        pulse: &dyn how_far::Pulse,
    ) -> Result<(), Error> {
        match &mut self.backend {
            Backend::V4(r) => r.decode(rect, out, stride, threads, Some(pulse)),
        }
    }
    /// The file byte ranges [`Self::decode_region`] of `rect` would fetch,
    /// sorted and merged, without reading them: a caller that holds its
    /// bytes elsewhere (an HTTP range cache, a browser worker) fetches these
    /// and then decodes in one batch. The same size and budget checks apply.
    ///
    /// With a file checksum the ranges include the checksum pieces that are
    /// not yet verified, as the decode would fetch them; once a region
    /// decodes, later plans shrink accordingly. Without a unit table hint,
    /// planning reads record heads as decoding does (the units past those
    /// walked so far, and a DC-only unit's DC record head); those reads lie
    /// inside the returned ranges.
    /// V4 returns complete selected tile extents plus conservative uncached
    /// shared-model metadata dependencies and pending checksum pieces. This may
    /// include unused shared definitions; reconstruction resolves only selected
    /// group dependencies. It does not scan unrelated entropy during planning.
    pub fn region_ranges(&mut self, rect: Rect) -> Result<Vec<core::ops::Range<u64>>, Error> {
        match &mut self.backend {
            Backend::V4(r) => r.ranges(rect),
        }
    }
    /// Whole-primary decoded bitmap coverage. A partial crop remains Pending.
    pub fn pixel_checksum_status(&self) -> crate::pixelsum::PixelChecksumStatus {
        match &self.backend {
            Backend::V4(r) => r.file.pixel_status(),
        }
    }
}

/// A buffered window of the file.
#[derive(Default)]
struct Window {
    at: u64,
    buf: Vec<u8>,
}

impl Window {
    fn holds(&self, a: u64, b: u64) -> bool {
        a >= self.at && b <= self.at + self.buf.len() as u64
    }
    /// Makes `[a, b)` available, reading a new window of at least
    /// [`WINDOW`] bytes (one batch) when it is not.
    fn ensure<R: ReadAt>(
        &mut self,
        src: &mut R,
        stats: &mut ReadStats,
        file_len: u64,
        a: u64,
        b: u64,
    ) -> Result<(), Error> {
        if b > file_len || a > b {
            return Err(Error::Corrupt("truncated"));
        }
        if self.holds(a, b) {
            return Ok(());
        }
        let e = a + (b - a).max(WINDOW).min(file_len - a);
        self.buf = fetch(src, stats, &[(a, e)])?.pop().unwrap();
        self.at = a;
        Ok(())
    }
    fn slice(&self, a: u64, b: u64) -> &[u8] {
        &self.buf[(a - self.at) as usize..(b - self.at) as usize]
    }
}

/// A zeroed buffer of `n` bytes, or `TooLarge`.
fn buffer(n: usize) -> Result<Vec<u8>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::TooLarge)?;
    v.resize(n, 0);
    Ok(v)
}

/// Reads `ranges` (file offsets) in one batch.
fn fetch<R: ReadAt>(
    src: &mut R,
    stats: &mut ReadStats,
    ranges: &[(u64, u64)],
) -> Result<Vec<Vec<u8>>, Error> {
    let mut bufs = Vec::new();
    bufs.try_reserve_exact(ranges.len())
        .map_err(|_| Error::TooLarge)?;
    let mut total = 0u64;
    for &(a, b) in ranges {
        let n = usize::try_from(b - a).map_err(|_| Error::TooLarge)?;
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Error::TooLarge)?;
        v.resize(n, 0);
        bufs.push(v);
        total += n as u64;
    }
    let mut reqs: Vec<(u64, &mut [u8])> = ranges
        .iter()
        .zip(bufs.iter_mut())
        .map(|(r, b)| (r.0, &mut b[..]))
        .collect();
    src.read_many_at(&mut reqs)?;
    stats.reads += ranges.len() as u64;
    stats.bytes += total;
    stats.batches += 1;
    Ok(bufs)
}

/// Decodes `rect` of the primary image of the file `data` into `out` (rows
/// of `stride` bytes); see [`RegionReader`].
pub fn decode_region(
    data: &[u8],
    rect: Rect,
    out: &mut [u8],
    stride: usize,
) -> Result<ImageInfo, crate::At<Error>> {
    decode_region_raw(data, rect, out, stride).map_err(|error| error.traced())
}

pub(crate) fn decode_region_raw(
    data: &[u8],
    rect: Rect,
    out: &mut [u8],
    stride: usize,
) -> Result<ImageInfo, Error> {
    let mut r = RegionReader::open(crate::planes::SliceReader::new(data))?;
    r.decode_region(rect, out, stride)?;
    Ok(r.header().info.clone())
}

/// [`decode_region`] on up to `threads` threads.
pub fn decode_region_threads(
    data: &[u8],
    rect: Rect,
    out: &mut [u8],
    stride: usize,
    threads: usize,
) -> Result<ImageInfo, crate::At<Error>> {
    decode_region_threads_raw(data, rect, out, stride, threads).map_err(|error| error.traced())
}

pub(crate) fn decode_region_threads_raw(
    data: &[u8],
    rect: Rect,
    out: &mut [u8],
    stride: usize,
    threads: usize,
) -> Result<ImageInfo, Error> {
    let mut r = RegionReader::open(crate::planes::SliceReader::new(data))?;
    r.decode_region_threads(rect, out, stride, threads)?;
    Ok(r.header().info.clone())
}
