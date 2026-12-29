//! Ordinary decoding selects one grammar from the declared version.

use super::{LossyFile, LossyWork, NumericFile, NumericWork, TileLayout, TileLimits};
use crate::decode_resources::DecodeSession;
use crate::parse::limits::Admission;
use crate::planes::Rect;
use crate::{Error, Header, ImageInfo, Metadata};
use alloc::vec::Vec;
#[cfg(feature = "std")]
use how_far::ProgressExt;
use how_far::Pulse;

// These are fixed-size admitted views, matching the ordinary decoder's
// Prepared enum. Keep them on the stack rather than boxing a wire driver.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ImageFile<'a, 's, C> {
    Numeric(NumericFile<'a, 's, C>),
    Lossy(LossyFile<'a, 's, C>),
}
pub(crate) enum GroupWork<'a> {
    Numeric(NumericWork<'a>),
    Lossy(LossyWork<'a>),
}
#[allow(clippy::large_enum_variant)]
pub(crate) enum ImageEvent<'a> {
    Group(GroupWork<'a>),
    Tile(super::TilePixelCheck<'a>),
}
#[derive(Clone, Copy)]
pub(crate) struct Crop {
    pub rect: Rect,
    pub columns: u64,
    pub s0: u64,
    pub g0: u64,
    pub gn: u64,
}
impl Crop {
    fn ordinal(self, id: u64) -> Result<usize, Error> {
        let s = (id / self.columns)
            .checked_sub(self.s0)
            .ok_or(Error::Corrupt("V4 crop stripe"))?;
        let g = (id % self.columns)
            .checked_sub(self.g0)
            .filter(|&g| g < self.gn)
            .ok_or(Error::Corrupt("V4 crop column"))?;
        usize::try_from(
            s.checked_mul(self.gn)
                .and_then(|n| n.checked_add(g))
                .ok_or(Error::TooLarge)?,
        )
        .map_err(|_| Error::TooLarge)
    }
}
fn copy_group(
    rect: Rect,
    pixels: &[u8],
    row: usize,
    output: &mut [u8],
    stride: usize,
    bpp: usize,
    crop: Option<Crop>,
) -> Result<(), Error> {
    let target = crop.map_or(rect, |c| c.rect);
    let x0 = rect.x().max(target.x());
    let y0 = rect.y().max(target.y());
    let x1 = (rect.x() + rect.width()).min(target.x() + target.width());
    let y1 = (rect.y() + rect.height()).min(target.y() + target.height());
    if x0 >= x1 || y0 >= y1 {
        return Err(Error::Corrupt("V4 crop nonintersecting work"));
    }
    let width = (x1 - x0) as usize * bpp;
    for y in y0..y1 {
        let src = (y - rect.y()) as usize * row + (x0 - rect.x()) as usize * bpp;
        let dst = if crop.is_some() {
            (y - target.y()) as usize * stride + (x0 - target.x()) as usize * bpp
        } else {
            y as usize * stride + x0 as usize * bpp
        };
        output
            .get_mut(dst..dst + width)
            .ok_or(Error::InvalidInput("V4 output stride/extent"))?
            .copy_from_slice(&pixels[src..src + width]);
    }
    Ok(())
}

/// Reusable per-worker scratch shared across V4 lossless and lossy units.
#[derive(Default)]
pub(crate) struct DecodeScratch {
    pub(crate) numeric: crate::v1::NumericScratch,
    pub(crate) lossy: crate::lossy::v4::LossyAcScratch,
}

impl DecodeScratch {
    pub(crate) fn release_charge(&mut self) {
        self.numeric.release_charge();
        self.lossy.release_charge();
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.lossy
            .value()
            .retained_bytes()
            .saturating_add(self.numeric.value().retained_bytes())
    }
}

impl GroupWork<'_> {
    pub(crate) fn id(&self) -> u64 {
        match self {
            Self::Numeric(work) => work.entry.entry.id,
            Self::Lossy(work) => work.id(),
        }
    }
    pub(crate) fn rect(&self) -> Result<Rect, Error> {
        match self {
            Self::Numeric(work) => work.rect(),
            Self::Lossy(work) => work.rect(),
        }
    }
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn encoded_bytes(&self) -> usize {
        match self {
            Self::Numeric(work) => usize::try_from(work.entry.entry.record_len).unwrap_or(0),
            Self::Lossy(work) => work.encoded_bytes(),
        }
    }
    pub(crate) fn decode<C: Fn() -> bool + Sync>(
        &self,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        scratch: &mut DecodeScratch,
    ) -> Result<(), Error> {
        match self {
            Self::Numeric(work) => {
                work.decode_into_with_scratch(output, stride, session, &mut scratch.numeric)
            }
            Self::Lossy(work) => work.decode_into_with_decode_scratch(
                output,
                stride,
                session,
                &mut scratch.lossy,
                &mut scratch.numeric,
            ),
        }
        .map(|_| ())
    }
    /// Output already holds the reference rectangle. Retain only a local
    /// lossy group copy while reconstruction overwrites it.
    pub(crate) fn decode_reference<C: Fn() -> bool + Sync>(
        &self,
        info: &ImageInfo,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        scratch: &mut DecodeScratch,
    ) -> Result<(), Error> {
        match self {
            Self::Numeric(work) => work
                .decode_reference_with_scratch(output, stride, session, &mut scratch.numeric)
                .map(|_| ()),
            Self::Lossy(work) => {
                let rect = work.rect()?;
                let mut local = info.clone();
                local.width = rect.width();
                local.height = rect.height();
                let row = local.row_bytes();
                let length = row
                    .checked_mul(local.height as usize)
                    .ok_or(Error::TooLarge)?;
                let _memory = session.v4_working(length as u128)?;
                let mut reference = Vec::new();
                reference
                    .try_reserve_exact(length)
                    .map_err(|_| Error::TooLarge)?;
                for y in 0..local.height as usize {
                    let at = y.checked_mul(stride).ok_or(Error::TooLarge)?;
                    reference.extend_from_slice(
                        output
                            .get(at..at.checked_add(row).ok_or(Error::TooLarge)?)
                            .ok_or(Error::InvalidInput("V4 reference output extent"))?,
                    );
                }
                work.decode_with_reference_with_decode_scratch(
                    output,
                    stride,
                    Some(crate::ImageRef::packed(&reference, &local)),
                    session,
                    &mut scratch.lossy,
                    &mut scratch.numeric,
                )
                .map(|_| ())
            }
        }
    }
}
impl<'a, 's, C: Fn() -> bool + Sync> ImageFile<'a, 's, C> {
    fn open(data: &'a [u8], session: &'s DecodeSession<C>) -> Result<Self, Error> {
        let file = super::file::parse_file(data, session)?;
        Self::from_parsed(file, data.len(), session, None)
    }
    pub(crate) fn from_parsed(
        file: crate::container::File<'a>,
        length: usize,
        session: &'s DecodeSession<C>,
        inherited: Option<&ImageInfo>,
    ) -> Result<Self, Error> {
        if file.header.planar.is_some() {
            return Err(Error::Unsupported("planar image requires decode_planar"));
        }
        session.v4_output(&file.header.info)?;
        let limits = TileLimits {
            max_object_bytes: u64::MAX,
            max_tile_bytes: u64::MAX,
        };
        Ok(match file.header.coding {
            crate::Coding::Lossless => {
                Self::Numeric(NumericFile::from_parsed(file, length, limits, session)?)
            }
            crate::Coding::Lossy => Self::Lossy(LossyFile::from_inherited(
                file, length, limits, session, inherited,
            )?),
        })
    }
    fn header(&self) -> &Header {
        match self {
            Self::Numeric(file) => file.header(),
            Self::Lossy(file) => file.header(),
        }
    }
    pub(crate) fn pixelsum(&self) -> crate::pixelsum::Table<'a> {
        match self {
            Self::Numeric(file) => file.pixelsum(),
            Self::Lossy(file) => file.pixelsum(),
        }
    }
    pub(crate) fn can_decode_rgba8_direct(&self, session: &DecodeSession<C>) -> bool {
        let info = &self.header().info;
        if info.channels != crate::Channels::Rgb
            || info.sample != crate::SampleType::U8
            || info.has_custom_precision()
            || !matches!(self, Self::Lossy(_))
            || matches!(self.pixelsum(), crate::pixelsum::Table::Known(..))
        {
            return false;
        }
        if let Self::Lossy(lf) = self
            && lf.check_config().is_some()
            && (session.v4_pixel_checks(crate::v4::CheckScope::GroupPixels)
                || session.v4_pixel_checks(crate::v4::CheckScope::TilePixels))
        {
            return false;
        }
        true
    }
    fn layout(&self) -> TileLayout {
        match self {
            Self::Numeric(file) => file.layout(),
            Self::Lossy(file) => file.layout(),
        }
    }
    fn group_rect(&self, id: u64) -> Result<Rect, Error> {
        match self {
            Self::Numeric(file) => file.group_rect(id),
            Self::Lossy(file) => file.group_rect(id),
        }
    }
    pub(crate) fn visit(
        self,
        mut callback: impl FnMut(ImageEvent<'a>) -> Result<(), Error>,
    ) -> Result<(Header, Metadata), Error> {
        match self {
            Self::Numeric(file) => file.visit_checked(&mut callback),
            Self::Lossy(file) => file.visit_checked(&mut callback),
        }
    }
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn visit_parallel(
        self,
        mut callback: impl FnMut(ImageEvent<'a>) -> Result<(), Error>,
    ) -> Result<(Header, Metadata), Error> {
        match self {
            Self::Numeric(file) => file.visit_checked_parallel(&mut callback),
            Self::Lossy(file) => file.visit_checked_parallel(&mut callback),
        }
    }
}

fn observing(pulse: Option<&dyn Pulse>) -> bool {
    #[cfg(feature = "std")]
    {
        pulse.is_some_and(|pulse| pulse.live().is_some())
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = pulse;
        false
    }
}

pub(crate) fn into<C: Fn() -> bool + Sync>(
    data: &[u8],
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
) -> Result<(Header, Metadata), Error> {
    observed(data, output, stride, session, None)
}

pub(crate) fn observed<C: Fn() -> bool + Sync>(
    data: &[u8],
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    pulse: Option<&dyn Pulse>,
) -> Result<(Header, Metadata), Error> {
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    {
        let requested = session.effective_threads();
        if requested > 1 {
            let workers = if session.auto_threads() {
                // Only engage automatic multi-threading on images large enough
                // to amortize wakeup overhead and when the session has ample
                // working-memory and work-unit headroom (tight-budget sessions
                // and tiny images run on serial `plan::Rows` so budget admission
                // fails before touching output bytes).
                if let Ok(hdr) = super::header(data, session.v4_header_limit()) {
                    let pixels =
                        u64::from(hdr.info.width).saturating_mul(u64::from(hdr.info.height));
                    let min_work = pixels
                        .saturating_mul(hdr.info.bytes_per_pixel() as u64)
                        .saturating_mul(4);
                    if pixels >= 65_536 && session.v4_available_work() >= min_work {
                        let avail = session.v4_available_working();
                        requested.min((avail / (4 << 20)) as usize)
                    } else {
                        1
                    }
                } else {
                    1
                }
            } else {
                requested
            };
            if workers > 1 {
                return run(data, output, stride, session, pulse, workers);
            }
        }
    }
    let (mut rows, mut checksum, _) =
        super::plan::Rows::new(alloc::borrow::Cow::Borrowed(data), session)?;
    let info = rows.info().clone();
    let extent = info
        .checked_stride_len(stride)
        .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
    if output.len() < extent {
        return Err(Error::InvalidInput("V4 output stride/extent"));
    }
    let (progress, _progress_memory) = rows.progress(pulse)?;
    let cancel = session.v4_cancel();
    let check = || {
        if cancel.is_some_and(|cancel| cancel()) {
            return Err(Error::Cancelled);
        }
        if let Some(pulse) = pulse {
            pulse.check().map_err(|_| Error::Cancelled)?;
        }
        Ok(())
    };
    let mut scratch_guard = session.v4_scratch_guard();
    core::mem::swap(&mut *scratch_guard, rows.scratch_mut());
    let result = (|| {
        for y in 0..info.height as usize {
            let row = &mut output[y * stride..][..info.row_bytes()];
            if !rows.next_row_observed(row, &check, progress.as_ref())? {
                return Err(Error::Corrupt("V4 primary image too short"));
            }
            if let Some(sum) = &mut checksum {
                sum.row_checked(row, &check)?;
            }
        }
        check()?;
        Ok(rows.description())
    })();
    core::mem::swap(&mut *scratch_guard, rows.scratch_mut());
    drop(scratch_guard);
    session.v4_restore(rows.resume())?;
    result
}

/// Decode an already-opened plane tile into the caller buffer.
#[inline(never)]
pub(crate) fn decode_file_into<C: Fn() -> bool + Sync>(
    file: ImageFile<'_, '_, C>,
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    workers: usize,
) -> Result<ImageInfo, Error> {
    run_file(file, output, stride, session, None, workers).map(|(header, _)| header.info)
}

/// Decode an already-opened V4 U8 RGB lossy plane tile directly into opaque
/// RGBA8 (`stride >= width * 4`). Caller must have verified
/// [`ImageFile::can_decode_rgba8_direct`].
#[inline(never)]
pub(crate) fn decode_file_rgba8_into<C: Fn() -> bool + Sync>(
    file: ImageFile<'_, '_, C>,
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
) -> Result<ImageInfo, Error> {
    let info = file.header().info.clone();
    let row = (info.width as usize)
        .checked_mul(4)
        .ok_or(Error::TooLarge)?;
    let extent = stride
        .checked_mul(info.height as usize - 1)
        .and_then(|v| v.checked_add(row))
        .ok_or(Error::TooLarge)?;
    if stride < row || output.len() < extent {
        return Err(Error::InvalidInput("V4 output stride/extent"));
    }
    let mut scratch = session.v4_scratch_guard();
    let (header, _) = file.visit(|event| match event {
        ImageEvent::Group(GroupWork::Lossy(work)) => {
            let rect = work.rect()?;
            let at = (rect.y() as usize)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(rect.x() as usize * 4))
                .ok_or(Error::TooLarge)?;
            let s = &mut *scratch;
            work.decode_rgba8_into_with_decode_scratch(
                &mut output[at..],
                stride,
                session,
                &mut s.lossy,
                &mut s.numeric,
            )?;
            Ok(())
        }
        ImageEvent::Group(GroupWork::Numeric(_)) => Err(Error::Corrupt("V4 numeric in lossy file")),
        ImageEvent::Tile(_) => Ok(()),
    })?;
    Ok(header.info)
}

pub(crate) fn run<C: Fn() -> bool + Sync>(
    data: &[u8],
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    pulse: Option<&dyn Pulse>,
    requested: usize,
) -> Result<(Header, Metadata), Error> {
    let _models = session.v4_model_scope();
    let file = ImageFile::open(data, session)?;
    run_file(file, output, stride, session, pulse, requested)
}

pub(crate) fn run_file<C: Fn() -> bool + Sync>(
    file: ImageFile<'_, '_, C>,
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    pulse: Option<&dyn Pulse>,
    requested: usize,
) -> Result<(Header, Metadata), Error> {
    run_file_mode(file, output, stride, session, pulse, requested, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_file_mode<C: Fn() -> bool + Sync>(
    file: ImageFile<'_, '_, C>,
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    pulse: Option<&dyn Pulse>,
    requested: usize,
    inter: bool,
) -> Result<(Header, Metadata), Error> {
    let info = file.header().info.clone();
    let (columns, rows) = file.layout().group_grid();
    let count =
        usize::try_from(u64::from(columns) * u64::from(rows)).map_err(|_| Error::TooLarge)?;
    let workers = if requested <= 1 || count <= 1 {
        1
    } else {
        crate::par::worker_count(requested.min(available_workers()), count)
    };
    let extent = info
        .checked_stride_len(stride)
        .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
    if output.len() < extent {
        return Err(Error::InvalidInput("V4 output stride/extent"));
    }
    let sum = file.pixelsum();
    if matches!(sum, crate::pixelsum::Table::Known(..)) {
        session.admission().pixel_checksum(&info)?;
    }
    let mut progress_memory = None;
    let progress = if observing(pulse) {
        let pulse = pulse.unwrap();
        progress_memory = Some(session.v4_working(count as u128 * 1024)?);
        let mut shapes = Vec::new();
        shapes
            .try_reserve_exact(count)
            .map_err(|_| Error::TooLarge)?;
        for id in 0..count {
            let rect = file.group_rect(id as u64)?;
            shapes.push(crate::progress::UnitShape {
                stripe: id / columns as usize,
                group: id % columns as usize,
                groups: columns as usize,
                y: rect.y() as usize,
                rows: rect.height() as usize,
                x: rect.x() as usize,
                cols: rect.width() as usize,
            });
        }
        crate::progress::UnitProgress::plan(pulse, shapes.into_iter(), workers)
    } else {
        None
    };
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    let result = if workers > 1 {
        let base_window = group_window(workers, count);
        let wide_window = workers.saturating_mul(64).min(count);
        let window = if wide_window > base_window
            && session.v4_available_working() >= (wide_window as u64).saturating_mul(4096)
        {
            wide_window
        } else {
            base_window
        };
        let pending_memory =
            session.v4_working(window as u128 * core::mem::size_of::<GroupWork<'_>>() as u128)?;
        let mut pending = Vec::new();
        pending
            .try_reserve_exact(window)
            .map_err(|_| Error::TooLarge)?;
        let result = file.visit_parallel(|event| {
            let work = match event {
                ImageEvent::Group(work) => work,
                ImageEvent::Tile(tile) => {
                    flush_mode(
                        &mut pending,
                        output,
                        stride,
                        &info,
                        session,
                        progress.as_ref(),
                        None,
                        workers,
                        inter,
                    )?;
                    tile.verify(&info, output, stride, session)?;
                    return Ok(());
                }
            };
            pending.push(work);
            if pending.len() == window {
                flush_mode(
                    &mut pending,
                    output,
                    stride,
                    &info,
                    session,
                    progress.as_ref(),
                    None,
                    workers,
                    inter,
                )?;
            }
            Ok(())
        })?;
        flush_mode(
            &mut pending,
            output,
            stride,
            &info,
            session,
            progress.as_ref(),
            None,
            workers,
            inter,
        )?;
        drop(pending_memory);
        result
    } else {
        let mut scratch = session.v4_scratch_guard();
        file.visit(|event| {
            let work = match event {
                ImageEvent::Group(work) => work,
                ImageEvent::Tile(tile) => {
                    tile.verify(&info, output, stride, session)?;
                    return Ok(());
                }
            };
            decode_one_mode(
                work,
                output,
                stride,
                &info,
                session,
                progress.as_ref(),
                None,
                &mut scratch,
                inter,
            )
        })?
    };
    #[cfg(any(
        not(feature = "std"),
        all(target_family = "wasm", not(feature = "rayon"))
    ))]
    let result = {
        let mut scratch = session.v4_scratch_guard();
        file.visit(|event| {
            let work = match event {
                ImageEvent::Group(work) => work,
                ImageEvent::Tile(tile) => {
                    tile.verify(&info, output, stride, session)?;
                    return Ok(());
                }
            };
            decode_one_mode(
                work,
                output,
                stride,
                &info,
                session,
                progress.as_ref(),
                None,
                &mut scratch,
                inter,
            )
        })?
    };
    sum.verify_checked_with_provider_threads(
        0,
        &info,
        output,
        stride,
        workers,
        session.hash_provider(),
        || session.adapter_work(64 * 1024),
    )?;
    if let Some(pulse) = pulse {
        pulse.check().map_err(|_| Error::Cancelled)?;
    }
    drop(progress_memory);
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_one<C: Fn() -> bool + Sync>(
    work: GroupWork<'_>,
    output: &mut [u8],
    stride: usize,
    info: &ImageInfo,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    scratch: &mut DecodeScratch,
) -> Result<(), Error> {
    decode_one_mode(
        work, output, stride, info, session, progress, crop, scratch, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_one_mode<C: Fn() -> bool + Sync>(
    work: GroupWork<'_>,
    output: &mut [u8],
    stride: usize,
    info: &ImageInfo,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    scratch: &mut DecodeScratch,
    inter: bool,
) -> Result<(), Error> {
    let rect = work.rect()?;
    let id = crop.map_or_else(
        || usize::try_from(work.id()).map_err(|_| Error::TooLarge),
        |crop| crop.ordinal(work.id()),
    )?;
    let decoded = (|| {
        if let Some(progress) = progress {
            progress.begin(id)?;
        }
        if crop.is_some() {
            let row = rect.width() as usize * info.bytes_per_pixel();
            let len = row
                .checked_mul(rect.height() as usize)
                .ok_or(Error::TooLarge)?;
            let _memory = session.v4_working(len as u128)?;
            let mut pixels = Vec::new();
            pixels.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
            pixels.resize(len, 0);
            work.decode(&mut pixels, row, session, scratch)?;
            copy_group(
                rect,
                &pixels,
                row,
                output,
                stride,
                info.bytes_per_pixel(),
                crop,
            )
        } else {
            let at = (rect.y() as usize)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(rect.x() as usize * info.bytes_per_pixel()))
                .ok_or(Error::TooLarge)?;
            if inter {
                work.decode_reference(info, &mut output[at..], stride, session, scratch)
            } else {
                work.decode(&mut output[at..], stride, session, scratch)
            }
        }
    })();
    if let Some(progress) = progress {
        progress.end(id, &decoded);
    }
    decoded
}

/// Default worker count for parallel encode and decode when not opted out.
#[cfg_attr(
    not(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon"))),
    allow(dead_code)
)]
pub(crate) const DEFAULT_THREADS: usize = 8;

/// Default worker count: up to [`DEFAULT_THREADS`], capped by the active Rayon
/// pool (when called inside one) or available host parallelism, or `1` on
/// targets without threading.
pub(crate) fn default_threads() -> usize {
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    {
        #[cfg(feature = "rayon")]
        let avail = if rayon::current_thread_index().is_some() {
            rayon::current_num_threads()
        } else {
            available_workers()
        };
        #[cfg(not(feature = "rayon"))]
        let avail = available_workers();
        DEFAULT_THREADS.min(avail).max(1)
    }
    #[cfg(not(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon"))))]
    {
        1
    }
}

pub(crate) fn available_workers() -> usize {
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
    }
    #[cfg(all(feature = "std", feature = "rayon", target_family = "wasm"))]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(any(
        all(feature = "std", not(target_family = "wasm")),
        all(feature = "std", feature = "rayon", target_family = "wasm")
    )))]
    {
        1
    }
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
pub(crate) fn group_window(workers: usize, groups: usize) -> usize {
    workers.saturating_mul(4).min(groups)
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
#[allow(clippy::too_many_arguments)]
fn flush_bands<C: Fn() -> bool + Sync>(
    pending: &mut Vec<GroupWork<'_>>,
    mut output: &mut [u8],
    stride: usize,
    info: &ImageInfo,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    workers: usize,
    inter: bool,
) -> Result<bool, Error> {
    let target = crop.map_or(Rect::new(0, 0, info.width, info.height), |c| c.rect);
    let bottom = target.y() + target.height();
    let right = target.x() + target.width();

    // Fast path 1: monotonic full-width horizontal stripes (1 group per band).
    let mut full_width = true;
    let mut next_y = target.y();
    for work in pending.iter() {
        let rect = work.rect()?;
        if rect.x() != target.x()
            || rect.width() != target.width()
            || rect.height() == 0
            || rect.y() < next_y
            || rect.y() + rect.height() > bottom
        {
            full_width = false;
            break;
        }
        next_y = rect.y() + rect.height();
    }

    #[repr(align(64))]
    struct AlignedRange {
        head: core::sync::atomic::AtomicUsize,
        tail: core::sync::atomic::AtomicUsize,
        end: usize,
    }
    #[repr(align(64))]
    struct AlignedSlot<T>(std::sync::Mutex<Option<T>>);

    fn partition_weighted(weights: &[u64], active: usize) -> Vec<AlignedRange> {
        let count = weights.len();
        let mut ranges = Vec::with_capacity(active);
        let total: u64 = weights.iter().copied().sum();
        let mut pos = 0usize;
        let mut cum = 0u64;
        for w in 0..active {
            let start = pos;
            let end = if w + 1 == active {
                count
            } else {
                let target = total.saturating_mul((w + 1) as u64) / active as u64;
                let max_end = count - (active - 1 - w);
                let mut e = start + 1;
                cum += weights[start];
                while e < max_end && cum + (weights[e] >> 1) < target {
                    cum += weights[e];
                    e += 1;
                }
                e
            };
            ranges.push(AlignedRange {
                head: core::sync::atomic::AtomicUsize::new(start),
                tail: core::sync::atomic::AtomicUsize::new(end),
                end,
            });
            pos = end;
        }
        ranges
    }

    #[allow(clippy::too_many_arguments)]
    fn run_band_ranges<
        C: Fn() -> bool + Sync,
        B: Send,
        F: Fn(
                usize,
                B,
                &DecodeSession<&(dyn Fn() -> bool + Sync)>,
                &mut DecodeScratch,
            ) -> Result<(), (usize, Error)>
            + Sync,
    >(
        active: usize,
        weights: &[u64],
        band_slots: &[AlignedSlot<B>],
        scratch_slots: &[AlignedSlot<&mut DecodeScratch>],
        failure: &std::sync::Mutex<Option<(usize, Error)>>,
        policy: crate::decode_resources::DecodePolicy,
        cancel: Option<&C>,
        budget: &alloc::sync::Arc<crate::decode_resources::V4WorkBudget>,
        hash_provider: Option<alloc::sync::Arc<dyn crate::HashProvider>>,
        run: F,
    ) {
        let ranges = partition_weighted(weights, active);
        let worker_id = core::sync::atomic::AtomicUsize::new(0);
        let claimed = core::sync::atomic::AtomicU64::new(0);
        crate::par::scoped_reuse(active, true, || {
            let wid = worker_id.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let home = if active <= 64 {
                #[cfg(feature = "rayon")]
                let pref = rayon::current_thread_index().unwrap_or(wid) % active;
                #[cfg(not(feature = "rayon"))]
                let pref = wid % active;
                let prev = claimed.fetch_or(1u64 << pref, core::sync::atomic::Ordering::Relaxed);
                if (prev & (1u64 << pref)) == 0 {
                    pref
                } else {
                    let mut chosen = wid % active;
                    let mut cur = prev | (1u64 << pref);
                    let valid_mask = if active == 64 {
                        u64::MAX
                    } else {
                        (1u64 << active) - 1
                    };
                    loop {
                        let free = (!cur) & valid_mask;
                        if free == 0 {
                            break;
                        }
                        let bit = free.trailing_zeros() as usize;
                        let bit_mask = 1u64 << bit;
                        match claimed.compare_exchange_weak(
                            cur,
                            cur | bit_mask,
                            core::sync::atomic::Ordering::Relaxed,
                            core::sync::atomic::Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                chosen = bit;
                                break;
                            }
                            Err(actual) => cur = actual,
                        }
                    }
                    chosen
                }
            } else {
                wid % active
            };
            let mut local_fallback;
            let scratch: &mut DecodeScratch = if let Some(slot) = scratch_slots.get(home)
                && let Some(s) = slot
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            {
                s
            } else {
                local_fallback = DecodeScratch::default();
                &mut local_fallback
            };
            let check = move || cancel.is_some_and(|c| c());
            let check_ref: &(dyn Fn() -> bool + Sync) = &check;
            let worker = DecodeSession::v4_worker(policy, check_ref, budget)
                .with_optional_hash_provider(hash_provider.clone());
            let mut run_index = |index: usize| -> bool {
                let Some(band) = band_slots[index]
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                else {
                    return false;
                };
                if let Err((err_idx, error)) = run(index, band, &worker, scratch) {
                    let mut first = failure
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if first.as_ref().is_none_or(|(earlier, _)| err_idx < *earlier) {
                        *first = Some((err_idx, error));
                    }
                }
                true
            };
            let end = ranges[home].end;
            loop {
                let index = ranges[home]
                    .head
                    .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if index >= end || !run_index(index) {
                    break;
                }
            }
            loop {
                let mut best_v = None;
                let mut best_rem = 0usize;
                for step in 1..active {
                    let v = (home + step) % active;
                    let r = &ranges[v];
                    let rem = r
                        .tail
                        .load(core::sync::atomic::Ordering::Relaxed)
                        .saturating_sub(r.head.load(core::sync::atomic::Ordering::Relaxed));
                    if rem > best_rem {
                        best_rem = rem;
                        best_v = Some(v);
                    }
                }
                let Some(v) = best_v else {
                    break;
                };
                let r = &ranges[v];
                let prev = r.tail.load(core::sync::atomic::Ordering::Relaxed);
                if prev <= r.head.load(core::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
                if r.tail
                    .compare_exchange_weak(
                        prev,
                        prev - 1,
                        core::sync::atomic::Ordering::Relaxed,
                        core::sync::atomic::Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    run_index(prev - 1);
                }
            }
        });
    }

    if full_width {
        let count = pending.len();
        let active = workers.min(count).max(1);
        let (policy, reserved) = session.v4_worker_policy(count as u128 * 512, active)?;
        let memory = session.v4_working(u128::from(reserved))?;
        // Keep `GroupWork` owned on the parent thread so workers borrow `&works[index]`
        // instead of dropping `Arc<LossySetup>` / `Arc<AcModel>` across CCDs per stripe.
        let mut works = Vec::new();
        works
            .try_reserve_exact(count)
            .map_err(|_| Error::TooLarge)?;
        let mut weights = Vec::with_capacity(count);
        let mut band_slots = Vec::new();
        band_slots
            .try_reserve_exact(count)
            .map_err(|_| Error::TooLarge)?;
        let mut offset = 0;
        let row = target.width() as usize * info.bytes_per_pixel();
        for work in pending.drain(..) {
            let rect = work.rect()?;
            let px_base = ((u64::from(rect.width()) * u64::from(rect.height())) >> 4).max(1);
            weights.push(px_base.saturating_add(work.encoded_bytes() as u64));
            let start = (rect.y() - target.y()) as usize * stride;
            let len = (rect.height() as usize - 1) * stride + row;
            let rest = output
                .get_mut(start - offset..)
                .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
            let (band, tail) = rest
                .split_at_mut_checked(len)
                .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
            works.push(work);
            band_slots.push(AlignedSlot(std::sync::Mutex::new(Some(band))));
            output = tail;
            offset = start + len;
        }

        let cancel = session.v4_cancel();
        let budget = DecodeSession::<C>::v4_work_budget(policy);
        let hash_provider = session.shared_hash_provider();
        let failure = std::sync::Mutex::new(None::<(usize, Error)>);
        let mut scratch_guard = session.v4_worker_scratches(active);
        let scratch_slots: Vec<_> = scratch_guard
            .as_mut_slice()
            .iter_mut()
            .map(|s| AlignedSlot(std::sync::Mutex::new(Some(s))))
            .collect();
        run_band_ranges(
            active,
            &weights,
            &band_slots,
            &scratch_slots,
            &failure,
            policy,
            cancel,
            &budget,
            hash_provider,
            |index, band, worker, scratch| {
                let work = &works[index];
                let result = if inter {
                    work.decode_reference(info, band, stride, worker, scratch)
                } else {
                    decode_group(work, band, stride, worker, progress, crop, scratch)
                };
                result.map_err(|error| (index, error))
            },
        );
        drop(scratch_slots);
        drop(scratch_guard);
        drop(band_slots);
        drop(works);
        session.v4_charge_workers(&budget)?;
        drop(memory);
        return failure
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map_or(Ok(true), |(_, error)| Err(error));
    }

    // Fast path 2: uncropped column-group images grouped into disjoint vertical
    // row-bands. Each band owns a disjoint `&mut [u8]` slice so workers decode
    // every column group directly into `output` with zero temp buffer, zero
    // output Mutex, and zero memcpy.
    if crop.is_some() {
        return Ok(false);
    }
    let bpp = info.bytes_per_pixel();
    // Validate and collect row-band spans `(band_y, band_h, group_count)`.
    let mut spans: Vec<(u32, u32, usize)> = Vec::new();
    let mut cur_y = 0u32;
    let mut cur_h = 0u32;
    let mut cur_x_end = 0u32;
    let mut cur_n = 0usize;
    let mut prev_bottom = target.y();
    for work in pending.iter() {
        let rect = work.rect()?;
        if rect.width() == 0
            || rect.height() == 0
            || rect.x() < target.x()
            || rect.x() + rect.width() > right
            || rect.y() < target.y()
            || rect.y() + rect.height() > bottom
        {
            return Ok(false);
        }
        if cur_n > 0 && rect.y() == cur_y && rect.height() == cur_h {
            if rect.x() < cur_x_end {
                return Ok(false);
            }
            cur_x_end = rect.x() + rect.width();
            cur_n += 1;
        } else {
            if cur_n > 0 {
                spans.push((cur_y, cur_h, cur_n));
                prev_bottom = cur_y + cur_h;
            }
            if rect.y() < prev_bottom {
                return Ok(false);
            }
            cur_y = rect.y();
            cur_h = rect.height();
            cur_x_end = rect.x() + rect.width();
            cur_n = 1;
        }
    }
    if cur_n > 0 {
        spans.push((cur_y, cur_h, cur_n));
    }
    // Only use row-band parallelism when there are enough vertical bands to
    // keep workers busy (avoid serializing wide 1-stripe panoramic images).
    if spans.len() < workers {
        return Ok(false);
    }

    let count = pending.len();
    let active = workers.min(spans.len()).max(1);
    let (policy, reserved) = session.v4_worker_policy(count as u128 * 512, active)?;
    let memory = session.v4_working(u128::from(reserved))?;
    let mut band_items = Vec::new();
    band_items
        .try_reserve_exact(spans.len())
        .map_err(|_| Error::TooLarge)?;
    let mut band_slots = Vec::new();
    band_slots
        .try_reserve_exact(spans.len())
        .map_err(|_| Error::TooLarge)?;
    let mut weights = Vec::with_capacity(spans.len());
    let mut offset = 0usize;
    let row = target.width() as usize * bpp;
    let mut drain = pending.drain(..).enumerate();
    for (by, bh, gn) in spans {
        let start = (by - target.y()) as usize * stride;
        let len = (bh as usize - 1) * stride + row;
        let rest = output
            .get_mut(start - offset..)
            .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
        let (band, tail) = rest
            .split_at_mut_checked(len)
            .ok_or(Error::InvalidInput("V4 output stride/extent"))?;
        let mut items = Vec::with_capacity(gn);
        let mut w = ((u64::from(target.width()) * u64::from(bh)) >> 4).max(1);
        for _ in 0..gn {
            let (idx, work) = drain.next().unwrap();
            let rect = work.rect()?;
            w = w.saturating_add(work.encoded_bytes() as u64);
            let x_off = (rect.x() - target.x()) as usize * bpp;
            items.push((idx, x_off, work));
        }
        weights.push(w);
        band_items.push(items);
        band_slots.push(AlignedSlot(std::sync::Mutex::new(Some(band))));
        output = tail;
        offset = start + len;
    }

    let cancel = session.v4_cancel();
    let hash_provider = session.shared_hash_provider();
    let budget = DecodeSession::<C>::v4_work_budget(policy);
    let failure = std::sync::Mutex::new(None::<(usize, Error)>);
    let mut scratch_guard = session.v4_worker_scratches(active);
    let scratch_slots: Vec<_> = scratch_guard
        .as_mut_slice()
        .iter_mut()
        .map(|s| AlignedSlot(std::sync::Mutex::new(Some(s))))
        .collect();
    run_band_ranges(
        active,
        &weights,
        &band_slots,
        &scratch_slots,
        &failure,
        policy,
        cancel,
        &budget,
        hash_provider,
        |band_idx, band, worker, scratch| {
            for (index, x_off, work) in &band_items[band_idx] {
                let result = if inter {
                    work.decode_reference(info, &mut band[*x_off..], stride, worker, scratch)
                } else {
                    decode_group(
                        work,
                        &mut band[*x_off..],
                        stride,
                        worker,
                        progress,
                        None,
                        scratch,
                    )
                };
                if let Err(error) = result {
                    return Err((*index, error));
                }
            }
            Ok(())
        },
    );
    drop(scratch_slots);
    drop(scratch_guard);
    drop(band_slots);
    drop(band_items);
    session.v4_charge_workers(&budget)?;
    drop(memory);
    failure
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .map_or(Ok(true), |(_, error)| Err(error))
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
fn decode_group<C: Fn() -> bool + Sync>(
    work: &GroupWork<'_>,
    output: &mut [u8],
    stride: usize,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    scratch: &mut DecodeScratch,
) -> Result<(), Error> {
    let id = crop.map_or_else(
        || usize::try_from(work.id()).map_err(|_| Error::TooLarge),
        |crop| crop.ordinal(work.id()),
    )?;
    if let Some(progress) = progress {
        progress.begin(id)?;
    }
    let result = work.decode(output, stride, session, scratch);
    if let Some(progress) = progress {
        progress.end(id, &result);
    }
    result
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush<C: Fn() -> bool + Sync>(
    pending: &mut Vec<GroupWork<'_>>,
    output: &mut [u8],
    stride: usize,
    info: &ImageInfo,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    workers: usize,
) -> Result<(), Error> {
    flush_mode(
        pending, output, stride, info, session, progress, crop, workers, false,
    )
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
fn resolve_lossy_dependencies<C: Fn() -> bool + Sync>(
    pending: &[GroupWork<'_>],
    session: &DecodeSession<C>,
    workers: usize,
) -> Result<(), Error> {
    let mut deps = Vec::new();
    for work in pending {
        if let GroupWork::Lossy(lossy) = work {
            lossy.collect_deferred(&mut deps);
        }
    }
    if deps.is_empty() {
        return Ok(());
    }
    let dep_workers = workers.min(deps.len());
    let (policy, reserved) = session.v4_worker_policy(deps.len() as u128 * 256, dep_workers)?;
    let memory = session.v4_working(u128::from(reserved))?;
    let cancel = session.v4_cancel();
    let hash_provider = session.shared_hash_provider();
    let budget = DecodeSession::<C>::v4_work_budget(policy);
    let failure = std::sync::Mutex::new(None::<(usize, Error)>);
    crate::par::scoped_work(
        dep_workers,
        true,
        deps,
        || {
            (
                DecodeSession::v4_worker(policy, || cancel.is_some_and(|c| c()), &budget)
                    .with_optional_hash_provider(hash_provider.clone()),
                crate::v1::NumericScratch::default(),
            )
        },
        |(worker, scratch), index, dep| {
            if let Err(error) = dep.pre_resolve(worker, scratch) {
                let mut first = failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if first.as_ref().is_none_or(|(earlier, _)| index < *earlier) {
                    *first = Some((index, error));
                }
            }
        },
    );
    session.v4_charge_workers(&budget)?;
    drop(memory);
    failure
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .map_or(Ok(()), |(_, error)| Err(error))
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
#[allow(clippy::too_many_arguments)]
fn flush_mode<C: Fn() -> bool + Sync>(
    pending: &mut Vec<GroupWork<'_>>,
    output: &mut [u8],
    stride: usize,
    info: &ImageInfo,
    session: &DecodeSession<C>,
    progress: Option<&crate::progress::UnitProgress<'_>>,
    crop: Option<Crop>,
    workers: usize,
    inter: bool,
) -> Result<(), Error> {
    if pending.is_empty() {
        return Ok(());
    }
    let workers = workers.min(pending.len());
    if flush_bands(
        pending, output, stride, info, session, progress, crop, workers, inter,
    )? {
        return Ok(());
    }
    resolve_lossy_dependencies(pending, session, workers)?;
    if inter {
        let mut scratch = session.v4_scratch_guard();
        for work in pending.drain(..) {
            decode_one_mode(
                work,
                output,
                stride,
                info,
                session,
                progress,
                crop,
                &mut scratch,
                true,
            )?;
        }
        return Ok(());
    }
    let bpp = info.bytes_per_pixel();
    let scratch = pending.iter().try_fold(0usize, |largest, work| {
        let rect = work.rect()?;
        let bytes = (rect.width() as usize)
            .checked_mul(rect.height() as usize)
            .and_then(|pixels| pixels.checked_mul(bpp))
            .ok_or(Error::TooLarge)?;
        Ok(largest.max(bytes))
    })?;
    let bytes = pending.len() as u128 * 512 + scratch as u128 * workers as u128;
    let (policy, reserved) = session.v4_worker_policy(bytes, workers)?;
    let _memory = session.v4_working(u128::from(reserved))?;
    let cancel = session.v4_cancel();
    let hash_provider = session.shared_hash_provider();
    let budget = DecodeSession::<C>::v4_work_budget(policy);
    let queue = std::sync::Mutex::new(pending.drain(..).enumerate());
    let output = std::sync::Mutex::new(output);
    let failure = std::sync::Mutex::new(None::<(usize, Error)>);
    let run = || {
        let worker = DecodeSession::v4_worker(policy, || cancel.is_some_and(|c| c()), &budget)
            .with_optional_hash_provider(hash_provider.clone());
        // Both the crop buffer and decode scratch belong to this batch.
        let mut pixels = Vec::new();
        let mut decode_scratch = DecodeScratch::default();
        loop {
            let Some((index, work)) = queue.lock().unwrap().next() else {
                break;
            };
            let result = (|| {
                let rect = work.rect()?;
                let row = rect.width() as usize * bpp;
                let len = row * rect.height() as usize;
                if pixels.is_empty() {
                    pixels = bytemuck::allocation::try_zeroed_vec(scratch)
                        .map_err(|_| Error::TooLarge)?;
                }
                let group = &mut pixels[..len];
                decode_group(
                    &work,
                    group,
                    row,
                    &worker,
                    progress,
                    crop,
                    &mut decode_scratch,
                )?;
                copy_group(
                    rect,
                    group,
                    row,
                    &mut output.lock().unwrap(),
                    stride,
                    bpp,
                    crop,
                )
            })();
            if let Err(error) = result {
                let mut first = failure.lock().unwrap();
                if first.as_ref().is_none_or(|(earlier, _)| index < *earlier) {
                    *first = Some((index, error));
                }
            }
        }
    };
    if workers == 1 {
        run();
    } else {
        crate::par::scoped_reuse(workers, true, run);
    }
    session.v4_charge_workers(&budget)?;
    failure
        .into_inner()
        .unwrap()
        .map_or(Ok(()), |(_, error)| Err(error))
}

#[cfg(feature = "std")]
pub(crate) fn threaded(
    data: &[u8],
    output: &mut [u8],
    stride: usize,
    threads: usize,
    limits: &crate::Limits,
    pulse: Option<&dyn Pulse>,
) -> Result<ImageInfo, Error> {
    let session = DecodeSession::with_cancel(
        crate::decode_resources::DecodePolicy::default().with_output_limits(*limits),
        || pulse.is_some_and(|p| p.check().is_err()),
    );
    session.admit_input(data)?;
    let _input = session.v4_precharged()?;
    run(data, output, stride, &session, pulse, threads).map(|(header, _)| header.info)
}

pub(crate) fn allocating<C: Fn() -> bool + Sync>(
    data: &[u8],
    session: &DecodeSession<C>,
) -> Result<(ImageInfo, Vec<u8>), Error> {
    allocating_with_metadata(data, session).map(|(info, pixels, _)| (info, pixels))
}

pub(crate) fn allocating_with_metadata<C: Fn() -> bool + Sync>(
    data: &[u8],
    session: &DecodeSession<C>,
) -> Result<(ImageInfo, Vec<u8>, Metadata), Error> {
    let header = super::header(data, session.v4_header_limit())?;
    session.v4_output(&header.info)?;
    let size = header.info.checked_buffer_len().ok_or(Error::TooLarge)?;
    let row = header.info.row_bytes();
    let mut output = bytemuck::allocation::try_zeroed_vec(size).map_err(|_| Error::TooLarge)?;
    let (header, metadata) = into(data, &mut output, row, session)?;
    Ok((header.info, output, metadata))
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::decode_resources::DecodePolicy;
    use crate::{Channels, ImageRef, ImiEncoderConfig, SampleType};
    use alloc::vec;
    fn fixture(lossy: bool, checksum: bool) -> (Vec<u8>, Vec<u8>, ImageInfo) {
        let info = ImageInfo::new(41, 31, Channels::Rgba, SampleType::U8);
        let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 73 + i / 7 * 41) as u8)
            .collect();
        let config = if lossy {
            ImiEncoderConfig::lossy(71.0)
        } else {
            ImiEncoderConfig::lossless()
        }
        .with_checksum(checksum);
        let file = config
            .encode_samples_raw(ImageRef::packed(&pixels, &info), &Metadata::default())
            .unwrap();
        let expected = crate::v1::decode(&file).unwrap().1;
        (file, expected, info)
    }
    #[test]
    fn ordinary_v4_decode_probe_metadata_and_cumulative_input_agree() {
        for lossy in [false, true] {
            for checksum in [false, true] {
                let (file, expected, info) = fixture(lossy, checksum);
                assert_eq!(
                    crate::v1::header(&file).unwrap().version,
                    crate::parse::header::HEADER_VERSION
                );
                assert_eq!(crate::v1::decode(&file).unwrap().1, expected);
                let mut session = DecodeSession::new(
                    DecodePolicy::default().with_max_input_bytes(2 * file.len() as u64),
                );
                assert_eq!(session.decode_raw(&file).unwrap().1, expected);
                assert_eq!(session.usage().input_bytes, file.len() as u64);
                let stride = info.row_bytes() + 13;
                let mut output = vec![0x9C; stride * info.height as usize];
                session.decode_into_raw(&file, &mut output, stride).unwrap();
                assert_eq!(session.usage().input_bytes, 2 * file.len() as u64);
                for y in 0..info.height as usize {
                    assert_eq!(
                        &output[y * stride..][..info.row_bytes()],
                        &expected[y * info.row_bytes()..][..info.row_bytes()]
                    );
                    assert!(
                        output[y * stride + info.row_bytes()..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0x9C)
                    );
                }
                assert!(matches!(session.decode_raw(&file), Err(Error::TooLarge)));
                let mut probe = DecodeSession::new(DecodePolicy::default());
                let inspection = probe.inspect(&file, |_| Ok(true)).unwrap();
                assert_eq!(inspection.info, info);
                assert_eq!(probe.usage().input_bytes, file.len() as u64);
                let cancelled =
                    DecodeSession::with_cancel(DecodePolicy::default(), || true).decode(&file);
                assert!(matches!(
                    cancelled.map_err(|err| err.decompose().0),
                    Err(Error::Cancelled)
                ));
            }
        }
    }
    #[cfg(feature = "std")]
    #[test]
    fn parallel_groups_share_the_work_limit() {
        let parent = DecodeSession::new(
            crate::decode_resources::DecodePolicy::default().with_max_work_units(17),
        );
        parent.adapter_work(2).unwrap();
        let (policy, _) = parent.v4_worker_policy(0, 2).unwrap();
        let budget = DecodeSession::<fn() -> bool>::v4_work_budget(policy);
        let left = DecodeSession::v4_worker(policy, || false, &budget);
        let right = DecodeSession::v4_worker(policy, || false, &budget);

        left.v4_reserve_work(9).unwrap();
        left.adapter_work(9).unwrap();
        assert!(matches!(right.adapter_work(7), Err(Error::TooLarge)));
        right.adapter_work(6).unwrap();
        parent.v4_charge_workers(&budget).unwrap();
        assert_eq!(parent.usage().work_units, 17);
        assert!(matches!(parent.adapter_work(1), Err(Error::TooLarge)));
    }

    #[cfg(feature = "std")]
    #[test]
    fn ordinary_threaded_v4_batches_match_serial_pixels_and_padding() {
        for lossy in [false, true] {
            for checksum in [false, true] {
                let info = ImageInfo::new(67, 53, Channels::Rgba, SampleType::U8);
                let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
                    .map(|i| (i * 73 + i / 7 * 41) as u8)
                    .collect();
                let config = if lossy {
                    ImiEncoderConfig::lossy(71.0)
                        .with_lossy_tuning(crate::LossyTuning::default().with_stripe_block_rows(2))
                        .with_column_groups(Some(16))
                } else {
                    ImiEncoderConfig::lossless().with_row_groups(crate::RowGroups::new(
                        13,
                        9,
                        8 << 20,
                    ))
                }
                .with_checksum(checksum);
                let file = config
                    .encode_samples_raw(ImageRef::packed(&pixels, &info), &Metadata::default())
                    .unwrap();
                let expected = crate::v1::decode(&file).unwrap().1;
                let stride = info.row_bytes() + 19;
                for threads in [1, 2, 4, 8, usize::MAX] {
                    let mut output = vec![0xA7; stride * info.height as usize];
                    assert_eq!(
                        crate::v1::decode_into_threads_with_limits(
                            &file,
                            &mut output,
                            stride,
                            threads,
                            &crate::Limits::DEFAULT
                        )
                        .unwrap(),
                        info
                    );
                    for y in 0..info.height as usize {
                        assert_eq!(
                            &output[y * stride..][..info.row_bytes()],
                            &expected[y * info.row_bytes()..][..info.row_bytes()]
                        );
                        assert!(
                            output[y * stride + info.row_bytes()..(y + 1) * stride]
                                .iter()
                                .all(|&b| b == 0xA7)
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_full_width_bands_accept_an_unpadded_last_row() {
        let info = ImageInfo::new(67, 53, Channels::Rgb, SampleType::U8);
        let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 73 + i / 7 * 41) as u8)
            .collect();
        let file = ImiEncoderConfig::lossy(71.0)
            .with_lossy_tuning(crate::LossyTuning::default().with_stripe_block_rows(2))
            .with_column_groups(None)
            .encode_samples_raw(ImageRef::packed(&pixels, &info), &Metadata::default())
            .unwrap();
        let expected = crate::v1::decode(&file).unwrap().1;
        let stride = info.row_bytes() + 19;
        let mut output = vec![0xa7; info.checked_stride_len(stride).unwrap()];
        let session = DecodeSession::new(DecodePolicy::default());
        let decoded = ImageFile::open(&file, &session).unwrap();
        assert_eq!(decoded.layout().group_grid(), (1, 4));
        crate::v1::decode_into_threads(&file, &mut output, stride, 4).unwrap();
        for (row, expected) in output.chunks(stride).zip(expected.chunks(info.row_bytes())) {
            assert_eq!(&row[..info.row_bytes()], expected);
            assert!(row[info.row_bytes()..].iter().all(|&p| p == 0xa7));
        }
    }

    #[test]
    fn failed_v4_slice_keeps_its_input_charge_and_releases_precharged_scope() {
        let (file, _, _) = fixture(true, false);
        let mut broken = file.clone();
        let mut r = crate::ByteReader::new(&broken);
        crate::parse::header::read_header_v4(&mut r, 64 << 10).unwrap();
        let at = r.pos;
        broken[at] = b'Z';
        let mut session =
            DecodeSession::new(DecodePolicy::default().with_max_input_bytes(2 * file.len() as u64));
        assert!(session.decode_raw(&broken).is_err());
        assert_eq!(session.usage().input_bytes, file.len() as u64);
        session.decode_raw(&file).unwrap();
        assert_eq!(session.usage().input_bytes, 2 * file.len() as u64);
    }
    #[test]
    fn explicit_numeric_writer_finishes_and_verifies_outer_checksums() {
        let info = ImageInfo::new(41, 31, Channels::Rgba, SampleType::U16);
        let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 73) as u8)
            .collect();
        let config = ImiEncoderConfig::lossless()
            .with_row_groups(crate::RowGroups::new(9, 7, 8 << 20))
            .with_checksum(true);
        let spatial = crate::v4::SpatialConfig {
            tile_columns: 3,
            tile_rows: 2,
            order: crate::v4::TileOrder::Morton,
            integrity: crate::v4::ObjectIntegrity::ObjectsAndTiles,
            limits: TileLimits {
                max_object_bytes: 1 << 20,
                max_tile_bytes: 16 << 20,
            },
        };
        let file = crate::v4::encode_numeric(
            info.clone(),
            &pixels,
            info.row_bytes(),
            &Metadata::default(),
            &config,
            spatial,
        )
        .unwrap();
        assert_eq!(crate::v1::decode(&file).unwrap().1, pixels);
        let check = DecodeSession::new(DecodePolicy::default());
        let parsed = crate::v4::file::parse_file(&file, &check).unwrap();
        assert!(parsed.checksum.and_then(|sum| sum.pieces).is_some());
        let mut broken = file.clone();
        let last = broken.len() - 1;
        broken[last] ^= 1;
        assert!(crate::v1::decode(&broken).is_err());
    }
}
