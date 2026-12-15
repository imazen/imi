#![forbid(unsafe_code)]
//! Dataset reads over caller-supplied positional sources.
use imij::planes::ReadAt;
use imij::{Channels, ImageInfo, Limits, SampleType};
use imij_set::{Entry, Reader};
use std::collections::HashMap;
use std::io::{self, Write};

whereat::define_at_crate_info!();

#[cfg(feature = "native")]
mod cache;
#[cfg(feature = "native")]
mod native;
#[cfg(feature = "python")]
mod python;

#[cfg(feature = "native")]
pub use cache::DiskCache;
#[cfg(feature = "native")]
pub use native::{BatchReader, NativeSource};

pub type Result<T> = std::result::Result<T, whereat::At<io::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Sample {
    Still(u64),
    Item { key: u64, ordinal: u64 },
}

impl Sample {
    fn key(self) -> u64 {
        match self {
            Self::Still(key) | Self::Item { key, .. } => key,
        }
    }
}

pub struct Dataset<S> {
    reader: Reader<S>,
    max_encoded: usize,
    limits: Limits,
    #[cfg(feature = "native")]
    cache: Option<DiskCache>,
}

fn invalid(message: &'static str) -> whereat::At<io::Error> {
    whereat::at!(io::Error::new(io::ErrorKind::InvalidInput, message))
}

fn traced(error: impl std::error::Error + Send + Sync + 'static) -> whereat::At<io::Error> {
    whereat::at!(io::Error::other(error))
}

#[cfg(feature = "native")]
fn check_stop(pulse: &dyn how_far::Pulse) -> Result<()> {
    pulse.check().map_err(|reason| {
        whereat::at!(io::Error::new(
            io::ErrorKind::Interrupted,
            reason.to_string()
        ))
    })
}

fn packed_len(info: &ImageInfo) -> Result<usize> {
    if info.width() == 0 || info.height() == 0 {
        return Err(invalid("empty image dimensions"));
    }
    info.checked_buffer_len()
        .ok_or_else(|| invalid("packed image extent exceeds address space"))
}

impl<S: ReadAt> Dataset<S> {
    pub fn open(source: S, max_encoded: usize, limits: Limits) -> Result<Self> {
        Ok(Self {
            reader: Reader::open(source).map_err(traced)?,
            max_encoded,
            limits,
            #[cfg(feature = "native")]
            cache: None,
        })
    }

    /// Allow verified public entries from this reader to use a disk cache.
    #[cfg(feature = "native")]
    pub fn with_disk_cache(mut self, cache: DiskCache) -> Self {
        self.cache = Some(cache);
        self
    }

    fn entry(&mut self, key: u64) -> Result<Entry> {
        self.reader
            .get(key)
            .map_err(traced)?
            .ok_or_else(|| whereat::at!(io::Error::new(io::ErrorKind::NotFound, "archive key")))
    }

    fn encoded(&mut self, entry: &Entry) -> Result<Vec<u8>> {
        if entry.len() > self.max_encoded as u64 {
            return Err(invalid("encoded image exceeds the dataset limit"));
        }
        #[cfg(feature = "native")]
        let writable_cache = if let Some(cache) = &self.cache
            && entry.access_policy().is_none()
        {
            // Admit access through the archive before consulting the shared disk cache.
            self.reader.entry_source(entry).map_err(traced)?;
            match cache.get(entry, &how_far::NoPulse) {
                Ok(Some(data)) => return Ok(data),
                Ok(None) => Some(cache),
                Err(_) => None,
            }
        } else {
            None
        };
        let data = self
            .reader
            .read_entry_bounded(entry, self.max_encoded)
            .map_err(traced)?;
        #[cfg(feature = "native")]
        if let Some(cache) = writable_cache {
            // The archive has already verified these bytes. Scoring can
            // continue if the optional cache filesystem is unavailable.
            let _ = cache.put(entry, &data, cache::LockWait::Scoring, &how_far::NoPulse);
        }
        Ok(data)
    }

    /// Stream and verify a complete entry. Publish the sink only after success.
    pub fn copy_entry(
        &mut self,
        key: u64,
        sink: &mut dyn Write,
        pulse: &dyn how_far::Pulse,
    ) -> Result<()> {
        let entry = self.entry(key)?;
        #[cfg(feature = "native")]
        if let Some(cache) = &self.cache
            && entry.len() <= self.max_encoded as u64
            && entry.access_policy().is_none()
        {
            self.reader.entry_source(&entry).map_err(traced)?;
            check_stop(pulse)?;
            let cached = match cache.get(&entry, pulse) {
                Ok(data) => data,
                Err(error) if error.error().kind() == io::ErrorKind::Interrupted => {
                    return Err(error);
                }
                Err(_) => None,
            };
            check_stop(pulse)?;
            if let Some(data) = cached {
                for chunk in data.chunks(64 * 1024) {
                    check_stop(pulse)?;
                    sink.write_all(chunk).map_err(traced)?;
                }
                return check_stop(pulse);
            }
        }
        self.reader
            .copy_to_with_pulse(&entry, sink, pulse)
            .map_err(traced)
    }

    /// Populate the disk cache for explicit whole entries. An independent
    /// reader can run this while the foreground reader handles sparse items.
    #[cfg(feature = "native")]
    pub fn prefetch_entries(&mut self, keys: &[u64], pulse: &dyn how_far::Pulse) -> Result<usize> {
        let cache = self
            .cache
            .clone()
            .ok_or_else(|| invalid("prefetch requires a disk cache"))?;
        let mut ready = 0;
        for batch in keys.chunks(256) {
            let entries = self.reader.get_many(batch).map_err(traced)?;
            for entry in entries {
                check_stop(pulse)?;
                let entry = entry.ok_or_else(|| {
                    whereat::at!(io::Error::new(io::ErrorKind::NotFound, "archive key"))
                })?;
                self.reader.entry_source(&entry).map_err(traced)?;
                if !cache.admits(&entry) {
                    continue;
                }
                let stored = if cache.contains(&entry, pulse)? {
                    true
                } else if entry.len() <= self.max_encoded as u64 {
                    let data = self
                        .reader
                        .read_entry_bounded(&entry, self.max_encoded)
                        .map_err(traced)?;
                    check_stop(pulse)?;
                    cache.put(&entry, &data, cache::LockWait::Explicit, pulse)?
                } else {
                    cache.fill(&entry, pulse, |sink| {
                        self.reader
                            .copy_to_with_pulse(&entry, sink, pulse)
                            .map_err(traced)
                    })?
                };
                if stored {
                    ready += 1;
                }
            }
        }
        Ok(ready)
    }

    /// Reconstruct the selected native sample with its declared image info.
    pub fn decode(&mut self, sample: Sample) -> Result<(ImageInfo, Vec<u8>)> {
        let entry = self.entry(sample.key())?;
        let limits = self.limits;
        match sample {
            Sample::Still(_) => {
                let data = self.encoded(&entry)?;
                imij::decode_with_limits(&data, &limits).map_err(traced)
            }
            Sample::Item { ordinal, .. } => self.item(&entry, ordinal, &limits),
        }
    }

    fn item(
        &mut self,
        entry: &Entry,
        ordinal: u64,
        limits: &Limits,
    ) -> Result<(ImageInfo, Vec<u8>)> {
        self.reader
            .decode_indexed_item_verified(entry, ordinal, 32, self.max_encoded, limits, 1)
            .map_err(traced)
    }

    /// Write homogeneous packed RGB8 storage codes in input order.
    /// Reuse verified output slots for repeated samples in this batch.
    /// A failed batch can leave some output slots written.
    pub fn read_rgb8_into(
        &mut self,
        samples: &[Sample],
        width: u32,
        height: u32,
        out: &mut [u8],
    ) -> Result<()> {
        let info = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
        self.read_packed(samples, &info, out, false)
    }

    /// Write native-endian samples matching the expected image descriptor.
    /// Storage codes, color and precision declarations are matched exactly.
    /// A failed batch can leave some output slots written.
    pub fn read_packed_into(
        &mut self,
        samples: &[Sample],
        expected: &ImageInfo,
        out: &mut [u8],
    ) -> Result<()> {
        self.read_packed(samples, expected, out, true)
    }

    fn read_packed(
        &mut self,
        samples: &[Sample],
        expected: &ImageInfo,
        out: &mut [u8],
        match_descriptor: bool,
    ) -> Result<()> {
        let (width, height) = (expected.width(), expected.height());
        let size = packed_len(expected)?;
        let stride = expected.row_bytes();
        if size as u64 > self.limits.max_bytes
            || u64::from(width) * u64::from(height) > self.limits.max_pixels
            || size.checked_mul(samples.len()) != Some(out.len())
        {
            return Err(invalid("batch output extent or image limits"));
        }
        let mut limits = self.limits;
        limits.max_pixels = u64::from(width) * u64::from(height);
        let check = |info: &ImageInfo| {
            if info.width() == width
                && info.height() == height
                && info.channels() == expected.channels()
                && info.sample() == expected.sample()
                && (!match_descriptor || info == expected)
            {
                Ok(())
            } else {
                Err(invalid(
                    "sample does not match the requested image descriptor",
                ))
            }
        };
        let mut decoded = HashMap::new();
        if samples.len() > 1 {
            decoded.try_reserve(samples.len()).map_err(traced)?;
        }
        for (index, &sample) in samples.iter().enumerate() {
            let start = index * size;
            if let Some(&earlier) = decoded.get(&sample) {
                out.copy_within(earlier..earlier + size, start);
                continue;
            }
            let slot = &mut out[start..start + size];
            let entry = self.entry(sample.key())?;
            match sample {
                Sample::Still(_) => {
                    let data = self.encoded(&entry)?;
                    check(&imij::header(&data).map_err(traced)?.info)?;
                    imij::decode_into_threads_with_limits(&data, slot, stride, 1, &limits)
                        .map_err(traced)?;
                }
                Sample::Item { ordinal, .. } => {
                    let (info, pixels) = self.item(&entry, ordinal, &limits)?;
                    check(&info)?;
                    slot.copy_from_slice(&pixels);
                }
            }
            if samples.len() > 1 {
                decoded.insert(sample, start);
            }
        }
        Ok(())
    }
}
