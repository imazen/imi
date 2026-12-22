#![forbid(unsafe_code)]
//! Dataset reads over caller-supplied positional sources.
use imij::planes::ReadAt;
use imij::{Channels, ImageInfo, Limits, SampleType};
use imij_set::{Entry, Reader};
use std::collections::{HashMap, HashSet};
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

    /// Open a dataset reading `tail_bytes` from the archive tail in one request.
    pub fn open_with_tail(
        source: S,
        tail_bytes: u64,
        max_encoded: usize,
        limits: Limits,
    ) -> Result<Self> {
        Ok(Self {
            reader: Reader::open_with_tail(source, tail_bytes).map_err(traced)?,
            max_encoded,
            limits,
            #[cfg(feature = "native")]
            cache: None,
        })
    }

    /// Create a sibling dataset reader sharing the immutable archive tail and
    /// validated index cache with zero extra I/O.
    pub fn clone_shared(&self) -> Self
    where
        S: Clone,
    {
        Self {
            reader: self.reader.clone_shared(),
            max_encoded: self.max_encoded,
            limits: self.limits,
            #[cfg(feature = "native")]
            cache: self.cache.clone(),
        }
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
        const PREFETCH_WAVE_BYTES: usize = 16 * 1024 * 1024;
        let cache = self
            .cache
            .clone()
            .ok_or_else(|| invalid("prefetch requires a disk cache"))?;
        let mut ready = 0;
        for batch in keys.chunks(256) {
            let entries = self.reader.get_many(batch).map_err(traced)?;
            let mut bounded_misses: Vec<Entry> = Vec::new();
            let mut bounded_bytes: usize = 0;
            let flush_bounded = |reader: &mut Reader<S>,
                                 misses: &mut Vec<Entry>,
                                 bytes: &mut usize,
                                 ready: &mut usize|
             -> Result<()> {
                if misses.is_empty() {
                    return Ok(());
                }
                let refs: Vec<&Entry> = misses.iter().collect();
                let blobs = reader
                    .read_entries_bounded_with_stop(&refs, *bytes, pulse)
                    .map_err(traced)?;
                check_stop(pulse)?;
                for (entry, data) in misses.iter().zip(blobs) {
                    check_stop(pulse)?;
                    if cache.put(entry, &data, cache::LockWait::Explicit, pulse)? {
                        *ready += 1;
                    }
                }
                misses.clear();
                *bytes = 0;
                Ok(())
            };
            for entry in entries {
                check_stop(pulse)?;
                let entry = entry.ok_or_else(|| {
                    whereat::at!(io::Error::new(io::ErrorKind::NotFound, "archive key"))
                })?;
                self.reader.entry_source(&entry).map_err(traced)?;
                if !cache.admits(&entry) {
                    continue;
                }
                if cache.contains(&entry, pulse)? {
                    ready += 1;
                } else if entry.len() <= self.max_encoded as u64 {
                    let elen = entry.len() as usize;
                    if !bounded_misses.is_empty()
                        && bounded_bytes.saturating_add(elen) > PREFETCH_WAVE_BYTES
                    {
                        flush_bounded(
                            &mut self.reader,
                            &mut bounded_misses,
                            &mut bounded_bytes,
                            &mut ready,
                        )?;
                    }
                    bounded_bytes = bounded_bytes.saturating_add(elen);
                    bounded_misses.push(entry);
                } else {
                    flush_bounded(
                        &mut self.reader,
                        &mut bounded_misses,
                        &mut bounded_bytes,
                        &mut ready,
                    )?;
                    let stored = cache.fill(&entry, pulse, |sink| {
                        self.reader
                            .copy_to_with_pulse(&entry, sink, pulse)
                            .map_err(traced)
                    })?;
                    if stored {
                        ready += 1;
                    }
                }
            }
            flush_bounded(
                &mut self.reader,
                &mut bounded_misses,
                &mut bounded_bytes,
                &mut ready,
            )?;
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
        // Batch-resolve all unique keys in the slice using `get_many` so NFS
        // and HTTP sources fetch index pages in one coalesced batch.
        let mut unique_keys: Vec<u64> = Vec::new();
        let mut seen_keys: HashSet<u64> = HashSet::new();
        let mut key_to_entry: HashMap<u64, Entry> = HashMap::new();
        for &sample in samples {
            let k = sample.key();
            if seen_keys.insert(k) {
                unique_keys.push(k);
            }
        }
        for chunk in unique_keys.chunks(4096) {
            let resolved = self.reader.get_many(chunk).map_err(traced)?;
            for (&k, entry) in chunk.iter().zip(resolved) {
                let entry = entry.ok_or_else(|| {
                    whereat::at!(io::Error::new(io::ErrorKind::NotFound, "archive key"))
                })?;
                key_to_entry.insert(k, entry);
            }
        }

        // Batch-fetch uncached Still blobs in bounded offset-coalesced waves.
        const STILL_WAVE_BYTES: usize = 32 * 1024 * 1024;
        let mut decoded = HashMap::new();
        if samples.len() > 1 {
            decoded.try_reserve(samples.len()).map_err(traced)?;
        }
        let mut still_indices: Vec<usize> = Vec::new();
        let mut still_entries: Vec<Entry> = Vec::new();
        let mut still_write_cache: Vec<bool> = Vec::new();
        let mut still_wave_bytes: usize = 0;

        let flush_stills = |reader: &mut Reader<S>,
                            #[cfg(feature = "native")] cache: &Option<DiskCache>,
                            indices: &mut Vec<usize>,
                            entries: &mut Vec<Entry>,
                            write_cache: &mut Vec<bool>,
                            wave_bytes: &mut usize,
                            out: &mut [u8]|
         -> Result<()> {
            if indices.is_empty() {
                return Ok(());
            }
            let refs: Vec<&Entry> = entries.iter().collect();
            let blobs = reader
                .read_entries_bounded(&refs, *wave_bytes)
                .map_err(traced)?;
            for (((&index, entry), data), &can_cache) in indices
                .iter()
                .zip(entries.iter())
                .zip(blobs.iter())
                .zip(write_cache.iter())
            {
                #[cfg(feature = "native")]
                if can_cache && let Some(cache) = cache {
                    let _ = cache.put(entry, data, cache::LockWait::Scoring, &how_far::NoPulse);
                }
                #[cfg(not(feature = "native"))]
                let _ = (entry, can_cache);
                let start = index * size;
                let slot = &mut out[start..start + size];
                check(&imij::header(data).map_err(traced)?.info)?;
                imij::decode_into_threads_with_limits(data, slot, stride, 1, &limits)
                    .map_err(traced)?;
            }
            indices.clear();
            entries.clear();
            write_cache.clear();
            *wave_bytes = 0;
            Ok(())
        };

        let mut duplicates: Vec<(usize, usize)> = Vec::new();
        for (index, &sample) in samples.iter().enumerate() {
            let start = index * size;
            if let Some(&earlier) = decoded.get(&sample) {
                duplicates.push((earlier, start));
                continue;
            }
            if samples.len() > 1 {
                decoded.insert(sample, start);
            }
            let entry = key_to_entry
                .get(&sample.key())
                .ok_or_else(|| {
                    whereat::at!(io::Error::new(io::ErrorKind::NotFound, "archive key"))
                })?
                .clone();
            match sample {
                Sample::Still(_) => {
                    if entry.len() > self.max_encoded as u64 {
                        return Err(invalid("encoded image exceeds the dataset limit"));
                    }
                    #[cfg(feature = "native")]
                    let mut can_cache = false;
                    #[cfg(not(feature = "native"))]
                    let can_cache = false;
                    #[cfg(feature = "native")]
                    if let Some(cache) = &self.cache
                        && entry.access_policy().is_none()
                    {
                        self.reader.entry_source(&entry).map_err(traced)?;
                        match cache.get(&entry, &how_far::NoPulse) {
                            Ok(Some(data)) => {
                                let slot = &mut out[start..start + size];
                                check(&imij::header(&data).map_err(traced)?.info)?;
                                imij::decode_into_threads_with_limits(
                                    &data, slot, stride, 1, &limits,
                                )
                                .map_err(traced)?;
                                continue;
                            }
                            Ok(None) => can_cache = true,
                            Err(_) => can_cache = false,
                        }
                    }
                    let elen = entry.len() as usize;
                    let wave_cap = STILL_WAVE_BYTES.max(self.max_encoded);
                    if !still_indices.is_empty() && still_wave_bytes.saturating_add(elen) > wave_cap
                    {
                        flush_stills(
                            &mut self.reader,
                            #[cfg(feature = "native")]
                            &self.cache,
                            &mut still_indices,
                            &mut still_entries,
                            &mut still_write_cache,
                            &mut still_wave_bytes,
                            out,
                        )?;
                    }
                    still_wave_bytes = still_wave_bytes.saturating_add(elen);
                    still_indices.push(index);
                    still_entries.push(entry);
                    still_write_cache.push(can_cache);
                }
                Sample::Item { ordinal, .. } => {
                    let (info, pixels) = self.item(&entry, ordinal, &limits)?;
                    check(&info)?;
                    out[start..start + size].copy_from_slice(&pixels);
                }
            }
        }
        flush_stills(
            &mut self.reader,
            #[cfg(feature = "native")]
            &self.cache,
            &mut still_indices,
            &mut still_entries,
            &mut still_write_cache,
            &mut still_wave_bytes,
            out,
        )?;
        for (earlier, start) in duplicates {
            out.copy_within(earlier..earlier + size, start);
        }
        Ok(())
    }
}
