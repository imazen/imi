use crate::{
    Channels, Dataset, DiskCache, ImageInfo, Limits, Result, Sample, SampleType, invalid,
    packed_len, traced,
};
use imij::planes::ReadAt;
use rayon::prelude::*;
use std::{
    fs::File,
    io::{self, Read},
    num::NonZeroUsize,
    path::Path,
    sync::Arc,
    time::Duration,
};

#[derive(Clone)]
pub struct NativeSource(Arc<Transport>);

enum Transport {
    File(Local),
    Http(Http),
}

const DEFAULT_FILE_CONCURRENCY: usize = 8;
const FILE_TAIL_BYTES: u64 = imij_set::DEFAULT_FILE_TAIL_BYTES;
const HTTP_TAIL_BYTES: u64 = 64 * 1024;

struct Local {
    file: File,
    len: u64,
    tail: Vec<u8>,
    pool: rayon::ThreadPool,
    #[cfg(not(unix))]
    cursor: std::sync::Mutex<()>,
}

impl Local {
    fn read_file(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_exact_at(&self.file, out, at)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let _cursor = self
                .cursor
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (&self.file).seek(SeekFrom::Start(at))?;
            (&self.file).read_exact(out)
        }
    }

    fn read(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let end = at
            .checked_add(out.len() as u64)
            .filter(|end| *end <= self.len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "read past EOF"))?;
        let tail_start = self.len - self.tail.len() as u64;
        if let Some(start) = at.checked_sub(tail_start)
            && end <= self.len
        {
            let start = start as usize;
            out.copy_from_slice(&self.tail[start..start + out.len()]);
            return Ok(());
        }
        self.read_file(at, out)
    }
}

struct Http {
    url: String,
    agent: ureq::Agent,
    etag: String,
    len: u64,
    tail: Vec<u8>,
    pool: rayon::ThreadPool,
}

fn bad_response() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "HTTP range or snapshot mismatch",
    )
}

impl NativeSource {
    /// Open a local or network-mounted (e.g. NFS) archive file with a shared
    /// 1 MiB tail buffer and default 8-way concurrent `read_many_at` fan-out.
    pub fn file(path: impl AsRef<Path>) -> Result<Self> {
        Self::file_with_concurrency(path, NonZeroUsize::new(DEFAULT_FILE_CONCURRENCY).unwrap())
    }

    /// Open a local or network-mounted archive file with explicit concurrent
    /// `read_many_at` I/O fan-out.
    pub fn file_with_concurrency(
        path: impl AsRef<Path>,
        concurrent_requests: NonZeroUsize,
    ) -> Result<Self> {
        let file = File::open(path).map_err(traced)?;
        let len = file.metadata().map_err(traced)?.len();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(concurrent_requests.get())
            .build()
            .map_err(traced)?;
        let mut local = Local {
            file,
            len,
            tail: Vec::new(),
            pool,
            #[cfg(not(unix))]
            cursor: std::sync::Mutex::new(()),
        };
        let tail_start = len.saturating_sub(FILE_TAIL_BYTES);
        let mut tail = vec![0; (len - tail_start) as usize];
        local.read_file(tail_start, &mut tail).map_err(traced)?;
        local.tail = tail;
        Ok(Self(Arc::new(Transport::File(local))))
    }

    pub(crate) fn preferred_tail_bytes(&self) -> u64 {
        match &*self.0 {
            Transport::File(_) => FILE_TAIL_BYTES,
            Transport::Http(_) => HTTP_TAIL_BYTES,
        }
    }

    /// Open a seekable immutable HTTP representation with a strong ETag.
    pub fn http(url: &str, concurrent_requests: NonZeroUsize) -> Result<Self> {
        Self::open_http(url, concurrent_requests, None)
    }

    /// Require the same strong ETag at open, including across separate processes.
    pub fn http_with_etag(
        url: &str,
        concurrent_requests: NonZeroUsize,
        expected_etag: &str,
    ) -> Result<Self> {
        Self::open_http(url, concurrent_requests, Some(expected_etag))
    }

    fn open_http(
        url: &str,
        concurrent_requests: NonZeroUsize,
        expected_etag: Option<&str>,
    ) -> Result<Self> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build()
            .into();
        let mut probe = agent
            .get(url)
            .header("Accept-Encoding", "identity")
            .header("Range", "bytes=0-0");
        if let Some(etag) = expected_etag {
            probe = probe.header("If-Match", etag);
        }
        let mut response = probe.call().map_err(traced)?;
        let etag = response
            .headers()
            .get("ETag")
            .and_then(|value| value.to_str().ok())
            .filter(|tag| tag.len() >= 2 && tag.starts_with('"') && tag.ends_with('"'))
            .ok_or_else(|| traced(bad_response()))?
            .to_owned();
        if expected_etag.is_some_and(|expected| expected != etag) {
            return Err(traced(bad_response()));
        }
        let len = check_range(&response, 0, 1).map_err(traced)?;
        read_body(&mut response, &mut [0]).map_err(traced)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(concurrent_requests.get())
            .build()
            .map_err(traced)?;
        let mut source = Http {
            url: url.into(),
            agent,
            etag,
            len,
            tail: Vec::new(),
            pool,
        };
        let start = len.saturating_sub(64 * 1024);
        let mut tail = vec![0; (len - start) as usize];
        source.read(start, &mut tail).map_err(traced)?;
        source.tail = tail;
        Ok(Self(Arc::new(Transport::Http(source))))
    }
}

fn check_range(response: &ureq::http::Response<ureq::Body>, at: u64, end: u64) -> io::Result<u64> {
    let headers = response.headers();
    if response.status() != 206
        || headers
            .get("Content-Encoding")
            .is_some_and(|enc| enc != "identity")
    {
        return Err(bad_response());
    }
    let (span, total) = headers
        .get("Content-Range")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once('/'))
        .ok_or_else(bad_response)?;
    let len: u64 = total.parse().map_err(|_| bad_response())?;
    if span != format!("bytes {at}-{}", end - 1) || end > len {
        return Err(bad_response());
    }
    Ok(len)
}

fn read_body(response: &mut ureq::http::Response<ureq::Body>, out: &mut [u8]) -> io::Result<()> {
    let mut body = response.body_mut().as_reader();
    body.read_exact(out)?;
    if body.read(&mut [0])? != 0 {
        return Err(bad_response());
    }
    Ok(())
}

impl Http {
    fn read(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        let end = at
            .checked_add(out.len() as u64)
            .filter(|end| *end <= self.len)
            .ok_or_else(bad_response)?;
        if out.is_empty() {
            return Ok(());
        }
        // Every worker opens the same snapshot and can reuse its archive tail.
        if let Some(start) = at.checked_sub(self.len - self.tail.len() as u64) {
            let start = start as usize;
            out.copy_from_slice(&self.tail[start..start + out.len()]);
            return Ok(());
        }
        let mut response = self
            .agent
            .get(&self.url)
            .header("Accept-Encoding", "identity")
            .header("If-Match", &self.etag)
            .header("Range", format!("bytes={at}-{}", end - 1))
            .call()
            .map_err(io::Error::other)?;
        if check_range(&response, at, end)? != self.len
            || response
                .headers()
                .get("ETag")
                .and_then(|value| value.to_str().ok())
                != Some(&self.etag)
        {
            return Err(bad_response());
        }
        read_body(&mut response, out)
    }
}

impl ReadAt for NativeSource {
    fn len(&mut self) -> std::result::Result<u64, imij::Error> {
        match &*self.0 {
            Transport::File(file) => Ok(file.len),
            Transport::Http(source) => Ok(source.len),
        }
    }

    fn read_exact_at(&mut self, at: u64, out: &mut [u8]) -> std::result::Result<(), imij::Error> {
        match &*self.0 {
            Transport::File(file) => file.read(at, out),
            Transport::Http(source) => source.pool.install(|| source.read(at, out)),
        }
        .map_err(|_| imij::Error::Read)
    }

    fn read_many_at(
        &mut self,
        reqs: &mut [(u64, &mut [u8])],
    ) -> std::result::Result<(), imij::Error> {
        if reqs.len() <= 1 {
            for (at, out) in reqs {
                self.read_exact_at(*at, out)?;
            }
            return Ok(());
        }
        match &*self.0 {
            Transport::Http(source) => source
                .pool
                .install(|| {
                    reqs.par_iter_mut()
                        .try_for_each(|(at, out)| source.read(*at, out))
                })
                .map_err(|_| imij::Error::Read),
            Transport::File(source) => {
                #[cfg(unix)]
                {
                    source
                        .pool
                        .install(|| {
                            reqs.par_iter_mut()
                                .try_for_each(|(at, out)| source.read(*at, out))
                        })
                        .map_err(|_| imij::Error::Read)
                }
                #[cfg(not(unix))]
                {
                    for (at, out) in reqs {
                        source.read(*at, out).map_err(|_| imij::Error::Read)?;
                    }
                    Ok(())
                }
            }
        }
    }
}

/// Persistent worker readers over one immutable source. Caller owns the output.
pub struct BatchReader {
    readers: Vec<Dataset<NativeSource>>,
    pool: rayon::ThreadPool,
}

impl BatchReader {
    pub fn open(
        source: NativeSource,
        workers: NonZeroUsize,
        max_encoded: usize,
        limits: Limits,
        cache: Option<DiskCache>,
    ) -> Result<Self> {
        let mut readers = Vec::new();
        readers.try_reserve_exact(workers.get()).map_err(traced)?;
        let tail_bytes = source.preferred_tail_bytes();
        let primary = Dataset::open_with_tail(source, tail_bytes, max_encoded, limits)?;
        let primary = match &cache {
            Some(cache) => primary.with_disk_cache(cache.clone()),
            None => primary,
        };
        for _ in 1..workers.get() {
            readers.push(primary.clone_shared());
        }
        readers.push(primary);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers.get())
            .build()
            .map_err(traced)?;
        Ok(Self { readers, pool })
    }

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

    /// Fill a packed batch with native-endian samples and exact descriptors.
    pub fn read_packed_into(
        &mut self,
        samples: &[Sample],
        expected: &ImageInfo,
        out: &mut [u8],
    ) -> Result<()> {
        self.read_packed(samples, expected, out, true)
    }

    pub(super) fn read_packed(
        &mut self,
        samples: &[Sample],
        expected: &ImageInfo,
        out: &mut [u8],
        match_descriptor: bool,
    ) -> Result<()> {
        let size = packed_len(expected)?;
        if size.checked_mul(samples.len()) != Some(out.len()) {
            return Err(invalid("batch output extent"));
        }
        if samples.is_empty() {
            return Ok(());
        }
        let chunk = samples.len().div_ceil(self.readers.len());
        self.pool.install(|| {
            self.readers
                .par_iter_mut()
                .zip(
                    samples
                        .par_chunks(chunk)
                        .zip(out.par_chunks_mut(chunk * size)),
                )
                .try_for_each(|(reader, (samples, out))| {
                    reader.read_packed(samples, expected, out, match_descriptor)
                })
        })
    }
}
