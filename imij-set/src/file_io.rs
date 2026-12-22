//! File-backed positional I/O for [`crate::Reader`].

use crate::SetResult;
use imij::planes::ReadAt;
use std::fs::File;
use std::io;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

/// Default tail read for [`crate::Reader::open_file`] (1 MiB: typical NFS `rsize`).
pub(crate) const DEFAULT_FILE_TAIL_BYTES: u64 = 1024 * 1024;
/// Default concurrent `pread` fan-out for [`FileSource::open`].
const DEFAULT_FILE_CONCURRENCY: usize = 8;

struct FileInner {
    file: File,
    len: u64,
    concurrency: NonZeroUsize,
    #[cfg(not(unix))]
    cursor: std::sync::Mutex<()>,
}

impl FileInner {
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_exact_at(&self.file, out, offset)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let _guard = self
                .cursor
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (&self.file).seek(SeekFrom::Start(offset))?;
            (&self.file).read_exact(out)
        }
    }
}

/// Cloneable, single-FD positional file source for [`crate::Reader`].
///
/// Uses lock-free `pread` on Unix, caches the file length at open to avoid
/// per-operation `stat`/`seek` round trips on NFS, and fans out multi-range
/// [`ReadAt::read_many_at`] batches across scoped threads.
#[derive(Clone)]
pub struct FileSource {
    inner: Arc<FileInner>,
}

impl FileSource {
    /// Open an immutable archive file with cached length and 8-way concurrent
    /// multi-range reads.
    pub fn open(path: impl AsRef<Path>) -> SetResult<Self> {
        crate::trace_io(|| {
            let file = File::open(path)?;
            let len = file.metadata()?.len();
            Ok(Self {
                inner: Arc::new(FileInner {
                    file,
                    len,
                    concurrency: NonZeroUsize::new(DEFAULT_FILE_CONCURRENCY).unwrap(),
                    #[cfg(not(unix))]
                    cursor: std::sync::Mutex::new(()),
                }),
            })
        })
    }

    /// Set the maximum concurrent threads used by [`ReadAt::read_many_at`].
    pub fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.concurrency = concurrency;
        } else if let Ok(file) = self.inner.file.try_clone() {
            self.inner = Arc::new(FileInner {
                file,
                len: self.inner.len,
                concurrency,
                #[cfg(not(unix))]
                cursor: std::sync::Mutex::new(()),
            });
        }
        self
    }
}

impl ReadAt for FileSource {
    fn len(&mut self) -> Result<u64, imij::Error> {
        Ok(self.inner.len)
    }

    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        self.inner
            .read_at(offset, out)
            .map_err(|_| imij::Error::Read)
    }

    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), imij::Error> {
        #[cfg(unix)]
        let parallel = self.inner.concurrency.get() > 1 && reqs.len() > 1;
        #[cfg(not(unix))]
        let parallel = false;

        if !parallel {
            for (offset, out) in reqs.iter_mut() {
                self.inner
                    .read_at(*offset, out)
                    .map_err(|_| imij::Error::Read)?;
            }
            return Ok(());
        }

        let workers = reqs.len().min(self.inner.concurrency.get());
        let chunk = reqs.len().div_ceil(workers);
        let inner = &self.inner;
        std::thread::scope(|scope| {
            let handles: Vec<_> = reqs
                .chunks_mut(chunk)
                .map(|slice| {
                    scope.spawn(move || -> io::Result<()> {
                        for (offset, out) in slice.iter_mut() {
                            inner.read_at(*offset, out)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            let mut failed = false;
            for handle in handles {
                failed |= !matches!(handle.join(), Ok(Ok(())));
            }
            if failed {
                Err(imij::Error::Read)
            } else {
                Ok(())
            }
        })
    }
}
