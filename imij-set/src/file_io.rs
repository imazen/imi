//! File-backed positional I/O and atomic archive publication.
//!
//! Designed so local disks and network filesystems (such as NFSv4) get full
//! multi-MiB sequential writes, crash-safe atomic publication, single-FD
//! lock-free positional reads (`pread`), and concurrent multi-range fetches
//! without changing the archive wire format.

use crate::SetResult;
use imij::planes::ReadAt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default write buffer size (4 MiB: 4× a typical 1 MiB NFS `wsize`).
pub const DEFAULT_WRITE_BUFFER_BYTES: usize = 4 * 1024 * 1024;
/// Default tail read size for [`crate::Reader::open_file`] (1 MiB: matches typical NFS `rsize`).
pub const DEFAULT_FILE_TAIL_BYTES: u64 = 1024 * 1024;
/// Default concurrent `pread` fan-out for [`FileSource::open`].
const DEFAULT_FILE_CONCURRENCY: usize = 8;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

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
/// per-operation `stat`/`seek` metadata round trips on network filesystems,
/// and fans out multi-range [`ReadAt::read_many_at`] batches across scoped
/// threads when concurrency is greater than one.
#[derive(Clone)]
pub struct FileSource {
    inner: Arc<FileInner>,
}

impl FileSource {
    /// Open an immutable archive file with cached length and default
    /// concurrent multi-range reads (`8` threads).
    pub fn open(path: impl AsRef<Path>) -> SetResult<Self> {
        crate::trace_io(|| {
            let file = File::open(path)?;
            Self::from_file_io(file)
        })
    }

    /// Wrap an already-opened read-only [`File`].
    pub fn from_file(file: File) -> SetResult<Self> {
        crate::trace_io(|| Self::from_file_io(file))
    }

    fn from_file_io(file: File) -> io::Result<Self> {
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
    }

    /// Set the maximum number of concurrent threads used by [`ReadAt::read_many_at`].
    ///
    /// Pass `1` for strictly sequential single-threaded reads.
    pub fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.concurrency = concurrency;
        } else {
            let cloned = FileInner {
                file: match self.inner.file.try_clone() {
                    Ok(file) => file,
                    Err(_) => return self,
                },
                len: self.inner.len,
                concurrency,
                #[cfg(not(unix))]
                cursor: std::sync::Mutex::new(()),
            };
            self.inner = Arc::new(cloned);
        }
        self
    }

    /// File length recorded when this source was opened.
    pub fn file_len(&self) -> u64 {
        self.inner.len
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
            let mut handles = Vec::with_capacity(workers);
            for slice in reqs.chunks_mut(chunk) {
                handles.push(scope.spawn(move || -> io::Result<()> {
                    for (offset, out) in slice.iter_mut() {
                        inner.read_at(*offset, out)?;
                    }
                    Ok(())
                }));
            }
            let mut first_err = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(io::Error::other("file read worker panicked"));
                        }
                    }
                }
            }
            match first_err {
                None => Ok(()),
                Some(_) => Err(imij::Error::Read),
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PublishMode {
    CreateNew,
    Replace,
}

fn unique_part_path(dir: &Path, stem: &str, suffix: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{stem}.{pid}.{seq}.{suffix}"))
}

fn create_unique_file(dir: &Path, stem: &str, suffix: &str) -> io::Result<(PathBuf, File)> {
    for _ in 0..64 {
        let candidate = unique_part_path(dir, stem, suffix);
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate unique staging file",
    ))
}

fn parent_and_stem(target: &Path) -> io::Result<(PathBuf, String)> {
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "target path needs a filename")
        })?;
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((parent, name.to_owned()))
}

fn publish_part_to_target(part: &Path, target: &Path, mode: PublishMode) -> io::Result<()> {
    match mode {
        PublishMode::Replace => fs::rename(part, target)?,
        PublishMode::CreateNew => match fs::hard_link(part, target) {
            Ok(()) => {
                let _ = fs::remove_file(part);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => return Err(err),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
                ) =>
            {
                if target.try_exists()? {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        "target archive already exists",
                    ));
                }
                fs::rename(part, target)?;
            }
            Err(err) => return Err(err),
        },
    }
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Buffered, crash-safe archive file sink with atomic publication.
///
/// Writes to a unique `.part` file through a 4 MiB [`BufWriter`] (matching
/// multi-MiB NFS `wsize` alignment), and on [`Self::publish`] flushes,
/// `sync_data`s, closes the file descriptor *before* rename (required for
/// NFSv4 close-to-open `COMMIT` before visibility), and atomically publishes
/// to the final path. Dropping an unpublished `StagedFile` closes and removes
/// the temporary file cleanly.
///
/// With [`Self::create_new_staged`] or [`Self::replace_staged`], all writes
/// go to a fast local staging directory (e.g. NVMe) first, and [`Self::publish`]
/// streams the completed archive sequentially in 4 MiB chunks to a sibling
/// `.part` file on the destination filesystem before atomic publication.
pub struct StagedFile {
    target: PathBuf,
    mode: PublishMode,
    stage_path: PathBuf,
    remote_stage_dir: Option<PathBuf>,
    buf_cap: usize,
    writer: Option<BufWriter<File>>,
    published: bool,
}

impl StagedFile {
    /// Stage a new archive next to `target`, refusing to overwrite an existing file.
    pub fn create_new(target: impl AsRef<Path>) -> SetResult<Self> {
        Self::open_impl(
            target.as_ref(),
            PublishMode::CreateNew,
            None,
            DEFAULT_WRITE_BUFFER_BYTES,
        )
    }

    /// Stage an archive next to `target`, atomically replacing any existing file on [`Self::publish`].
    pub fn replace(target: impl AsRef<Path>) -> SetResult<Self> {
        Self::open_impl(
            target.as_ref(),
            PublishMode::Replace,
            None,
            DEFAULT_WRITE_BUFFER_BYTES,
        )
    }

    /// Stage a new archive in `staging_dir` (e.g. local NVMe), then stream-copy
    /// sequentially to `target`'s filesystem and publish without overwriting.
    pub fn create_new_staged(
        target: impl AsRef<Path>,
        staging_dir: impl AsRef<Path>,
    ) -> SetResult<Self> {
        Self::open_impl(
            target.as_ref(),
            PublishMode::CreateNew,
            Some(staging_dir.as_ref()),
            DEFAULT_WRITE_BUFFER_BYTES,
        )
    }

    /// Stage an archive in `staging_dir` (e.g. local NVMe), then stream-copy
    /// sequentially to `target`'s filesystem and atomically replace `target`.
    pub fn replace_staged(
        target: impl AsRef<Path>,
        staging_dir: impl AsRef<Path>,
    ) -> SetResult<Self> {
        Self::open_impl(
            target.as_ref(),
            PublishMode::Replace,
            Some(staging_dir.as_ref()),
            DEFAULT_WRITE_BUFFER_BYTES,
        )
    }

    fn open_impl(
        target: &Path,
        mode: PublishMode,
        staging_dir: Option<&Path>,
        buf_cap: usize,
    ) -> SetResult<Self> {
        crate::trace_io(|| {
            if mode == PublishMode::CreateNew && target.try_exists()? {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("archive already exists: {}", target.display()),
                ));
            }
            let (dest_parent, stem) = parent_and_stem(target)?;
            let (stage_path, file, remote_stage_dir) = match staging_dir {
                Some(local_dir) => {
                    let (p, f) = create_unique_file(local_dir, &stem, "imijset.stage")?;
                    (p, f, Some(dest_parent))
                }
                None => {
                    let (p, f) = create_unique_file(&dest_parent, &stem, "imijset.part")?;
                    (p, f, None)
                }
            };
            Ok(Self {
                target: target.to_path_buf(),
                mode,
                stage_path,
                remote_stage_dir,
                buf_cap: buf_cap.max(64 * 1024),
                writer: Some(BufWriter::with_capacity(buf_cap.max(64 * 1024), file)),
                published: false,
            })
        })
    }

    /// Flush, sync data, close the file descriptor, and atomically publish to the target path.
    pub fn publish(self) -> SetResult<()> {
        self.publish_with_stop(&how_far::Unstoppable)
    }

    /// Cooperatively cancellable variant of [`Self::publish`].
    ///
    /// Checks `stop` before publishing and between sequential copy chunks when
    /// copying from a local staging directory to a remote filesystem.
    pub fn publish_with_stop(mut self, stop: &dyn how_far::Stop) -> SetResult<()> {
        crate::check_stop(stop)?;
        let mut bw = self.writer.take().ok_or_else(|| {
            whereat::at!(crate::SetError::Io(io::Error::other(
                "staged file already finalized"
            )))
        })?;
        let mut file = crate::trace_io(|| {
            bw.flush()?;
            bw.into_inner().map_err(|e| e.into_error())
        })?;

        if let Some(dest_parent) = self.remote_stage_dir.clone() {
            let (_, stem) = crate::trace_io(|| parent_and_stem(&self.target))?;
            let (dest_part, mut dest_file) =
                crate::trace_io(|| create_unique_file(&dest_parent, &stem, "imijset.part"))?;
            let copy_res: SetResult<()> = (|| {
                crate::trace_io(|| file.seek(SeekFrom::Start(0)))?;
                let chunk_len = if stop.may_stop() {
                    (1024 * 1024).min(self.buf_cap)
                } else {
                    self.buf_cap
                };
                let mut buf = vec![0u8; chunk_len];
                loop {
                    crate::check_stop(stop)?;
                    let n = crate::trace_io(|| file.read(&mut buf))?;
                    if n == 0 {
                        break;
                    }
                    crate::trace_io(|| dest_file.write_all(&buf[..n]))?;
                }
                crate::check_stop(stop)?;
                crate::trace_io(|| {
                    dest_file.flush()?;
                    dest_file.sync_data()
                })
            })();
            // Always close remote FD before rename or unlink (prevents NFS silly-rename).
            drop(dest_file);
            if let Err(err) = copy_res {
                let _ = fs::remove_file(&dest_part);
                return Err(err);
            }
            if let Err(err) =
                crate::trace_io(|| publish_part_to_target(&dest_part, &self.target, self.mode))
            {
                let _ = fs::remove_file(&dest_part);
                return Err(err);
            }
            drop(file);
            let _ = fs::remove_file(&self.stage_path);
        } else {
            crate::trace_io(|| file.sync_data())?;
            // Close FD before rename so NFSv4 executes close-to-open COMMIT first.
            drop(file);
            crate::trace_io(|| publish_part_to_target(&self.stage_path, &self.target, self.mode))?;
        }
        self.published = true;
        Ok(())
    }
}

impl Write for StagedFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer
            .as_mut()
            .ok_or_else(|| io::Error::other("staged file already finalized"))?
            .write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer
            .as_mut()
            .ok_or_else(|| io::Error::other("staged file already finalized"))?
            .flush()
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        // Drop BufWriter/File before unlinking to prevent NFS `.nfs*` silly-rename leftovers.
        drop(self.writer.take());
        if !self.published {
            let _ = fs::remove_file(&self.stage_path);
        }
    }
}
