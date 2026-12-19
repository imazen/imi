use crate::{Result, invalid, traced};
use imij_set::Entry;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::SystemTime,
};

struct State {
    files: HashMap<String, (u64, SystemTime)>,
    pending: usize,
    bytes: u64,
}

struct Cache {
    dir: PathBuf,
    _lock: File,
    capacity: u64,
    entries: usize,
    state: Mutex<State>,
}

/// Shared, exclusive directory cache for verified public archive entries.
/// The quota counts logical file bytes, including pending writes.
#[derive(Clone)]
pub struct DiskCache(Arc<Cache>);

impl DiskCache {
    pub fn open(dir: impl AsRef<Path>, capacity: u64, entries: usize) -> Result<Self> {
        if capacity == 0 || entries == 0 {
            return Err(invalid("cache capacities must be positive"));
        }
        let dir = dir.as_ref().join("imij-cache-v1");
        fs::create_dir_all(&dir).map_err(traced)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("lock"))
            .map_err(traced)?;
        lock.try_lock().map_err(traced)?;
        let cache = Self(Arc::new(Cache {
            dir,
            _lock: lock,
            capacity,
            entries,
            state: Mutex::new(State {
                files: HashMap::new(),
                pending: 0,
                bytes: 0,
            }),
        }));
        {
            let mut state = cache.state();
            for entry in fs::read_dir(&cache.0.dir).map_err(traced)? {
                let entry = entry.map_err(traced)?;
                let name = entry.file_name();
                let name = name.to_str().ok_or_else(|| invalid("cache filename"))?;
                if name == "lock" {
                    continue;
                }
                if !entry.file_type().map_err(traced)?.is_file() {
                    return Err(invalid("cache member is not a regular file"));
                }
                if name.ends_with(".part") {
                    fs::remove_file(entry.path()).map_err(traced)?;
                    continue;
                }
                if !name.ends_with(".blob") {
                    return Err(invalid("unknown file in cache directory"));
                }
                let meta = entry.metadata().map_err(traced)?;
                if cache.room(&mut state, meta.len())? {
                    state.bytes += meta.len();
                    state
                        .files
                        .insert(name.into(), (meta.len(), meta.modified().map_err(traced)?));
                } else {
                    fs::remove_file(entry.path()).map_err(traced)?;
                }
            }
        }
        Ok(cache)
    }

    /// Committed plus reserved payload bytes.
    pub fn used_bytes(&self) -> u64 {
        self.state().bytes
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn room(&self, state: &mut State, len: u64) -> Result<bool> {
        let Some(ceiling) = self.0.capacity.checked_sub(len) else {
            return Ok(false);
        };
        while state.bytes > ceiling || state.files.len() + state.pending >= self.0.entries {
            let Some(key) = state
                .files
                .iter()
                .min_by_key(|(_, (_, time))| *time)
                .map(|(key, _)| key.clone())
            else {
                return Ok(false);
            };
            fs::remove_file(self.0.dir.join(&key)).map_err(traced)?;
            state.bytes -= state.files.remove(&key).unwrap().0;
        }
        Ok(true)
    }

    pub(crate) fn get(&self, entry: &Entry) -> Result<Option<Vec<u8>>> {
        let key = key(entry);
        let mut state = self.state();
        let Some((len, touched)) = state.files.get_mut(&key) else {
            return Ok(None);
        };
        let mut file = File::open(self.0.dir.join(&key)).map_err(traced)?;
        let mut data = Vec::new();
        if *len == entry.len() && file.metadata().map_err(traced)?.len() == *len {
            let n = usize::try_from(*len).map_err(traced)?;
            data.try_reserve_exact(n).map_err(traced)?;
            data.resize(n, 0);
            if file.read_exact(&mut data).is_ok()
                && entry.checksum().algorithm().digest(&data) == entry.checksum()
            {
                *touched = SystemTime::now();
                let _ = file.set_modified(*touched);
                return Ok(Some(data));
            }
        }
        drop(file);
        fs::remove_file(self.0.dir.join(&key)).map_err(traced)?;
        state.bytes -= state.files.remove(&key).unwrap().0;
        Ok(None)
    }

    pub(crate) fn put(&self, entry: &Entry, data: &[u8]) -> Result<()> {
        self.fill(entry, |out| out.write_all(data).map_err(traced))
            .map(|_| ())
    }

    pub(crate) fn fill(
        &self,
        entry: &Entry,
        write: impl FnOnce(&mut File) -> Result<()>,
    ) -> Result<bool> {
        let key = key(entry);
        let final_path = self.0.dir.join(&key);
        let path = final_path.with_extension("part");
        let len = entry.len();
        let file = {
            let mut state = self.state();
            if state.files.contains_key(&key) {
                return Ok(true);
            }
            if path.try_exists().map_err(traced)? || !self.room(&mut state, len)? {
                return Ok(false);
            }
            let file = File::create_new(&path).map_err(traced)?;
            state.bytes += len;
            state.pending += 1;
            file
        };
        let mut reservation = Reservation {
            cache: self,
            path,
            len,
            written: false,
        };
        let mut file = file;
        write(&mut file)?;
        if file.metadata().map_err(traced)?.len() != len {
            return Err(invalid("cache fill length disagrees with archive"));
        }
        file.sync_data().map_err(traced)?;
        drop(file);
        let mut state = self.state();
        fs::rename(&reservation.path, final_path).map_err(traced)?;
        reservation.written = true;
        state.pending -= 1;
        state.files.insert(key, (len, SystemTime::now()));
        Ok(true)
    }
}

struct Reservation<'a> {
    cache: &'a DiskCache,
    path: PathBuf,
    len: u64,
    written: bool,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.written {
            let mut state = self.cache.state();
            if fs::remove_file(&self.path).is_ok() {
                state.pending -= 1;
                state.bytes -= self.len;
            }
        }
    }
}

fn key(entry: &Entry) -> String {
    let digest = entry.checksum();
    let hex: String = digest
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{}-{}-{hex}.blob", digest.algorithm().wire(), entry.len())
}
