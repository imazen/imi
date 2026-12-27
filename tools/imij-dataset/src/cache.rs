use crate::{Result, check_stop, invalid, traced};
use how_far::{NoPulse, Pulse};
use imij_set::{Digest, Entry};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, TryLockError},
    time::{Duration, Instant},
};

const PACKS: usize = 8;
const EPOCH_BYTES: u64 = 8;
const LENGTH_AT: usize = 1 + Digest::MAX_WIDTH;
const RECORD_BYTES: usize = LENGTH_AT + 8;
const STAGE_PREFIX: u64 = EPOCH_BYTES + RECORD_BYTES as u64;
const TAG: &[u8] =
    b"Signature: 8a477f597d28d172789f06886806bc55\n# Disposable IMI dataset cache.\n";

#[derive(Clone, Copy)]
pub(crate) enum LockWait {
    Scoring,
    Explicit,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key([u8; RECORD_BYTES]);

impl Key {
    fn entry(entry: &Entry) -> Self {
        let mut key = [0; RECORD_BYTES];
        let digest = entry.checksum();
        key[0] = digest.algorithm().wire();
        key[1..1 + digest.as_bytes().len()].copy_from_slice(digest.as_bytes());
        key[LENGTH_AT..].copy_from_slice(&entry.len().to_le_bytes());
        Self(key)
    }

    fn len(self) -> u64 {
        u64::from_le_bytes(self.0[LENGTH_AT..].try_into().unwrap())
    }
}

#[derive(Default)]
struct Pack {
    epoch: u64,
    end: u64,
    bytes: u64,
    count: usize,
    records: HashMap<Key, u64>,
}

impl Pack {
    // Read metadata incrementally on each opener. The actual payload is only
    // read on a hit. An interrupted append leaves a removable tail.
    fn refresh(
        &mut self,
        path: &Path,
        capacity: u64,
        entries: usize,
        repair: bool,
    ) -> io::Result<()> {
        let mut file = match File::options().read(true).write(repair).open(path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                *self = Self::default();
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        let len = file.metadata()?.len();
        let mut epoch = [0; 8];
        if len >= EPOCH_BYTES {
            file.read_exact(&mut epoch)?;
        }
        let epoch = u64::from_le_bytes(epoch);
        if epoch != self.epoch || len < self.end {
            *self = Self::default();
        }
        if epoch != 0 && self.epoch == 0 {
            self.epoch = epoch;
            self.end = EPOCH_BYTES;
        }
        while self.epoch != 0 && len - self.end >= RECORD_BYTES as u64 && self.count < entries {
            file.seek(SeekFrom::Start(self.end))?;
            let mut record = Key([0; RECORD_BYTES]);
            file.read_exact(&mut record.0)?;
            let start = self.end + RECORD_BYTES as u64;
            let Some(end) = start.checked_add(record.len()).filter(|end| *end <= len) else {
                break;
            };
            if record.len() > capacity - self.bytes {
                break;
            }
            self.records.try_reserve(1).map_err(io::Error::other)?;
            self.records.insert(record, start);
            self.end = end;
            self.bytes += record.len();
            self.count += 1;
        }
        if repair && self.end != len {
            file.set_len(self.end)?;
        }
        Ok(())
    }
}

struct Cache {
    dir: PathBuf,
    _control: File,
    capacity: u64,
    entries: usize,
    index: Mutex<Index>,
}

#[derive(Default)]
struct Index {
    packs: [Pack; PACKS],
    revision: Option<u64>,
}

/// A packed disk cache for verified archive entries. Processes using the same
/// root and limits share the same byte and record quotas and at most 12 files.
#[derive(Clone)]
pub struct DiskCache(Arc<Cache>);

impl DiskCache {
    pub fn open(dir: impl AsRef<Path>, capacity: u64, entries: usize) -> Result<Self> {
        if capacity == 0 || entries == 0 {
            return Err(invalid("cache capacities must be positive"));
        }
        let dir = dir.as_ref().join("imij-cache-v2");
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(&dir).map_err(traced)?;
        if !fs::symlink_metadata(&dir).map_err(traced)?.is_dir() {
            return Err(invalid("cache root must be a directory"));
        }

        let control = open_lock(&dir.join("control")).map_err(traced)?;
        wait_for_lock(LockWait::Explicit, &NoPulse, || {
            try_file_lock(&control, true)
        })?;
        let mut has_packs = false;
        for item in fs::read_dir(&dir).map_err(traced)? {
            let item = item.map_err(traced)?;
            let name = item.file_name();
            let pack = (0..PACKS).any(|slot| name == pack_name(slot).as_str());
            let allowed = matches!(
                name.to_str(),
                Some("control" | "stage-lock" | "stage.part" | "CACHEDIR.TAG" | "tag.part")
            ) || pack;
            if !allowed || !item.file_type().map_err(traced)?.is_file() {
                return Err(invalid("unrecognized member in cache directory"));
            }
            has_packs |= pack;
        }

        let mut config = [0; 24];
        config[..8].copy_from_slice(b"IMIJCv2\0");
        config[8..16].copy_from_slice(&capacity.to_le_bytes());
        config[16..].copy_from_slice(&(entries as u64).to_le_bytes());
        if control.metadata().map_err(traced)?.len() < 32 && !has_packs {
            control.set_len(0).map_err(traced)?;
            (&control).write_all(&config).map_err(traced)?;
            (&control).write_all(&[0; 8]).map_err(traced)?;
        } else {
            let mut stored = [0; 24];
            (&control).read_exact(&mut stored).map_err(traced)?;
            if config != stored {
                return Err(invalid(
                    "shared cache requires matching byte and entry limits",
                ));
            }
        }

        let tag = dir.join("CACHEDIR.TAG");
        let temp = dir.join("tag.part");
        let mut signature = [0; 43];
        if File::open(&tag)
            .and_then(|mut file| file.read_exact(&mut signature))
            .is_err()
            || signature != TAG[..43]
        {
            fs::write(&temp, TAG).map_err(traced)?;
            fs::rename(temp, tag).map_err(traced)?;
        } else {
            remove(&temp).map_err(traced)?;
        }
        let stage_lock = open_lock(&dir.join("stage-lock")).map_err(traced)?;
        if try_file_lock(&stage_lock, true)?.is_some() {
            remove(&dir.join("stage.part")).map_err(traced)?;
        }
        control.unlock().map_err(traced)?;
        Ok(Self(Arc::new(Cache {
            dir,
            _control: control,
            capacity,
            entries,
            index: Mutex::new(Index::default()),
        })))
    }

    /// Cached plus reserved payload bytes. Reports the full budget if the
    /// backing cache cannot be read.
    pub fn used_bytes(&self) -> u64 {
        self.usage().unwrap_or(self.0.capacity)
    }

    pub(crate) fn admits(&self, entry: &Entry) -> bool {
        entry.len() <= self.0.capacity
    }

    fn gate(&self, write: bool, wait: LockWait, pulse: &dyn Pulse) -> Result<File> {
        // A separate open gives each operation its own advisory lock.
        let lock = File::options()
            .read(true)
            .write(true)
            .open(self.0.dir.join("control"))
            .map_err(traced)?;
        wait_for_lock(wait, pulse, || try_file_lock(&lock, write))?;
        Ok(lock)
    }

    fn index(
        &self,
        control: &mut File,
        repair: bool,
        wait: LockWait,
        pulse: &dyn Pulse,
    ) -> Result<MutexGuard<'_, Index>> {
        let mut index = wait_for_lock(wait, pulse, || match self.0.index.try_lock() {
            Ok(index) => Ok(Some(index)),
            Err(TryLockError::Poisoned(error)) => Ok(Some(error.into_inner())),
            Err(TryLockError::WouldBlock) => Ok(None),
        })?;
        let revision = revision(control)?;
        if !repair && index.revision == Some(revision) {
            return Ok(index);
        }
        index.revision = None;
        for (slot, pack) in index.packs.iter_mut().enumerate() {
            pack.refresh(&self.path(slot), self.0.capacity, self.0.entries, repair)
                .map_err(traced)?;
        }
        index.revision = Some(revision);
        Ok(index)
    }

    fn path(&self, slot: usize) -> PathBuf {
        self.0.dir.join(pack_name(slot))
    }

    fn pending(&self) -> Result<(u64, usize)> {
        match fs::metadata(self.0.dir.join("stage.part")) {
            Ok(meta) => Ok((meta.len().saturating_sub(STAGE_PREFIX), 1)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok((0, 0)),
            Err(err) => Err(traced(err)),
        }
    }

    fn usage(&self) -> Result<u64> {
        let mut gate = self.gate(false, LockWait::Scoring, &NoPulse)?;
        let index = self.index(&mut gate, false, LockWait::Scoring, &NoPulse)?;
        let (bytes, _) = totals(&index.packs);
        Ok(bytes.saturating_add(self.pending()?.0))
    }

    pub(crate) fn contains(&self, entry: &Entry, pulse: &dyn Pulse) -> Result<bool> {
        let mut gate = self.gate(false, LockWait::Explicit, pulse)?;
        Ok(find(
            &self
                .index(&mut gate, false, LockWait::Explicit, pulse)?
                .packs,
            Key::entry(entry),
        )
        .is_some())
    }

    pub(crate) fn get(&self, entry: &Entry, pulse: &dyn Pulse) -> Result<Option<Vec<u8>>> {
        let mut gate = self.gate(false, LockWait::Scoring, pulse)?;
        let location = find(
            &self
                .index(&mut gate, false, LockWait::Scoring, pulse)?
                .packs,
            Key::entry(entry),
        );
        let Some((slot, start)) = location else {
            return Ok(None);
        };
        let len = usize::try_from(entry.len()).map_err(traced)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(traced)?;
        data.resize(len, 0);
        let mut file = File::open(self.path(slot)).map_err(traced)?;
        file.seek(SeekFrom::Start(start)).map_err(traced)?;
        let expected = entry.checksum();
        let algo = expected.algorithm().standard().ok_or_else(|| {
            traced(io::Error::new(
                io::ErrorKind::Unsupported,
                "dataset cache requires a registered digest algorithm (1..=5)",
            ))
        })?;
        let mut hash = imij::Hasher::try_new(algo, None).map_err(traced)?;
        for chunk in data.chunks_mut(64 * 1024) {
            check_stop(pulse)?;
            file.read_exact(chunk).map_err(traced)?;
            hash.update(chunk).map_err(traced)?;
        }
        Ok((hash.finish().map_err(traced)? == expected).then_some(data))
    }

    fn evict(&self, packs: &mut [Pack; PACKS], slot: usize) -> Result<()> {
        remove(&self.path(slot)).map_err(traced)?;
        packs[slot] = Pack::default();
        Ok(())
    }

    fn room(&self, packs: &mut [Pack; PACKS], len: u64) -> Result<bool> {
        let stage = self.0.dir.join("stage.part");
        if stage.try_exists().map_err(traced)? {
            let stage_lock = open_lock(&self.0.dir.join("stage-lock")).map_err(traced)?;
            if try_file_lock(&stage_lock, true)?.is_some() {
                remove(&stage).map_err(traced)?;
            }
        }
        let (pending_bytes, pending_entries) = self.pending()?;
        let (Some(bytes), Some(entries)) = (
            self.0
                .capacity
                .checked_sub(len)
                .and_then(|left| left.checked_sub(pending_bytes)),
            self.0.entries.checked_sub(1 + pending_entries),
        ) else {
            return Ok(false);
        };
        let (mut used_bytes, mut used_entries) = totals(packs);
        while used_bytes > bytes || used_entries > entries {
            let slot = packs
                .iter()
                .enumerate()
                .filter(|(_, pack)| pack.epoch != 0)
                .min_by_key(|(_, pack)| pack.epoch)
                .unwrap()
                .0;
            used_bytes -= packs[slot].bytes;
            used_entries -= packs[slot].count;
            self.evict(packs, slot)?;
        }
        Ok(true)
    }

    pub(crate) fn put(
        &self,
        entry: &Entry,
        data: &[u8],
        wait: LockWait,
        pulse: &dyn Pulse,
    ) -> Result<bool> {
        if data.len() as u64 != entry.len() {
            return Err(invalid("cache fill length disagrees with archive"));
        }
        let mut gate = self.gate(true, wait, pulse)?;
        let mut index = self.index(&mut gate, true, wait, pulse)?;
        let packs = &mut index.packs;
        let epoch = advance(&mut gate, packs)?;
        if !self.room(packs, entry.len())? {
            return Ok(false);
        }
        let (slot, newest) = packs
            .iter()
            .enumerate()
            .max_by_key(|(_, pack)| pack.epoch)
            .unwrap();
        let key = Key::entry(entry);
        if newest.epoch != 0
            && newest.bytes + entry.len() <= self.0.capacity.div_ceil(PACKS as u64)
            && newest.count < self.0.entries.div_ceil(PACKS)
        {
            let mut file = File::options()
                .append(true)
                .open(self.path(slot))
                .map_err(traced)?;
            file.write_all(&key.0).map_err(traced)?;
            file.write_all(data).map_err(traced)?;
        } else {
            let slot = oldest(packs);
            self.evict(packs, slot)?;
            let mut file = File::create_new(self.path(slot)).map_err(traced)?;
            file.write_all(&epoch.to_le_bytes()).map_err(traced)?;
            file.write_all(&key.0).map_err(traced)?;
            file.write_all(data).map_err(traced)?;
        }
        Ok(true)
    }

    pub(crate) fn fill(
        &self,
        entry: &Entry,
        pulse: &dyn Pulse,
        write: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<bool> {
        let lock = open_lock(&self.0.dir.join("stage-lock")).map_err(traced)?;
        if try_file_lock(&lock, true)?.is_none() {
            return Ok(false);
        }
        let stage = Stage {
            path: self.0.dir.join("stage.part"),
            _lock: lock,
        };
        let mut file = {
            let mut gate = self.gate(true, LockWait::Explicit, pulse)?;
            remove(&stage.path).map_err(traced)?;
            let mut index = self.index(&mut gate, true, LockWait::Explicit, pulse)?;
            let packs = &mut index.packs;
            if find(packs, Key::entry(entry)).is_some() {
                return Ok(true);
            }
            advance(&mut gate, packs)?;
            if !self.room(packs, entry.len())? {
                return Ok(false);
            }
            let mut file = File::create_new(&stage.path).map_err(traced)?;
            let total = STAGE_PREFIX
                .checked_add(entry.len())
                .ok_or_else(|| invalid("cache extent"))?;
            file.set_len(total).map_err(traced)?;
            file.seek(SeekFrom::Start(EPOCH_BYTES)).map_err(traced)?;
            file.write_all(&Key::entry(entry).0).map_err(traced)?;
            file
        };

        let mut sink = Bounded {
            file: &mut file,
            left: entry.len(),
        };
        write(&mut sink)?;
        if sink.left != 0 {
            return Err(invalid("short cache fill"));
        }

        file.sync_data().map_err(traced)?;
        let mut gate = self.gate(true, LockWait::Explicit, pulse)?;
        let mut index = self.index(&mut gate, true, LockWait::Explicit, pulse)?;
        let packs = &mut index.packs;
        let epoch = advance(&mut gate, packs)?;
        file.seek(SeekFrom::Start(0)).map_err(traced)?;
        file.write_all(&epoch.to_le_bytes()).map_err(traced)?;
        drop(file);
        let slot = oldest(packs);
        self.evict(packs, slot)?;
        fs::rename(&stage.path, self.path(slot)).map_err(traced)?;
        Ok(true)
    }
}

struct Stage {
    path: PathBuf,
    _lock: File,
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = remove(&self.path);
    }
}

struct Bounded<'a> {
    file: &'a mut File,
    left: u64,
}

impl Write for Bounded<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.left {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cache fill exceeds its reservation",
            ));
        }
        let n = self.file.write(bytes)?;
        self.left -= n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn pack_name(slot: usize) -> String {
    format!("{slot}.pack")
}

fn find(packs: &[Pack; PACKS], key: Key) -> Option<(usize, u64)> {
    packs
        .iter()
        .enumerate()
        .filter_map(|(slot, pack)| Some((slot, *pack.records.get(&key)?, pack.epoch)))
        .max_by_key(|(_, _, epoch)| *epoch)
        .map(|(slot, start, _)| (slot, start))
}

fn oldest(packs: &[Pack; PACKS]) -> usize {
    packs
        .iter()
        .enumerate()
        .min_by_key(|(_, pack)| pack.epoch)
        .unwrap()
        .0
}

fn revision(control: &mut File) -> Result<u64> {
    let mut previous = [0; 8];
    control.seek(SeekFrom::Start(24)).map_err(traced)?;
    control.read_exact(&mut previous).map_err(traced)?;
    Ok(u64::from_le_bytes(previous))
}

// Publish the invalidation before modifying any pack. If this process
// terminates mid-write, other processes will rescan the committed prefix.
fn advance(control: &mut File, packs: &[Pack; PACKS]) -> Result<u64> {
    let epoch = packs
        .iter()
        .map(|p| p.epoch)
        .max()
        .unwrap()
        .max(revision(control)?)
        .checked_add(1)
        .ok_or_else(|| invalid("cache epoch exhausted"))?;
    control.seek(SeekFrom::Start(24)).map_err(traced)?;
    control.write_all(&epoch.to_le_bytes()).map_err(traced)?;
    Ok(epoch)
}

fn totals(packs: &[Pack; PACKS]) -> (u64, usize) {
    packs.iter().fold((0, 0), |(bytes, entries), pack| {
        (
            bytes.saturating_add(pack.bytes),
            entries.saturating_add(pack.count),
        )
    })
}

fn open_lock(path: &Path) -> io::Result<File> {
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

fn try_file_lock(file: &File, write: bool) -> Result<Option<()>> {
    let acquired = if write {
        file.try_lock()
    } else {
        file.try_lock_shared()
    };
    match acquired {
        Ok(()) => Ok(Some(())),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(err) => Err(traced(err)),
    }
}

fn wait_for_lock<T>(
    wait: LockWait,
    pulse: &dyn Pulse,
    mut attempt: impl FnMut() -> Result<Option<T>>,
) -> Result<T> {
    // The cache is optional. Give a local writer time to finish, but never
    // wait indefinitely for a frozen worker or an inherited handle.
    check_stop(pulse)?;
    if let Some(lock) = attempt()? {
        return Ok(lock);
    }
    let (budget, delay) = match wait {
        LockWait::Scoring => (Duration::from_millis(100), Duration::from_millis(4)),
        LockWait::Explicit => (Duration::from_secs(5), Duration::from_millis(1)),
    };
    let deadline = Instant::now() + budget;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        std::thread::sleep(delay.min(remaining));
        check_stop(pulse)?;
        if let Some(lock) = attempt()? {
            return Ok(lock);
        }
    }
    Err(whereat::at!(io::Error::new(
        io::ErrorKind::TimedOut,
        "dataset cache lock is busy"
    )))
}

fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}
