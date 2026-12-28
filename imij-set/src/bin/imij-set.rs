#![forbid(unsafe_code)]

use imij_set::{
    EntryMetadata, FileSource, HashAlgorithm, IndexPlacement, Limits, OpenOptions, Summary, Writer,
    rewrite_v2_to_v3,
};
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

const WRITE_BUFFER_BYTES: usize = 4 * 1024 * 1024;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Internal CLI staging sink: 4 MiB buffered sibling `.part` file that
/// `sync_data`s, closes its FD before publish (for NFSv4 close-to-open
/// `COMMIT`), refuses to overwrite existing archives, and cleans up on drop.
struct StagedCreate {
    target: PathBuf,
    part: PathBuf,
    writer: Option<BufWriter<File>>,
    published: bool,
}

impl StagedCreate {
    fn open(target: &Path) -> io::Result<Self> {
        if target.try_exists()? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("archive already exists: {}", target.display()),
            ));
        }
        let stem = target
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "target path needs a filename")
            })?;
        let parent = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let part = parent.join(format!(".{stem}.{pid}.{seq}.imijset.part"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&part)
            {
                Ok(file) => {
                    return Ok(Self {
                        target: target.to_path_buf(),
                        part,
                        writer: Some(BufWriter::with_capacity(WRITE_BUFFER_BYTES, file)),
                        published: false,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not allocate unique staging file",
        ))
    }

    fn publish(mut self) -> io::Result<()> {
        let mut bw = self
            .writer
            .take()
            .ok_or_else(|| io::Error::other("staged file already finalized"))?;
        bw.flush()?;
        let file = bw.into_inner().map_err(|e| e.into_error())?;
        file.sync_data()?;
        // Close FD before publish so NFSv4 runs close-to-open COMMIT first.
        drop(file);
        match fs::hard_link(&self.part, &self.target) {
            Ok(()) => {
                let _ = fs::remove_file(&self.part);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => return Err(err),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
                ) =>
            {
                if self.target.try_exists()? {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        "target archive already exists",
                    ));
                }
                fs::rename(&self.part, &self.target)?;
            }
            Err(err) => return Err(err),
        }
        if let Some(parent) = self.target.parent().filter(|p| !p.as_os_str().is_empty())
            && let Ok(dir) = File::open(parent)
        {
            let _ = dir.sync_all();
        }
        self.published = true;
        Ok(())
    }
}

impl Write for StagedCreate {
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

impl Drop for StagedCreate {
    fn drop(&mut self) {
        // Close FD before unlink to avoid NFS `.nfs*` silly-rename leftovers.
        drop(self.writer.take());
        if !self.published {
            let _ = fs::remove_file(&self.part);
        }
    }
}

const HELP: &str = "\
Inspect, verify, and package IMIJ-set v3 archives.

Usage:
  imij-set list [--max-segments N] [--] ARCHIVE
  imij-set verify [--all-generations] [--max-segments N] [--] ARCHIVE
  imij-set pack [--hash ALGORITHM] [--pack-index | --no-pack-index]
                [--interleaved] [--] NEW_ARCHIVE INPUT...
  imij-set upgrade-v2 [--] INPUT_V2 OUTPUT_V3

list writes a TSV inventory of the latest entries and their complete digests.
verify checks the archive index and every latest entry's encoded bytes; pass
--all-generations to verify the full generation hash chain, commit metadata
digests, and every historical/superseded blob across all generations.
Governed scopes require an application with an audit grant.
pack keeps input bytes unchanged, uses basenames as entry names, stages through
a 4 MiB buffered .part file with sync_data + close-before-rename, and refuses to
overwrite an existing archive. Default: xxh3-128, AtCommit + packed index.
--interleaved emits index pages between blobs (lower writer RAM).
upgrade-v2 rewrites a retired IMIJSET\\x02 archive into a hash-chained
IMIJSET\\x03 archive, verifying every page and blob digest while staging
atomically without overwriting OUTPUT_V3.

Algorithms: xxh3-128 (default), blake3-256 (built-in);
            sha256, sha384, sha512 (recognized on inspection; require a HashProvider)
";

const ALGORITHMS: [(&str, HashAlgorithm); 5] = [
    ("xxh3-128", HashAlgorithm::Xxh3_128),
    ("blake3-256", HashAlgorithm::Blake3_256),
    ("sha256", HashAlgorithm::Sha256),
    ("sha384", HashAlgorithm::Sha384),
    ("sha512", HashAlgorithm::Sha512),
];

enum Command {
    Help,
    Version,
    List {
        path: PathBuf,
        max_segments: Option<usize>,
    },
    Verify {
        path: PathBuf,
        all_generations: bool,
        max_segments: Option<usize>,
    },
    Pack {
        algorithm: HashAlgorithm,
        pack_index: bool,
        placement: IndexPlacement,
        output: PathBuf,
        inputs: Vec<PathBuf>,
    },
    UpgradeV2 {
        input: PathBuf,
        output: PathBuf,
    },
}

fn parse_inspect_flags(
    mut args: &[OsString],
    allow_all_generations: bool,
) -> Result<(PathBuf, bool, Option<usize>), String> {
    let mut all_generations = false;
    let mut max_segments = None;
    while let Some((flag, rest)) = args.split_first() {
        match flag.to_str() {
            Some("--all-generations") if allow_all_generations && !all_generations => {
                all_generations = true;
                args = rest;
            }
            Some("--max-segments") if max_segments.is_none() => {
                let Some((val, rest)) = rest.split_first() else {
                    return Err("--max-segments requires a positive integer".into());
                };
                let n: usize = val
                    .to_str()
                    .and_then(|s| s.parse().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --max-segments value {:?}", val))?;
                max_segments = Some(n);
                args = rest;
            }
            Some("--") => {
                args = rest;
                break;
            }
            _ if flag.as_encoded_bytes().starts_with(b"-") => {
                return Err(format!("unknown option {:?}", flag));
            }
            _ => break,
        }
    }
    match args {
        [path] => Ok((path.into(), all_generations, max_segments)),
        _ => Err("supply exactly one archive path".into()),
    }
}

impl Command {
    fn parse(args: &[OsString]) -> Result<Self, String> {
        let Some((command, args)) = args.split_first() else {
            return Ok(Self::Help);
        };
        if args == ["--help"] || args == ["-h"] {
            return Ok(Self::Help);
        }
        match (command.to_str(), args) {
            (Some("-h" | "--help"), []) => Ok(Self::Help),
            (Some("-V" | "--version"), []) => Ok(Self::Version),
            (Some("list"), rest) => {
                let (path, _, max_segments) = parse_inspect_flags(rest, false)?;
                Ok(Self::List { path, max_segments })
            }
            (Some("verify"), rest) => {
                let (path, all_generations, max_segments) = parse_inspect_flags(rest, true)?;
                Ok(Self::Verify {
                    path,
                    all_generations,
                    max_segments,
                })
            }
            (Some("pack"), _) => {
                let mut args = args;
                let mut algorithm = None;
                let mut pack_index = None;
                let mut placement = IndexPlacement::AtCommit;
                while let Some((flag, rest)) = args.split_first() {
                    match flag.to_str() {
                        Some("--hash") if algorithm.is_none() => {
                            let Some((name, rest)) = rest.split_first() else {
                                return Err("--hash requires an algorithm name".into());
                            };
                            let value = ALGORITHMS
                                .iter()
                                .find(|(label, _)| name == *label)
                                .map(|(_, algorithm)| *algorithm)
                                .ok_or_else(|| format!("unknown checksum algorithm {:?}", name))?;
                            algorithm = Some(value);
                            args = rest;
                        }
                        Some("--pack-index") if pack_index.is_none() => {
                            pack_index = Some(true);
                            args = rest;
                        }
                        Some("--no-pack-index") if pack_index.is_none() => {
                            pack_index = Some(false);
                            args = rest;
                        }
                        Some("--interleaved") if placement == IndexPlacement::AtCommit => {
                            placement = IndexPlacement::Interleaved;
                            args = rest;
                        }
                        Some("--") => {
                            args = rest;
                            break;
                        }
                        _ if flag.as_encoded_bytes().starts_with(b"-") => {
                            return Err(format!("unknown pack option {:?}", flag));
                        }
                        _ => break,
                    }
                }
                let Some((output, inputs)) =
                    args.split_first().filter(|(_, inputs)| !inputs.is_empty())
                else {
                    return Err("pack requires a new archive path and at least one input".into());
                };
                Ok(Self::Pack {
                    algorithm: algorithm.unwrap_or(HashAlgorithm::DEFAULT),
                    pack_index: pack_index.unwrap_or(true),
                    placement,
                    output: output.into(),
                    inputs: inputs.iter().map(PathBuf::from).collect(),
                })
            }
            (Some("upgrade-v2"), rest) => {
                let rest = if let Some((arg, tail)) = rest.split_first() {
                    if arg == "--" {
                        tail
                    } else if arg.to_str().is_some_and(|s| s.starts_with('-')) {
                        return Err(format!("unknown option {:?}", arg));
                    } else {
                        rest
                    }
                } else {
                    rest
                };
                match rest {
                    [input, output] => Ok(Self::UpgradeV2 {
                        input: input.into(),
                        output: output.into(),
                    }),
                    _ => Err("upgrade-v2 requires INPUT_V2 and OUTPUT_V3 paths".into()),
                }
            }
            _ => Err(format!("unknown command {:?}", command)),
        }
    }
}

fn path_error(action: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{action} {}: {error}", path.display()),
    )
}

fn pack(
    algorithm: HashAlgorithm,
    pack_index: bool,
    placement: IndexPlacement,
    output: &Path,
    paths: Vec<PathBuf>,
) -> io::Result<()> {
    let mut names = BTreeSet::new();
    let mut inputs = Vec::with_capacity(paths.len());
    for path in paths {
        let info = path
            .metadata()
            .map_err(|error| path_error("inspect", &path, error))?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.chars().any(char::is_control) && name.len() <= 4096);
        let name = name.filter(|name| names.insert((*name).to_owned()));
        let Some(name) = name.filter(|_| info.is_file()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} needs a regular file with a distinct UTF-8 basename",
                    path.display()
                ),
            ));
        };
        inputs.push((name.to_owned(), path));
    }
    let staged = StagedCreate::open(output).map_err(|error| path_error("create", output, error))?;
    let mut writer = Writer::new(staged)
        .with_hash_algorithm(algorithm)
        .and_then(|writer| writer.with_index_placement(placement))
        .and_then(|writer| writer.with_packed_index(pack_index))
        .map_err(imij_set::SetError::into_io)?;
    for (key, (name, path)) in inputs.into_iter().enumerate() {
        let mut input = File::open(&path).map_err(|error| path_error("open", &path, error))?;
        let info = input
            .metadata()
            .map_err(|error| path_error("inspect", &path, error))?;
        if !info.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is no longer a regular file", path.display()),
            ));
        }
        let mut metadata = EntryMetadata::default();
        metadata.set_filename(Some(name));
        writer
            .insert_with_metadata(
                key as u64,
                info.len(),
                0,
                Summary::default(),
                &metadata,
                &mut input,
            )
            .map_err(|error| path_error("pack", &path, imij_set::SetError::into_io(error)))?;
    }
    let (staged, _) = writer
        .finish()
        .map_err(|error| path_error("commit", output, imij_set::SetError::into_io(error)))?;
    staged
        .publish()
        .map_err(|error| path_error("publish", output, error))?;
    Ok(())
}

fn upgrade_v2(input: &Path, output: &Path, out: &mut impl Write) -> io::Result<()> {
    let source = FileSource::open(input)
        .map_err(|error| path_error("open", input, imij_set::SetError::into_io(error)))?;
    let staged = StagedCreate::open(output).map_err(|error| path_error("create", output, error))?;
    let (staged, snap) = rewrite_v2_to_v3(source, staged)
        .map_err(|error| path_error("upgrade-v2", input, imij_set::SetError::into_io(error)))?;
    staged
        .publish()
        .map_err(|error| path_error("publish", output, error))?;
    writeln!(
        out,
        "Upgraded v2 archive to v3 ({} generation(s), {} bytes).",
        snap.generation(),
        snap.end()
    )?;
    Ok(())
}

fn inspect(
    path: &Path,
    verify: bool,
    all_generations: bool,
    max_segments: Option<usize>,
    out: &mut impl Write,
) -> io::Result<()> {
    let mut limits = Limits::default();
    if let Some(n) = max_segments {
        limits.max_segments = n;
    }
    let mut reader = OpenOptions::new()
        .limits(limits)
        .open_file(path)
        .map_err(|error| path_error("read", path, imij_set::SetError::into_io(error)))?;

    if verify && all_generations {
        let chain = reader
            .verify_generation_chain()
            .map_err(|error| path_error("verify", path, imij_set::SetError::into_io(error)))?;
        let mut total_entries = 0u64;
        let mut total_bytes = 0u64;
        let mut prev_reader: Option<imij_set::Reader<FileSource>> = None;
        for snap in &chain {
            let mut gen_reader = reader
                .clone_shared()
                .into_generation(snap.generation())
                .map_err(|error| path_error("verify", path, imij_set::SetError::into_io(error)))?;
            let mut listing = gen_reader.listing().map_err(imij_set::SetError::into_io)?;
            while let Some(entry) = listing
                .next(&mut gen_reader)
                .map_err(imij_set::SetError::into_io)?
            {
                let start = snap.previous_end().unwrap_or(0);
                // Only skip re-reading an entry pointing before this generation's
                // start if the immediately preceding generation already verified
                // the exact same key -> (offset, len, checksum) binding.
                let already_verified = if entry.offset() < start && snap.generation() > 1 {
                    if let Some(prev) = prev_reader.as_mut() {
                        prev.get(entry.key())
                            .map_err(imij_set::SetError::into_io)?
                            .is_some_and(|p| {
                                p.offset() == entry.offset()
                                    && p.len() == entry.len()
                                    && p.checksum() == entry.checksum()
                            })
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !already_verified {
                    gen_reader
                        .copy_to(&entry, &mut io::sink())
                        .map_err(|error| {
                            io::Error::new(
                                error.error().kind(),
                                format!("gen {} entry {}: {error}", snap.generation(), entry.key()),
                            )
                        })?;
                    total_entries += 1;
                    total_bytes += entry.len();
                }
            }
            prev_reader = Some(gen_reader);
        }
        writeln!(
            out,
            "Verified {} generation(s), {total_entries} live-at-generation entries ({total_bytes} payload bytes).",
            chain.len()
        )?;
        return Ok(());
    }

    let mut listing = reader.listing().map_err(imij_set::SetError::into_io)?;
    let mut count = 0u64;
    let mut bytes = 0u64;
    if !verify {
        writeln!(out, "key\tbytes\talgorithm\tdigest\tname")?;
    }
    while let Some(entry) = listing
        .next(&mut reader)
        .map_err(imij_set::SetError::into_io)?
    {
        if verify {
            reader.copy_to(&entry, &mut io::sink()).map_err(|error| {
                io::Error::new(
                    error.error().kind(),
                    format!("entry {}: {error}", entry.key()),
                )
            })?;
            count += 1;
            bytes += entry.len();
        } else {
            let digest = entry.checksum();
            let name = entry.metadata().filename().unwrap_or("");
            writeln!(
                out,
                "{}\t{}\t{}\t{:x}\t{:?}",
                entry.key(),
                entry.len(),
                digest.algorithm().name(),
                digest,
                name
            )?;
        }
    }
    if verify {
        writeln!(out, "Verified {count} entries ({bytes} payload bytes).")?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let command = match Command::parse(&args) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("imij-set: {error}\nSee imij-set --help.");
            return ExitCode::from(2);
        }
    };
    let mut out = io::stdout().lock();
    let result = match command {
        Command::Help => write!(out, "{HELP}"),
        Command::Version => writeln!(out, "imij-set {}", env!("CARGO_PKG_VERSION")),
        Command::List { path, max_segments } => {
            inspect(&path, false, false, max_segments, &mut out)
        }
        Command::Verify {
            path,
            all_generations,
            max_segments,
        } => inspect(&path, true, all_generations, max_segments, &mut out),
        Command::Pack {
            algorithm,
            pack_index,
            placement,
            output,
            inputs,
        } => pack(algorithm, pack_index, placement, &output, inputs),
        Command::UpgradeV2 { input, output } => upgrade_v2(&input, &output, &mut out),
    };
    match result.and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("imij-set: {error}");
            ExitCode::FAILURE
        }
    }
}
