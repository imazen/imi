#![forbid(unsafe_code)]
use imij::Error;
use imij::planes::{SeekReader, SliceReader};
use imij::validation::inventory::{MAX_FILE, inspect};
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    process::ExitCode,
};
use zencodec::inventory::{Disposition, Inventory};

fn load(path: &std::ffi::OsStr) -> Result<Inventory, &'static str> {
    let result = if path == "-" {
        let mut bytes = Vec::new();
        let mut stdin = io::stdin().lock();
        stdin
            .by_ref()
            .take(MAX_FILE)
            .read_to_end(&mut bytes)
            .map_err(|_| "read")?;
        if bytes.len() as u64 == MAX_FILE && stdin.read(&mut [0]).map_err(|_| "read")? != 0 {
            return Err("limit");
        }
        inspect(&mut SliceReader::new(&bytes))
    } else {
        let file = File::open(path).map_err(|_| "read")?;
        inspect(&mut SeekReader::new(file))
    };
    result.map_err(|error| match error.error() {
        Error::TooLarge => "limit",
        Error::Read => "read",
        Error::Unsupported(_) => "unsupported",
        _ => "malformed",
    })
}

fn run() -> io::Result<bool> {
    let mut args = env::args_os().skip(1);
    if args.next().as_deref() != Some("inventory".as_ref())
        || args.next().as_deref() != Some("--tsv".as_ref())
        || args.len() != 1
    {
        writeln!(io::stderr(), "usage: imi-inventory inventory --tsv FILE|-")?;
        return Ok(false);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "file\toffset\tlength\tdepth\tkind\ttag\tdisposition\tlabel\tdetail"
    )?;
    let inv = match load(&args.next().unwrap()) {
        Ok(map) => map,
        Err(reason) => {
            writeln!(out, "-\t-\t-\t-\tfile\t-\terror\t-\t{reason}")?;
            out.flush()?;
            return Ok(false);
        }
    };
    // Parts are inserted in depth-first wire order. Never print paths,
    // metadata values, dynamic labels or error strings from input.
    let mut clean = true;
    for p in inv.parts() {
        let mut depth = 0;
        let mut parent = p.parent();
        while let Some(up) = parent.and_then(|id| inv.get(id)) {
            depth += 1;
            parent = up.parent();
        }
        clean &= !matches!(
            p.disposition(),
            Disposition::Trailing | Disposition::Malformed
        );
        writeln!(
            out,
            "-\t{}\t{}\t{depth}\t{}\t{}\t{}\t{}\t-",
            p.range().start,
            p.len(),
            p.kind().name(),
            p.tag(),
            p.disposition(),
            p.label().unwrap_or("-")
        )?;
    }
    out.flush()?;
    Ok(clean)
}

fn main() -> ExitCode {
    if matches!(run(), Ok(true)) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
