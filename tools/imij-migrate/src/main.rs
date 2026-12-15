#![forbid(unsafe_code)]

mod archive;
mod image;

use std::{env, error::Error, io, path::Path};

whereat::define_at_crate_info!();

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn require(ok: bool, reason: impl Into<String>) -> Result<()> {
    if !ok {
        return Err(whereat::at!(io::Error::other(reason.into())).into());
    }
    Ok(())
}

const USAGE: &str = "Usage: imij-migrate [--preset PRESET] [--threads N] INPUT.imijset OUTPUT.imijset\n\
    Presets: minlz-compact (default), minlz-balanced, minlz-fast, misa-compact, default";

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let mut preset = "minlz-compact".into();
    let mut threads = 1;
    let mut paths = Vec::new();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--preset") => {
                preset = args
                    .next()
                    .and_then(|val| val.into_string().ok())
                    .ok_or_else(|| io::Error::other("--preset requires a preset name"))?;
            }
            Some("--threads") => {
                threads = args
                    .next()
                    .and_then(|val| val.to_str()?.parse().ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| io::Error::other("--threads requires a positive integer"))?;
            }
            Some(text) if text.starts_with('-') => return Err(io::Error::other(USAGE).into()),
            _ => paths.push(arg),
        }
    }
    let [input, output] = paths.as_slice() else {
        return Err(io::Error::other(USAGE).into());
    };
    let config = image::config(&preset, threads)?;
    let receipt = archive::migrate(Path::new(input), Path::new(output), &config, threads)?;
    println!(
        "complete preset={preset} entries={} image_blobs={} frames={} pixel_bytes={} opaque={} indexes={}",
        receipt.entries,
        receipt.image_blobs,
        receipt.frames,
        receipt.pixel_bytes,
        receipt.opaque,
        receipt.indexes
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("imij-migrate: {error}");
        std::process::exit(1);
    }
}
