//! Group-size study on the same rasters as filter_groups plus structured samples.
use imij::{__fuzz::filter_matrix, Channels, SampleType};
use std::{fs, path::PathBuf};
fn measure(name: &str, ch: Channels, st: SampleType, px: &[u8], refpx: Option<&[u8]>) -> Vec<u8> {
    let mut ids = Vec::new();
    for (i, inside, outside) in filter_matrix(1024, 64, ch, st, px, refpx) {
        ids.push(i);
        for (setting, sizes) in [("inside", Some(inside)), ("outside", outside)] {
            if let Some([m, l, z]) = sizes {
                println!("{name},{i},{setting},{m},{l},{z}");
            }
        }
    }
    ids
}
fn main() {
    let root = PathBuf::from(std::env::args_os().nth(1).unwrap());
    println!("group,filter,placement,misa77,minlz,zstd");
    for name in [
        "baby-lossless",
        "city-lossless",
        "grass-lossless",
        "night-lossless",
        "codec_wiki",
        "graph",
        "terminal",
        "windows95",
    ] {
        let image = fs::read(root.join(format!("{name}.rgb"))).unwrap();
        assert_eq!(image.len(), 1024 * 512 * 3);
        for (i, px) in image.as_chunks::<{ 1024 * 64 * 3 }>().0.iter().enumerate() {
            measure(
                &format!("{name}-{i}"),
                Channels::Rgb,
                SampleType::U8,
                px,
                None,
            );
        }
    }
    let mut seen = Vec::new();
    for (ch, st) in [
        (Channels::Gray, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgba, SampleType::F16),
        (Channels::Scalar, SampleType::F32),
        (Channels::Gray, SampleType::F64),
    ] {
        let bpp = ch.count() * st.bytes();
        let mut px = Vec::new();
        for y in 0..64 {
            for x in 0..1024 {
                for c in 0..ch.count() {
                    let v = (x / 8 + y / 4 + c * 19) % 127;
                    let f = (x + y * 9 + c) as f64 * 0.001;
                    match st {
                        SampleType::U8 => px.push(if c == 3 { 255 } else { v as u8 }),
                        SampleType::F32 => px.extend((f as f32).to_ne_bytes()),
                        SampleType::F64 => px.extend(f.to_ne_bytes()),
                        _ => px.extend(((v * 257) as u16).to_ne_bytes()),
                    }
                }
            }
        }
        let mut prev = px.clone();
        for x in prev.chunks_exact_mut(128 * bpp) {
            x[..8 * bpp].fill(1);
        }
        let name = format!("generated-{ch:?}-{st:?}");
        seen.extend(measure(&name, ch, st, &px, Some(&prev)));
    }
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, (0..=26).collect::<Vec<_>>());
}
