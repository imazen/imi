#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

#[allow(dead_code)]
mod group {
    include!("fast_lz_group_core.rs");
}
#[allow(dead_code)]
mod surgery {
    include!("v4_surgery.rs");
}
mod rt {
    include!("fast_lz_roundtrip_core.rs");
}

/// misa77 (codec 0) or upstream MinLZ (codec 1) at `level`.
fn compress(codec: u8, level: u8, raw: &[u8]) -> Option<Vec<u8>> {
    if codec != 1 {
        return group::compress_misa77(codec, level, raw);
    }
    let level = match level % 8 {
        0 => minlz::Level::SuperFast,
        1 => minlz::Level::Fastest,
        2 => minlz::Level::Balanced,
        3 => minlz::Level::Smallest,
        4 => minlz::Level::FastestSimd,
        5 => minlz::Level::BalancedSimd,
        6 => minlz::Level::SmallestSimd,
        _ if raw.len() <= 1 << 16 => minlz::Level::UltraSimd,
        _ => minlz::Level::SuperFastSimd,
    };
    let mut out = Vec::new();
    minlz::encode(&mut out, raw, level).ok()?;
    Some(out)
}

fuzz_target!(|data: &[u8]| {
    rt::run(data, &compress);
});
