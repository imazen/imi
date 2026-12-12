#![no_main]
// Throughput variant of `fast_lz_group`: same inputs and contracts except
// the per-input archmage token permutations (one tier per input). Shares
// its corpus with `fast_lz_group`; tier agreement stays with that target.
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

// Shared with the stable replay; not every item is used by this bin.
#[allow(dead_code)]
mod group {
    include!("fast_lz_group_core.rs");
}

/// Upstream MinLZ levels for codec 1 (Ultra only on small groups: it is slow).
fn compress(codec: u8, mode: u8, raw: &[u8]) -> Option<Vec<u8>> {
    if codec != 1 {
        return group::compress_misa77(codec, mode, raw);
    }
    let level = match mode % 8 {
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
    group::run_with(data, &compress, false);
});
