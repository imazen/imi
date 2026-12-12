// `minlz_mutate` target: structure-aware MinLZ corruption. Byte-level
// fuzzing rarely forms a valid SIMD block (PivCo tables, chunk records,
// reverse varints), so this target builds valid blocks with the upstream
// encoder and corrupts those.
//
// Input: `level u8 · count u8 · count × (pos u24le · op u8) · payload`.
// 1. Encode `payload` with upstream `minio-minlz` at `level` (all ten levels:
//    classic, SIMD, Ultra). The vendored decoder must reproduce `payload`
//    exactly on every token permutation (`minlz_roundtrip` against the
//    upstream encoder until imij's own encoder lands).
// 2. Apply the mutations to the encoded block (bit flip, byte set, truncate,
//    insert) and run the `minlz_differential` contract on the result.

use crate::differential::{check_tiers, run as differential};

/// Every upstream compression level.
pub const LEVELS: [minlz::Level; 10] = [
    minlz::Level::SuperFast,
    minlz::Level::Fastest,
    minlz::Level::Balanced,
    minlz::Level::Smallest,
    minlz::Level::SuperFastSimd,
    minlz::Level::FastestSimd,
    minlz::Level::BalancedSimd,
    minlz::Level::SmallestSimd,
    minlz::Level::Ultra,
    minlz::Level::UltraSimd,
];

/// Largest payload this target encodes (Ultra levels are slow).
const MAX_PAYLOAD: usize = 1 << 20;

/// Applies one mutation `(pos, op)` to `block`.
pub fn mutate(block: &mut Vec<u8>, pos: u32, op: u8) {
    if block.is_empty() {
        block.push(op);
        return;
    }
    let at = pos as usize % block.len();
    match op & 3 {
        0 => block[at] ^= 1 << ((op >> 2) & 7),
        1 => block[at] = op,
        2 => block.truncate(at),
        _ => block.insert(at, op),
    }
}

pub fn run(data: &[u8]) {
    let Some((&level, rest)) = data.split_first() else {
        return;
    };
    let Some((&count, rest)) = rest.split_first() else {
        return;
    };
    let count = (count % 9) as usize;
    if rest.len() < count * 4 {
        return;
    }
    let (muts, payload) = rest.split_at(count * 4);
    if payload.len() > MAX_PAYLOAD {
        return;
    }
    let level = LEVELS[level as usize % LEVELS.len()];
    let mut block = Vec::new();
    if minlz::encode(&mut block, payload, level).is_err() {
        return;
    }

    // Valid block: every vendored tier reproduces the payload.
    check_tiers(&block, &Some(Ok(payload.to_vec())));

    if count == 0 {
        return;
    }
    for m in muts.as_chunks::<4>().0 {
        let pos = u32::from_le_bytes([m[0], m[1], m[2], 0]);
        mutate(&mut block, pos, m[3]);
    }
    differential(&block);
}
