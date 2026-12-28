//! Wasm SIMD128 unpack of the split-Huffman mode's plain bit streams using
//! hoisted 64-bit magnitude and 128-bit sign windows (`split_tables::unpack_bc_fast`)
//! with branchless `VAL1`/`DEP4` sign deposition (avoiding per-group bounds
//! checks and scalar-to-v128 roundtrips). Bit-identical to scalar `split_unpack`.

use super::coef::PK_GROUPS;
use super::split_tables::{unpack_bc_fast, unpack_bc_tail};
use archmage::prelude::*;

#[cold]
#[inline(never)]
fn unpack_bc_fast_full(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    ws: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64) {
    unpack_bc_fast::<true>(mag, sgn, n, ws, qb, om, os)
}

/// Unpacks a range of block-channels starting at `(om, os)` from flat packed `wid`;
/// returns updated `(magnitude, sign, widths_consumed)` offsets. Requires `q[..nbc * 64]` to be zeroed.
#[arcane]
pub(crate) fn unpack_range(
    _t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    let (mut om, mut os) = (om, os);
    let mut wi = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;
    let counts = &counts[..nbc];
    let qbs = &mut q.as_chunks_mut::<64>().0[..nbc];
    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let ws: &[u8; PK_GROUPS] = wid[wi..wi + PK_GROUPS].try_into().unwrap();
        wi += n;
        let qb = &mut qbs[bc];
        if om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os) = unpack_bc_fast::<false>(mag, sgn, n, ws, qb, om, os);
            } else {
                (om, os) = unpack_bc_fast_full(mag, sgn, n, ws, qb, om, os);
            }
        } else {
            (om, os) = unpack_bc_tail(mag, sgn, n, ws, qb, om, os);
        }
    }
    (om, os, wi)
}

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[cfg(test)]
pub(crate) fn unpack(
    t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    let (om, os, _) = unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0);
    (om, os)
}
