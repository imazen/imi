//! Wasm SIMD128 unpack of [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf)
//! (`QSH-123`) using hoisted 64-bit magnitude + 128-bit sign windows and 1-lookup
//! `QUINARY_VALS` (`unpack_bc_fast`, matching `split_wasm.rs`). Bit-identical to
//! scalar `unpack_bc`.

use super::coef::PK_GROUPS;
use super::ternary::{unpack_bc, unpack_bc_fast};
use archmage::prelude::*;

#[cold]
#[inline(never)]
fn unpack_bc_fast_full(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    syms: &[u8],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64) {
    unpack_bc_fast::<true>(mag, sgn, n, syms, qb, om, os)
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `syms`
/// into zeroed `q[..nbc * 64]`. Returns `(om, os, si_used)`.
#[arcane]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    _t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    syms: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    let (mut om, mut os) = (om, os);
    let mut si = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;
    let counts = &counts[..nbc];
    let qbs = &mut q.as_chunks_mut::<64>().0[..nbc];
    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb = &mut qbs[bc];
        if om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os) = unpack_bc_fast::<false>(mag, sgn, n, &syms[si..], qb, om, os);
            } else {
                (om, os) = unpack_bc_fast_full(mag, sgn, n, &syms[si..], qb, om, os);
            }
        } else {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
        }
        si += n;
    }
    (om, os, si)
}
