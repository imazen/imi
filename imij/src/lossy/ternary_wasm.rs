//! Wasm SIMD128 unpack of [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf)
//! bit streams using hoisted 64-bit magnitude and 128-bit sign windows
//! (`ternary::unpack_bc_fast`) with branchless `ONE_ONLY_VALS` lookup for
//! pure-ternary `{0, ±1}` groups. Bit-identical to scalar [`super::ternary::unpack_bc`].

use super::coef::PK_GROUPS;
use super::ternary::{unpack_bc, unpack_bc_fast};
use archmage::prelude::*;

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn unpack_bc_fast_full(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    tris: &[u8],
    w2: &[u8],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    unpack_bc_fast::<true>(mag, sgn, n, tris, w2, qb, om, os)
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `tris`
/// and `w2` into zeroed `q[..nbc * 64]`. Returns `(om, os, ti_used, wi_used)`.
#[arcane]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    _t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    tris: &[u8],
    w2: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize, usize) {
    let (mut om, mut os) = (om, os);
    let mut ti = 0usize;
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
        let qb = &mut qbs[bc];
        let wi_used;
        if om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os, wi_used) =
                    unpack_bc_fast::<false>(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            } else {
                (om, os, wi_used) =
                    unpack_bc_fast_full(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            }
        } else {
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
        }
        ti += n;
        wi += wi_used;
    }
    (om, os, ti, wi)
}
