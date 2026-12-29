//! AVX2 (`X64V3Token`) unpack of [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf)
//! (`QSH-123`) using hoisted 64-bit magnitude + 128-bit sign windows and 1-lookup
//! `QUINARY_VALS` (`unpack_bc_fast`, matching `split_avx2.rs` to avoid XMM
//! roundtrips and per-group bounds checks). Bit-identical to scalar `unpack_bc`.

use super::coef::PK_GROUPS;
use super::ternary::{unpack_bc, unpack_bc_fast};
use archmage::prelude::*;

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `syms`
/// into zeroed `q[..nbc * 64]`. Returns `(om, os, si_used)`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    _t: X64V3Token,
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
    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os) = unpack_bc_fast::<false>(mag, sgn, n, &syms[si..], qb, om, os);
            } else {
                (om, os) = unpack_bc_fast::<true>(mag, sgn, n, &syms[si..], qb, om, os);
            }
        } else {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
        }
        si += n;
    }
    (om, os, si)
}
