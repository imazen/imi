// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Safe unaligned little-endian loads and stores.
//!
//! The encoder algorithms maintain the same bounds invariants as upstream; these
//! slice conversions keep those invariants checked without `unsafe`. On little-endian
//! targets the conversions inline to unaligned integer loads/stores in optimized builds.

#[inline(always)]
pub(crate) fn load8(b: &[u8], i: usize) -> u8 {
    assert!(!b.is_empty());
    // Hot parser loads use the same in-range invariants as upstream's unchecked loads.
    // The clamp is compiled to a branchless cmov and is a no-op on every valid call;
    // unlike repeated slice indexing it gives LLVM enough information to drop the
    // per-load panic branches after the one length assertion above.
    b[i.min(b.len() - 1)]
}

#[inline(always)]
pub(crate) fn load32(b: &[u8], i: usize) -> u32 {
    assert!(b.len() >= 4);
    let i = i.min(b.len() - 4);
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn load64(b: &[u8], i: usize) -> u64 {
    assert!(b.len() >= 8);
    let i = i.min(b.len() - 8);
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// Loads eight bytes from a fixed-size window with a constant offset. The
/// compiler knows the fixed window length, so no runtime slice check remains.
#[inline(always)]
pub(crate) fn load64_window<const N: usize>(w: &[u8; N], i: usize) -> u64 {
    const { assert!(N >= 8) };
    assert!(i + 8 <= N);
    u64::from_le_bytes(w[i..i + 8].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn store8(b: &mut [u8], i: usize, v: u8) {
    b[i] = v;
}

#[inline(always)]
pub(crate) fn store16(b: &mut [u8], i: usize, v: u16) {
    b[i..i + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub(crate) fn store32(b: &mut [u8], i: usize, v: u32) {
    b[i..i + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub(crate) fn store64(b: &mut [u8], i: usize, v: u64) {
    b[i..i + 8].copy_from_slice(&v.to_le_bytes());
}

/// Input bytes of encode progress between cancellation checks.
pub(crate) const INPUT_CANCEL_STEP: usize = 256 * 1024;

/// Runs `check` when input position `pos` reaches the next cancellation boundary.
#[inline(always)]
pub(crate) fn input_progress<F, E>(
    pos: usize,
    next_check: &mut usize,
    check: &mut F,
) -> Result<(), E>
where
    F: FnMut() -> Result<(), E>,
{
    while pos >= *next_check {
        check()?;
        *next_check += INPUT_CANCEL_STEP;
    }
    Ok(())
}

/// [`extend_match`], then accounts for its input progress at cancellation
/// boundaries. Match extension is a tight eight-byte scan and even a full 8 MiB
/// match is far below the 20 ms cancellation budget; keeping the original
/// chunked scan phase and shape both preserves upstream bytes and avoids a
/// per-chunk branch in this hot loop. Every crossed boundary is checked when
/// the scan completes, before the parser emits or searches further input.
#[inline(always)]
pub(crate) fn extend_match_checked<const CANCEL: bool, F, E>(
    src: &[u8],
    s: usize,
    candidate: usize,
    next_check: &mut usize,
    check: &mut F,
) -> Result<usize, E>
where
    F: FnMut() -> Result<(), E>,
{
    let end = extend_match(src, s, candidate);
    if CANCEL {
        input_progress(end, next_check, check)?;
    }
    Ok(end)
}

/// Extends a match from s and candidate in u64 chunks. Returns the end position in
/// the forward (s) stream. Chunk iterators use the slice length as their loop bound,
/// avoiding a second data-dependent bounds proof for the candidate stream.
#[inline(always)]
pub(crate) fn extend_match(src: &[u8], s: usize, candidate: usize) -> usize {
    assert!(candidate < s && s <= src.len());
    // Give both streams the same logical length. The loop's own i+8<=n end
    // proof then covers both eight-byte loads, so the hot loop keeps upstream's
    // simple two-load/compare/step shape without per-load slice branches.
    let n = src.len() - s;
    let forward = &src[s..];
    let back = &src[candidate..candidate + n];
    let mut i = 0;
    while n - i >= 8 {
        let a = u64::from_le_bytes(forward[i..][..8].try_into().unwrap());
        let b = u64::from_le_bytes(back[i..][..8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return s + i + (diff.trailing_zeros() as usize >> 3);
        }
        i += 8;
    }
    s + i
}

/// Counts equal bytes immediately before positions a and b, up to max.
/// Reverse slice iterators carry their ends in iterator state instead of proving
/// every descending index in-bounds.
#[inline(always)]
pub(crate) fn match_back(src: &[u8], a: usize, b: usize, max: usize) -> usize {
    assert!(max <= b && max <= a && b < a && a <= src.len());
    let mut n = 0;
    // Equal-length reverse iterators share one induction/end test in LLVM.
    for (&x, &y) in src[a - max..a]
        .iter()
        .rev()
        .zip(src[b - max..b].iter().rev())
    {
        if x != y {
            break;
        }
        n += 1;
    }
    n
}

/// Candidate-load flavor. Valid candidates are in-bounds on every target.
/// Branchless clamps were tried as a bounds-proof hint, but the extra data
/// dependency cost more than the never-taken panic edge on both x86 and
/// AArch64, so candidate loads keep the exact upstream-shape form.
#[inline(always)]
pub(crate) fn load32_candidate(b: &[u8], i: usize) -> u32 {
    load32_exact(b, i)
}

/// Eight-byte counterpart of [`load32_candidate`].
#[inline(always)]
pub(crate) fn load64_candidate(b: &[u8], i: usize) -> u64 {
    load64_exact(b, i)
}

/// Load four bytes at a position the caller has proven in-range. Unlike [`load32`],
/// invalid input panics rather than clamping; the guard is a never-taken cold branch.
#[inline(always)]
pub(super) fn load32_exact(b: &[u8], i: usize) -> u32 {
    // Slice indexing is the one necessary safety proof. Table entries are u32 or
    // narrower, so LLVM can omit the overflow half of the range check in hot parsers.
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

/// Load eight bytes at a position the caller has proven in-range; see [`load32_exact`].
#[inline(always)]
pub(super) fn load64_exact(b: &[u8], i: usize) -> u64 {
    // As load32_exact, for eight bytes.
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
