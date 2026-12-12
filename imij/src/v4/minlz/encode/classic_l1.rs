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

//! L1 / Fastest encoder.
//!
//! Ports `encode_l1.go:encodeBlockGo` (for inputs > 64 KiB) and
//! `encode_l1.go:encodeBlockGo64K` (for inputs ≤ 64 KiB).

use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY3_LITS, MAX_COPY3_OFFSET, MIN_COPY2_OFFSET,
    MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash5, hash6};
use super::load_store::{
    INPUT_CANCEL_STEP, extend_match, extend_match_checked, input_progress, load32_exact,
    load64_exact, match_back,
};

/// Entry point: dispatches on `src.len()`.  Returns the number of bytes
/// written into `dst` or `0` if the block is incompressible.
pub(super) fn encode_block<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    table32: &mut [u32; 1 << 15],
    table16_small: &mut [u16; SMALL_TABLE_SIZE],
    table16: &mut [u16; 1 << 13],
    check: &mut F,
) -> Result<usize, crate::Error>
where
    F: FnMut() -> Result<(), crate::Error>,
{
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return Ok(0);
    }
    if src.len() <= SMALL_TABLE_MAX_LEN {
        table16_small.fill(0);
        Ok(encode_block_64k::<SMALL_TABLE_SIZE>(
            dst,
            src,
            table16_small,
        ))
    } else if src.len() <= 65536 {
        table16.fill(0);
        Ok(encode_block_64k::<{ 1 << 13 }>(dst, src, table16))
    } else {
        table32.fill(0);
        if src.len() == 2 << 20 {
            encode_block_big_with::<{ 2 << 20 }, F, CANCEL>(dst, src, table32, check)
        } else {
            encode_block_big_with::<0, F, CANCEL>(dst, src, table32, check)
        }
    }
}

#[inline(never)]
fn encode_block_big_with<const EXACT_LEN: usize, F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u32; 1 << 15],
    check: &mut F,
) -> Result<usize, crate::Error>
where
    F: FnMut() -> Result<(), crate::Error>,
{
    const TABLE_BITS: u32 = 15;
    const SKIP_LOG: u32 = 6;

    // Most stream blocks have one exact power-of-two size. A monomorphized copy
    // for that size lets LLVM fold the length and many of the slice-end proofs.
    // EXACT_LEN = 0 is the dynamically sized fallback.
    let len = if EXACT_LEN == 0 {
        src.len()
    } else {
        assert!(src.len() == EXACT_LEN);
        EXACT_LEN
    };
    let s_limit = len - INPUT_MARGIN;
    let dst_limit = len - (len >> 5) - 6;
    let mut next_emit: usize = 0;
    let mut s: usize = 1;
    // SAFETY: s + 8 = 9 ≤ src.len() (caller ensures src.len() ≥ MIN_NON_LITERAL_BLOCK_SIZE = 16).
    let mut cv = load64_exact(src, s);
    let mut repeat: usize = 1;
    let mut d: usize = 0;
    let mut next_cancel = INPUT_CANCEL_STEP;

    'outer: loop {
        // Inner search loop — find a 4-byte match.
        let candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            if CANCEL {
                input_progress(s, &mut next_cancel, check)?;
            }
            let hash0 = hash6(cv, TABLE_BITS) as usize;
            let hash1 = hash6(cv >> 8, TABLE_BITS) as usize;
            let c0 = table[hash0] as usize;
            let c1 = table[hash1] as usize;
            table[hash0] = s as u32;
            table[hash1] = (s + 1) as u32;
            let hash2 = hash6(cv >> 16, TABLE_BITS) as usize;

            // Repeat check at offset +1.
            let prev = s.wrapping_sub(repeat).wrapping_add(1);
            if prev <= s {
                // At repeat offset one the probe is the low half of cv, which is
                // already loaded; other offsets remain in the emitted input prefix.
                let rep32 = if repeat == 1 {
                    cv as u32
                } else {
                    load32_exact(src, (prev as u32) as usize)
                };
                if ((cv >> 8) as u32) == rep32 {
                    let mut base = s + 1;
                    // Extend backwards.  base ≥ repeat at this point because
                    // base = s + 1 and we maintain `s ≥ repeat` after the
                    // first emit (repeat is updated to base - candidate ≤ base).
                    let back = match_back(
                        src,
                        base,
                        base - repeat,
                        (base - next_emit).min(base - repeat),
                    );
                    base -= back;
                    if d + (base - next_emit) > dst_limit {
                        return Ok(0);
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                    let cand = s - repeat + 4 + 1;
                    s = extend_match_checked::<CANCEL, _, _>(
                        src,
                        s + 4 + 1,
                        cand,
                        &mut next_cancel,
                        check,
                    )?;
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
                    cv = load64_exact(src, s);
                    continue;
                }
            }

            // SAFETY for the three load32s below: c{0,1,2} are previously
            // recorded `s` values (≤ current s) or 0; in either case
            // c + 4 ≤ s + 4 ≤ s_limit + 4 ≤ src.len().  c2 may equal `s`
            // or `s+1` after hash-collision with hash0/hash1 — that's a
            // legitimate self-referential RLE-style match, handled by the
            // decoder's forward-copy path.
            //
            // c1 is matched at s+1 and c2 at s+2, so each offset is bounded
            // at its own position.  An offset over MAX_COPY3_OFFSET would wrap
            // `encode_copy3`'s offset field (see `l1_max_copy3_offset_boundary`).
            if EXACT_LEN != 0 {
                // Table writes are at most len - 9: search writes are at s + 2
                // with s <= len - 12, and immediate-match writes at s < len - 8.
                assert!(c0 + 9 <= EXACT_LEN);
            }
            if c0 + MAX_COPY3_OFFSET >= s && (cv as u32) == load32_exact(src, c0) {
                candidate = c0;
                break;
            }
            let c2 = table[hash2] as usize;
            if EXACT_LEN != 0 {
                assert!(c1 + 9 <= EXACT_LEN);
            }
            if c1 + MAX_COPY3_OFFSET > s && ((cv >> 8) as u32) == load32_exact(src, c1) {
                table[hash2] = (s + 2) as u32;
                candidate = c1;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u32;
            if EXACT_LEN != 0 {
                assert!(c2 + 9 <= EXACT_LEN);
            }
            if c2 + MAX_COPY3_OFFSET >= s + 2 && ((cv >> 16) as u32) == load32_exact(src, c2) {
                candidate = c2;
                s += 2;
                break;
            }
            // SAFETY: next_s ≤ s_limit ⇒ next_s + 8 ≤ src.len().
            cv = load64_exact(src, next_s);
            s = next_s;
        }

        // Found a 4-byte match.  Extend backwards.
        let back = match_back(src, s, candidate, (s - next_emit).min(candidate));
        s -= back;
        let candidate_pos = candidate - back;
        let base = s;
        repeat = base - candidate_pos;

        // Extend forwards.
        s = extend_match_checked::<CANCEL, _, _>(
            src,
            s + 4,
            candidate_pos + 4,
            &mut next_cancel,
            check,
        )?;
        let length = s - base;

        if next_emit != base {
            let lit_count = base - next_emit;
            if lit_count > MAX_COPY3_LITS || repeat < MIN_COPY2_OFFSET {
                if d + (base - next_emit) > dst_limit {
                    return Ok(0);
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                d += emit_copy(&mut dst[d..], repeat, length);
            } else if repeat <= super::format::MAX_COPY2_OFFSET {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            } else {
                d += emit_copy_lits3(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            d += emit_copy(&mut dst[d..], repeat, length);
        }

        // Inner immediate-match loop.
        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            // SAFETY: s ≥ 5 (post-main-emit), s + 6 ≤ s_limit + 6 ≤ src.len().
            let x = load64_exact(src, s - 2);
            if d > dst_limit {
                return Ok(0);
            }
            let m2_hash = hash6(x, TABLE_BITS) as usize;
            let x_top = x >> 16;
            let curr_hash = hash6(x_top, TABLE_BITS) as usize;
            let cand = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u32;
            table[curr_hash] = s as u32;
            // SAFETY: cand was a previously recorded `s` value (< current s)
            // or 0; cand + 4 ≤ src.len().
            if EXACT_LEN != 0 {
                assert!(cand + 9 <= EXACT_LEN);
            }
            if s.saturating_sub(cand) > MAX_COPY3_OFFSET
                || (x_top as u32) != load32_exact(src, cand)
            {
                // SAFETY: s < s_limit ⇒ s + 1 + 8 ≤ src.len().
                cv = load64_exact(src, s + 1);
                s += 1;
                break;
            }
            repeat = s - cand;
            let base2 = s;
            s = extend_match_checked::<CANCEL, _, _>(
                src,
                s + 4,
                cand + 4,
                &mut next_cancel,
                check,
            )?;
            d += emit_copy(&mut dst[d..], repeat, s - base2);
        }
    }

    // emitRemainder
    if next_emit < len {
        if d + len - next_emit > dst_limit {
            return Ok(0);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    Ok(d)
}

/// Inputs up to this length use a [`SMALL_TABLE_SIZE`]-entry hash table.
const SMALL_TABLE_MAX_LEN: usize = 2 << 10;
/// Hash table entries for inputs up to [`SMALL_TABLE_MAX_LEN`] (2 KiB of
/// `u16`s).  Zeroing the full 16 KiB table would dominate the encode time
/// for such inputs, and most of it would stay empty.
const SMALL_TABLE_SIZE: usize = 1 << 10;

/// L1 encoder for inputs ≤ 64 KiB (port of `encodeBlockGo64K`), with a
/// `TABLE_SIZE`-entry hash table.
///
/// Go's `encodeBlockGo64K` always uses 8192 entries; small inputs use
/// [`SMALL_TABLE_SIZE`] instead (Go's amd64 assembly encoders also size the
/// table to the input).  Each size is a separate instantiation, so the hash
/// shift is a constant and table indexing needs no bounds checks.
#[inline(never)]
fn encode_block_64k<const TABLE_SIZE: usize>(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u16; TABLE_SIZE],
) -> usize {
    const { assert!(TABLE_SIZE.is_power_of_two()) };
    const SKIP_LOG: u32 = 5;

    let table_bits = TABLE_SIZE.trailing_zeros();
    let s_limit = src.len() - INPUT_MARGIN;
    let dst_limit = src.len() - (src.len() >> 5) - 6;
    let mut next_emit: usize = 0;
    let mut s: usize = 1;
    // SAFETY: src.len() ≥ MIN_NON_LITERAL_BLOCK_SIZE = 16 ⇒ s + 8 ≤ src.len().
    let mut cv = load64_exact(src, s);
    let mut repeat: usize = 1;
    let mut d: usize = 0;

    'outer: loop {
        let candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            let hash0 = hash5(cv, table_bits) as usize;
            let hash1 = hash5(cv >> 8, table_bits) as usize;
            let c0 = table[hash0] as usize;
            let c1 = table[hash1] as usize;
            table[hash0] = s as u16;
            table[hash1] = (s + 1) as u16;
            let hash2 = hash5(cv >> 16, table_bits) as usize;

            // Repeat check at offset +1.
            let prev = s.wrapping_sub(repeat).wrapping_add(1);
            if prev <= s {
                // At repeat offset one the probe is the low half of cv, which is
                // already loaded; other offsets remain in the emitted input prefix.
                let rep32 = if repeat == 1 {
                    cv as u32
                } else {
                    load32_exact(src, (prev as u32) as usize)
                };
                if ((cv >> 8) as u32) == rep32 {
                    let mut base = s + 1;
                    let back = match_back(
                        src,
                        base,
                        base - repeat,
                        (base - next_emit).min(base - repeat),
                    );
                    base -= back;
                    if d + (base - next_emit) > dst_limit {
                        return 0;
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                    let cand = s - repeat + 4 + 1;
                    s = extend_match(src, s + 4 + 1, cand);
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    cv = load64_exact(src, s);
                    continue;
                }
            }

            if (cv as u32) == load32_exact(src, c0) {
                candidate = c0;
                break;
            }
            let c2 = table[hash2] as usize;
            if ((cv >> 8) as u32) == load32_exact(src, c1) {
                table[hash2] = (s + 2) as u16;
                s += 1;
                candidate = c1;
                break;
            }
            table[hash2] = (s + 2) as u16;
            if ((cv >> 16) as u32) == load32_exact(src, c2) {
                s += 2;
                candidate = c2;
                break;
            }
            cv = load64_exact(src, next_s);
            s = next_s;
        }

        let back = match_back(src, s, candidate, (s - next_emit).min(candidate));
        s -= back;
        let candidate_pos = candidate - back;
        let base = s;
        repeat = base - candidate_pos;
        s = extend_match(src, s + 4, candidate_pos + 4);
        let length = s - base;

        if next_emit != base {
            let lit_count = base - next_emit;
            if lit_count > MAX_COPY2_LITS || repeat < MIN_COPY2_OFFSET {
                if d + (base - next_emit) > dst_limit {
                    return 0;
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                d += emit_copy(&mut dst[d..], repeat, length);
            } else {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            d += emit_copy(&mut dst[d..], repeat, length);
        }

        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            let x = load64_exact(src, s - 2);
            if d > dst_limit {
                return 0;
            }
            let m2_hash = hash5(x, table_bits) as usize;
            let x_top = x >> 16;
            let curr_hash = hash5(x_top, table_bits) as usize;
            let cand = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u16;
            table[curr_hash] = s as u16;
            if (x_top as u32) != load32_exact(src, cand) {
                cv = load64_exact(src, s + 1);
                s += 1;
                break;
            }
            repeat = s - cand;
            let base2 = s;
            s = extend_match(src, s + 4, cand + 4);
            d += emit_copy(&mut dst[d..], repeat, s - base2);
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit > dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}
