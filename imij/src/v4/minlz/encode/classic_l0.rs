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

//! L0 / SuperFast encoder.
//!
//! Ports `encode_l0.go:encodeFastBlockGo` (for inputs > 64 KiB) and
//! `encode_l0.go:encodeFastBlockGo64K` (for inputs ≤ 64 KiB).

use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MAX_COPY3_OFFSET,
    MIN_COPY2_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::hash8;
use super::load_store::{
    INPUT_CANCEL_STEP, extend_match, extend_match_checked, input_progress, load32_candidate,
    load64_candidate, load64_window, match_back,
};

/// Entry point: dispatches on `src.len()`.  Returns the number of bytes
/// written into `dst` or `0` if the block is incompressible.
pub(super) fn encode_block<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    table32: &mut [u32; 1 << 13],
    table16: &mut [u16; 1 << 12],
    check: &mut F,
) -> Result<usize, crate::Error>
where
    F: FnMut() -> Result<(), crate::Error>,
{
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        Ok(0)
    } else if src.len() <= 65536 {
        table16.fill(0);
        Ok(encode_block_64k(dst, src, table16))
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
    table: &mut [u32; 1 << 13],
    check: &mut F,
) -> Result<usize, crate::Error>
where
    F: FnMut() -> Result<(), crate::Error>,
{
    const TABLE_BITS: u32 = 13;
    const SKIP_LOG: u32 = 5;

    // See classic_l1: exact-size monomorphization folds the block length and
    // many slice-end proofs. EXACT_LEN = 0 is the dynamic fallback.
    let len = if EXACT_LEN == 0 {
        src.len()
    } else {
        assert!(src.len() == EXACT_LEN);
        EXACT_LEN
    };
    let s_limit = len - INPUT_MARGIN;
    let dst_limit = len - (len >> 3) - 6;
    let mut next_emit = 0;
    let mut s = 1;
    let mut repeat = 1;
    let mut d = 0;
    let mut next_cancel = INPUT_CANCEL_STEP;

    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 5;
            if next_s > s_limit {
                break 'outer;
            }
            if CANCEL {
                input_progress(s, &mut next_cancel, check)?;
            }
            let min_src_pos = s as isize - MAX_COPY3_OFFSET as isize;
            // The fixed window covers positions s through s+12; next_s is at
            // least s+5 and remains below s_limit.
            let win: &[u8; 13] = src[s..s + 13].try_into().unwrap();
            let cv = load64_window(win, 0);
            let cv1 = load64_window(win, 1);
            let hash0 = hash8(cv, TABLE_BITS) as usize;
            let hash1 = hash8(cv1, TABLE_BITS) as usize;
            candidate = table[hash0] as usize;
            let candidate2 = table[hash1] as usize;
            table[hash0] = s as u32;
            table[hash1] = (s + 1) as u32;
            let cv2 = load64_window(win, 2);
            let hash2 = hash8(cv2, TABLE_BITS) as usize;

            // A repeat offset of one reuses bytes already present in cv1. Other
            // repeat offsets remain within the already emitted input prefix.
            let rep32 = if repeat == 1 {
                cv as u32
            } else {
                load32_candidate(src, ((s - repeat + 1) as u32) as usize)
            };
            if cv1 as u32 == rep32 {
                let mut base = s + 1;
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
                continue;
            }

            if candidate as isize >= min_src_pos && cv == load64_candidate(src, candidate) {
                break;
            }
            candidate = table[hash2] as usize;
            if candidate2 as isize > min_src_pos && cv1 == load64_candidate(src, candidate2) {
                table[hash2] = (s + 2) as u32;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u32;
            if candidate as isize >= min_src_pos + 2 && cv2 == load64_candidate(src, candidate) {
                s += 2;
                break;
            }
            s = next_s;
        }

        // No backward extension: Go's loop for it is disabled (`for false && ...`).
        let base = s;
        repeat = base - candidate;
        s = extend_match_checked::<CANCEL, _, _>(
            src,
            s + 8,
            candidate + 8,
            &mut next_cancel,
            check,
        )?;
        let length = s - base;

        if next_emit != base {
            if base - next_emit > MAX_COPY3_LITS || repeat < MIN_COPY2_OFFSET {
                if d + (base - next_emit) > dst_limit {
                    return Ok(0);
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                d += emit_copy(&mut dst[d..], repeat, length);
            } else if repeat <= MAX_COPY2_OFFSET {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            } else {
                d += emit_copy_lits3(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            d += emit_copy(&mut dst[d..], repeat, length);
        }

        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            if d > dst_limit {
                return Ok(0);
            }
            // Positions s - 2 and s both need eight bytes; the fixed window
            // proves s - 2 through s + 7 in-bounds once.
            let win: &[u8; 10] = src[s - 2..s + 8].try_into().unwrap();
            let m2_hash = hash8(load64_window(win, 0), TABLE_BITS) as usize;
            let x = load64_window(win, 2);
            let curr_hash = hash8(x, TABLE_BITS) as usize;
            candidate = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u32;
            table[curr_hash] = s as u32;
            // SAFETY: the table holds 0 or positions below s.
            if s - candidate > MAX_COPY3_OFFSET || x != load64_candidate(src, candidate) {
                s += 1;
                break;
            }
            repeat = s - candidate;
            let base = s;
            s = extend_match_checked::<CANCEL, _, _>(
                src,
                s + 8,
                candidate + 8,
                &mut next_cancel,
                check,
            )?;
            d += emit_copy(&mut dst[d..], repeat, s - base);
        }
    }

    if next_emit < len {
        if d + len - next_emit > dst_limit {
            return Ok(0);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    Ok(d)
}

/// SuperFast encoder for inputs ≤ 64 KiB (port of `encodeFastBlockGo64K`).
#[inline(never)]
fn encode_block_64k(dst: &mut [u8], src: &[u8], table: &mut [u16; 1 << 12]) -> usize {
    const TABLE_BITS: u32 = 12;
    const SKIP_LOG: u32 = 4;

    // Go's dstLimit is negative below 34 bytes. Every path then fails a dstLimit check: the
    // first copy has literals before it and an offset below MIN_COPY2_OFFSET.
    let Some(dst_limit) = (src.len() - (src.len() >> 4)).checked_sub(32) else {
        return 0;
    };
    let s_limit = src.len() - INPUT_MARGIN;
    let mut next_emit = 0;
    let mut s = 1;
    let mut repeat = 1;
    let mut d = 0;

    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            // The fixed window covers positions s through s+11; next_s is at
            // least s+4 and remains below s_limit.
            let win: &[u8; 12] = src[s..s + 12].try_into().unwrap();
            let cv = load64_window(win, 0);
            let cv1 = load64_window(win, 1);
            let hash0 = hash8(cv, TABLE_BITS) as usize;
            let hash1 = hash8(cv1, TABLE_BITS) as usize;
            candidate = table[hash0] as usize;
            let candidate2 = table[hash1] as usize;
            table[hash0] = s as u16;
            table[hash1] = (s + 1) as u16;
            let cv2 = load64_window(win, 2);
            let hash2 = hash8(cv2, TABLE_BITS) as usize;

            // A repeat offset of one reuses bytes already present in cv1. Other
            // repeat offsets remain within the already emitted input prefix.
            let rep32 = if repeat == 1 {
                cv as u32
            } else {
                load32_candidate(src, ((s - repeat + 1) as u32) as usize)
            };
            if (cv >> 8) as u32 == rep32 {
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
                continue;
            }

            // SAFETY for the loads below: the table holds 0 or positions ≤ s + 2 < s_limit.
            if cv == load64_candidate(src, candidate) {
                break;
            }
            candidate = table[hash2] as usize;
            if cv1 == load64_candidate(src, candidate2) {
                table[hash2] = (s + 2) as u16;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u16;
            if cv2 == load64_candidate(src, candidate) {
                s += 2;
                break;
            }
            s = next_s;
        }

        let base = s;
        repeat = base - candidate;
        s = extend_match(src, s + 8, candidate + 8);
        let length = s - base;

        if next_emit != base {
            if base - next_emit > MAX_COPY2_LITS || repeat < MIN_COPY2_OFFSET {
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
            if d > dst_limit {
                return 0;
            }
            // Positions s - 2 and s both need eight bytes; the fixed window
            // proves s - 2 through s + 7 in-bounds once.
            let win: &[u8; 10] = src[s - 2..s + 8].try_into().unwrap();
            let m2_hash = hash8(load64_window(win, 0), TABLE_BITS) as usize;
            let x = load64_window(win, 2);
            let curr_hash = hash8(x, TABLE_BITS) as usize;
            candidate = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u16;
            table[curr_hash] = s as u16;
            // SAFETY: the table holds 0 or positions below s.
            if x != load64_candidate(src, candidate) {
                s += 1;
                break;
            }
            repeat = s - candidate;
            let base = s;
            s = extend_match(src, s + 8, candidate + 8);
            d += emit_copy(&mut dst[d..], repeat, s - base);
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
