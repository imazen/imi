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

//! The parser of LevelSuperFastSIMD, a port of `(*simdEncoder).encodeFastBlockGo` and
//! `encodeFastBlockGo64K` of Go's `encode_l0.go`.

use super::super::format::INPUT_MARGIN;
use super::super::hash::hash8;
use super::super::load_store::{
    INPUT_CANCEL_STEP, extend_match_checked, input_progress, load32_candidate, load64,
    load64_candidate, load64_exact, match_back,
};
use super::encode::Encoder;
use super::parse_block::Entry;

#[inline(always)]
fn load64_win13(w: &[u8; 13], i: usize) -> u64 {
    u64::from_le_bytes(w[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn load64_win10(w: &[u8; 10], i: usize) -> u64 {
    u64::from_le_bytes(w[i..i + 8].try_into().unwrap())
}

impl<'a> Encoder<'a> {
    /// Parses src like Go's function `encodeFastBlockGo`, without its size and offset limits.
    pub(super) fn encode_fast_block<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [u32; 1 << 13],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        table.fill(0);
        if src.len() == 2 << 20 {
            self.parse_fast::<_, _, { 2 << 20 }, F, CANCEL>(src, table, check)
        } else {
            self.parse_fast::<_, _, 0, F, CANCEL>(src, table, check)
        }
    }

    /// Parses src as [`Encoder::encode_fast_block`] does, for blocks of at most 64 KB, with 16 bit
    /// table entries.
    pub(super) fn encode_fast_block_64k<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [u16; 1 << 13],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        table.fill(0);
        self.parse_fast::<_, _, 0, F, CANCEL>(src, table, check)
    }

    /// The body of encode_fast_block and encode_fast_block_64k, which differ only in their tables.
    ///
    /// Its loads are unchecked, as Go's: src has more than MIN_SAVING bytes, s and the entries
    /// of the zeroed table stay at most s_limit, and candidates and repeat sources are below s.
    // Not inlined into the callers, whose unwinding drops the table: a function with a landing
    // pad keeps a frame pointer on Windows, a register the loop needs.
    #[inline(never)]
    fn parse_fast<E: Entry, const N: usize, const EXACT_LEN: usize, F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [E; N],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        const SKIP_LOG: usize = 5;
        const CHECK_REP: usize = 1;
        assert!(src.len() > crate::v4::minlz::MIN_SAVING);
        let len = if EXACT_LEN == 0 {
            src.len()
        } else {
            assert!(src.len() == EXACT_LEN);
            EXACT_LEN
        };
        let table_bits = N.trailing_zeros();
        let s_limit = len - INPUT_MARGIN;
        let mut next_emit = 0;
        let mut s = 1;
        let mut repeat = 1;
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
                // s + 5 <= next_s <= s_limit, so s + 13 <= src.len(). Taking one
                // fixed-size window lets LLVM see that the three overlapping loads are
                // in-bounds without repeating a proof for each load.
                let win: &[u8; 13] = src[s..s + 13].try_into().unwrap();
                let cv = load64_win13(win, 0);
                let hash0 = hash8(cv, table_bits) as usize;
                let cv1 = load64_win13(win, 1);
                let hash1 = hash8(cv1, table_bits) as usize;
                candidate = table[hash0].get();
                let candidate2 = table[hash1].get();
                table[hash0] = E::new(s);
                table[hash1] = E::new(s + 1);
                let cv2 = load64_win13(win, 2);
                let hash2 = hash8(cv2, table_bits) as usize;
                // The repeat offset is at most the output, so at most s.
                let rep32 = load32_candidate(src, s - repeat + CHECK_REP);
                if cv1 as u32 == rep32 {
                    let mut base = s + CHECK_REP;
                    let i = base - repeat;
                    // SAFETY: i < base <= s + 1.
                    base -= match_back(src, base, i, i.min(base - next_emit));
                    let candidate = s - repeat + 4 + CHECK_REP;
                    s = extend_match_checked::<CANCEL, _, _>(
                        src,
                        s + 4 + CHECK_REP,
                        candidate,
                        &mut next_cancel,
                        check,
                    )?;
                    if self.fast(src, next_emit, base, s, repeat) {
                        self.put_lits(src, next_emit, base - next_emit);
                        let t = 1 | self.put_ll(base - next_emit);
                        if self.put_match(t, repeat, s - base) {
                            self.end_chunk();
                        }
                    } else {
                        self.emit_repeat_lits(&src[next_emit..base], s - base);
                        repeat = self.rep;
                    }
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    continue;
                }

                // SAFETY: the table holds 0 or positions below s_limit.
                if cv == load64_candidate(src, candidate) {
                    break;
                }
                candidate = table[hash2].get();
                // SAFETY: as candidate.
                if cv1 == load64_candidate(src, candidate2) {
                    table[hash2] = E::new(s + 2);
                    candidate = candidate2;
                    s += 1;
                    break;
                }
                table[hash2] = E::new(s + 2);
                // SAFETY: as above.
                if cv2 == load64_candidate(src, candidate) {
                    s += 2;
                    break;
                }
                s = next_s;
            }

            let mut base = s;
            repeat = base - candidate;
            s = extend_match_checked::<CANCEL, _, _>(
                src,
                s + 8,
                candidate + 8,
                &mut next_cancel,
                check,
            )?;
            if self.fast(src, next_emit, base, s, repeat) {
                let b = self.put_offset(repeat);
                self.put_bits(b);
                self.put_lits(src, next_emit, base - next_emit);
                let t = self.put_ll(base - next_emit);
                if self.put_match(t, repeat, s - base) {
                    self.end_chunk();
                }
            } else {
                self.emit_copy_lits(&src[next_emit..base], repeat, s - base);
                repeat = self.rep;
            }

            loop {
                next_emit = s;
                if s >= s_limit {
                    break 'outer;
                }
                // s < s_limit after a match, so the ten bytes from s - 2 through
                // s + 7 are in-bounds. One fixed window proves both overlapping loads.
                let win: &[u8; 10] = src[s - 2..s + 8].try_into().unwrap();
                let m2_hash = hash8(load64_win10(win, 0), table_bits) as usize;
                let x = load64_win10(win, 2);
                let curr_hash = hash8(x, table_bits) as usize;
                candidate = table[curr_hash].get();
                table[m2_hash] = E::new(s - 2);
                table[curr_hash] = E::new(s);
                if x != load64_candidate(src, candidate) {
                    s += 1;
                    break;
                }
                repeat = s - candidate;
                base = s;
                s = extend_match_checked::<CANCEL, _, _>(
                    src,
                    s + 8,
                    candidate + 8,
                    &mut next_cancel,
                    check,
                )?;
                if self.one_op(repeat, s - base) {
                    let b = self.put_offset(repeat);
                    self.put_bits(b);
                    if self.put_match(0, repeat, s - base) {
                        self.end_chunk();
                    }
                } else {
                    self.emit_copy(repeat, s - base);
                    repeat = self.rep;
                }
            }
        }

        if next_emit < len {
            self.emit_literals(&src[next_emit..]);
        }
        Ok(())
    }
}
