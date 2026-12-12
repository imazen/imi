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

//! The parser of LevelFastestSIMD, a port of `(*simdEncoder).encodeBlockGo` and
//! `encodeBlockGo64K` of Go's `encode_l1.go`.

use super::super::format::INPUT_MARGIN;
use super::super::hash::hash6;
use super::super::load_store::{
    INPUT_CANCEL_STEP, extend_match_checked, input_progress, load32, load32_candidate,
    load32_exact, load64, load64_exact, match_back,
};
use super::encode::Encoder;

/// A hash table entry: a position in the block.
pub(super) trait Entry: Copy + Default {
    fn new(s: usize) -> Self;
    fn get(self) -> usize;
}

impl Entry for u32 {
    #[inline(always)]
    fn new(s: usize) -> Self {
        s as u32
    }
    #[inline(always)]
    fn get(self) -> usize {
        self as usize
    }
}

impl Entry for u16 {
    #[inline(always)]
    fn new(s: usize) -> Self {
        s as u16
    }
    #[inline(always)]
    fn get(self) -> usize {
        self as usize
    }
}

impl<'a> Encoder<'a> {
    /// Parses src like Go's function `encodeBlockGo`, without its size and offset limits.
    pub(super) fn encode_block<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [u32; 1 << 15],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        table.fill(0);
        if src.len() == 2 << 20 {
            self.parse_block::<_, _, { 2 << 20 }, F, CANCEL>(src, table, check)
        } else {
            self.parse_block::<_, _, 0, F, CANCEL>(src, table, check)
        }
    }

    /// Parses src as [`Encoder::encode_block`] does, for blocks of at most 64 KB, with fewer and 16
    /// bit table entries.
    pub(super) fn encode_block_64k<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [u16; 1 << 14],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        table.fill(0);
        self.parse_block::<_, _, 0, F, CANCEL>(src, table, check)
    }

    /// The body of encode_block and encode_block_64k, which differ only in their tables.
    ///
    /// Its loads are unchecked, as Go's: src has more than MIN_SAVING bytes, s and the entries
    /// of the zeroed table stay at most s_limit, and candidates and repeat sources are below s.
    // Not inlined, see parse_fast.
    #[inline(never)]
    fn parse_block<E: Entry, const N: usize, const EXACT_LEN: usize, F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [E; N],
        check: &mut F,
    ) -> Result<(), crate::Error>
    where
        F: FnMut() -> Result<(), crate::Error>,
    {
        const SKIP_LOG: usize = 6;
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
        // SAFETY: src.len() > MIN_SAVING.
        let mut cv = load64_exact(src, s);
        let mut repeat = 1;
        let mut next_cancel = INPUT_CANCEL_STEP;
        'outer: loop {
            let mut candidate;
            loop {
                let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
                if next_s > s_limit {
                    break 'outer;
                }
                if CANCEL {
                    input_progress(s, &mut next_cancel, check)?;
                }
                let hash0 = hash6(cv, table_bits) as usize;
                let hash1 = hash6(cv >> 8, table_bits) as usize;
                candidate = table[hash0].get();
                let candidate2 = table[hash1].get();
                table[hash0] = E::new(s);
                table[hash1] = E::new(s + 1);
                let hash2 = hash6(cv >> 16, table_bits) as usize;

                // The probe stays in the already emitted input prefix.
                let rep32 = load32_candidate(src, ((s - repeat + CHECK_REP) as u32) as usize);
                if (cv >> (CHECK_REP * 8)) as u32 == rep32 {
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
                    // SAFETY: s < s_limit.
                    cv = load64_exact(src, s);
                    continue;
                }

                // SAFETY: the table holds 0 or positions below s_limit.
                if cv as u32 == load32_candidate(src, candidate) {
                    break;
                }
                candidate = table[hash2].get();
                // SAFETY: as candidate.
                if (cv >> 8) as u32 == load32_candidate(src, candidate2) {
                    table[hash2] = E::new(s + 2);
                    candidate = candidate2;
                    s += 1;
                    break;
                }
                table[hash2] = E::new(s + 2);
                // SAFETY: as above.
                if (cv >> 16) as u32 == load32_candidate(src, candidate) {
                    s += 2;
                    break;
                }
                // SAFETY: next_s <= s_limit.
                cv = load64_exact(src, next_s);
                s = next_s;
            }

            // SAFETY: candidate < s.
            let n = match_back(src, s, candidate, candidate.min(s - next_emit));
            (candidate, s) = (candidate - n, s - n);
            let mut base = s;
            repeat = base - candidate;
            s = extend_match_checked::<CANCEL, _, _>(
                src,
                s + 4,
                candidate + 4,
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
                // SAFETY: 4 < s < s_limit after a match; the table as above.
                let mut x = load64_exact(src, s - 2);
                let m2_hash = hash6(x, table_bits) as usize;
                x >>= 16;
                let curr_hash = hash6(x, table_bits) as usize;
                candidate = table[curr_hash].get();
                table[m2_hash] = E::new(s - 2);
                table[curr_hash] = E::new(s);
                if x as u32 != load32_candidate(src, candidate) {
                    cv = load64_exact(src, s + 1);
                    s += 1;
                    break;
                }
                repeat = s - candidate;
                base = s;
                s = extend_match_checked::<CANCEL, _, _>(
                    src,
                    s + 4,
                    candidate + 4,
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
