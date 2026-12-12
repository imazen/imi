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

//! Encode primitives: literal, repeat, copy1/2/3, fused copy2/3.
//!
//! Ported from `asm_none.go` (`emitLiteral`, `emitRepeat`, `emitCopy`,
//! `emitCopyLits2`, `emitCopyLits3`, `encodeCopy3`) and `encode.go`
//! (`encodeCopy2`).  These functions assume `dst` is large enough; the
//! caller pre-allocates `max_encoded_len(src.len()) + ENCODE_SLACK` bytes.

use super::format::{
    MAX_COPY1_OFFSET, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MIN_COPY2_OFFSET,
    MIN_COPY3_OFFSET, TAG_COPY1, TAG_COPY2, TAG_COPY2_FUSED, TAG_COPY3, TAG_LITERAL, TAG_REPEAT,
};
use super::load_store::{store32, store64};

/// Copy a literal run. Keep this as one memcpy-shaped call: LLVM and libc
/// already specialize the short, hot sizes better than a branch ladder here.
#[inline(always)]
fn copy_lit16(dst: &mut [u8], lit: &[u8]) {
    dst[..lit.len()].copy_from_slice(lit);
}

/// Write a literal chunk and return the number of bytes written.
///
/// Port of `asm_none.go:emitLiteral`.  `dst` must hold at least
/// `lit.len() + 4` bytes.
#[inline(always)]
pub(super) fn emit_literal(dst: &mut [u8], lit: &[u8]) -> usize {
    if lit.is_empty() {
        return 0;
    }
    let n = lit.len() - 1;
    // Literal headers are at most four bytes. The output allocation carries
    // ENCODE_SLACK, so write the full u32 once; the payload copy immediately
    // overwrites any padding inside the logical stream.
    let (word, header) = match n {
        0..=28 => (u32::from((n as u8) << 3 | TAG_LITERAL), 1),
        29..=284 => {
            let w = u32::from((29 << 3) | TAG_LITERAL) | u32::from((n - 29) as u8) << 8;
            (w, 2)
        }
        285..=65564 => {
            let n2 = (n - 29) as u32;
            ((u32::from((30 << 3) | TAG_LITERAL) | (n2 << 8)), 3)
        }
        65565..=16_777_244 => {
            let n2 = (n - 29) as u32;
            ((u32::from((31 << 3) | TAG_LITERAL) | (n2 << 8)), 4)
        }
        _ => panic!("literal block too long: {}", lit.len()),
    };
    store32(dst, 0, word);
    copy_lit16(&mut dst[header..header + lit.len()], lit);
    header + lit.len()
}

/// Write a repeat chunk and return the number of bytes written.
///
/// Port of `asm_none.go:emitRepeat`.
#[inline]
pub(super) fn emit_repeat(dst: &mut [u8], length: usize) -> usize {
    debug_assert!(length > 0, "emit_repeat length must be > 0");
    // As with literal headers, the ENCODE_SLACK bytes make one full-width
    // little-endian write safe; only its logical prefix is part of the stream.
    if length < 30 {
        store32(dst, 0, u32::from(((length - 1) as u8) << 3 | TAG_REPEAT));
        return 1;
    }
    let length = length - 30;
    if length < 256 {
        store32(
            dst,
            0,
            u32::from((29 << 3) | TAG_REPEAT) | u32::from(length as u8) << 8,
        );
        return 2;
    }
    if length < 65536 {
        store32(
            dst,
            0,
            ((30 << 3) | TAG_REPEAT) as u32 | (length as u32) << 8,
        );
        return 3;
    }
    store32(
        dst,
        0,
        ((31 << 3) | TAG_REPEAT) as u32 | (length as u32) << 8,
    );
    4
}
/// Write a Copy2 chunk (no fused literals).
///
/// Port of `encode.go:encodeCopy2`.  Requires `offset ∈ [64, 65599]`,
/// `length >= 4`.
#[inline]
pub(super) fn encode_copy2(dst: &mut [u8], offset: usize, length: usize) -> usize {
    debug_assert!((MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&offset));
    debug_assert!(length >= 4);
    let length = length - 4;
    let offset_field = (offset - MIN_COPY2_OFFSET) as u64;
    // Copy2 is at most six bytes. Write all eight slack-covered bytes in one
    // store; bytes after the logical prefix are overwritten by the next token
    // or ignored at the end of the block.
    if length <= 60 {
        let x = u64::from(((length as u8) << 2) | TAG_COPY2) | offset_field << 8;
        store64(dst, 0, x);
        return 3;
    }
    let length = length - 60;
    if length < 256 {
        let x = u64::from((61 << 2) | TAG_COPY2) | offset_field << 8 | (length as u64) << 24;
        store64(dst, 0, x);
        return 4;
    }
    if length < 65536 {
        let x = u64::from((62 << 2) | TAG_COPY2) | offset_field << 8 | (length as u64) << 24;
        store64(dst, 0, x);
        return 5;
    }
    let x = u64::from((63 << 2) | TAG_COPY2) | offset_field << 8 | (length as u64) << 24;
    store64(dst, 0, x);
    6
}
/// Encode a Copy3 chunk with `lits` fused literals (0..=3).
///
/// Port of `asm_none.go:encodeCopy3`.  Does *not* write the literal bytes;
/// the caller is responsible for appending them after the returned tag.
#[inline]
fn encode_copy3(dst: &mut [u8], offset: usize, length: usize, lits: usize) -> usize {
    debug_assert!(offset >= MIN_COPY3_OFFSET);
    debug_assert!(length >= 4);
    debug_assert!(lits <= MAX_COPY3_LITS);
    let length = length - 4;
    let mut encoded: u32 =
        ((offset - MIN_COPY3_OFFSET) as u32) << 11 | TAG_COPY3 as u32 | ((lits as u32) << 3);
    // Copy3 is at most seven bytes, likewise covered by one slack-covered
    // eight-byte write.
    if length <= 60 {
        encoded |= (length as u32) << 5;
        store64(dst, 0, u64::from(encoded));
        return 4;
    }
    let length = length - 60;
    if length < 256 {
        encoded |= 61 << 5;
        store64(dst, 0, u64::from(encoded) | (length as u64) << 32);
        return 5;
    }
    if length < 65536 {
        encoded |= 62 << 5;
        store64(dst, 0, u64::from(encoded) | (length as u64) << 32);
        return 6;
    }
    encoded |= 63 << 5;
    store64(dst, 0, u64::from(encoded) | (length as u64) << 32);
    7
}
/// Write a copy chunk (Copy1/Copy2/Copy3) using the smallest encoding that
/// fits the given `(offset, length)`.
///
/// Port of `asm_none.go:emitCopy`.
#[inline]
pub(super) fn emit_copy(dst: &mut [u8], offset: usize, length: usize) -> usize {
    debug_assert!(offset > 0 && offset <= super::format::MAX_COPY3_OFFSET);
    debug_assert!(length >= 4);

    if offset > MAX_COPY2_OFFSET {
        return encode_copy3(dst, offset, length, 0);
    }
    if offset <= MAX_COPY1_OFFSET {
        let off = offset - 1;
        if length < 15 + 4 {
            let x = ((off as u16) << 6) | (((length - 4) as u16) << 2) | TAG_COPY1 as u16;
            store32(dst, 0, u32::from(x));
            return 2;
        }
        if length < 256 + 18 {
            let x = ((off as u16) << 6) | ((15u16) << 2) | TAG_COPY1 as u16;
            store32(dst, 0, u32::from(x) | u32::from((length - 18) as u8) << 16);
            return 3;
        }
        // Long copy: emit a maximum-length Copy1 (value 14 ⇒ length 18) and
        // chain the remainder via a Repeat.
        let x = ((off as u16) << 6) | ((14u16) << 2) | TAG_COPY1 as u16;
        store32(dst, 0, u32::from(x));
        return 2 + emit_repeat(&mut dst[2..], length - 18);
    }
    encode_copy2(dst, offset, length)
}

/// Emit a Copy2 chunk fused with 1..=4 literals.
///
/// `lits.len()` must be in `1..=MAX_COPY2_LITS`.  `offset` must lie in
/// `[MIN_COPY2_OFFSET, MAX_COPY2_OFFSET]`.  Long copies (length > 11) are
/// emitted as fused-Copy2 + Repeat.
#[inline]
pub(super) fn emit_copy_lits2(dst: &mut [u8], lits: &[u8], offset: usize, length: usize) -> usize {
    debug_assert!((MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&offset));
    debug_assert!(!lits.is_empty() && lits.len() <= MAX_COPY2_LITS);
    debug_assert!(length >= 4);

    let off_field = (offset - MIN_COPY2_OFFSET) as u16;
    let raw_len = length - 4;
    const COPY2_LIT_MAX_LEN_RAW: usize = super::format::COPY2_LIT_MAX_LEN - 4;

    if raw_len > COPY2_LIT_MAX_LEN_RAW {
        // Emit the maximum-length fused Copy2 and chain a Repeat.
        let tag = TAG_COPY2_FUSED
            | (((COPY2_LIT_MAX_LEN_RAW) as u8) << 5)
            | (((lits.len() - 1) as u8) << 3);
        store32(dst, 0, u32::from(tag) | u32::from(off_field) << 8);
        copy_lit16(&mut dst[3..3 + lits.len()], lits);
        let n = 3 + lits.len();
        return n + emit_repeat(&mut dst[n..], raw_len - COPY2_LIT_MAX_LEN_RAW);
    }

    let tag = TAG_COPY2_FUSED | ((raw_len as u8) << 5) | (((lits.len() - 1) as u8) << 3);
    store32(dst, 0, u32::from(tag) | u32::from(off_field) << 8);
    copy_lit16(&mut dst[3..3 + lits.len()], lits);
    3 + lits.len()
}

/// Return the number of bytes [`emit_literal`] would use for a literal of
/// length `n` (the header only, not the payload).  Port of
/// `encode.go:emitLiteralSizeN`.
#[inline]
pub(super) fn emit_literal_size_n(n: usize) -> usize {
    if n == 0 {
        0
    } else if n <= 29 {
        1
    } else if n <= 29 + (1 << 8) {
        2
    } else if n <= 29 + (1 << 16) {
        3
    } else {
        4
    }
}

/// Return the encoded size of an [`emit_repeat`] call.  Port of
/// `encode_l3.go:emitRepeatSize`.
#[inline]
pub(super) fn emit_repeat_size(length: usize) -> usize {
    if length == 0 {
        return 0;
    }
    if length <= 29 {
        return 1;
    }
    let length = length - 29;
    if length <= 256 {
        return 2;
    }
    if length <= 65536 {
        return 3;
    }
    4
}

/// Return the encoded size of an [`encode_copy2`] call (no literals).
/// Port of `encode_l3.go:emitCopy2Size`.
#[inline]
pub(super) fn emit_copy2_size(length: usize) -> usize {
    let length = length - 4;
    if length <= 60 {
        return 3;
    }
    let length = length - 60;
    if length < 256 {
        return 4;
    }
    if length < 65536 {
        return 5;
    }
    6
}

/// Return the encoded size of an [`emit_copy`] call.  Port of
/// `encode_l3.go:emitCopySize`.
#[inline]
pub(super) fn emit_copy_size(offset: usize, length: usize) -> usize {
    if offset > 65536 + 63 {
        // Copy3: 4-byte head + 0..3 extra length bytes.
        if length <= 64 {
            return 4;
        }
        let extra = length - 64;
        4 + ((usize::BITS - extra.leading_zeros()) as usize).div_ceil(8)
    } else if offset <= MAX_COPY1_OFFSET {
        if length <= 18 {
            2
        } else if length < 18 + 256 {
            3
        } else {
            2 + emit_repeat_size(length - 18)
        }
    } else {
        emit_copy2_size(length)
    }
}

/// Emit a Copy3 chunk fused with 1..=3 literals.
///
/// `lits.len()` must be in `1..=MAX_COPY3_LITS`.
#[inline]
pub(super) fn emit_copy_lits3(dst: &mut [u8], lits: &[u8], offset: usize, length: usize) -> usize {
    debug_assert!(offset >= MIN_COPY3_OFFSET);
    debug_assert!(!lits.is_empty() && lits.len() <= MAX_COPY3_LITS);
    let n = encode_copy3(dst, offset, length, lits.len());
    copy_lit16(&mut dst[n..n + lits.len()], lits);
    n + lits.len()
}
