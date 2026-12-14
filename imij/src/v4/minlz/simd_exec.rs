// Pure-safe (`#![forbid(unsafe_code)]`) MinLZ v1.1 SIMD stats & chunk execution kernels.
// - x86_64 AVX-512 (`X64V4xToken` via `archmage::attune`): 64-op batched expansion + stats
// - x86_64 AVX2 (`X64V3Token` via `archmage::attune`): 8-op batched unrolled execution + stats
// - aarch64 NEON (`NeonToken` via `archmage::attune`): 8-op batched unrolled execution + stats
// - wasm32 WASM128 (`Wasm128Token` via `archmage::attune`): 8-op batched unrolled execution + stats
// - Portable safe fallback + exact tail/head executor.

use super::simd_decode::Chunk;
use super::{MAX_LEN, OFF_TAB};
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use archmage::SimdToken;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use archmage::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Tier {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx512(archmage::X64V4xToken),
    #[cfg(target_arch = "x86_64")]
    Avx2(archmage::X64V3Token),
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon(archmage::NeonToken),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128(archmage::Wasm128Token),
}

impl Tier {
    pub(super) fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = archmage::X64V4xToken::summon() {
            return Tier::Avx512(tok);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = archmage::X64V3Token::summon() {
            return Tier::Avx2(tok);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = archmage::NeonToken::summon() {
            return Tier::Neon(tok);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = archmage::Wasm128Token::summon() {
            return Tier::Wasm128(tok);
        }
        Tier::Portable
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Tier::Portable => "portable",
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512(_) => "avx512-safe",
            #[cfg(target_arch = "x86_64")]
            Tier::Avx2(_) => "avx2-safe",
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon(_) => "neon-safe",
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Tier::Wasm128(_) => "wasm128-safe",
        }
    }

    pub(super) fn exec(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk<'_>,
        n: usize,
        st: &mut [usize; 4],
    ) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512(tok) => {
                let many_esc = c.n_esc * 8 >= c.n_tok;
                match (many_esc, c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_v4x::<true, false, ESC_WIDE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (true, _, false) => exec_v4x::<false, false, ESC_WIDE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, true, true) => exec_v4x::<true, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, true, false) => exec_v4x::<false, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, false, true) => exec_v4x::<true, false, ESC_BRANCH>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, false, false) => exec_v4x::<false, false, ESC_BRANCH>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                }
            }
            #[cfg(target_arch = "x86_64")]
            Tier::Avx2(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_avx2::<true, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (true, false) => exec_batch_avx2::<true, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, true) => exec_batch_avx2::<false, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, false) => exec_batch_avx2::<false, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
            },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_neon::<true, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (true, false) => exec_batch_neon::<true, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, true) => exec_batch_neon::<false, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, false) => exec_batch_neon::<false, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
            },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Tier::Wasm128(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_wasm::<true, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (true, false) => exec_batch_wasm::<true, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, true) => exec_batch_wasm::<false, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, false) => exec_batch_wasm::<false, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
            },
            Tier::Portable => exec_go(dst, lits, c, n, st),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub(super) fn exec_flat(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk<'_>,
        k0: usize,
        k: usize,
        cur: [usize; 4],
        st: &mut [usize; 4],
    ) {
        let n = k - k0;
        let tok_s = &c.tok[k0..];
        let ll_s = &c.ll[cur[0]..];
        let offc_s = &c.offc[cur[1]..];
        let esc_s = &c.esc[cur[2]..];
        let pos = cur[3];
        match self {
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512(tok) => {
                let many_esc = c.n_esc * 8 >= c.n_tok;
                match (many_esc, c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_v4x::<true, true, ESC_WIDE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (true, _, false) => exec_v4x::<false, true, ESC_WIDE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, true, true) => exec_v4x::<true, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, true, false) => exec_v4x::<false, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, false, true) => exec_v4x::<true, true, ESC_BRANCH>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, false, false) => exec_v4x::<false, true, ESC_BRANCH>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                }
            }
            #[cfg(target_arch = "x86_64")]
            Tier::Avx2(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_avx2::<true, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (true, false) => exec_batch_avx2::<true, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, true) => exec_batch_avx2::<false, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, false) => exec_batch_avx2::<false, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
            },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_neon::<true, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (true, false) => exec_batch_neon::<true, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, true) => exec_batch_neon::<false, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, false) => exec_batch_neon::<false, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
            },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Tier::Wasm128(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => exec_batch_wasm::<true, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (true, false) => exec_batch_wasm::<true, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, true) => exec_batch_wasm::<false, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, false) => exec_batch_wasm::<false, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
            },
            Tier::Portable => exec_flat_go(dst, lits, c, k0, k, cur, st),
        }
    }
}

#[inline(always)]
pub(super) fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn load256(b: &[u8], i: usize) -> [u8; 32] {
    b[i..i + 32].try_into().unwrap()
}

#[inline(always)]
fn store256(b: &mut [u8], i: usize, v: [u8; 32]) {
    b[i..i + 32].copy_from_slice(&v);
}

#[inline(always)]
fn raw_bits(raw: &[u8], pos: usize, nb: usize) -> usize {
    ((load64(raw, pos >> 3) >> (pos & 7)) & ((1u64 << nb) - 1)) as usize
}

// ============================================================================
// Stream statistics (AVX-512 / NEON / SWAR)
// ============================================================================

const LO: u64 = 0x0101010101010101;
const LO7: u64 = 0x7f7f7f7f7f7f7f7f;
const HI: u64 = 0x8080808080808080;

pub(super) fn tok_stats(tier: Tier, tok: &[u8]) -> (usize, usize, usize, usize, bool) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512(t) if !tok.is_empty() => {
            let (out, lit2, rep, esc4, ok) = tok_stats_v4x(t, tok);
            return (out, lit2 >> 1, tok.len() - rep, esc4 >> 2, ok);
        }
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(t) if tok.len() >= 32 => {
            let n = tok.len() & !31;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = tok_stats_avx2(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if tok.len() >= 16 => {
            let n = tok.len() & !15;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = tok_stats_neon(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if tok.len() >= 16 => {
            let n = tok.len() & !15;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = tok_stats_wasm(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        _ => {}
    }
    let (mut out, mut n_lit, mut n_rep, mut n_esc, mut i) = (0, 0, 0, 0, 0);
    let mut bad = 0u64;
    while i + 8 <= tok.len() {
        let x = load64(tok, i);
        n_lit += (x & (LO << 1)).count_ones() as usize;
        n_rep += (x & LO).count_ones() as usize;
        n_esc += (x & (x << 5) & HI).count_ones() as usize;
        bad |= x & ((x & 0x7878787878787878) + 0x7878787878787878);
        let y = (x >> 2) & 0x3f3f3f3f3f3f3f3f;
        let y = (y & 0x00ff00ff00ff00ff) + ((y >> 8) & 0x00ff00ff00ff00ff);
        out += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &b in &tok[i..] {
        out += usize::from(b >> 2);
        n_lit += usize::from((b >> 1) & 1);
        n_rep += usize::from(b & 1);
        n_esc += usize::from((b >> 7) & (b >> 2) & 1);
        bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
    }
    (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0)
}

pub(super) fn ll_stats(tier: Tier, ll: &[u8]) -> (usize, usize, bool) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512(t) if !ll.is_empty() => return ll_stats_v4x(t, ll),
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(t) if ll.len() >= 32 => {
            let n = ll.len() & !31;
            let (mut sum, mut n_esc, ok) = ll_stats_avx2(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if ll.len() >= 16 => {
            let n = ll.len() & !15;
            let (mut sum, mut n_esc, ok) = ll_stats_neon(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if ll.len() >= 16 => {
            let n = ll.len() & !15;
            let (mut sum, mut n_esc, ok) = ll_stats_wasm(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        _ => {}
    }
    let (mut sum, mut n_esc, mut i) = (0, 0, 0);
    let mut bad = 0u64;
    while i + 8 <= ll.len() {
        let x = load64(ll, i);
        let z = x ^ 0x2121212121212121;
        n_esc += (!(((z & LO7) + LO7) | z) & HI).count_ones() as usize;
        bad |= !(((x & LO7) + LO7) | x) | ((x & LO7) + 0x5e5e5e5e5e5e5e5e) | x;
        let y = (x & 0x00ff00ff00ff00ff) + ((x >> 8) & 0x00ff00ff00ff00ff);
        sum += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &v in &ll[i..] {
        sum += usize::from(v);
        if usize::from(v) == MAX_LEN + 1 {
            n_esc += 1;
        }
        if usize::from(v.wrapping_sub(1)) > MAX_LEN {
            bad = HI;
        }
    }
    (sum, n_esc, bad & HI == 0)
}

pub(super) fn off_stats(tier: Tier, offc: &[u8]) -> (usize, bool) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512(t) if !offc.is_empty() => {
            let (sum, zeros, ok) = off_stats_v4x(t, offc);
            return (sum + zeros - offc.len(), ok);
        }
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(t) if offc.len() >= 32 => {
            let n = offc.len() & !31;
            let (mut bits, ok) = off_stats_avx2(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if offc.len() >= 16 => {
            let n = offc.len() & !15;
            let (mut bits, ok) = off_stats_neon(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if offc.len() >= 16 => {
            let n = offc.len() & !15;
            let (mut bits, ok) = off_stats_wasm(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        _ => {}
    }
    let (mut n, mut i) = (0, 0);
    let mut bad = 0u64;
    while i + 8 <= offc.len() {
        let x = load64(offc, i);
        bad |= !(((x & LO7) + LO7) | x) | (x & ((x & LO7) + 0x5050505050505050));
        let y = (x >> 3) & 0x1f1f1f1f1f1f1f1f;
        n += (y.wrapping_mul(0x0101010101010101) >> 56) as usize;
        n -= ((((y & LO7) + LO7) | y) & HI).count_ones() as usize;
        i += 8;
    }
    for &s in &offc[i..] {
        n += (OFF_TAB[usize::from(s)] >> 24) as usize;
        if s.wrapping_sub(1) >= 175 {
            bad = HI;
        }
    }
    (n, bad & HI == 0)
}

// ============================================================================
// Portable & Exact Executors
// ============================================================================

fn delta_ref(lv: &mut [u8; 32], dst: &[u8], d: usize, r: usize) {
    if r >= 32 {
        for (v, x) in lv.iter_mut().zip(load256(dst, d - r)) {
            *v = v.wrapping_add(x);
        }
        return;
    }
    let (rs, r) = (d - r, r.max(1));
    let mut k = 0;
    for v in lv.iter_mut() {
        *v = v.wrapping_add(dst[rs + k]);
        k += 1;
        if k == r {
            k = 0;
        }
    }
}

fn exec_go(dst: &mut [u8], lits: &[u8], c: &Chunk<'_>, n: usize, st: &mut [usize; 4]) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi, mut pos) = (0, 0, 0, 0);
    for &t in &c.tok[..n] {
        let lit = (usize::from(t) >> 1) & 1;
        let nrep = (usize::from(t) & 1) ^ 1;
        let mut ll = usize::from(c.ll[li]) & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[usize::from(c.offc[oi])];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            delta_ref(&mut lv, dst, d, last.min(d));
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += usize::from(c.esc[gi]);
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let r = last.min(d);
        let mut ml = usize::from(t >> 2);
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r < ml.min(MAX_LEN) {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        } else {
            for j in (0..ml.max(1)).step_by(32) {
                store256(dst, d + j, load256(dst, d - r + j));
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

#[allow(clippy::too_many_arguments)]
fn exec_flat_go(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk<'_>,
    k0: usize,
    k: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k0..k] {
        let lit = (usize::from(t) >> 1) & 1;
        let nrep = (usize::from(t) & 1) ^ 1;
        let mut ll = usize::from(c.ll[li]) & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[usize::from(c.offc[oi])];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            let rf = load256(dst, d - last.max(MAX_LEN).min(d));
            for (v, r) in lv.iter_mut().zip(rf) {
                *v = v.wrapping_add(r);
            }
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += usize::from(c.esc[gi]);
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let mut ml = usize::from(t >> 2);
        let r = last.max(ml.min(MAX_LEN)).min(d);
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
        }
        for j in (0..ml.max(1)).step_by(32) {
            store256(dst, d + j, load256(dst, d - r + j));
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

pub(super) fn exec_exact(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk<'_>,
    k: usize,
    end: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k..end] {
        if t & 2 != 0 {
            let mut ll = usize::from(c.ll[li]);
            li += 1;
            if ll > MAX_LEN {
                ll += usize::from(c.esc[gi]);
                gi += 1;
            }
            dst[d..d + ll].copy_from_slice(&lits[l..l + ll]);
            let r = if c.flat {
                last.max(MAX_LEN).min(d)
            } else {
                last.min(d)
            };
            if c.delta && r > 0 {
                for j in 0..ll.min(32) {
                    dst[d + j] = dst[d + j].wrapping_add(dst[d - r + j % r]);
                }
            }
            d += ll;
            l += ll;
        }
        if t & 1 == 0 {
            let ot = OFF_TAB[usize::from(c.offc[oi])];
            oi += 1;
            let nb = (ot >> 24) as usize;
            last = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
            pos += nb;
        }
        let mut ml = usize::from(t >> 2);
        let r = if c.flat {
            last.max(ml.min(MAX_LEN)).min(d)
        } else {
            last.min(d)
        };
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r >= ml {
            dst.copy_within(d - r..d - r + ml, d);
        } else {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

// ============================================================================
// Pure-safe AVX-512 (X64V4xToken) Batched 64-op Executor + Stream Stats
// ============================================================================

#[cfg(target_arch = "x86_64")]
const ESC_BRANCH: u8 = 0;
#[cfg(target_arch = "x86_64")]
const ESC_NONE: u8 = 1;
#[cfg(target_arch = "x86_64")]
const ESC_WIDE: u8 = 2;

#[cfg(target_arch = "x86_64")]
const BATCH: usize = 64;

#[cfg(target_arch = "x86_64")]
static PERM_TAB_X86: [[u8; 32]; 64] = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 0;
    while r < 64 {
        let p = if r == 0 {
            1
        } else if r > MAX_LEN {
            MAX_LEN
        } else {
            r
        };
        let mut i = 0;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Batch512 {
    llx: [u8; BATCH],
    offx: [u32; BATCH],
    llw: [u16; BATCH],
    mlw: [u16; BATCH],
}

#[cold]
#[inline(never)]
fn cold_hint() {}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn tok_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut out, mut lit, mut rep, mut esc) = (zero, zero, zero, zero);
    let (m3f, m4, m2, m1) = (
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(4),
        _mm512_set1_epi8(2),
        _mm512_set1_epi8(1),
    );
    let max_v = _mm512_set1_epi8(135u8 as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    (
        _mm512_reduce_add_epi64(out) as usize,
        _mm512_reduce_add_epi64(lit) as usize,
        _mm512_reduce_add_epi64(rep) as usize,
        _mm512_reduce_add_epi64(esc) as usize,
        bad == 0,
    )
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn ll_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let c33 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c33) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c33) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn off_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let (c175, m1f) = (_mm512_set1_epi8(175u8 as i8), _mm512_set1_epi8(0x1f));
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_testn_epi8_mask(x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c175) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_mask_testn_epi8_mask(kv, x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c175) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn exec_v4x<const DELTA: bool, const FLAT: bool, const ESC: u8>(
    _t: X64V4xToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut s_pos = pos;

    // Hoisted opaque zero avoids Zen 4/5 zero-masking vpexpandb dependency penalty!
    let z0 = core::hint::black_box(_mm512_setzero_si512());
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi32(-1);
    let (c1, c2, c1f) = (
        _mm512_set1_epi32(0x01010101),
        _mm512_set1_epi32(0x02020202),
        _mm512_set1_epi32(0x1f1f1f1f),
    );
    let (c7, c8, c15) = (
        _mm512_set1_epi32(7),
        _mm512_set1_epi32(8),
        _mm512_set1_epi32(15),
    );
    let c32 = _mm512_set1_epi32(MAX_LEN as i32);
    let c33_8 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let c132_8 = _mm512_set1_epi8(132u8 as i8);
    let cff16 = _mm512_set1_epi16(0xff);
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let gidx = _mm512_maskz_mov_epi32(0xff00, c2);
    let c0123 = _mm512_set1_epi32(0x03020100);
    let lowb = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
    ));
    let mut carry = _mm512_set1_epi32(last as i32);
    let raise = FLAT && !DELTA;
    let wide = ESC == ESC_WIDE;

    let mut x = Batch512 {
        llx: [0; BATCH],
        offx: [0; BATCH],
        llw: [0; BATCH],
        mlw: [0; BATCH],
    };

    macro_rules! ld32 {
        ($slice:expr, $idx:expr) => {{
            let a: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            _mm256_loadu_si256(a)
        }};
    }
    macro_rules! st32 {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let a: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            _mm256_storeu_si256(a, __v);
        }};
    }
    macro_rules! ld64 {
        ($slice:expr, $idx:expr) => {{
            let a: &[u8; 64] = $slice[$idx..$idx + 64].try_into().unwrap();
            _mm512_loadu_si512(a)
        }};
    }
    macro_rules! st64 {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let a: &mut [u8; 64] = (&mut $slice[$idx..$idx + 64]).try_into().unwrap();
            _mm512_storeu_si512(a, __v);
        }};
    }
    macro_rules! pattern32 {
        ($r:expr, $src:expr) => {{
            let row = _mm256_loadu_si256(&PERM_TAB_X86[$r]);
            _mm256_permutexvar_epi8(row, ld32!(dst, $src))
        }};
    }

    while ti < n {
        let mut omax = carry;
        let m = (n - ti).min(BATCH);
        let kv = _bzhi_u64(u64::MAX, m as u32);
        let tok_b: &[u8; 64] = tok[ti..ti + 64].try_into().unwrap();
        let tokv = _mm512_maskz_mov_epi8(kv, _mm512_loadu_si512(tok_b));
        let k_lit = _mm512_test_epi8_mask(tokv, c2);
        let k_new = _mm512_mask_testn_epi8_mask(kv, tokv, c1);

        let ll_src = _mm512_xor_si512(ld64!(ll, li), z0);
        let l_vec = _mm512_mask_expand_epi8(z0, k_lit, ll_src);
        li += k_lit.count_ones() as usize;

        if wide {
            let a = _mm512_cmpeq_epi8_mask(l_vec, c33_8);
            let b = _mm512_cmpge_epu8_mask(tokv, c132_8);
            macro_rules! resolve_half {
                ($h:literal, $ly:expr, $ty:expr) => {{
                    let k = _pdep_u64(a >> (32 * $h), 0x5555555555555555)
                        | _pdep_u64(b >> (32 * $h), 0xaaaaaaaaaaaaaaaa);
                    let es = _mm512_xor_si512(ld64!(esc, gi), z0);
                    let e = _mm512_mask_expand_epi8(z0, k, es);
                    gi += k.count_ones() as usize;
                    let w_ll =
                        _mm512_add_epi16(_mm512_cvtepu8_epi16($ly), _mm512_and_si512(e, cff16));
                    let ll_out: &mut [u16; 32] =
                        (&mut x.llw[32 * $h..32 * $h + 32]).try_into().unwrap();
                    _mm512_storeu_si512(ll_out, w_ll);
                    let w_ml = _mm512_add_epi16(
                        _mm512_srli_epi16::<2>(_mm512_cvtepu8_epi16($ty)),
                        _mm512_srli_epi16::<8>(e),
                    );
                    let ml_out: &mut [u16; 32] =
                        (&mut x.mlw[32 * $h..32 * $h + 32]).try_into().unwrap();
                    _mm512_storeu_si512(ml_out, w_ml);
                }};
            }
            resolve_half!(
                0,
                _mm512_castsi512_si256(l_vec),
                _mm512_castsi512_si256(tokv)
            );
            resolve_half!(
                1,
                _mm512_extracti64x4_epi64::<1>(l_vec),
                _mm512_extracti64x4_epi64::<1>(tokv)
            );
        } else {
            _mm512_storeu_si512(&mut x.llx, l_vec);
        }

        let off_src = _mm512_xor_si512(ld64!(offc, oi), z0);
        let sym = _mm512_mask_expand_epi8(z0, k_new, off_src);
        oi += k_new.count_ones() as usize;

        let nb8 = _mm512_subs_epu8(_mm512_and_si512(_mm512_srli_epi16::<3>(sym), c1f), c1);
        let mut y = nb8;
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<8>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<16>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<32>(y));
        let exc8 = _mm512_sub_epi8(y, nb8);
        let t8 = _mm512_sad_epu8(nb8, zero);
        let mut q = t8;
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<7>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<6>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<4>(q, zero));
        let qabs = _mm512_add_epi64(_mm512_sub_epi64(q, t8), _mm512_set1_epi64(s_pos as i64));
        s_pos += _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_alignr_epi64::<7>(q, q))) as usize;

        macro_rules! group {
            ($h:literal) => {{
                let kg = (k_new >> (16 * $h)) as u16;
                let mut from = _mm512_mask_mov_epi32(ones, kg, iota);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<15>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<14>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<12>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<8>(from, ones), from);
                let s = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(sym));
                let nb = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(nb8));
                let mut bp = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(exc8));
                let qs = _mm512_alignr_epi64::<{ 2 * $h }>(qabs, qabs);
                bp = _mm512_add_epi32(_mm512_permutexvar_epi32(gidx, qs), bp);
                let wb = (_mm_cvtsi128_si64(_mm512_castsi512_si128(qs)) as usize) >> 3;
                let mut w = ld64!(raw, wb);
                let mut xi = _mm512_sub_epi32(bp, _mm512_set1_epi32((wb << 3) as i32));
                xi = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(xi), lowb);
                xi = _mm512_add_epi8(c0123, xi);
                w = _mm512_permutexvar_epi8(xi, w);
                w = _mm512_srlv_epi32(w, _mm512_and_si512(c7, bp));
                w = _mm512_andnot_si512(_mm512_sllv_epi32(ones, nb), w);
                let base = _mm512_ternarylogic_epi32::<0xd8>(_mm512_min_epu32(c8, s), s, c7);
                w = _mm512_add_epi32(_mm512_sllv_epi32(base, nb), w);
                let from = _mm512_permutex2var_epi32(w, from, carry);
                omax = _mm512_max_epu32(from, omax);
                let o = if raise {
                    let ml = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(tokv));
                    let ml = _mm512_min_epu32(c32, _mm512_srli_epi32::<2>(ml));
                    _mm512_max_epu32(from, ml)
                } else {
                    from
                };
                let off_out: &mut [u32; 16] =
                    (&mut x.offx[16 * $h..16 * $h + 16]).try_into().unwrap();
                _mm512_storeu_si512(off_out, o);
                carry = _mm512_permutexvar_epi32(c15, from);
            }};
        }
        group!(0);
        if m > 16 {
            group!(1);
            if m > 32 {
                group!(2);
                if m > 48 {
                    group!(3);
                }
            }
        }

        macro_rules! delta_ref_512 {
            ($check:literal) => {{
                let mut dr = last;
                if FLAT {
                    dr = dr.max(MAX_LEN);
                }
                if $check {
                    dr = dr.min(d);
                }
                let rs = d - dr;
                if !FLAT && dr < MAX_LEN {
                    cold_hint();
                    pattern32!(dr, rs)
                } else {
                    ld32!(dst, rs)
                }
            }};
        }

        macro_rules! copy_loop {
            ($check:literal) => {
                for j in 0..m {
                    let mut t = if !wide || (FLAT && DELTA) {
                        usize::from(tok_b[j])
                    } else {
                        0
                    };
                    if wide {
                        let mut lv = ld64!(lits, l_at);
                        if DELTA {
                            lv =
                                _mm512_add_epi8(lv, _mm512_zextsi256_si512(delta_ref_512!($check)));
                        }
                        st64!(dst, d, lv);
                    } else {
                        let mut lv = ld32!(lits, l_at);
                        if DELTA {
                            lv = _mm256_add_epi8(lv, delta_ref_512!($check));
                        }
                        st32!(dst, d, lv);
                    }
                    let mut llv = if wide {
                        usize::from(x.llw[j])
                    } else {
                        usize::from(x.llx[j])
                    };
                    let mut o = x.offx[j] as usize;
                    if wide {
                        if llv > 64 {
                            cold_hint();
                            let mut off = 64usize;
                            while off < llv {
                                st64!(dst, d + off, ld64!(lits, l_at + off));
                                off += 64;
                            }
                        }
                    } else if ESC == ESC_BRANCH && llv == MAX_LEN + 1 {
                        cold_hint();
                        let e = usize::from(esc[gi]);
                        gi += 1;
                        llv = e + MAX_LEN + 1;
                        let mut off = 32usize;
                        while off < llv {
                            st32!(dst, d + off, ld32!(lits, l_at + off));
                            off += 32;
                        }
                    }
                    d += llv;
                    l_at += llv;
                    if DELTA {
                        last = o;
                    }
                    if FLAT && DELTA {
                        t >>= 2;
                        if o < t {
                            cold_hint();
                            o = if t == MAX_LEN + 1 { o.max(MAX_LEN) } else { t };
                        }
                    }
                    if $check && o > d {
                        cold_hint();
                        o = d;
                    }
                    let src = d - o;
                    if wide {
                        t = usize::from(x.mlw[j]);
                        if o < t {
                            cold_hint();
                            if !FLAT && t <= MAX_LEN {
                                st32!(dst, d, pattern32!(o, src));
                            } else {
                                if !FLAT && o < MAX_LEN {
                                    st[3] = 1;
                                }
                                let mut off = 0usize;
                                while off < t {
                                    st32!(dst, d + off, ld32!(dst, src + off));
                                    off += 32;
                                }
                            }
                        } else {
                            st64!(dst, d, ld64!(dst, src));
                            if t > 64 {
                                cold_hint();
                                let mut off = 64usize;
                                while off < t {
                                    st64!(dst, d + off, ld64!(dst, src + off));
                                    off += 64;
                                }
                            }
                        }
                    } else {
                        if !(FLAT && DELTA) {
                            t >>= 2;
                        }
                        let v = if !FLAT && o < t {
                            cold_hint();
                            pattern32!(o, src)
                        } else {
                            ld32!(dst, src)
                        };
                        st32!(dst, d, v);
                        if ESC == ESC_BRANCH && t == MAX_LEN + 1 {
                            cold_hint();
                            if !FLAT && d - src < MAX_LEN {
                                st[3] = 1;
                            }
                            let e = usize::from(esc[gi]);
                            gi += 1;
                            let full = e + MAX_LEN + 1;
                            let mut off = 32usize;
                            while off < full {
                                st32!(dst, d + off, ld32!(dst, src + off));
                                off += 32;
                            }
                            d += e;
                        }
                    }
                    d += t;
                }
            };
        }

        if _mm512_reduce_max_epu32(omax) as usize <= d {
            copy_loop!(false);
        } else {
            copy_loop!(true);
        }
        ti += m;
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = if DELTA {
        last
    } else {
        _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize
    };
}

// ============================================================================
// Pure-safe NEON (NeonToken) Batched 8-op Executor + Stream Stats
// ============================================================================

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
static OFF_TAB_NEON: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 1usize;
    while s < 256 {
        let (v, nb) = (OFF_TAB[s] as u64, (OFF_TAB[s] as u64) >> 24);
        t[s] = ((1u64 << nb) - 1) | (nb << 32) | ((v & 0xffffff) << 40);
        s += 1;
    }
    t
};

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[repr(align(64))]
struct PermTabNeon([[u8; 32]; 64]);

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
static PERM_TAB_NEON: PermTabNeon = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 2usize;
    while r < 64 {
        let mut i = 0usize;
        while i < 32 {
            t[r][i] = if r < 32 { (i % r) as u8 } else { i as u8 };
            i += 1;
        }
        r += 1;
    }
    PermTabNeon(t)
};

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn tok_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (c1, c2, c33) = (vdupq_n_u8(1), vdupq_n_u8(2), vdupq_n_u8(33));
    let mut mx = vdupq_n_u8(0);
    let mut tot_out = vdupq_n_u32(0);
    let (mut lit, mut rep, mut esc) = (0usize, 0usize, 0usize);

    for run in b.chunks(16 * 126) {
        let mut acc_out = vdupq_n_u16(0);
        let (mut fl_l, mut fl_r, mut fl_e) = (vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0));
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(v, mx);
            let ml = vshrq_n_u8::<2>(v);
            acc_out = vpadalq_u8(acc_out, ml);
            fl_l = vaddq_u8(fl_l, vandq_u8(v, c2));
            fl_r = vaddq_u8(fl_r, vandq_u8(v, c1));
            fl_e = vaddq_u8(fl_e, vandq_u8(vceqq_u8(ml, c33), c1));
        }
        tot_out = vpadalq_u16(tot_out, acc_out);
        lit += usize::from(vaddlvq_u8(fl_l));
        rep += usize::from(vaddlvq_u8(fl_r));
        esc += usize::from(vaddlvq_u8(fl_e));
    }
    (
        vaddlvq_u32(tot_out) as usize,
        lit >> 1,
        rep,
        esc,
        vmaxvq_u8(mx) <= 135,
    )
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn ll_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, bool) {
    let (c1, c33) = (vdupq_n_u8(1), vdupq_n_u8(33));
    let mut mx = vdupq_n_u8(0);
    let mut tot = vdupq_n_u32(0);
    let mut esc = 0usize;

    for run in b.chunks(16 * 126) {
        let mut acc = vdupq_n_u16(0);
        let mut fl = vdupq_n_u8(0);
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(vsubq_u8(v, c1), mx);
            acc = vpadalq_u8(acc, v);
            fl = vaddq_u8(fl, vandq_u8(vceqq_u8(v, c33), c1));
        }
        tot = vpadalq_u16(tot, acc);
        esc += usize::from(vaddlvq_u8(fl));
    }
    (vaddlvq_u32(tot) as usize, esc, vmaxvq_u8(mx) <= 32)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn off_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, bool) {
    let c1 = vdupq_n_u8(1);
    let mut mx = vdupq_n_u8(0);
    let mut tot = vdupq_n_u32(0);

    for run in b.chunks(16 * 126) {
        let mut acc = vdupq_n_u16(0);
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(vsubq_u8(v, c1), mx);
            acc = vpadalq_u8(acc, vmaxq_u8(vshrq_n_u8::<3>(v), c1));
        }
        tot = vpadalq_u16(tot, acc);
    }
    (vaddlvq_u32(tot) as usize - b.len(), vmaxvq_u8(mx) <= 174)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn exec_batch_neon<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: NeonToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
    st: &mut [usize; 4],
) {
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut pos = pos0;
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut left = n;

    let ones = core::hint::black_box(0x0101010101010101u64);
    let z8 = vdup_n_u8(0);

    macro_rules! ld32n {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
        }};
    }
    macro_rules! st32n {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            vst1q_u8(&mut halves[0], __v.0);
            vst1q_u8(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_neon {
        ($v:expr, $r:expr) => {{
            let row = &PERM_TAB_NEON.0[$r];
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
            uint8x16x2_t(
                vqtbl2q_u8($v, vld1q_u8(&halves[0])),
                vqtbl2q_u8($v, vld1q_u8(&halves[1])),
            )
        }};
    }
    macro_rules! expand1 {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let a8: &[u8; 8] = $slice[$idx..$idx + 8].try_into().unwrap();
            $idx += (c >> 56) as usize;
            let v = vcombine_u8(vld1_u8(a8), z8);
            vget_lane_u64::<0>(vreinterpret_u64_u8(vqtbl1_u8(v, vcreate_u8(idx))))
        }};
    }
    macro_rules! run_op {
        ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
            let mut v = ld32n!(lits, l_at);
            if DELTA {
                let rv = if FLAT {
                    let r = last.max(32).min(d);
                    ld32n!(dst, d - r)
                } else {
                    let r = last.min(d);
                    let rv = ld32n!(dst, d - r);
                    if r < 32 {
                        cold_hint();
                        perm_neon!(rv, r)
                    } else {
                        rv
                    }
                };
                v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
            }
            st32n!(dst, d, v);

            let mut len = $len_expr;
            if !NO_ESC && len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32n!(dst, d + off, ld32n!(lits, l_at + off));
                    off += 32;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[$sym_expr];
            if $load_raw {
                $rw = load64(raw, pos >> 3) >> (pos & 7);
            }
            let r_bits = u64::from(($rw as u32) & (e as u32));
            let nb = ((e >> 32) as u8) as usize;
            $rw >>= nb;
            pos += nb;
            let cand = (r_bits + (e >> 40)) as usize;
            if cand != 0 {
                last = cand;
            }

            let mut ml = $ml_expr;
            let src: usize;
            if FLAT {
                let r = if last < ml {
                    cold_hint();
                    last.max(ml.min(32)).min(d)
                } else if last > d {
                    cold_hint();
                    d
                } else {
                    last
                };
                src = d - r;
                st32n!(dst, d, ld32n!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                let mv = ld32n!(dst, 0);
                st32n!(dst, d, if d < ml { perm_neon!(mv, d) } else { mv });
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32n!(dst, d, perm_neon!(ld32n!(dst, src), last));
                } else {
                    st32n!(dst, d, ld32n!(dst, src));
                }
            }
            if !NO_ESC && ml >= 33 {
                cold_hint();
                if !FLAT && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32n!(dst, d + off, ld32n!(dst, src + off));
                    off += 32;
                }
            }
            d += ml;
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1!(!t_next & ones, offc, oi);

    while left >= 8 {
        let tw = t_next;
        let (lw, sw) = (lwn, swn);
        ti += 8;
        left -= 8;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1!((t_next >> 1) & ones, ll, li);
            swn = expand1!(!t_next & ones, offc, oi);
        }
        macro_rules! step {
            ($k:literal, $ld:literal) => {
                run_op!(
                    (((tw >> (8 * $k)) as u8) >> 2) as usize,
                    ((lw >> (8 * $k)) as u8) as usize,
                    ((sw >> (8 * $k)) as u8) as usize,
                    $ld,
                    rw
                );
            };
        }
        step!(0, true);
        step!(1, false);
        step!(2, true);
        step!(3, false);
        step!(4, true);
        step!(5, false);
        step!(6, true);
        step!(7, false);
    }

    if left != 0 {
        let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
        while left != 0 {
            run_op!(
                ((tw as u8) >> 2) as usize,
                (lw as u8) as usize,
                (sw as u8) as usize,
                true,
                rw
            );
            tw >>= 8;
            lw >>= 8;
            sw >>= 8;
            left -= 1;
        }
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}

// ============================================================================
// Pure-safe AVX2 (X64V3Token) Batched 8-op Executor + Stream Stats
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn tok_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c33 = _mm256_set1_epi8(33);
    let m63 = _mm256_set1_epi8(63);
    let mut mx = z;
    let mut tot_out = z;
    let mut tot_lit = z;
    let mut tot_rep = z;
    let mut tot_esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(v, mx);
        let ml = _mm256_and_si256(_mm256_srli_epi16::<2>(v), m63);
        tot_out = _mm256_add_epi64(tot_out, _mm256_sad_epu8(ml, z));
        tot_lit = _mm256_add_epi64(tot_lit, _mm256_sad_epu8(_mm256_and_si256(v, c2), z));
        tot_rep = _mm256_add_epi64(tot_rep, _mm256_sad_epu8(_mm256_and_si256(v, c1), z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(ml, c33), c1);
        tot_esc = _mm256_add_epi64(tot_esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(135u8 as i8)),
        _mm256_set1_epi8(135u8 as i8),
    )) == -1;
    (
        sum64(tot_out),
        sum64(tot_lit) >> 1,
        sum64(tot_rep),
        sum64(tot_esc),
        ok,
    )
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn ll_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c33 = _mm256_set1_epi8(33);
    let mut mx = z;
    let mut tot = z;
    let mut esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(v, z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(v, c33), c1);
        esc = _mm256_add_epi64(esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(32)),
        _mm256_set1_epi8(32),
    )) == -1;
    (sum64(tot), sum64(esc), ok)
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn off_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let m31 = _mm256_set1_epi8(31);
    let mut mx = z;
    let mut tot = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        let q = _mm256_and_si256(_mm256_srli_epi16::<3>(v), m31);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(_mm256_max_epu8(q, c1), z));
    }
    let a: [u64; 4] = bytemuck::cast(tot);
    let sum = (a[0] + a[1] + a[2] + a[3]) as usize;
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(174u8 as i8)),
        _mm256_set1_epi8(174u8 as i8),
    )) == -1;
    (sum - b.len(), ok)
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn exec_batch_avx2<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: X64V3Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
    st: &mut [usize; 4],
) {
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut pos = pos0;
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut left = n;

    let ones = core::hint::black_box(0x0101010101010101u64);
    let c15 = _mm256_set1_epi8(15);
    let c16 = _mm256_set1_epi8(16);

    macro_rules! ld32a {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            _mm256_loadu_si256(b)
        }};
    }
    macro_rules! st32a {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            _mm256_storeu_si256(b, __v);
        }};
    }
    macro_rules! perm_avx2 {
        ($v:expr, $r:expr) => {{
            let __v = $v;
            let row = &PERM_TAB_NEON.0[$r];
            let m = _mm256_loadu_si256(row);
            let lo = _mm256_permute2x128_si256::<0x00>(__v, __v);
            let hi = _mm256_permute2x128_si256::<0x11>(__v, __v);
            let gt15 = _mm256_cmpgt_epi8(m, c15);
            _mm256_or_si256(
                _mm256_shuffle_epi8(lo, _mm256_or_si256(m, gt15)),
                _mm256_shuffle_epi8(hi, _mm256_sub_epi8(m, c16)),
            )
        }};
    }
    macro_rules! expand1a {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = _mm_cvtsi64_si128(load64($slice, $idx) as i64);
            $idx += (c >> 56) as usize;
            _mm_cvtsi128_si64(_mm_shuffle_epi8(v, _mm_cvtsi64_si128(idx as i64))) as u64
        }};
    }
    macro_rules! run_op_avx2 {
        ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
            let mut v = ld32a!(lits, l_at);
            if DELTA {
                let rv = if FLAT {
                    let r = last.max(32).min(d);
                    ld32a!(dst, d - r)
                } else {
                    let r = last.min(d);
                    let rv = ld32a!(dst, d - r);
                    if r < 32 {
                        cold_hint();
                        perm_avx2!(rv, r)
                    } else {
                        rv
                    }
                };
                v = _mm256_add_epi8(v, rv);
            }
            st32a!(dst, d, v);

            let mut len = $len_expr;
            if !NO_ESC && len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32a!(dst, d + off, ld32a!(lits, l_at + off));
                    off += 32;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[$sym_expr];
            if $load_raw {
                $rw = load64(raw, pos >> 3) >> (pos & 7);
            }
            let r_bits = u64::from(($rw as u32) & (e as u32));
            let nb = ((e >> 32) as u8) as usize;
            $rw >>= nb;
            pos += nb;
            let cand = (r_bits + (e >> 40)) as usize;
            if cand != 0 {
                last = cand;
            }

            let mut ml = $ml_expr;
            let src: usize;
            if FLAT {
                let r = if last < ml {
                    cold_hint();
                    last.max(ml.min(32)).min(d)
                } else if last > d {
                    cold_hint();
                    d
                } else {
                    last
                };
                src = d - r;
                st32a!(dst, d, ld32a!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                let mv = ld32a!(dst, 0);
                st32a!(dst, d, if d < ml { perm_avx2!(mv, d) } else { mv });
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32a!(dst, d, perm_avx2!(ld32a!(dst, src), last));
                } else {
                    st32a!(dst, d, ld32a!(dst, src));
                }
            }
            if !NO_ESC && ml >= 33 {
                cold_hint();
                if !FLAT && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32a!(dst, d + off, ld32a!(dst, src + off));
                    off += 32;
                }
            }
            d += ml;
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1a!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1a!(!t_next & ones, offc, oi);

    while left >= 8 {
        let tw = t_next;
        let (lw, sw) = (lwn, swn);
        ti += 8;
        left -= 8;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1a!((t_next >> 1) & ones, ll, li);
            swn = expand1a!(!t_next & ones, offc, oi);
        }
        macro_rules! step {
            ($k:literal, $ld:literal) => {
                run_op_avx2!(
                    (((tw >> (8 * $k)) as u8) >> 2) as usize,
                    ((lw >> (8 * $k)) as u8) as usize,
                    ((sw >> (8 * $k)) as u8) as usize,
                    $ld,
                    rw
                );
            };
        }
        step!(0, true);
        step!(1, false);
        step!(2, true);
        step!(3, false);
        step!(4, true);
        step!(5, false);
        step!(6, true);
        step!(7, false);
    }

    if left != 0 {
        let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
        while left != 0 {
            run_op_avx2!(
                ((tw as u8) >> 2) as usize,
                (lw as u8) as usize,
                (sw as u8) as usize,
                true,
                rw
            );
            tw >>= 8;
            lw >>= 8;
            sw >>= 8;
            left -= 1;
        }
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}

// ============================================================================
// Pure-safe WASM128 (Wasm128Token) Batched 8-op Executor + Stream Stats
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wasm128, import_intrinsics)]
fn hsum_u32x4(_t: Wasm128Token, v: v128) -> usize {
    (u32x4_extract_lane::<0>(v)
        + u32x4_extract_lane::<1>(v)
        + u32x4_extract_lane::<2>(v)
        + u32x4_extract_lane::<3>(v)) as usize
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wasm128, import_intrinsics)]
fn hsum_u8x16(t: Wasm128Token, v: v128) -> usize {
    hsum_u32x4(
        t,
        u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v)),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn tok_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (c1, c2, c33) = (u8x16_splat(1), u8x16_splat(2), u8x16_splat(33));
    let mut mx = u8x16_splat(0);
    let mut tot_out = u32x4_splat(0);
    let (mut lit, mut rep, mut esc) = (0usize, 0usize, 0usize);

    for run in b.chunks(16 * 126) {
        let mut acc_out = u16x8_splat(0);
        let (mut fl_l, mut fl_r, mut fl_e) = (u8x16_splat(0), u8x16_splat(0), u8x16_splat(0));
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(v, mx);
            let ml = u8x16_shr(v, 2);
            acc_out = i16x8_add(acc_out, u16x8_extadd_pairwise_u8x16(ml));
            fl_l = i8x16_add(fl_l, v128_and(v, c2));
            fl_r = i8x16_add(fl_r, v128_and(v, c1));
            fl_e = i8x16_add(fl_e, v128_and(u8x16_eq(ml, c33), c1));
        }
        tot_out = i32x4_add(tot_out, u32x4_extadd_pairwise_u16x8(acc_out));
        lit += hsum_u8x16(t, fl_l);
        rep += hsum_u8x16(t, fl_r);
        esc += hsum_u8x16(t, fl_e);
    }
    (
        hsum_u32x4(t, tot_out),
        lit >> 1,
        rep,
        esc,
        !v128_any_true(u8x16_gt(mx, u8x16_splat(135))),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn ll_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, bool) {
    let (c1, c33) = (u8x16_splat(1), u8x16_splat(33));
    let mut mx = u8x16_splat(0);
    let mut tot = u32x4_splat(0);
    let mut esc = 0usize;

    for run in b.chunks(16 * 126) {
        let mut acc = u16x8_splat(0);
        let mut fl = u8x16_splat(0);
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(i8x16_sub(v, c1), mx);
            acc = i16x8_add(acc, u16x8_extadd_pairwise_u8x16(v));
            fl = i8x16_add(fl, v128_and(u8x16_eq(v, c33), c1));
        }
        tot = i32x4_add(tot, u32x4_extadd_pairwise_u16x8(acc));
        esc += hsum_u8x16(t, fl);
    }
    (
        hsum_u32x4(t, tot),
        esc,
        !v128_any_true(u8x16_gt(mx, u8x16_splat(32))),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn off_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, bool) {
    let c1 = u8x16_splat(1);
    let mut mx = u8x16_splat(0);
    let mut tot = u32x4_splat(0);

    for run in b.chunks(16 * 126) {
        let mut acc = u16x8_splat(0);
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(i8x16_sub(v, c1), mx);
            acc = i16x8_add(
                acc,
                u16x8_extadd_pairwise_u8x16(u8x16_max(u8x16_shr(v, 3), c1)),
            );
        }
        tot = i32x4_add(tot, u32x4_extadd_pairwise_u16x8(acc));
    }
    (
        hsum_u32x4(t, tot) - b.len(),
        !v128_any_true(u8x16_gt(mx, u8x16_splat(174))),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn exec_batch_wasm<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: Wasm128Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
    st: &mut [usize; 4],
) {
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut pos = pos0;
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut left = n;

    let ones = core::hint::black_box(0x0101010101010101u64);
    let s16 = u8x16_splat(16);

    macro_rules! ld32w {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            (v128_load(&halves[0]), v128_load(&halves[1]))
        }};
    }
    macro_rules! st32w {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            v128_store(&mut halves[0], __v.0);
            v128_store(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_wasm {
        ($v:expr, $r:expr) => {{
            let __v = $v;
            let row = &PERM_TAB_NEON.0[$r];
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
            let m0 = v128_load(&halves[0]);
            let m1 = v128_load(&halves[1]);
            (
                v128_or(
                    u8x16_swizzle(__v.0, m0),
                    u8x16_swizzle(__v.1, i8x16_sub(m0, s16)),
                ),
                v128_or(
                    u8x16_swizzle(__v.0, m1),
                    u8x16_swizzle(__v.1, i8x16_sub(m1, s16)),
                ),
            )
        }};
    }
    macro_rules! expand1w {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = u64x2(load64($slice, $idx), 0);
            $idx += (c >> 56) as usize;
            u64x2_extract_lane::<0>(u8x16_swizzle(v, u64x2(idx, 0)))
        }};
    }
    macro_rules! run_op_wasm {
        ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
            let mut v = ld32w!(lits, l_at);
            if DELTA {
                let rv = if FLAT {
                    let r = last.max(32).min(d);
                    ld32w!(dst, d - r)
                } else {
                    let r = last.min(d);
                    let rv = ld32w!(dst, d - r);
                    if r < 32 {
                        cold_hint();
                        perm_wasm!(rv, r)
                    } else {
                        rv
                    }
                };
                v = (i8x16_add(v.0, rv.0), i8x16_add(v.1, rv.1));
            }
            st32w!(dst, d, v);

            let mut len = $len_expr;
            if !NO_ESC && len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32w!(dst, d + off, ld32w!(lits, l_at + off));
                    off += 32;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[$sym_expr];
            if $load_raw {
                $rw = load64(raw, pos >> 3) >> (pos & 7);
            }
            let r_bits = u64::from(($rw as u32) & (e as u32));
            let nb = ((e >> 32) as u8) as usize;
            $rw >>= nb;
            pos += nb;
            let cand = (r_bits + (e >> 40)) as usize;
            if cand != 0 {
                last = cand;
            }

            let mut ml = $ml_expr;
            let src: usize;
            if FLAT {
                let r = if last < ml {
                    cold_hint();
                    last.max(ml.min(32)).min(d)
                } else if last > d {
                    cold_hint();
                    d
                } else {
                    last
                };
                src = d - r;
                st32w!(dst, d, ld32w!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                let mv = ld32w!(dst, 0);
                st32w!(dst, d, if d < ml { perm_wasm!(mv, d) } else { mv });
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32w!(dst, d, perm_wasm!(ld32w!(dst, src), last));
                } else {
                    st32w!(dst, d, ld32w!(dst, src));
                }
            }
            if !NO_ESC && ml >= 33 {
                cold_hint();
                if !FLAT && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32w!(dst, d + off, ld32w!(dst, src + off));
                    off += 32;
                }
            }
            d += ml;
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1w!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1w!(!t_next & ones, offc, oi);

    while left >= 8 {
        let tw = t_next;
        let (lw, sw) = (lwn, swn);
        ti += 8;
        left -= 8;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1w!((t_next >> 1) & ones, ll, li);
            swn = expand1w!(!t_next & ones, offc, oi);
        }
        macro_rules! step {
            ($k:literal, $ld:literal) => {
                run_op_wasm!(
                    (((tw >> (8 * $k)) as u8) >> 2) as usize,
                    ((lw >> (8 * $k)) as u8) as usize,
                    ((sw >> (8 * $k)) as u8) as usize,
                    $ld,
                    rw
                );
            };
        }
        step!(0, true);
        step!(1, false);
        step!(2, true);
        step!(3, false);
        step!(4, true);
        step!(5, false);
        step!(6, true);
        step!(7, false);
    }

    if left != 0 {
        let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
        while left != 0 {
            run_op_wasm!(
                ((tw as u8) >> 2) as usize,
                (lw as u8) as usize,
                (sw as u8) as usize,
                true,
                rw
            );
            tw >>= 8;
            lw >>= 8;
            sw >>= 8;
            left -= 1;
        }
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}
