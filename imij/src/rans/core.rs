//! Shared 16-lane interleaved rANS core: lane layout, stream reader,
//! unified 32-bit packed LUT entries, and exact reciprocal encoder primitives.
//!
//! Used by all three lossless rANS coders (Tag 0 adaptive, Tag 1 rANS V2,
//! Tag 4 North-context rANS) as well as the lossy and wide-sample tiers.
//!
//! Unified 32-bit packed decode LUT entry layout:
//! - bits `0..=9`:   `freq - 1` (`0..=1023`, supports `LOG_M <= 10`)
//! - bits `10..=19`: `bias` (`slot - cum[sym]`, `0..=1023`; bit 19 is always 0 for `LOG_M <= 9`)
//! - bits `20..=27`: `sym` (`0..=255`)
//! - bits `28..=31`: `nb.min(15)` (extra-bit count; `0` when symbol has no extra bits)
//!
//! For coders with `LOG_M <= 9`, bit 19 (`MISSING_ENTRY`) is guaranteed zero
//! in every valid entry and can be used as an out-of-band sentinel for missing
//! contexts with zero inner-loop overhead.

use crate::Error;

/// Number of interleaved rANS lanes per stripe slot.
pub(crate) const NL: usize = 16;

/// Lower bound of every 32-bit rANS state (`2^16`).
pub(crate) const RANS_L: u32 = 1 << 16;

/// Out-of-band sentinel for missing contexts in coders with `LOG_M <= 9`
/// (bit 19 is guaranteed 0 in every valid [`pack_entry`] slot when `bias < 512`).
pub(crate) const MISSING_ENTRY: u32 = 1 << 19;

/// Packs one decode LUT entry in the unified 32-bit format.
#[inline(always)]
pub(crate) const fn pack_entry(freq: u32, bias: u32, sym: u32, nb: u32) -> u32 {
    debug_assert!(freq >= 1 && freq <= 1024);
    debug_assert!(bias < 1024);
    debug_assert!(sym < 256);
    debug_assert!(nb <= 15);
    (freq - 1) | (bias << 10) | (sym << 20) | (nb << 28)
}

/// Fills one context's decode LUT slice (`dst.len() == 1 << log_m`) from
/// normalized frequencies summing to `dst.len()`.
#[inline]
pub(crate) fn fill_context_lut(
    dst: &mut [u32],
    freqs: &[u32],
    mut nb_for_sym: impl FnMut(usize) -> u32,
) {
    let mut cum = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let nb = nb_for_sym(sym).min(15);
        let f_usize = f as usize;
        for bias in 0..f_usize {
            dst[cum + bias] = pack_entry(f, bias as u32, sym as u32, nb);
        }
        cum += f_usize;
    }
    debug_assert_eq!(cum, dst.len());
}

/// Persistent per-(stripe, slot) 16-lane rANS decoder state.
pub(crate) struct LaneState {
    pub x: [u32; NL],
    pub run: [u32; NL],
    /// Next 16-bit word index into [`Words`].
    pub wp: usize,
}

impl LaneState {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            x: [RANS_L; NL],
            run: [0; NL],
            wp: 0,
        }
    }
}

/// Partition `width` pixels across `NL = 16` interleaved lanes.
/// Returns `(lane_width, per_lane_widths, active_lanes)`.
#[inline]
pub(crate) fn lane_widths(width: usize) -> (usize, [u32; NL], usize) {
    let lw = width.div_ceil(NL).max(1);
    let mut widths = [0u32; NL];
    let mut active = 0usize;
    for (l, w) in widths.iter_mut().enumerate() {
        let start = l * lw;
        if start < width {
            *w = lw.min(width - start) as u32;
            active = l + 1;
        }
    }
    (lw, widths, active)
}

/// A stripe slot's 16-bit renormalization word stream, read in place.
/// Reads past the end come from a zero-padded copy of the tail so SIMD
/// refills may over-read safely without bounds checks in the inner loop.
pub(crate) struct Words<'a> {
    body: &'a [u8],
    /// Number of real 16-bit words.
    pub len: usize,
    tail_start: usize,
    tail: [u8; 128],
}

impl<'a> Words<'a> {
    pub(crate) const EMPTY: Self = Self {
        body: &[],
        len: 0,
        tail_start: 0,
        tail: [0u8; 128],
    };

    #[cfg(feature = "v3")]
    pub(crate) fn span(&self, source: &[u8]) -> Result<core::ops::Range<usize>, Error> {
        crate::owned::span(source, self.body)
    }

    pub(crate) fn from_bytes(b: &'a [u8], active: usize) -> Result<(Self, [u32; NL]), Error> {
        if b.len() < 4 * active || !(b.len() - 4 * active).is_multiple_of(2) {
            return Err(Error::Corrupt("short lane stream"));
        }
        let mut x = [RANS_L; NL];
        for (l, xi) in x.iter_mut().enumerate().take(active) {
            *xi = u32::from_le_bytes(b[4 * l..4 * l + 4].try_into().unwrap());
            if *xi < RANS_L {
                return Err(Error::Corrupt("bad initial state"));
            }
        }
        Ok((Self::from_body(&b[4 * active..])?, x))
    }

    /// Shared word reader for ordinary and compact restart-state envelopes.
    pub(crate) fn from_body(body: &'a [u8]) -> Result<Self, Error> {
        if !body.len().is_multiple_of(2) {
            return Err(Error::Corrupt("odd lane word stream"));
        }
        let len = body.len() / 2;
        let tail_start = len.saturating_sub(16);
        let mut tail = [0u8; 128];
        tail[..2 * (len - tail_start)].copy_from_slice(&body[2 * tail_start..]);
        Ok(Self {
            body,
            len,
            tail_start,
            tail,
        })
    }

    /// 16 words (32 bytes, little-endian) starting at word `wp`.
    #[inline(always)]
    pub(crate) fn chunk(&self, wp: usize) -> &[u8; 32] {
        if let Some(off) = wp.checked_mul(2)
            && let Some(c) = self.body.get(off..).and_then(|s| s.first_chunk::<32>())
        {
            return c;
        }
        self.chunk_tail(wp)
    }

    #[cold]
    #[inline(never)]
    fn chunk_tail(&self, wp: usize) -> &[u8; 32] {
        // Tail covers words [tail_start, tail_start + 64); clamp corrupt overruns.
        let o = wp.saturating_sub(self.tail_start).min(48);
        self.tail[2 * o..2 * o + 32].try_into().unwrap()
    }

    #[inline(always)]
    pub(crate) fn word(&self, wp: usize) -> u16 {
        let c = self.chunk(wp);
        u16::from_le_bytes([c[0], c[1]])
    }
}

/// One scalar renormalization step: an `x < RANS_L` lane pulls the next
/// stream word. Shared by all lossless coders and the lab bilevel decoder.
#[inline(always)]
pub(crate) fn renorm_one(x: &mut u32, wp: &mut usize, words: &Words<'_>) {
    if *x < RANS_L {
        *x = (*x << 16) | words.word(*wp) as u32;
        *wp += 1;
    }
}

/// Hybrid-uint value + run token parameters shared across Tag 0 and Tag 1.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) struct HybridUintSpec {
    pub vt: u32,
    pub dlim_v: u32,
    pub dlim_r: u32,
    pub mpow: u32,
    pub mmask: u32,
}

impl HybridUintSpec {
    #[inline(always)]
    #[cfg_attr(
        all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) const fn new(vt: u32, k: u32, kr: u32, m: u32) -> Self {
        Self {
            vt,
            dlim_v: 1u32 << k,
            dlim_r: 1u32 << kr,
            mpow: 1u32 << m,
            mmask: (1u32 << m) - 1,
        }
    }
}

/// Precomputed reciprocal-division rANS encode symbol (`freq <= 1024`).
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Default)]
pub(crate) struct EncSymbol {
    pub freq: u32,
    pub cum: u32,
    /// Exact division multiplier for 32-bit `x`: `ceil(2^64 / freq)`.
    pub recip: u64,
}

#[cfg(feature = "encode")]
impl EncSymbol {
    #[inline(always)]
    pub(crate) const fn new(freq: u32, cum: u32) -> Self {
        // For freq >= 2 and x < 2^32, `(x * recip) >> 64 == x / freq` exactly.
        let recip = if freq <= 1 {
            0
        } else {
            (u64::MAX / freq as u64) + 1
        };
        Self { freq, cum, recip }
    }

    /// Exact quotient `x / self.freq` for any 32-bit `x`.
    #[inline(always)]
    pub(crate) const fn div(self, x: u32) -> u32 {
        if self.freq == 1 {
            x
        } else {
            ((x as u128 * self.recip as u128) >> 64) as u32
        }
    }
}

/// Renormalizes `x` before encoding `sym` at runtime scale `1 << log_m`,
/// returning the emitted 16-bit word if renormalization fired.
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_renorm_sym_dyn(x: &mut u32, sym: EncSymbol, log_m: u32) -> Option<u16> {
    debug_assert!(sym.freq > 0);
    let x_max = (sym.freq as u64) << (32 - log_m);
    if (*x as u64) >= x_max {
        let w = *x as u16;
        *x >>= 16;
        Some(w)
    } else {
        None
    }
}

/// Advances `x` by encoding `sym` at runtime scale `1 << log_m` (caller already
/// ran [`enc_renorm_sym_dyn`]).
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_advance_sym_dyn(x: &mut u32, sym: EncSymbol, log_m: u32) {
    let q = sym.div(*x);
    debug_assert_eq!(q, *x / sym.freq);
    *x = (q << log_m) + (*x - q * sym.freq) + sym.cum;
}

/// Renormalizes `x` before encoding `sym` at scale `1 << LOG_M`, returning the
/// emitted 16-bit word if renormalization fired.
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_renorm_sym<const LOG_M: u32>(x: &mut u32, sym: EncSymbol) -> Option<u16> {
    enc_renorm_sym_dyn(x, sym, LOG_M)
}

/// Advances `x` by encoding `sym` at scale `1 << LOG_M` (caller already ran
/// [`enc_renorm_sym`]).
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_advance_sym<const LOG_M: u32>(x: &mut u32, sym: EncSymbol) {
    enc_advance_sym_dyn(x, sym, LOG_M);
}

/// Renormalizes `x` before encoding `nb` raw extra bits (`1..=16`), returning
/// the emitted 16-bit word if renormalization fired.
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_renorm_bits(x: &mut u32, nb: u32) -> Option<u16> {
    debug_assert!((1..=16).contains(&nb));
    let x_max = ((RANS_L as u64) >> nb) << 16;
    if (*x as u64) >= x_max {
        let w = *x as u16;
        *x >>= 16;
        Some(w)
    } else {
        None
    }
}

/// Advances `x` by pushing `nb` raw extra bits (`val < (1 << nb)`).
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn enc_advance_bits(x: &mut u32, val: u32, nb: u32) {
    *x = (*x << nb) | val;
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn pack_entry_and_fill_lut() {
        let mut lut = vec![0u32; 512];
        let freqs = [128u32, 64, 320];
        fill_context_lut(&mut lut, &freqs, |sym| sym as u32 * 2);
        for (slot, &e) in lut.iter().enumerate() {
            assert_eq!(e & (1 << 19), 0, "slot {slot} set bit 19");
            let f = (e & 1023) + 1;
            let bias = (e >> 10) & 1023;
            let sym = (e >> 20) & 255;
            let nb = e >> 28;
            assert_eq!(nb, sym * 2);
            assert!(bias < f);
        }
    }

    #[test]
    fn enc_symbol_exact_division_and_roundtrip() {
        for freq in 1..=1024u32 {
            let s = EncSymbol::new(freq, 0);
            for x in [
                0u32,
                1,
                freq - 1,
                freq,
                freq + 1,
                RANS_L,
                u32::MAX / 2,
                u32::MAX,
            ] {
                assert_eq!(s.div(x), x / freq, "freq={freq} x={x}");
            }
        }
        // Roundtrip at LOG_M = 8, 9, 10
        fn check_scale<const LM: u32>() {
            let m = 1u32 << LM;
            let freqs = [m / 4, m / 2, m - (m / 4) - (m / 2)];
            let mut lut = vec![0u32; m as usize];
            fill_context_lut(&mut lut, &freqs, |_| 0);
            let syms: Vec<EncSymbol> = {
                let mut cum = 0;
                freqs
                    .iter()
                    .map(|&f| {
                        let es = EncSymbol::new(f, cum);
                        cum += f;
                        es
                    })
                    .collect()
            };
            let seq = [0usize, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1, 2];
            let mut x = RANS_L;
            let mut words = Vec::new();
            for &s in seq.iter().rev() {
                if let Some(w) = enc_renorm_sym::<LM>(&mut x, syms[s]) {
                    words.push(w);
                }
                enc_advance_sym::<LM>(&mut x, syms[s]);
            }
            words.reverse();
            let mut body = Vec::new();
            for w in words {
                body.extend_from_slice(&w.to_le_bytes());
            }
            let stream = Words::from_body(&body).unwrap();
            let mut wp = 0usize;
            for &want in &seq {
                let e = super::super::core_scalar::decode_sym_scalar::<LM>(
                    &lut,
                    lut.len() - 1,
                    0,
                    &mut x,
                    &mut wp,
                    &stream,
                );
                assert_eq!(((e >> 20) & 255) as usize, want);
            }
            assert_eq!(wp, stream.len);
            assert_eq!(x, RANS_L);
        }
        check_scale::<8>();
        check_scale::<9>();
        check_scale::<10>();
    }
}
