//! Unified exact frequency-table wire codec for V4 adaptive rANS models.
//!
//! Shared across both `SetupImmutable` and `InlinePerGroup` tables so every
//! admitted profile (`NeighbourSum`, `ClusteredRes`, `NorthOnly`) uses one
//! deterministic, overflow-free format supporting alphabets up to 256 symbols
//! (including `nz == 256` dense 8-bit contexts) and scales `M ∈ {256, 512, 1024}`:
//!
//! - `mode = 0`: unused context (`InlinePerGroup` only; `Corrupt` for
//!   `SetupImmutable`). Decoder fills the context's LUT with `MISSING_ENTRY`.
//! - `mode = 1`: singleton — `sym: u8` (`< alphabet_size`), implicit freq `M`.
//! - `mode = 2`: sparse exact — `nz: uvarint` (`2..=alphabet_size`), then `nz`
//!   strictly increasing `(sym: u8, freq: uvarint)` pairs summing to `M`.
//! - `mode = 3`: zero-run exact — walks `sym = 0..alphabet_size`; `0` followed
//!   by `run: u8` (`1..=alphabet_size - sym`) skips `run` zero entries;
//!   `1..=127` encodes `freq = first`; `128..=255` followed by `hi: u8`
//!   (`1..=8`) encodes `freq = (first & 127) + (hi << 7)`. Must cover all
//!   `alphabet_size` symbols and sum to exactly `M`.
//! - `mode = 4..=255`: reserved (`Error::Corrupt`).

#[cfg(feature = "encode")]
use alloc::vec::Vec;

#[cfg(feature = "encode")]
use crate::put_varint;
use crate::{ByteReader, Error};

pub(crate) const TBL_MODE_UNUSED: u8 = 0;
pub(crate) const TBL_MODE_SINGLE: u8 = 1;
pub(crate) const TBL_MODE_SPARSE: u8 = 2;
pub(crate) const TBL_MODE_ZERORUN: u8 = 3;

const BAD_FREQ: Error = Error::Corrupt("V4 adaptive frequency table");

/// Decode one context's exact normalized frequency table into `out[..alphabet_size]`.
///
/// Returns `Ok(true)` when the context is populated (frequencies sum to `m_total`),
/// or `Ok(false)` when `mode == 0` (unused inline context; `out` is left all-zero).
///
/// When `run_cap_end` is `Some(limit)`, any nonzero frequency at `sym >= limit`
/// returns `Error::Corrupt("run token past the run cap")`.
pub(crate) fn read_freq_table(
    r: &mut ByteReader<'_>,
    alphabet_size: usize,
    m_total: u32,
    allow_unused: bool,
    run_cap_end: Option<usize>,
    out: &mut [u32],
) -> Result<bool, Error> {
    if alphabet_size == 0 || alphabet_size > 256 || out.len() < alphabet_size {
        return Err(BAD_FREQ);
    }
    out[..alphabet_size].fill(0);
    let mode = r.u8()?;
    match mode {
        TBL_MODE_UNUSED => {
            if !allow_unused {
                return Err(BAD_FREQ);
            }
            Ok(false)
        }
        TBL_MODE_SINGLE => {
            let sym = usize::from(r.u8()?);
            if sym >= alphabet_size {
                return Err(BAD_FREQ);
            }
            if run_cap_end.is_some_and(|limit| sym >= limit) {
                return Err(Error::Corrupt("run token past the run cap"));
            }
            out[sym] = m_total;
            Ok(true)
        }
        TBL_MODE_SPARSE => {
            let nz = r.var_usize()?;
            if nz < 2 || nz > alphabet_size {
                return Err(BAD_FREQ);
            }
            let mut sum = 0u32;
            let mut prev_sym: Option<usize> = None;
            for _ in 0..nz {
                let sym = usize::from(r.u8()?);
                if sym >= alphabet_size || prev_sym.is_some_and(|prev| sym <= prev) {
                    return Err(BAD_FREQ);
                }
                prev_sym = Some(sym);
                let f = r.varint()?;
                if f == 0 || f > u64::from(m_total) {
                    return Err(BAD_FREQ);
                }
                if run_cap_end.is_some_and(|limit| sym >= limit) {
                    return Err(Error::Corrupt("run token past the run cap"));
                }
                let f32 = f as u32;
                out[sym] = f32;
                sum = sum.checked_add(f32).ok_or(BAD_FREQ)?;
            }
            if sum != m_total {
                return Err(BAD_FREQ);
            }
            Ok(true)
        }
        TBL_MODE_ZERORUN => {
            let mut sym = 0usize;
            let mut sum = 0u32;
            while sym < alphabet_size {
                let first = u32::from(r.u8()?);
                if first == 0 {
                    let run = usize::from(r.u8()?);
                    if run == 0 || run > alphabet_size - sym {
                        return Err(BAD_FREQ);
                    }
                    sym += run;
                    continue;
                }
                let freq = if first < 128 {
                    first
                } else {
                    let hi = u32::from(r.u8()?);
                    // Largest valid M is 1024 = (0) + (8 << 7).
                    if hi == 0 || hi > 8 {
                        return Err(BAD_FREQ);
                    }
                    (first & 127) + (hi << 7)
                };
                if freq > m_total - sum {
                    return Err(BAD_FREQ);
                }
                if run_cap_end.is_some_and(|limit| sym >= limit) {
                    return Err(Error::Corrupt("run token past the run cap"));
                }
                out[sym] = freq;
                sum += freq;
                sym += 1;
            }
            if sum != m_total {
                return Err(BAD_FREQ);
            }
            Ok(true)
        }
        _ => Err(BAD_FREQ),
    }
}

/// Validate and skip one frequency table without allocating or zeroing a scratch
/// LUT buffer (keeps setup pass-1 header validation fast on small images).
pub(crate) fn validate_freq_table(
    r: &mut ByteReader<'_>,
    alphabet_size: usize,
    m_total: u32,
    allow_unused: bool,
    run_cap_end: Option<usize>,
) -> Result<bool, Error> {
    if alphabet_size == 0 || alphabet_size > 256 {
        return Err(BAD_FREQ);
    }
    let mode = r.u8()?;
    match mode {
        TBL_MODE_UNUSED => {
            if !allow_unused {
                return Err(BAD_FREQ);
            }
            Ok(false)
        }
        TBL_MODE_SINGLE => {
            let sym = usize::from(r.u8()?);
            if sym >= alphabet_size {
                return Err(BAD_FREQ);
            }
            if run_cap_end.is_some_and(|limit| sym >= limit) {
                return Err(Error::Corrupt("run token past the run cap"));
            }
            Ok(true)
        }
        TBL_MODE_SPARSE => {
            let nz = r.var_usize()?;
            if nz < 2 || nz > alphabet_size {
                return Err(BAD_FREQ);
            }
            let mut sum = 0u32;
            let mut prev_sym: Option<usize> = None;
            for _ in 0..nz {
                let sym = usize::from(r.u8()?);
                if sym >= alphabet_size || prev_sym.is_some_and(|prev| sym <= prev) {
                    return Err(BAD_FREQ);
                }
                prev_sym = Some(sym);
                let f = r.varint()?;
                if f == 0 || f > u64::from(m_total) {
                    return Err(BAD_FREQ);
                }
                if run_cap_end.is_some_and(|limit| sym >= limit) {
                    return Err(Error::Corrupt("run token past the run cap"));
                }
                sum = sum.checked_add(f as u32).ok_or(BAD_FREQ)?;
            }
            if sum != m_total {
                return Err(BAD_FREQ);
            }
            Ok(true)
        }
        TBL_MODE_ZERORUN => {
            let mut sym = 0usize;
            let mut sum = 0u32;
            while sym < alphabet_size {
                let first = u32::from(r.u8()?);
                if first == 0 {
                    let run = usize::from(r.u8()?);
                    if run == 0 || run > alphabet_size - sym {
                        return Err(BAD_FREQ);
                    }
                    sym += run;
                    continue;
                }
                let freq = if first < 128 {
                    first
                } else {
                    let hi = u32::from(r.u8()?);
                    if hi == 0 || hi > 8 {
                        return Err(BAD_FREQ);
                    }
                    (first & 127) + (hi << 7)
                };
                if freq > m_total - sum {
                    return Err(BAD_FREQ);
                }
                if run_cap_end.is_some_and(|limit| sym >= limit) {
                    return Err(Error::Corrupt("run token past the run cap"));
                }
                sum += freq;
                sym += 1;
            }
            if sum != m_total {
                return Err(BAD_FREQ);
            }
            Ok(true)
        }
        _ => Err(BAD_FREQ),
    }
}

/// Encode one context's exact normalized frequency table, picking the smallest
/// valid representation (`UNUSED`, `SINGLE`, `SPARSE`, or `ZERORUN`).
#[cfg(feature = "encode")]
pub(crate) fn write_freq_table(
    freqs: &[u32],
    m_total: u32,
    allow_unused: bool,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    if freqs.is_empty() || freqs.len() > 256 || m_total == 0 || m_total > 1024 {
        return Err(Error::InvalidInput("V4 adaptive frequency table shape"));
    }
    let mut nz_count = 0usize;
    let mut only_sym = 0u8;
    let mut sum = 0u32;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            nz_count += 1;
            only_sym = sym as u8;
            sum = sum.saturating_add(f);
        }
    }
    if nz_count == 0 {
        if !allow_unused {
            return Err(Error::InvalidInput("empty non-inline frequency table"));
        }
        out.push(TBL_MODE_UNUSED);
        return Ok(());
    }
    if sum != m_total {
        return Err(Error::InvalidInput("unnormalized frequency table"));
    }
    if nz_count == 1 {
        out.push(TBL_MODE_SINGLE);
        out.push(only_sym);
        return Ok(());
    }

    // Measure sparse vs zero-run exact byte lengths and emit the smaller.
    let sparse_len = {
        let mut len = 1 + if nz_count < 128 { 1 } else { 2 };
        for &f in freqs {
            if f > 0 {
                len += 1 + if f < 128 { 1 } else { 2 };
            }
        }
        len
    };
    let zerorun_len = {
        let mut len = 1usize;
        let mut sym = 0usize;
        while sym < freqs.len() {
            if freqs[sym] == 0 {
                let mut run = 0usize;
                while sym + run < freqs.len() && freqs[sym + run] == 0 && run < 255 {
                    run += 1;
                }
                len += 2;
                sym += run;
            } else {
                len += if freqs[sym] < 128 { 1 } else { 2 };
                sym += 1;
            }
        }
        len
    };

    if sparse_len <= zerorun_len {
        out.push(TBL_MODE_SPARSE);
        put_varint(out, nz_count as u64);
        for (sym, &f) in freqs.iter().enumerate() {
            if f > 0 {
                out.push(sym as u8);
                put_varint(out, u64::from(f));
            }
        }
    } else {
        out.push(TBL_MODE_ZERORUN);
        let mut sym = 0usize;
        while sym < freqs.len() {
            let f = freqs[sym];
            if f == 0 {
                let mut run = 0usize;
                while sym + run < freqs.len() && freqs[sym + run] == 0 && run < 255 {
                    run += 1;
                }
                out.push(0);
                out.push(run as u8);
                sym += run;
            } else if f < 128 {
                out.push(f as u8);
                sym += 1;
            } else {
                out.push(((f & 127) | 128) as u8);
                out.push((f >> 7) as u8);
                sym += 1;
            }
        }
    }
    Ok(())
}
