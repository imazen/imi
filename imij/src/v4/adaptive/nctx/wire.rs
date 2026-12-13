use super::super::freq::{TBL_MODE_SINGLE, TBL_MODE_SPARSE, TBL_MODE_UNUSED, TBL_MODE_ZERORUN};
use super::*;
use crate::ByteReader;

pub(super) struct Coded<'a> {
    pub states: [u32; LANES],
    pub words: Words<'a>,
    pub wp: usize,
}

impl Coded<'_> {
    pub fn finish(&self) -> Result<(), Error> {
        if self.wp == self.words.len && self.states == [LOWER; LANES] {
            Ok(())
        } else {
            Err(BAD)
        }
    }
}

/// Read one slot's inline frequency tables (`CONTEXTS = 4`, capped cumulatively
/// at `MAX_INLINE_TABLE_BYTES` per group) and its 16-lane rANS bitstream.
pub(super) fn read_slot_stream<'a>(
    r: &mut ByteReader<'a>,
    wide: bool,
    samples: usize,
    lut: &mut Vec<u32>,
    inline_tbl_bytes: &mut usize,
) -> Result<Coded<'a>, Error> {
    resize(lut, TABLE_SIZE, 0)?;
    let tbl_start = r.pos;
    for (ctx, table) in lut.as_chunks_mut::<SCALE>().0.iter_mut().enumerate() {
        // Row 0 always uses context 0, so context 0 must be populated.
        read_freq_lut_512(r, wide, ctx > 0, table)?;
    }
    let tbl_len = r.pos.saturating_sub(tbl_start);
    *inline_tbl_bytes = inline_tbl_bytes.saturating_add(tbl_len);
    if *inline_tbl_bytes > MAX_INLINE_TABLE_BYTES {
        return Err(BAD);
    }

    let mut states = [0u32; LANES];
    for state in &mut states {
        *state = r.u32()?;
        if *state < LOWER {
            return Err(BAD);
        }
    }
    let count = r.var_usize()?;
    let max_words = samples.checked_mul(if wide { 2 } else { 1 }).ok_or(BAD)?;
    if count > max_words {
        return Err(BAD);
    }
    let word_bytes = count.checked_mul(2).ok_or(BAD)?;
    let words = Words::from_body(r.bytes(word_bytes)?)?;
    Ok(Coded {
        states,
        words,
        wp: 0,
    })
}

/// Single-pass parser for the unified `freq` wire grammar (`mode 0/1/2/3`,
/// `M = 512`) that packs decoded rANS entries directly into a 512-entry LUT.
fn read_freq_lut_512(
    r: &mut ByteReader<'_>,
    wide: bool,
    allow_unused: bool,
    lut: &mut [u32; SCALE],
) -> Result<bool, Error> {
    let alphabet = if wide { 64 } else { 256 };
    match r.u8()? {
        TBL_MODE_UNUSED => {
            if !allow_unused {
                return Err(BAD);
            }
            lut.fill(MISSING_ENTRY);
            Ok(false)
        }
        TBL_MODE_SINGLE => {
            let sym = usize::from(r.u8()?);
            if sym >= alphabet {
                return Err(BAD);
            }
            let nbits = if wide { token_parts(sym as u32).1 } else { 0 };
            let base = crate::rans::pack_entry(SCALE as u32, 0, sym as u32, nbits);
            for (bias, entry) in lut.iter_mut().enumerate() {
                *entry = base + ((bias as u32) << 10);
            }
            Ok(true)
        }
        TBL_MODE_SPARSE => {
            let b0 = usize::from(r.u8()?);
            let nz = if b0 < 128 {
                b0
            } else {
                let b1 = usize::from(r.u8()?);
                if b1 == 0 || b1 > 2 {
                    return Err(BAD);
                }
                (b0 & 127) | (b1 << 7)
            };
            if nz < 2 || nz > alphabet {
                return Err(BAD);
            }
            let mut start = 0usize;
            let mut prev_sym: Option<usize> = None;
            for _ in 0..nz {
                let sym = usize::from(r.u8()?);
                if sym >= alphabet || prev_sym.is_some_and(|prev| sym <= prev) {
                    return Err(BAD);
                }
                prev_sym = Some(sym);
                let f0 = usize::from(r.u8()?);
                let freq = if f0 < 128 {
                    f0
                } else {
                    let f1 = usize::from(r.u8()?);
                    if f1 == 0 || f1 > 4 {
                        return Err(BAD);
                    }
                    (f0 & 127) | (f1 << 7)
                };
                if freq == 0 || freq > SCALE - start {
                    return Err(BAD);
                }
                let nbits = if wide { token_parts(sym as u32).1 } else { 0 };
                let base = crate::rans::pack_entry(freq as u32, 0, sym as u32, nbits);
                for (bias, entry) in lut[start..start + freq].iter_mut().enumerate() {
                    *entry = base + ((bias as u32) << 10);
                }
                start += freq;
            }
            if start != SCALE {
                return Err(BAD);
            }
            Ok(true)
        }
        TBL_MODE_ZERORUN => {
            let mut sym = 0usize;
            let mut start = 0usize;
            while sym < alphabet {
                let first = usize::from(r.u8()?);
                if first == 0 {
                    let run = usize::from(r.u8()?);
                    if run == 0 || run > alphabet - sym {
                        return Err(BAD);
                    }
                    sym += run;
                    continue;
                }
                let freq = if first < 128 {
                    first
                } else {
                    let hi = usize::from(r.u8()?);
                    if hi == 0 || hi > 4 {
                        return Err(BAD);
                    }
                    (first & 127) + (hi << 7)
                };
                if freq > SCALE - start {
                    return Err(BAD);
                }
                let nbits = if wide { token_parts(sym as u32).1 } else { 0 };
                let base = crate::rans::pack_entry(freq as u32, 0, sym as u32, nbits);
                for (bias, entry) in lut[start..start + freq].iter_mut().enumerate() {
                    *entry = base + ((bias as u32) << 10);
                }
                start += freq;
                sym += 1;
            }
            if start != SCALE {
                return Err(BAD);
            }
            Ok(true)
        }
        _ => Err(BAD),
    }
}

#[inline(always)]
pub(super) fn token_parts(sym: u32) -> (u16, u32) {
    if sym < 16 {
        (sym as u16, 0)
    } else {
        let nbits = (sym - 16) / 4 + 2;
        (((4 + (sym & 3)) << nbits) as u16, nbits)
    }
}

#[cfg(feature = "encode")]
#[inline(always)]
pub(super) fn hybrid(value: u16) -> (usize, u32, u32) {
    if value < 16 {
        (value as usize, 0, 0)
    } else {
        let log = 15 - value.leading_zeros();
        let nbits = log - 2;
        let value = u32::from(value);
        let sym = (log << 2) + ((value >> nbits) & 3);
        (sym as usize, value & ((1 << nbits) - 1), nbits)
    }
}
