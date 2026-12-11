use super::*;
use crate::ByteReader;

/// Missing tables carry a marker outside the packed entry fields.
pub(super) const MISSING: u32 = 1 << 31;

pub(super) struct Coded<'a> {
    pub states: [u32; LANES],
    words: &'a [u8],
}

impl<'w> Coded<'w> {
    #[inline]
    pub fn pop(&mut self) -> Result<u32, Error> {
        let (word, tail) = self.words.split_first_chunk::<2>().ok_or(BAD)?;
        self.words = tail;
        Ok(u32::from(u16::from_le_bytes(*word)))
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    ))]
    #[inline(always)]
    pub fn pop_block<'tail, const N: usize>(
        &mut self,
        count: usize,
        tail: &'tail mut core::mem::MaybeUninit<[u8; N]>,
    ) -> Result<&'tail [u8; N], Error>
    where
        'w: 'tail,
    {
        let bytes = count * 2;
        if let Some(block) = self.words.first_chunk::<N>() {
            self.words = &self.words[bytes..];
            return Ok(block);
        }
        self.pop_tail(bytes, tail)
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    ))]
    #[cold]
    #[inline(never)]
    fn pop_tail<'tail, const N: usize>(
        &mut self,
        bytes: usize,
        tail: &'tail mut core::mem::MaybeUninit<[u8; N]>,
    ) -> Result<&'tail [u8; N], Error> {
        let (prefix, rest) = self.words.split_at_checked(bytes).ok_or(BAD)?;
        let mut block = [0; N];
        block[..bytes].copy_from_slice(prefix);
        self.words = rest;
        Ok(tail.write(block))
    }

    pub fn finish(&self) -> Result<(), Error> {
        if self.words.is_empty() && self.states == [LOWER; LANES] {
            Ok(())
        } else {
            Err(BAD)
        }
    }
}

pub(super) enum Channel<'a> {
    Const(u16),
    Coded(Coded<'a>),
}

pub(super) fn channel<'a>(
    r: &mut ByteReader<'a>,
    wide: bool,
    samples: usize,
    lut: &mut Vec<u32>,
) -> Result<Channel<'a>, Error> {
    match r.u8()? {
        1 => {
            return Ok(Channel::Const(if wide {
                r.u16()?
            } else {
                u16::from(r.u8()?)
            }));
        }
        2 => {}
        _ => return Err(BAD),
    }
    let mask = r.u8()?;
    if mask & 1 == 0 || mask >= (1 << CONTEXTS) {
        return Err(BAD);
    }
    resize(lut, TABLE_SIZE, 0)?;
    for (ctx, table) in lut.as_chunks_mut::<SCALE>().0.iter_mut().enumerate() {
        if mask & (1 << ctx) != 0 {
            read_table(r, wide, table)?;
        } else {
            table.fill(MISSING);
        }
    }
    let mut states = [0; LANES];
    for state in &mut states {
        *state = r.u32()?;
        if *state < LOWER {
            return Err(BAD);
        }
    }
    let count = r.u32()?;
    if u64::from(count) > samples as u64 * if wide { 2 } else { 1 } {
        return Err(BAD);
    }
    let words = r.bytes_len(u64::from(count) * 2)?;
    Ok(Channel::Coded(Coded { states, words }))
}

fn read_table(r: &mut ByteReader<'_>, wide: bool, lut: &mut [u32; SCALE]) -> Result<(), Error> {
    let alphabet = if wide { 64 } else { 256 };
    let mut sym = 0;
    let mut start = 0;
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
        for (bias, entry) in lut[start..start + freq].iter_mut().enumerate() {
            *entry =
                (freq as u32 - 1) | ((bias as u32) << 10) | ((sym as u32) << 20) | (nbits << 26);
        }
        start += freq;
        sym += 1;
    }
    if start != SCALE {
        return Err(BAD);
    }
    Ok(())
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
