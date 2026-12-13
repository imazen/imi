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

#[allow(clippy::large_enum_variant)]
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
            table.fill(MISSING_ENTRY);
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
    let words = Words::from_body(r.bytes_len(u64::from(count) * 2)?)?;
    Ok(Channel::Coded(Coded {
        states,
        words,
        wp: 0,
    }))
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
            *entry = crate::rans::pack_entry(freq as u32, bias as u32, sym as u32, nbits);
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
