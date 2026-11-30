//! Lab LZ symbol schedules using the existing IMI Huffman and rANS models.

use alloc::vec;
use alloc::vec::Vec;

use crate::bits::{BitReader, BitWriter};
use crate::huffman::{self, DecodeTable, ReadTable};
use crate::rans::{self, LOG_M, M, NL, RANS_L, Sym, Words};
use crate::{ByteReader, Error, put_varint};

pub(super) const TABLES_PER_GROUP: usize = 7;
pub(super) const MAX_TABLES: usize = 2 * TABLES_PER_GROUP;
const ANS_LANES: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct Symbol {
    pub table: usize,
    pub value: u8,
}

pub(super) type Histogram = [u64; 256];

pub(super) fn counts(symbols: &[Symbol], tables: usize) -> Vec<Histogram> {
    let mut counts = vec![[0; 256]; tables];
    for symbol in symbols {
        counts[symbol.table][symbol.value as usize] += 1;
    }
    counts
}

pub(super) fn write(out: &mut Vec<u8>, symbols: &[Symbol], hist: &[Histogram], ans: bool) {
    let mut header = BitWriter::new();
    let payload = if ans {
        let frequency: Vec<_> = hist
            .iter()
            .map(|h| {
                if h.iter().all(|&n| n == 0) {
                    header.put(0, 1);
                    let mut f = vec![0; 256];
                    f[0] = M;
                    return f;
                }
                header.put(1, 1);
                let (weights, frequency, precision) = rans::choose_table(h);
                rans::write_weights(&mut header, &weights, precision);
                frequency
            })
            .collect();
        let tables = rans::EncodeTables::direct(&frequency);
        let mut lanes: [Vec<Sym>; NL] = Default::default();
        for (i, symbol) in symbols.iter().enumerate() {
            lanes[i % ANS_LANES].push(Sym {
                step: i as u32,
                ctx: symbol.table as u16,
                tok: symbol.value,
                nb: 0,
                extra: 0,
            });
        }
        let mut output = Vec::new();
        rans::encode_lanes_tables(&tables, &lanes, ANS_LANES, &mut output);
        output
    } else {
        let lengths: Vec<_> = hist.iter().map(|h| huffman::build_lengths(h, 12)).collect();
        let tables: Vec<_> = lengths
            .iter()
            .zip(hist)
            .map(|(l, h)| (l.as_slice(), h.as_slice()))
            .collect();
        huffman::write_tables(&mut header, &tables, 8);
        let codes: Vec<_> = lengths
            .iter()
            .map(|l| huffman::canonical_codes(l))
            .collect();
        let mut bits = BitWriter::new();
        for symbol in symbols {
            let s = symbol.value as usize;
            let t = symbol.table;
            bits.put(codes[t][s] as u32, lengths[t][s] as u32);
        }
        bits.finish()
    };
    let header = header.finish();
    for bytes in [header, payload] {
        put_varint(out, bytes.len() as u64);
        out.extend_from_slice(&bytes);
    }
}

pub(super) struct AnsReader<'a> {
    // Entry = offset within the symbol's interval (10), frequency (11), byte (8).
    lookup: Vec<[u32; M as usize]>,
    used: [bool; MAX_TABLES],
    words: Words<'a>,
    state: [u32; ANS_LANES],
    lane: usize,
    next_word: usize,
}

pub(super) enum Reader<'a> {
    Huffman {
        tables: Vec<Option<DecodeTable>>,
        bits: BitReader<'a>,
        length: usize,
    },
    Ans(AnsReader<'a>),
}

impl<'a> Reader<'a> {
    pub fn new(r: &mut ByteReader<'a>, count: usize, ans: bool) -> Result<Self, Error> {
        let header_len = r.var_usize()?;
        let mut header = BitReader::new(r.bytes(header_len)?);
        let payload_len = r.var_usize()?;
        let payload = r.bytes(payload_len)?;
        let reader = if ans {
            let (words, state) = Words::from_bytes(payload, ANS_LANES)?;
            let mut lookup = Vec::new();
            lookup
                .try_reserve_exact(count)
                .map_err(|_| Error::TooLarge)?;
            let mut used = [false; MAX_TABLES];
            for active in &mut used[..count] {
                let mut table = [0; M as usize];
                if header.read_refill(1) != 0 {
                    *active = true;
                    let (weights, _) = rans::read_weights(&mut header, 256)?;
                    let freqs = rans::weights_to_freq(&weights)
                        .ok_or(Error::Corrupt("empty LZ ANS table"))?;
                    let mut start = 0;
                    for (symbol, &freq) in freqs.iter().enumerate() {
                        let end = start + freq as usize;
                        for (offset, entry) in table[start..end].iter_mut().enumerate() {
                            *entry = ((symbol as u32) << 21) | (freq << 10) | offset as u32;
                        }
                        start = end;
                    }
                }
                lookup.push(table);
            }
            Self::Ans(AnsReader {
                lookup,
                used,
                words,
                state: state[..ANS_LANES].try_into().unwrap(),
                lane: 0,
                next_word: 0,
            })
        } else {
            let tables = huffman::read_tables(&mut header, count, 256, 8)?
                .into_iter()
                .map(|table| match table {
                    ReadTable::Empty => Ok(None),
                    ReadTable::Single(s) => Ok(Some(DecodeTable::single(s))),
                    ReadTable::Coded(l) => DecodeTable::build(&l).map(Some),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Self::Huffman {
                tables,
                bits: BitReader::new(payload),
                length: payload_len,
            }
        };
        finish_bits(&mut header, header_len)?;
        Ok(reader)
    }

    #[inline]
    pub fn read(&mut self, table: usize) -> Result<u8, Error> {
        match self {
            Self::Huffman { tables, bits, .. } => {
                let table = tables[table]
                    .as_ref()
                    .ok_or(Error::Corrupt("empty LZ Huffman table"))?;
                bits.refill();
                Ok(table.decode(bits) as u8)
            }
            Self::Ans(ans) => {
                if !ans.used[table] {
                    return Err(Error::Corrupt("unused LZ ANS table"));
                }
                let state = &mut ans.state[ans.lane];
                ans.lane = (ans.lane + 1) % ANS_LANES;
                let packed = ans.lookup[table][(*state & (M - 1)) as usize];
                *state = ((packed >> 10) & 2047) * (*state >> LOG_M) + (packed & (M - 1));
                if *state < RANS_L {
                    if ans.next_word == ans.words.len {
                        return Err(Error::Corrupt("truncated LZ ANS words"));
                    }
                    rans::renorm_one(state, &mut ans.next_word, &ans.words);
                }
                Ok((packed >> 21) as u8)
            }
        }
    }

    pub fn finish(&mut self) -> Result<(), Error> {
        match self {
            Self::Huffman { bits, length, .. } => finish_bits(bits, *length),
            Self::Ans(ans) => {
                if ans.state != [RANS_L; ANS_LANES] || ans.next_word != ans.words.len {
                    return Err(Error::Corrupt("inexact LZ ANS termination"));
                }
                Ok(())
            }
        }
    }
}

pub(super) fn finish_bits(bits: &mut BitReader<'_>, bytes: usize) -> Result<(), Error> {
    let Some(pad) = (bytes as u64 * 8).checked_sub(bits.bits_read()) else {
        return Err(Error::Corrupt("truncated LZ bitstream"));
    };
    if pad >= 8 || bits.read_refill(pad as u32) != 0 {
        return Err(Error::Corrupt("trailing LZ bits"));
    }
    Ok(())
}
