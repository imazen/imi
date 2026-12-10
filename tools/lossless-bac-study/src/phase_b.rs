// Phase B: Pure-safe (`#![forbid(unsafe_code)]`) unified-offset + `safe_pivco` SIMD Huffman
// + fast burst match replay + fused SIMD planar green-delta / north-delta strip codec.

use crate::offsets::{
    PREFIX, VOptTable, decode_pivco_stream, decode_vopt16_uniform, encode_pivco_stream,
    encode_vopt16_uniform, merge_pow2_offsets, split_pow2_offsets,
};
use crate::safe_pivco;
use archmage::SimdToken;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
use archmage::prelude::*;
use std::error::Error;

pub type BoxErr = Box<dyn Error + Send + Sync>;

pub const BLOCK: usize = 1 << 18;
pub const SUFFIX: usize = 48;
pub const SMALL: usize = 128;
pub const CELL: usize = 1 << 12;
pub const FIRST_NEW: u8 = 131;

const MAX_BITS: usize = 11;
const TABLE_SIZE: usize = 1 << MAX_BITS;
const LANES: usize = 12;
const SIZE_BYTES: usize = 2 * (LANES - 1);
const MARKER: u64 = 1 << 63;

const COMMANDS: [u16; 256] = [
    0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800, 0x0900, 0x0a00, 0x0b00, 0x0c00,
    0x0d00, 0x0e00, 0x0f00, 0x0001, 0x0101, 0x0201, 0x0301, 0x0401, 0x0501, 0x0601, 0x0701, 0x0801,
    0x0901, 0x0b01, 0x0c01, 0x0d01, 0x0f01, 0x0002, 0x0102, 0x0202, 0x0302, 0x0402, 0x0602, 0x0a02,
    0x0003, 0x0103, 0x0203, 0x0303, 0x0503, 0x0903, 0x0004, 0x0104, 0x0204, 0x0304, 0x0404, 0x0804,
    0x0c04, 0x0005, 0x0105, 0x0205, 0x0305, 0x0705, 0x0b05, 0x0006, 0x0106, 0x0206, 0x0306, 0x0406,
    0x0007, 0x0107, 0x0207, 0x0507, 0x0008, 0x0108, 0x0408, 0x0808, 0x0009, 0x0109, 0x0309, 0x000a,
    0x010a, 0x020a, 0x000b, 0x010b, 0x0f0b, 0x000c, 0x010c, 0x040c, 0x0f0c, 0x000d, 0x010d, 0x020d,
    0x030d, 0x000e, 0x010e, 0x020e, 0x000f, 0x010f, 0x0010, 0x0011, 0x0111, 0x0012, 0x0112, 0x0212,
    0x0013, 0x0113, 0x0213, 0x0014, 0x0114, 0x0214, 0x0015, 0x0115, 0x0215, 0x0315, 0x0016, 0x0216,
    0x0316, 0x0416, 0x0017, 0x0117, 0x0317, 0x0018, 0x0218, 0x0418, 0x0019, 0x0319, 0x001a, 0x021a,
    0x001b, 0x011b, 0x001c, 0x001d, 0x001e, 0x011e, 0x021e, 0x001f, 0x011f, 0x0020, 0x0420, 0x0083,
    0x0183, 0x0283, 0x0383, 0x0483, 0x0583, 0x0683, 0x0783, 0x0883, 0x0983, 0x0a83, 0x0b83, 0x0c83,
    0x0d83, 0x0e83, 0x0f83, 0x0084, 0x0184, 0x0284, 0x0384, 0x0484, 0x0584, 0x0684, 0x0784, 0x0884,
    0x0984, 0x0a84, 0x0b84, 0x0c84, 0x0d84, 0x0085, 0x0185, 0x0285, 0x0385, 0x0485, 0x0585, 0x0785,
    0x0b85, 0x0c85, 0x0086, 0x0186, 0x0286, 0x0386, 0x0486, 0x0686, 0x0a86, 0x0087, 0x0187, 0x0287,
    0x0387, 0x0487, 0x0587, 0x0088, 0x0188, 0x0288, 0x0388, 0x0488, 0x0888, 0x0089, 0x0189, 0x0289,
    0x0389, 0x008a, 0x018a, 0x028a, 0x038a, 0x048a, 0x008b, 0x018b, 0x028b, 0x038b, 0x008c, 0x018c,
    0x028c, 0x038c, 0x048c, 0x008d, 0x018d, 0x028d, 0x038d, 0x008e, 0x018e, 0x028e, 0x008f, 0x018f,
    0x028f, 0x0090, 0x0190, 0x0490, 0x0890, 0x0091, 0x0191, 0x0391, 0x0092, 0x0093, 0x0193, 0x0094,
    0x0a94, 0x0b94, 0x0c94, 0x0095, 0x0195, 0x0395, 0x0096, 0x0496, 0x0097, 0x0197, 0x0098, 0x0298,
    0x0498, 0x0099, 0x0199, 0x0399, 0x009a, 0x029a, 0x009b, 0x019b, 0x009c, 0x009d, 0x009e, 0x029e,
    0x019f, 0x00a0, 0x01a0, 0x04a0,
];

const COMMAND_PACK16: [u16; 256] = {
    let mut pack = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let entry = COMMANDS[i];
        let lit = entry >> 8;
        let len = entry & 0x7f;
        pack[i] = ((lit + len) << 8) | lit;
        i += 1;
    }
    pack
};

// ============================================================================
// Frozen Optimal Parse Extractor (from Entropy 13 reference streams)
// ============================================================================

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
    fn u8(&mut self) -> Result<u8, BoxErr> {
        let &b = self.data.get(self.pos).ok_or("eof u8")?;
        self.pos += 1;
        Ok(b)
    }
    fn u16(&mut self) -> Result<u16, BoxErr> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u24(&mut self) -> Result<usize, BoxErr> {
        let b = self.bytes(3)?;
        Ok(usize::from(b[0]) | (usize::from(b[1]) << 8) | (usize::from(b[2]) << 16))
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], BoxErr> {
        let end = self.pos.checked_add(n).ok_or("overflow")?;
        let s = self.data.get(self.pos..end).ok_or("eof bytes")?;
        self.pos = end;
        Ok(s)
    }
}

fn load_tail64(data: &[u8], pos: usize) -> u64 {
    if let Some(c) = data.get(pos..pos + 8) {
        u64::from_le_bytes(c.try_into().unwrap())
    } else {
        let mut buf = [0u8; 8];
        if pos < data.len() {
            let n = data.len() - pos;
            buf[..n].copy_from_slice(&data[pos..]);
        }
        u64::from_le_bytes(buf)
    }
}

fn decode_ref_huffman(input: &[u8], output: &mut [u8]) -> Result<(), BoxErr> {
    if output.is_empty() {
        return Ok(());
    }
    let mut lengths = [0u8; 256];
    let hdr_size = match input.first() {
        Some(0) => {
            let nibs = input.get(1..129).ok_or("bad huf flat header")?;
            for (i, &b) in nibs.iter().enumerate() {
                lengths[2 * i] = b & 15;
                lengths[2 * i + 1] = b >> 4;
            }
            129
        }
        Some(1) => {
            let present = input.get(1..33).ok_or("bad huf sparse header")?;
            let count: usize = present.iter().map(|b| b.count_ones() as usize).sum();
            let sz = 33 + count.div_ceil(2);
            let nibs = input.get(33..sz).ok_or("truncated huf sparse nibs")?;
            let mut it = nibs.iter().copied();
            let mut pair = 0u8;
            let mut odd = false;
            for (byte_idx, &mask) in present.iter().enumerate() {
                let mut m = mask;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    let sym = byte_idx * 8 + bit;
                    let len = if odd {
                        pair >> 4
                    } else {
                        pair = it.next().ok_or("short huf nibs")?;
                        pair & 15
                    };
                    if len == 0 {
                        return Err("zero length in sparse huf".into());
                    }
                    lengths[sym] = len;
                    odd = !odd;
                    m &= m - 1;
                }
            }
            sz
        }
        _ => return Err("unknown huf header mode".into()),
    };

    let mut counts = [0usize; MAX_BITS + 1];
    for &l in &lengths {
        if usize::from(l) > MAX_BITS {
            return Err("huf len > 11".into());
        }
        if l > 0 {
            counts[usize::from(l)] += 1;
        }
    }
    let total: usize = counts.iter().sum();
    let used: usize = (1..=MAX_BITS).map(|l| counts[l] << (MAX_BITS - l)).sum();
    let mut table = [0u16; TABLE_SIZE];
    let singleton = if used != TABLE_SIZE {
        if total != 1 || counts[1] != 1 {
            return Err("incomplete huf code".into());
        }
        let sym = lengths.iter().position(|&l| l == 1).unwrap() as u16;
        let entry = 1u16 | (sym << 8);
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = if i & 1 == 0 { entry } else { 0 };
        }
        true
    } else {
        let mut order = Vec::with_capacity(total);
        for len in 1..=MAX_BITS {
            for (sym, &l) in lengths.iter().enumerate() {
                if usize::from(l) == len {
                    order.push((len, sym as u16));
                }
            }
        }
        let mut code = 0u16;
        let mut prev_len = 0usize;
        for (len, sym) in order {
            code <<= len - prev_len;
            prev_len = len;
            let rev = (code.reverse_bits() >> (16 - len)) as usize;
            let entry = (len as u16) | (sym << 8);
            let step = 1usize << len;
            let mut idx = rev;
            while idx < TABLE_SIZE {
                table[idx] = entry;
                idx += step;
            }
            code += 1;
        }
        false
    };

    let body = &input[hdr_size..];
    let payload_size = body
        .len()
        .checked_sub(SIZE_BYTES)
        .ok_or("short huf lanes")?;
    let (payload, sizes) = body.split_at(payload_size);
    let mut lane_pos = [0usize; LANES];
    let mut lane_end = [0usize; LANES];
    let mut lane_bits = [0u64; LANES];
    let mut at = 0usize;
    for k in 0..LANES - 1 {
        let sz = u16::from_le_bytes([sizes[2 * k], sizes[2 * k + 1]]) as usize;
        let end = at + sz;
        if end > payload.len() {
            return Err("huf lane bounds".into());
        }
        lane_pos[k] = at;
        lane_end[k] = end;
        lane_bits[k] = load_tail64(body, at) | MARKER;
        at = end;
    }
    lane_pos[LANES - 1] = at;
    lane_end[LANES - 1] = payload.len();
    lane_bits[LANES - 1] = load_tail64(body, at) | MARKER;

    for (j, dst) in output.iter_mut().rev().enumerate() {
        let k = j % LANES;
        let entry = table[lane_bits[k] as usize & (TABLE_SIZE - 1)];
        let width = (entry & 63) as usize;
        if singleton && width == 0 {
            return Err("singleton bad bit".into());
        }
        *dst = (entry >> 8) as u8;
        let next_bits = lane_bits[k] >> width;
        let consumed = next_bits.leading_zeros() as usize;
        lane_pos[k] += consumed >> 3;
        lane_bits[k] = (load_tail64(body, lane_pos[k]) | MARKER) >> (consumed & 7);
    }
    for k in 0..LANES {
        let used_end = lane_pos[k] + usize::from(lane_bits[k].leading_zeros() != 0);
        if used_end != lane_end[k] {
            return Err("huf lane trailing mismatch".into());
        }
    }
    Ok(())
}

#[derive(Clone)]
pub enum ParsedBlock {
    Stored {
        start: usize,
        end: usize,
        raw: Vec<u8>,
    },
    Coded {
        start: usize,
        end: usize,
        mode: u8,
        strides: Vec<u8>,
        commands: Vec<u8>,
        literals: Vec<u8>,
        offsets: Vec<u32>,
    },
}

#[derive(Clone)]
pub struct ParsedStrip {
    pub raw_len: usize,
    pub prefix: Vec<u8>,
    pub suffix: Vec<u8>,
    pub blocks: Vec<ParsedBlock>,
}

/// Extracts the exact LZ parse from a `reference_codec` EntropyOptimal (level 13) compressed strip.
pub fn parse_via_entropy13(raw_strip: &[u8]) -> Result<(ParsedStrip, Vec<u8>), BoxErr> {
    let frame =
        reference_codec::compress(raw_strip, reference_codec::CompressionMode::EntropyOptimal)?;
    if frame.len() < 8 {
        return Err("short entropy13 frame".into());
    }
    let hdr = u64::from_le_bytes(frame[..8].try_into().unwrap());
    let tag = (hdr >> 56) as u8;
    if tag != 2 {
        return Err(format!("unexpected tag {tag}").into());
    }
    let raw_len = (hdr & 0x00ff_ffff_ffff_ffff) as usize;
    if raw_len <= SMALL {
        return Ok((
            ParsedStrip {
                raw_len,
                prefix: frame[8..].to_vec(),
                suffix: Vec::new(),
                blocks: Vec::new(),
            },
            frame,
        ));
    }
    let raw_at = frame
        .len()
        .checked_sub(PREFIX as usize + SUFFIX)
        .ok_or("short tail")?;
    let prefix = frame[raw_at..raw_at + PREFIX as usize].to_vec();
    let suffix = frame[raw_at + PREFIX as usize..].to_vec();
    let mut r = ByteCursor::new(&frame[8..raw_at]);
    let end_limit = raw_len - SUFFIX;
    let mut start = PREFIX as usize;
    let mut blocks = Vec::new();
    while start < end_limit {
        let stop_at = ((start / BLOCK + 1) * BLOCK).min(end_limit);
        let mode = r.u8()?;
        match mode {
            0..=3 => {
                let cmd = r.u24()?;
                let lit = r.u24()?;
                let o1 = r.u24()?;
                let o2 = r.u24()?;
                let o3 = r.u24()?;
                let offsets_n = o1 + o2 + o3;
                let wide = o2 + o3;
                let coded_mask = r.u16()?;
                let strides = if mode & 2 == 0 {
                    Vec::new()
                } else {
                    r.bytes(stop_at.div_ceil(CELL) - start / CELL)?.to_vec()
                };
                let sizes = [
                    cmd,
                    lit,
                    o1,
                    o2,
                    o2,
                    o3,
                    o3,
                    o3,
                    offsets_n.div_ceil(8),
                    wide.div_ceil(8),
                ];
                let mut wire_sizes = sizes;
                for (i, ws) in wire_sizes.iter_mut().enumerate() {
                    if coded_mask & (1 << i) != 0 {
                        *ws = r.u24()?;
                    }
                }
                let mut raw_streams: [Vec<u8>; 10] = Default::default();
                for i in 0..10 {
                    let wire = r.bytes(wire_sizes[i])?;
                    if coded_mask & (1 << i) == 0 {
                        raw_streams[i] = wire.to_vec();
                    } else {
                        let mut dec = vec![0u8; sizes[i]];
                        decode_ref_huffman(wire, &mut dec)?;
                        raw_streams[i] = dec;
                    }
                }
                let offsets = merge_ref_offsets(&raw_streams, offsets_n);
                blocks.push(ParsedBlock::Coded {
                    start,
                    end: stop_at,
                    mode,
                    strides,
                    commands: core::mem::take(&mut raw_streams[0]),
                    literals: core::mem::take(&mut raw_streams[1]),
                    offsets,
                });
            }
            4 => {
                let raw = r.bytes(stop_at - start)?.to_vec();
                blocks.push(ParsedBlock::Stored {
                    start,
                    end: stop_at,
                    raw,
                });
            }
            _ => return Err(format!("bad mode {mode}").into()),
        }
        start = stop_at;
    }
    if r.remaining() != 0 {
        return Err("trailing bytes in entropy13 frame".into());
    }
    Ok((
        ParsedStrip {
            raw_len,
            prefix,
            suffix,
            blocks,
        },
        frame,
    ))
}

fn merge_ref_offsets(streams: &[Vec<u8>; 10], n: usize) -> Vec<u32> {
    let (low1, low2, high2) = (&streams[2], &streams[3], &streams[4]);
    let (low3, mid3, high3) = (&streams[5], &streams[6], &streams[7]);
    let (f1, f2) = (&streams[8], &streams[9]);
    let mut out = Vec::with_capacity(n);
    let (mut i1, mut w, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
    for at in 0..n {
        let b1 = (f1[at >> 3] >> (at & 7)) & 1;
        let val = if b1 == 0 {
            let v = u32::from(low1[i1]);
            i1 += 1;
            v
        } else {
            let b2 = (f2[w >> 3] >> (w & 7)) & 1;
            w += 1;
            if b2 == 0 {
                let v = u32::from(low2[i2]) | (u32::from(high2[i2]) << 8);
                i2 += 1;
                v
            } else {
                let v =
                    u32::from(low3[i3]) | (u32::from(mid3[i3]) << 8) | (u32::from(high3[i3]) << 16);
                i3 += 1;
                v
            }
        };
        out.push(val + PREFIX);
    }
    out
}

// ============================================================================
// Phase B Wire Format (per-strip tables OR image-shared tables!)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetMode {
    VOpt16Uniform,
    Pow2PivCo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableScope {
    PerStrip,
    SharedImage,
}

#[derive(Clone, Debug)]
pub struct SharedImageTables {
    pub cmd_tab: safe_pivco::Table,
    pub lit_tab: safe_pivco::Table,
    pub off_vopt: VOptTable,
    pub off_pow2_tab: safe_pivco::Table,
    pub header_bytes: usize,
}

impl SharedImageTables {
    pub fn fit(strips: &[ParsedStrip], off_mode: OffsetMode) -> Self {
        let mut enc = safe_pivco::Encoder::default();
        let mut h_cmd = [0u64; 256];
        let mut h_lit = [0u64; 256];
        let mut h_pow2 = [0u64; 256];
        let mut all_d = Vec::new();
        for s in strips {
            for b in &s.blocks {
                if let ParsedBlock::Coded {
                    commands,
                    literals,
                    offsets,
                    ..
                } = b
                {
                    enc.histogram(&mut h_cmd, commands);
                    enc.histogram(&mut h_lit, literals);
                    match off_mode {
                        OffsetMode::VOpt16Uniform => {
                            all_d.extend(offsets.iter().map(|&o| o - PREFIX));
                        }
                        OffsetMode::Pow2PivCo => {
                            for &o in offsets {
                                let (sym, _, _) = crate::offsets::pow2_encode_sym(o - PREFIX);
                                h_pow2[usize::from(sym)] += 1;
                            }
                        }
                    }
                }
            }
        }
        let cmd_tab = fit_table_from_hist(&h_cmd);
        let lit_tab = fit_table_from_hist(&h_lit);
        let off_vopt = if off_mode == OffsetMode::VOpt16Uniform {
            VOptTable::fit(&all_d, 16)
        } else {
            VOptTable::default()
        };
        let off_pow2_tab = if off_mode == OffsetMode::Pow2PivCo {
            fit_table_from_hist(&h_pow2)
        } else {
            safe_pivco::Table::default()
        };
        let mut hdr = Vec::new();
        cmd_tab.write_nibble_header(&mut hdr);
        lit_tab.write_nibble_header(&mut hdr);
        match off_mode {
            OffsetMode::VOpt16Uniform => off_vopt.write(&mut hdr),
            OffsetMode::Pow2PivCo => off_pow2_tab.write_nibble_header(&mut hdr),
        }
        Self {
            cmd_tab,
            lit_tab,
            off_vopt,
            off_pow2_tab,
            header_bytes: hdr.len(),
        }
    }
}

fn fit_table_from_hist(hist: &[u64; 256]) -> safe_pivco::Table {
    let mut lens = [0u8; 256];
    let mut t = safe_pivco::Table::default();
    if safe_pivco::build_lengths(hist, &mut lens) {
        t.set_lengths(&lens).expect("valid pivco lengths");
    } else {
        lens[0] = 1;
        t.set_lengths(&lens).expect("fallback single-symbol table");
    }
    t
}

/// Encodes one `ParsedStrip` into Phase B wire bytes.
pub fn encode_phase_b_strip(
    strip: &ParsedStrip,
    off_mode: OffsetMode,
    scope: TableScope,
    shared: Option<&SharedImageTables>,
    allow_rle: bool,
) -> Result<Vec<u8>, BoxErr> {
    let mut out = Vec::new();
    out.extend_from_slice(&(strip.raw_len as u32).to_le_bytes());
    if strip.raw_len <= SMALL {
        out.extend_from_slice(&strip.prefix);
        return Ok(out);
    }

    let mut enc = safe_pivco::Encoder::default();
    let local_cmd: safe_pivco::Table;
    let local_lit: safe_pivco::Table;
    let mut local_vopt = VOptTable::default();
    let mut local_pow2 = safe_pivco::Table::default();

    let (cmd_tab, lit_tab, off_vopt, off_pow2) = match (scope, shared) {
        (TableScope::SharedImage, Some(sh)) => {
            (&sh.cmd_tab, &sh.lit_tab, &sh.off_vopt, &sh.off_pow2_tab)
        }
        _ => {
            let mut h_cmd = [0u64; 256];
            let mut h_lit = [0u64; 256];
            let mut h_pow2 = [0u64; 256];
            let mut all_d = Vec::new();
            for b in &strip.blocks {
                if let ParsedBlock::Coded {
                    commands,
                    literals,
                    offsets,
                    ..
                } = b
                {
                    enc.histogram(&mut h_cmd, commands);
                    enc.histogram(&mut h_lit, literals);
                    match off_mode {
                        OffsetMode::VOpt16Uniform => {
                            all_d.extend(offsets.iter().map(|&o| o - PREFIX));
                        }
                        OffsetMode::Pow2PivCo => {
                            for &o in offsets {
                                let (sym, _, _) = crate::offsets::pow2_encode_sym(o - PREFIX);
                                h_pow2[usize::from(sym)] += 1;
                            }
                        }
                    }
                }
            }
            local_cmd = fit_table_from_hist(&h_cmd);
            local_lit = fit_table_from_hist(&h_lit);
            local_cmd.write_nibble_header(&mut out);
            local_lit.write_nibble_header(&mut out);
            match off_mode {
                OffsetMode::VOpt16Uniform => {
                    local_vopt = VOptTable::fit(&all_d, 16);
                    local_vopt.write(&mut out);
                }
                OffsetMode::Pow2PivCo => {
                    local_pow2 = fit_table_from_hist(&h_pow2);
                    local_pow2.write_nibble_header(&mut out);
                }
            }
            (&local_cmd, &local_lit, &local_vopt, &local_pow2)
        }
    };

    out.extend_from_slice(&strip.prefix);
    out.extend_from_slice(&strip.suffix);
    out.push(strip.blocks.len() as u8);

    let mut tmp = Vec::new();
    for b in &strip.blocks {
        match b {
            ParsedBlock::Stored { start, end, raw } => {
                out.push(4);
                out.extend_from_slice(&(*start as u32).to_le_bytes());
                out.extend_from_slice(&(*end as u32).to_le_bytes());
                out.extend_from_slice(raw);
            }
            ParsedBlock::Coded {
                start,
                end,
                mode,
                strides,
                commands,
                literals,
                offsets,
            } => {
                out.push(*mode);
                out.extend_from_slice(&(*start as u32).to_le_bytes());
                out.extend_from_slice(&(*end as u32).to_le_bytes());
                out.extend_from_slice(&(commands.len() as u32).to_le_bytes());
                out.extend_from_slice(&(literals.len() as u32).to_le_bytes());
                out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
                if *mode & 2 != 0 {
                    out.extend_from_slice(&(strides.len() as u16).to_le_bytes());
                    out.extend_from_slice(strides);
                }

                // Commands
                tmp.clear();
                encode_pivco_stream(commands, cmd_tab, &mut enc, allow_rle, &mut tmp)?;
                out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
                out.extend_from_slice(&tmp);

                // Literals
                tmp.clear();
                encode_pivco_stream(literals, lit_tab, &mut enc, allow_rle, &mut tmp)?;
                out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
                out.extend_from_slice(&tmp);

                // Offsets
                match off_mode {
                    OffsetMode::VOpt16Uniform => {
                        let (ids, raw_bits) = encode_vopt16_uniform(offsets, off_vopt);
                        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
                        out.extend_from_slice(&(raw_bits.len() as u32).to_le_bytes());
                        out.extend_from_slice(&ids);
                        out.extend_from_slice(&raw_bits);
                    }
                    OffsetMode::Pow2PivCo => {
                        let (ids, raw_bits) = split_pow2_offsets(offsets);
                        tmp.clear();
                        encode_pivco_stream(&ids, off_pow2, &mut enc, allow_rle, &mut tmp)?;
                        out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
                        out.extend_from_slice(&(raw_bits.len() as u32).to_le_bytes());
                        out.extend_from_slice(&tmp);
                        out.extend_from_slice(&raw_bits);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Reusable per-worker decode scratch (zero per-strip allocations after warmup).
#[derive(Default)]
pub struct PhaseBScratch {
    pub pv: safe_pivco::Decoder,
    pub cmds: Vec<u8>,
    pub lits: Vec<u8>,
    pub off_ids: Vec<u8>,
    pub offsets: Vec<u32>,
    pub rle_tmp: Vec<u8>,
    pub strip_out: Vec<u8>,
}

/// Decodes one Phase B wire strip into `scratch.strip_out[..raw_len]` (returns `raw_len`).
pub fn decode_phase_b_strip(
    wire: &[u8],
    off_mode: OffsetMode,
    scope: TableScope,
    shared: Option<&SharedImageTables>,
    sc: &mut PhaseBScratch,
) -> Result<usize, BoxErr> {
    let mut r = ByteCursor::new(wire);
    let raw_len = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
    // Always maintain +64 bytes guard slack after `raw_len` for safe wild-copy replay!
    if sc.strip_out.len() < raw_len + 64 {
        sc.strip_out.resize(raw_len + 64, 0);
    }
    if raw_len <= SMALL {
        let p = r.bytes(raw_len)?;
        sc.strip_out[..raw_len].copy_from_slice(p);
        return Ok(raw_len);
    }

    let mut local_cmd = safe_pivco::Table::default();
    let mut local_lit = safe_pivco::Table::default();
    let mut local_vopt = VOptTable::default();
    let mut local_pow2 = safe_pivco::Table::default();

    let (cmd_tab, lit_tab, off_vopt, off_pow2) = match (scope, shared) {
        (TableScope::SharedImage, Some(sh)) => {
            (&sh.cmd_tab, &sh.lit_tab, &sh.off_vopt, &sh.off_pow2_tab)
        }
        _ => {
            let n1 = local_cmd.read_nibble_header(&wire[r.pos..])?;
            r.pos += n1;
            let n2 = local_lit.read_nibble_header(&wire[r.pos..])?;
            r.pos += n2;
            match off_mode {
                OffsetMode::VOpt16Uniform => {
                    let (vt, n3) = VOptTable::read(&wire[r.pos..])?;
                    local_vopt = vt;
                    r.pos += n3;
                }
                OffsetMode::Pow2PivCo => {
                    let n3 = local_pow2.read_nibble_header(&wire[r.pos..])?;
                    r.pos += n3;
                }
            }
            (&local_cmd, &local_lit, &local_vopt, &local_pow2)
        }
    };

    let prefix = r.bytes(PREFIX as usize)?;
    let suffix = r.bytes(SUFFIX)?;
    sc.strip_out[..PREFIX as usize].copy_from_slice(prefix);

    let n_blocks = usize::from(r.u8()?);
    let mut repeat = PREFIX as usize;

    for _ in 0..n_blocks {
        let mode = r.u8()?;
        let start = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let end = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        if end > raw_len || start > end {
            return Err("invalid block bounds".into());
        }
        if mode == 4 {
            let raw = r.bytes(end - start)?;
            sc.strip_out[start..end].copy_from_slice(raw);
            continue;
        }
        let n_cmd = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let n_lit = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let n_off = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let strides: &[u8] = if mode & 2 != 0 {
            let ns = usize::from(r.u16()?);
            r.bytes(ns)?
        } else {
            &[]
        };

        let cmd_wlen = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let cmd_wire = r.bytes(cmd_wlen)?;
        let lit_wlen = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let lit_wire = r.bytes(lit_wlen)?;
        let off_a_len = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let off_b_len = u32::from_le_bytes(r.bytes(4)?.try_into().unwrap()) as usize;
        let off_a = r.bytes(off_a_len)?;
        let off_b = r.bytes(off_b_len)?;

        // Decode commands, literals (+32B pad), and offsets (+4 pad)
        if sc.cmds.len() < n_cmd {
            sc.cmds.resize(n_cmd, 0);
        }
        decode_pivco_stream(
            cmd_wire,
            cmd_tab,
            &mut sc.pv,
            &mut sc.rle_tmp,
            &mut sc.cmds[..n_cmd],
        )?;

        if sc.lits.len() < n_lit + 32 {
            sc.lits.resize(n_lit + 32, 0);
        }
        decode_pivco_stream(
            lit_wire,
            lit_tab,
            &mut sc.pv,
            &mut sc.rle_tmp,
            &mut sc.lits[..n_lit],
        )?;

        if sc.offsets.len() < n_off + 4 {
            sc.offsets.resize(n_off + 4, PREFIX);
        }
        match off_mode {
            OffsetMode::VOpt16Uniform => {
                decode_vopt16_uniform(off_a, off_b, off_vopt, n_off, &mut sc.offsets[..n_off])?;
            }
            OffsetMode::Pow2PivCo => {
                if sc.off_ids.len() < n_off {
                    sc.off_ids.resize(n_off, 0);
                }
                decode_pivco_stream(
                    off_a,
                    off_pow2,
                    &mut sc.pv,
                    &mut sc.rle_tmp,
                    &mut sc.off_ids[..n_off],
                )?;
                merge_pow2_offsets(&sc.off_ids[..n_off], off_b, &mut sc.offsets[..n_off])?;
            }
        }
        sc.offsets[n_off] = PREFIX;

        let sub = (mode & 1) != 0;
        let out_slice = &mut sc.strip_out[..raw_len + 64];
        if sub {
            replay_fast::<true>(
                &sc.cmds[..n_cmd],
                &sc.lits[..n_lit + 32],
                n_lit,
                &sc.offsets[..n_off + 4],
                n_off,
                out_slice,
                start,
                end,
                &mut repeat,
            )?;
        } else {
            replay_fast::<false>(
                &sc.cmds[..n_cmd],
                &sc.lits[..n_lit + 32],
                n_lit,
                &sc.offsets[..n_off + 4],
                n_off,
                out_slice,
                start,
                end,
                &mut repeat,
            )?;
        }

        if mode & 2 != 0 {
            apply_cell_deltas(&mut sc.strip_out[..raw_len], start, end, strides);
        }
    }
    // Write raw suffix AFTER all block wild-copies (which can overwrite up to +32 bytes past `end`).
    sc.strip_out[raw_len - SUFFIX..raw_len].copy_from_slice(suffix);
    Ok(raw_len)
}

// ============================================================================
// Pure-safe Fast Burst Match Replay (4x unrolled wild-copy + SIMD SUB + SIMD delta)
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn replay_one_fast<const SUB: bool>(
    code: u8,
    lits: &[u8],
    offsets: &[u32],
    out: &mut [u8],
    lit_at: &mut usize,
    off_at: &mut usize,
    at: &mut usize,
    distance: &mut usize,
) -> Result<(), &'static str> {
    let pair = COMMAND_PACK16[usize::from(code)];
    let lit_len = usize::from(pair as u8);
    let total = usize::from(pair >> 8);
    let base = *at;
    let match_at = base + lit_len;

    let lit16: [u8; 16] = lits[*lit_at..*lit_at + 16].try_into().unwrap();
    if SUB {
        let src = base.checked_sub(*distance).ok_or("sub underflow")?;
        let pred16: [u8; 16] = out[src..src + 16].try_into().unwrap();
        let mut sum = [0u8; 16];
        for k in 0..16 {
            sum[k] = pred16[k].wrapping_add(lit16[k]);
        }
        out[base..base + 16].copy_from_slice(&sum);
    } else {
        out[base..base + 16].copy_from_slice(&lit16);
    }
    *lit_at += lit_len;

    let is_new = usize::from(code >= FIRST_NEW);
    let cand = offsets[*off_at] as usize;
    if is_new != 0 {
        *distance = cand;
    }
    *off_at += is_new;

    let msrc = match_at.checked_sub(*distance).ok_or("match underflow")?;
    let m32: [u8; 32] = out[msrc..msrc + 32].try_into().unwrap();
    out[match_at..match_at + 32].copy_from_slice(&m32);
    *at = base + total;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn replay_fast<const SUB: bool>(
    commands: &[u8],
    lits: &[u8],
    lit_exact_len: usize,
    offsets: &[u32],
    off_exact_len: usize,
    out: &mut [u8],
    start: usize,
    end: usize,
    repeat: &mut usize,
) -> Result<(), BoxErr> {
    let mut at = start;
    let mut lit_at = 0usize;
    let mut off_at = 0usize;
    let mut distance = *repeat;
    // Each command advances `at` by at most 15 + 32 = 47 bytes, so 4 commands advance at most 188 bytes.
    let fast4_guard = out.len().saturating_sub(256);
    let fast1_guard = out.len().saturating_sub(64);
    let mut ci = 0usize;
    let n_cmd = commands.len();

    while ci + 4 <= n_cmd
        && at <= fast4_guard
        && lit_at + 64 <= lits.len()
        && off_at + 4 <= offsets.len()
    {
        let c0 = commands[ci];
        let c1 = commands[ci + 1];
        let c2 = commands[ci + 2];
        let c3 = commands[ci + 3];
        ci += 4;
        replay_one_fast::<SUB>(
            c0,
            lits,
            offsets,
            out,
            &mut lit_at,
            &mut off_at,
            &mut at,
            &mut distance,
        )?;
        replay_one_fast::<SUB>(
            c1,
            lits,
            offsets,
            out,
            &mut lit_at,
            &mut off_at,
            &mut at,
            &mut distance,
        )?;
        replay_one_fast::<SUB>(
            c2,
            lits,
            offsets,
            out,
            &mut lit_at,
            &mut off_at,
            &mut at,
            &mut distance,
        )?;
        replay_one_fast::<SUB>(
            c3,
            lits,
            offsets,
            out,
            &mut lit_at,
            &mut off_at,
            &mut at,
            &mut distance,
        )?;
    }

    while ci < n_cmd && at <= fast1_guard {
        let c = commands[ci];
        ci += 1;
        replay_one_fast::<SUB>(
            c,
            lits,
            offsets,
            out,
            &mut lit_at,
            &mut off_at,
            &mut at,
            &mut distance,
        )?;
    }

    while ci < n_cmd {
        let code = commands[ci];
        ci += 1;
        let pair = COMMAND_PACK16[usize::from(code)];
        let lit_len = usize::from(pair as u8);
        let total = usize::from(pair >> 8);
        let match_at = at + lit_len;
        let next = at + total;

        if SUB {
            if lit_len != 0 {
                let src = at.checked_sub(distance).ok_or("sub underflow")?;
                let (hist, tail) = out.split_at_mut(at);
                for ((d, &p), &v) in tail[..lit_len]
                    .iter_mut()
                    .zip(&hist[src..src + lit_len])
                    .zip(&lits[lit_at..lit_at + lit_len])
                {
                    *d = p.wrapping_add(v);
                }
            }
        } else if lit_len != 0 {
            out[at..match_at].copy_from_slice(&lits[lit_at..lit_at + lit_len]);
        }
        lit_at += lit_len;

        if code >= FIRST_NEW {
            distance = offsets[off_at] as usize;
            off_at += 1;
        }
        let match_len = total - lit_len;
        if match_len != 0 {
            let src = match_at.checked_sub(distance).ok_or("match underflow")?;
            let (hist, tail) = out.split_at_mut(match_at);
            tail[..match_len].copy_from_slice(&hist[src..src + match_len]);
        }
        at = next;
    }

    if at != end || lit_at != lit_exact_len || off_at != off_exact_len {
        return Err(format!(
            "phase_b replay mismatch: at={at}/{end} lit={lit_at}/{lit_exact_len} off={off_at}/{off_exact_len}"
        )
        .into());
    }
    *repeat = distance;
    Ok(())
}

fn apply_cell_deltas(out: &mut [u8], start: usize, end: usize, strides: &[u8]) {
    let mut cell_idx = 0usize;
    let mut pos = start;
    while pos < end {
        let next = ((pos / CELL + 1) * CELL).min(end);
        let stride = usize::from(strides[cell_idx]);
        cell_idx += 1;
        if stride != 0 {
            delta_restore(&mut out[..next], pos, stride);
        }
        pos = next;
    }
}

fn delta_restore(out: &mut [u8], at: usize, stride: usize) {
    if stride == 0 || at < stride || at >= out.len() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if stride <= 16
        && let Some(tok) = archmage::X64V3Token::summon()
    {
        delta_restore_v3(tok, out, at, stride);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if stride <= 16
        && let Some(tok) = archmage::NeonToken::summon()
    {
        delta_restore_neon(tok, out, at, stride);
        return;
    }
    for i in at..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

#[cfg(target_arch = "x86_64")]
const fn delta_rep_mask(stride: usize) -> [u8; 16] {
    let mut mask = [0u8; 16];
    let mut j = 0;
    while j < 16 {
        mask[j] = (16 - stride + (j % stride)) as u8;
        j += 1;
    }
    mask
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn delta_restore_v3(_t: X64V3Token, out: &mut [u8], at: usize, stride: usize) {
    if out.len() - at < 16 || at < 16 {
        for i in at..out.len() {
            out[i] = out[i].wrapping_add(out[i - stride]);
        }
        return;
    }
    let p_init: &[u8; 16] = out[at - 16..at].try_into().unwrap();
    let mut prev = _mm_loadu_si128(p_init);
    let (chunks, tail) = out[at..].as_chunks_mut::<16>();
    let tail_len = tail.len();

    macro_rules! run_s {
        ($s:expr; $($sh:literal),+) => {{
            const M: [u8; 16] = delta_rep_mask($s);
            let rep = _mm_loadu_si128(&M);
            for chunk in chunks {
                let mut x = _mm_loadu_si128(chunk);
                $(x = _mm_add_epi8(x, _mm_slli_si128::<$sh>(x));)+
                x = _mm_add_epi8(x, _mm_shuffle_epi8(prev, rep));
                _mm_storeu_si128(chunk, x);
                prev = x;
            }
        }};
    }
    match stride {
        1 => run_s!(1; 1, 2, 4, 8),
        2 => run_s!(2; 2, 4, 8),
        3 => run_s!(3; 3, 6, 12),
        4 => run_s!(4; 4, 8),
        5 => run_s!(5; 5, 10),
        6 => run_s!(6; 6, 12),
        7 => run_s!(7; 7, 14),
        8 => run_s!(8; 8),
        9 => run_s!(9; 9),
        10 => run_s!(10; 10),
        11 => run_s!(11; 11),
        12 => run_s!(12; 12),
        13 => run_s!(13; 13),
        14 => run_s!(14; 14),
        15 => run_s!(15; 15),
        16 => {
            for chunk in chunks {
                let x = _mm_add_epi8(_mm_loadu_si128(chunk), prev);
                _mm_storeu_si128(chunk, x);
                prev = x;
            }
        }
        _ => {}
    }
    let tail_start = out.len() - tail_len;
    for i in tail_start..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn delta_restore_neon(_t: NeonToken, out: &mut [u8], at: usize, stride: usize) {
    if stride == 16 && out.len() - at >= 16 && at >= 16 {
        let p_init: &[u8; 16] = out[at - 16..at].try_into().unwrap();
        let mut prev = vld1q_u8(p_init);
        let (chunks, tail) = out[at..].as_chunks_mut::<16>();
        let tail_len = tail.len();
        for chunk in chunks {
            let x = vaddq_u8(vld1q_u8(chunk), prev);
            vst1q_u8(chunk, x);
            prev = x;
        }
        let tail_start = out.len() - tail_len;
        for i in tail_start..out.len() {
            out[i] = out[i].wrapping_add(out[i - 16]);
        }
        return;
    }
    for i in at..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}
