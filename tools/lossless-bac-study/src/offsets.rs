// Pure-safe (`#![forbid(unsafe_code)]`) unified offset codecs for Phase B:
// - `VOptTable`: OpenZL-style V-optimal K-bucket DP (preserving stride spikes as 0-ebit singletons)
// - `VOpt16Uniform`: 100% entropy-free 4-bit uniform bucket IDs + packed raw low bits
// - `Pow2Bin`: fixed power-of-two bins (0..32 verbatim, >=32 8 sub-bins/octave) + `safe_pivco` IDs
//   + packed raw low bits (zero V-opt table header).

use crate::safe_pivco;
use std::collections::BTreeMap;

pub const PREFIX: u32 = 32;

/// Number of extra raw bits for each Pow2-Bin symbol `0..256`.
/// Symbols `0..32` have `0` extra bits (`base = sym`); `sym >= 32` uses `group = sym - 32`,
/// `exp = 5 + (group >> 3)`, `sub = group & 7`, `ebits = exp - 3`,
/// `base = (1 << exp) + (sub << (exp - 3))`.
/// Supports offsets up to `2^27` (`ebits <= 24`, symbols `0..192`).
pub const POW2_EBITS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut s = 32usize;
    while s < 224 {
        let group = s - 32;
        let exp = 5 + (group >> 3);
        let eb = exp - 3;
        if eb <= 24 {
            t[s] = eb as u8;
        }
        s += 1;
    }
    t
};

pub const POW2_BASE: [u32; 256] = {
    let mut t = [PREFIX; 256];
    let mut s = 0usize;
    while s < 224 {
        if s < 32 {
            t[s] = s as u32 + PREFIX;
        } else {
            let group = (s - 32) as u32;
            let exp = 5 + (group >> 3);
            let eb = exp - 3;
            let sub = group & 7;
            if eb <= 24 {
                t[s] = (1u32 << exp) + (sub << eb) + PREFIX;
            }
        }
        s += 1;
    }
    t
};

pub const POW2_MASK: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 0usize;
    while s < 256 {
        let eb = POW2_EBITS[s];
        t[s] = if eb == 0 { 0 } else { (1u64 << eb) - 1 };
        s += 1;
    }
    t
};

#[inline(always)]
pub fn pow2_encode_sym(d: u32) -> (u8, u32, u8) {
    if d < 32 {
        (d as u8, 0, 0)
    } else {
        let exp = 31 - d.leading_zeros();
        let eb = exp - 3;
        let sub = (d >> eb) & 7;
        let sym = 32 + ((exp - 5) << 3) + sub;
        let rem = d & ((1u32 << eb) - 1);
        (sym as u8, rem, eb as u8)
    }
}

/// LSB-first raw bit packer with trailing 8-byte guard slack for branchless `u64` loads.
pub struct BitPacker {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl Default for BitPacker {
    fn default() -> Self {
        Self::new()
    }
}

impl BitPacker {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, val: u32, width: u8) {
        if width == 0 {
            return;
        }
        self.acc |= u64::from(val) << self.bits;
        self.bits += u32::from(width);
        while self.bits >= 8 {
            self.bytes.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.acc as u8);
        }
        self.bytes
    }
}

#[inline(always)]
fn load_u64_padded(buf: &[u8], byte_pos: usize) -> u64 {
    if let Some(c) = buf.get(byte_pos..byte_pos + 8) {
        u64::from_le_bytes(c.try_into().unwrap())
    } else {
        let mut tmp = [0u8; 8];
        if byte_pos < buf.len() {
            let n = buf.len() - byte_pos;
            tmp[..n].copy_from_slice(&buf[byte_pos..]);
        }
        u64::from_le_bytes(tmp)
    }
}

/// V-optimal K-bucket offset table (`d = offset - PREFIX`).
/// Pre-adds `PREFIX` into `bases_plus_prefix` so decode adds zero extra instructions!
#[derive(Clone, Debug)]
pub struct VOptTable {
    pub k: usize,
    pub bases: [u32; 32],
    pub bases_plus_prefix: [u32; 32],
    pub ebits: [u8; 32],
    pub masks: [u64; 32],
}

impl Default for VOptTable {
    fn default() -> Self {
        Self {
            k: 1,
            bases: [0; 32],
            bases_plus_prefix: [PREFIX; 32],
            ebits: [24; 32],
            masks: [(1u64 << 24) - 1; 32],
        }
    }
}

impl VOptTable {
    pub fn header_bytes(&self) -> usize {
        1 + self.k * 4
    }

    /// Writes `1 byte K + K * (u24 base + u8 ebits)`.
    pub fn write(&self, out: &mut Vec<u8>) {
        out.push(self.k as u8);
        for i in 0..self.k {
            let b = self.bases[i];
            out.push(b as u8);
            out.push((b >> 8) as u8);
            out.push((b >> 16) as u8);
            out.push(self.ebits[i]);
        }
    }

    pub fn read(src: &[u8]) -> Result<(Self, usize), &'static str> {
        if src.is_empty() {
            return Err("vopt table truncated");
        }
        let k = usize::from(src[0]);
        if k == 0 || k > 32 || src.len() < 1 + k * 4 {
            return Err("invalid vopt table");
        }
        let mut t = Self {
            k,
            bases: [0; 32],
            bases_plus_prefix: [PREFIX; 32],
            ebits: [0; 32],
            masks: [0; 32],
        };
        for i in 0..k {
            let off = 1 + i * 4;
            let b = u32::from(src[off])
                | (u32::from(src[off + 1]) << 8)
                | (u32::from(src[off + 2]) << 16);
            let eb = src[off + 3];
            if eb > 24 {
                return Err("vopt ebits > 24");
            }
            t.bases[i] = b;
            t.bases_plus_prefix[i] = b + PREFIX;
            t.ebits[i] = eb;
            t.masks[i] = if eb == 0 { 0 } else { (1u64 << eb) - 1 };
        }
        Ok((t, 1 + k * 4))
    }

    /// Fits an optimal `<= max_k` bucket table over `d = offset - PREFIX` values.
    pub fn fit(values: &[u32], max_k: usize) -> Self {
        let max_k = max_k.clamp(1, 32);
        if values.is_empty() {
            let mut t = Self::default();
            t.ebits[0] = 0;
            t.masks[0] = 0;
            return t;
        }
        let mut hist = BTreeMap::<u32, u64>::new();
        for &v in values {
            *hist.entry(v).or_insert(0) += 1;
        }
        let mut items: Vec<(u32, u32, u64)> = hist.into_iter().map(|(v, c)| (v, v, c)).collect();

        const MAX_ITEMS: usize = 320;
        if items.len() > MAX_ITEMS {
            let mut by_freq: Vec<(usize, u64)> = items
                .iter()
                .enumerate()
                .map(|(i, &(_, _, c))| (i, c))
                .collect();
            by_freq.sort_unstable_by_key(|a| core::cmp::Reverse(a.1));
            let mut is_spike = vec![false; items.len()];
            for &(idx, _) in by_freq.iter().take(64) {
                is_spike[idx] = true;
            }
            let total_non_spike: usize = is_spike.iter().filter(|&&s| !s).count();
            let target_non_spike = MAX_ITEMS.saturating_sub(64).max(1);
            let group_sz = total_non_spike.div_ceil(target_non_spike).max(1);
            let mut merged = Vec::with_capacity(MAX_ITEMS + 16);
            let mut cur: Option<(u32, u32, u64, usize)> = None;
            for (i, &(lo, hi, cnt)) in items.iter().enumerate() {
                if is_spike[i] {
                    if let Some((a, b, c, _)) = cur.take() {
                        merged.push((a, b, c));
                    }
                    merged.push((lo, hi, cnt));
                } else if let Some((a, prev_hi, c, n)) = cur {
                    if n < group_sz {
                        cur = Some((a, hi, c + cnt, n + 1));
                    } else {
                        merged.push((a, prev_hi, c));
                        cur = Some((lo, hi, cnt, 1));
                    }
                } else {
                    cur = Some((lo, hi, cnt, 1));
                }
            }
            if let Some((a, b, c, _)) = cur {
                merged.push((a, b, c));
            }
            items = merged;
        }

        let m = items.len();
        let k_eff = max_k.min(m).max(1);
        let mut pref = vec![0u64; m + 1];
        for i in 0..m {
            pref[i + 1] = pref[i] + items[i].2;
        }
        let range_ebits = |i: usize, j: usize| -> u8 {
            let span = items[j].1 - items[i].0;
            if span == 0 {
                0
            } else {
                (u32::BITS - span.leading_zeros()) as u8
            }
        };

        let inf = u64::MAX / 4;
        let mut dp = vec![vec![inf; m]; k_eff + 1];
        let mut split = vec![vec![0usize; m]; k_eff + 1];
        for j in 0..m {
            dp[1][j] = pref[j + 1] * u64::from(range_ebits(0, j));
            split[1][j] = 0;
        }
        for b in 2..=k_eff {
            for j in (b - 1)..m {
                let mut best_cost = inf;
                let mut best_i = b - 1;
                for i in (b - 1)..=j {
                    let prev = dp[b - 1][i - 1];
                    if prev >= best_cost {
                        continue;
                    }
                    let cnt = pref[j + 1] - pref[i];
                    let cost = prev + cnt * u64::from(range_ebits(i, j));
                    if cost < best_cost {
                        best_cost = cost;
                        best_i = i;
                    }
                }
                dp[b][j] = best_cost;
                split[b][j] = best_i;
            }
        }

        let mut ranges = Vec::with_capacity(k_eff);
        let mut cur_j = m - 1;
        for b in (1..=k_eff).rev() {
            let start_i = split[b][cur_j];
            ranges.push((items[start_i].0, range_ebits(start_i, cur_j)));
            if start_i == 0 {
                break;
            }
            cur_j = start_i - 1;
        }
        ranges.reverse();

        let mut t = Self {
            k: ranges.len(),
            bases: [0; 32],
            bases_plus_prefix: [PREFIX; 32],
            ebits: [0; 32],
            masks: [0; 32],
        };
        for (i, &(b, eb)) in ranges.iter().enumerate() {
            t.bases[i] = b;
            t.bases_plus_prefix[i] = b + PREFIX;
            t.ebits[i] = eb;
            t.masks[i] = if eb == 0 { 0 } else { (1u64 << eb) - 1 };
        }
        t
    }

    #[inline(always)]
    pub fn lookup(&self, d: u32) -> (u8, u32) {
        let idx = self.bases[..self.k]
            .partition_point(|&b| b <= d)
            .saturating_sub(1);
        (idx as u8, d - self.bases[idx])
    }
}

/// Encodes `offsets` (`>= PREFIX`) using 4-bit uniform V-opt16 bucket IDs + packed raw low bits.
pub fn encode_vopt16_uniform(offsets: &[u32], table: &VOptTable) -> (Vec<u8>, Vec<u8>) {
    let mut ids = Vec::with_capacity(offsets.len().div_ceil(2));
    let mut bp = BitPacker::new();
    let mut pair_idx = 0usize;
    let mut cur_byte = 0u8;
    for &off in offsets {
        let d = off - PREFIX;
        let (id, rem) = table.lookup(d);
        bp.push(rem, table.ebits[usize::from(id)]);
        if (pair_idx & 1) == 0 {
            cur_byte = id & 0x0F;
        } else {
            ids.push(cur_byte | ((id & 0x0F) << 4));
        }
        pair_idx += 1;
    }
    if (pair_idx & 1) != 0 {
        ids.push(cur_byte);
    }
    (ids, bp.finish())
}

/// Fast 2-at-a-time decoder for 4-bit uniform V-opt16 offsets directly into `out[..count]`.
/// `out` must have length `>= count + 4`.
pub fn decode_vopt16_uniform(
    packed_ids: &[u8],
    raw_bits: &[u8],
    table: &VOptTable,
    count: usize,
    out: &mut [u32],
) -> Result<(), &'static str> {
    if packed_ids.len() < count.div_ceil(2) || out.len() < count {
        return Err("vopt16 buffer too short");
    }
    let bases = &table.bases_plus_prefix;
    let ebits = &table.ebits;
    let masks = &table.masks;
    let safe_bits = raw_bits.len().saturating_sub(8) * 8;
    let mut bit_pos = 0usize;
    let pairs = count >> 1;
    let mut oi = 0usize;

    let mut pi = 0usize;
    while pi < pairs && bit_pos + 48 <= safe_bits {
        let b = packed_ids[pi];
        let id0 = usize::from(b & 0x0F);
        let id1 = usize::from(b >> 4);
        let w = u64::from_le_bytes(
            raw_bits[bit_pos >> 3..(bit_pos >> 3) + 8]
                .try_into()
                .unwrap(),
        ) >> (bit_pos & 7);
        let eb0 = usize::from(ebits[id0]);
        let eb1 = usize::from(ebits[id1]);
        out[oi] = bases[id0] + ((w & masks[id0]) as u32);
        out[oi + 1] = bases[id1] + (((w >> eb0) & masks[id1]) as u32);
        bit_pos += eb0 + eb1;
        oi += 2;
        pi += 1;
    }

    while pi < pairs {
        let b = packed_ids[pi];
        let id0 = usize::from(b & 0x0F);
        let id1 = usize::from(b >> 4);
        let eb0 = usize::from(ebits[id0]);
        let eb1 = usize::from(ebits[id1]);
        let w0 = load_u64_padded(raw_bits, bit_pos >> 3) >> (bit_pos & 7);
        out[oi] = bases[id0] + ((w0 & masks[id0]) as u32);
        bit_pos += eb0;
        let w1 = load_u64_padded(raw_bits, bit_pos >> 3) >> (bit_pos & 7);
        out[oi + 1] = bases[id1] + ((w1 & masks[id1]) as u32);
        bit_pos += eb1;
        oi += 2;
        pi += 1;
    }

    if (count & 1) != 0 {
        let id = usize::from(packed_ids[pairs] & 0x0F);
        let eb = usize::from(ebits[id]);
        let w = load_u64_padded(raw_bits, bit_pos >> 3) >> (bit_pos & 7);
        out[oi] = bases[id] + ((w & masks[id]) as u32);
        bit_pos += eb;
    }
    if bit_pos.div_ceil(8) > raw_bits.len() {
        return Err("vopt16 raw bits overrun");
    }
    Ok(())
}

/// Encodes `offsets` (`>= PREFIX`) into `(pow2_ids, packed_raw_bits)`.
pub fn split_pow2_offsets(offsets: &[u32]) -> (Vec<u8>, Vec<u8>) {
    let mut ids = Vec::with_capacity(offsets.len());
    let mut bp = BitPacker::new();
    for &off in offsets {
        let (sym, rem, eb) = pow2_encode_sym(off - PREFIX);
        ids.push(sym);
        bp.push(rem, eb);
    }
    (ids, bp.finish())
}

/// Decodes Pow2-Bin offsets from already-decoded `ids[..count]` + `raw_bits` into `out[..count]`.
pub fn merge_pow2_offsets(
    ids: &[u8],
    raw_bits: &[u8],
    out: &mut [u32],
) -> Result<(), &'static str> {
    let count = ids.len();
    if out.len() < count {
        return Err("pow2 out too short");
    }
    let safe_bits = raw_bits.len().saturating_sub(8) * 8;
    let mut bit_pos = 0usize;
    let mut i = 0usize;

    while i + 2 <= count && bit_pos + 48 <= safe_bits {
        let s0 = usize::from(ids[i]);
        let s1 = usize::from(ids[i + 1]);
        let w = u64::from_le_bytes(
            raw_bits[bit_pos >> 3..(bit_pos >> 3) + 8]
                .try_into()
                .unwrap(),
        ) >> (bit_pos & 7);
        let eb0 = usize::from(POW2_EBITS[s0]);
        let eb1 = usize::from(POW2_EBITS[s1]);
        out[i] = POW2_BASE[s0] + ((w & POW2_MASK[s0]) as u32);
        out[i + 1] = POW2_BASE[s1] + (((w >> eb0) & POW2_MASK[s1]) as u32);
        bit_pos += eb0 + eb1;
        i += 2;
    }

    while i < count {
        let s = usize::from(ids[i]);
        let eb = usize::from(POW2_EBITS[s]);
        let w = load_u64_padded(raw_bits, bit_pos >> 3) >> (bit_pos & 7);
        out[i] = POW2_BASE[s] + ((w & POW2_MASK[s]) as u32);
        bit_pos += eb;
        i += 1;
    }
    if bit_pos.div_ceil(8) > raw_bits.len() {
        return Err("pow2 raw bits overrun");
    }
    Ok(())
}

/// Encodes an arbitrary-length byte stream with `safe_pivco` in `<= 65535`-byte chunks sharing `t`.
/// Format: `[mode: 1B]`:
/// - `0`: raw stored (`src` verbatim)
/// - `1`: chunked `safe_pivco` (`[chunk_len_u16 + block_bytes]*`)
/// - `2`: dominant-byte RLE (`[dom_byte: 1B] + [rle_len: u32 LE] + pivco_chunks_or_raw`)
pub fn encode_pivco_stream(
    src: &[u8],
    t: &safe_pivco::Table,
    enc: &mut safe_pivco::Encoder,
    allow_rle: bool,
    out: &mut Vec<u8>,
) -> Result<(), safe_pivco::Error> {
    if src.is_empty() {
        out.push(0);
        return Ok(());
    }
    // Check dominant-byte RLE opportunity on skewed streams (e.g. indexed commands).
    if allow_rle && src.len() >= 64 {
        let mut hist = [0u64; 256];
        enc.histogram(&mut hist, src);
        let (mut dom, mut dom_cnt) = (0u8, 0u64);
        for (s, &c) in hist.iter().enumerate() {
            if c > dom_cnt {
                dom = s as u8;
                dom_cnt = c;
            }
        }
        if dom_cnt * 100 >= src.len() as u64 * 65 {
            let mut rle = Vec::with_capacity(src.len() / 2);
            let mut i = 0usize;
            while i < src.len() {
                let b = src[i];
                if b == dom {
                    let mut run = 1usize;
                    while i + run < src.len() && run < 256 && src[i + run] == dom {
                        run += 1;
                    }
                    rle.push(dom);
                    rle.push((run - 1) as u8);
                    i += run;
                } else {
                    rle.push(b);
                    i += 1;
                }
            }
            if rle.len() + 6 < src.len() {
                // Build a dedicated table for the RLE stream if worthwhile, else store RLE raw.
                let mut rhist = [0u64; 256];
                enc.histogram(&mut rhist, &rle);
                let mut rlens = [0u8; 256];
                let mut rt = safe_pivco::Table::default();
                let mut coded = Vec::new();
                if safe_pivco::build_lengths(&rhist, &mut rlens) && rt.set_lengths(&rlens).is_ok() {
                    rt.write_nibble_header(&mut coded);
                    if encode_chunks(&rle, &rt, enc, &mut coded).is_ok()
                        && coded.len() + 1 < rle.len()
                    {
                        out.push(3); // RLE + inline PivCo table
                        out.push(dom);
                        out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
                        out.extend_from_slice(&coded);
                        return Ok(());
                    }
                }
                out.push(2); // RLE raw
                out.push(dom);
                out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
                out.extend_from_slice(&rle);
                return Ok(());
            }
        }
    }

    let mut coded = Vec::with_capacity(src.len());
    encode_chunks(src, t, enc, &mut coded)?;
    if coded.len() < src.len() {
        out.push(1);
        out.extend_from_slice(&coded);
    } else {
        out.push(0);
        out.extend_from_slice(src);
    }
    Ok(())
}

fn encode_chunks(
    src: &[u8],
    t: &safe_pivco::Table,
    enc: &mut safe_pivco::Encoder,
    out: &mut Vec<u8>,
) -> Result<(), safe_pivco::Error> {
    for chunk in src.chunks(safe_pivco::MAX_BLOCK_SIZE) {
        let blk = enc.encode_vec(chunk, t)?;
        out.extend_from_slice(&(blk.len() as u32).to_le_bytes());
        out.extend_from_slice(&blk);
    }
    Ok(())
}

/// Decodes a stream written by [`encode_pivco_stream`] into `dst[..exact_len]`.
pub fn decode_pivco_stream(
    src: &[u8],
    t: &safe_pivco::Table,
    dec: &mut safe_pivco::Decoder,
    rle_scratch: &mut Vec<u8>,
    dst: &mut [u8],
) -> Result<(), &'static str> {
    if dst.is_empty() {
        return Ok(());
    }
    let (&mode, body) = src.split_first().ok_or("empty pivco stream")?;
    match mode {
        0 => {
            if body.len() != dst.len() {
                return Err("raw stream length mismatch");
            }
            dst.copy_from_slice(body);
            Ok(())
        }
        1 => decode_chunks(body, t, dec, dst),
        2 | 3 => {
            if body.len() < 5 {
                return Err("short rle header");
            }
            let dom = body[0];
            let rle_len = u32::from_le_bytes(body[1..5].try_into().unwrap()) as usize;
            let rest = &body[5..];
            let rle_bytes: &[u8] = if mode == 2 {
                if rest.len() != rle_len {
                    return Err("raw rle length mismatch");
                }
                rest
            } else {
                let mut rt = safe_pivco::Table::default();
                let hdr_n = rt.read_nibble_header(rest).map_err(|_| "bad rle table")?;
                rle_scratch.resize(rle_len, 0);
                decode_chunks(&rest[hdr_n..], &rt, dec, &mut rle_scratch[..rle_len])?;
                &rle_scratch[..rle_len]
            };
            let mut si = 0usize;
            let mut di = 0usize;
            while si < rle_bytes.len() {
                let b = rle_bytes[si];
                si += 1;
                if b == dom {
                    if si >= rle_bytes.len() {
                        return Err("truncated rle run");
                    }
                    let run = usize::from(rle_bytes[si]) + 1;
                    si += 1;
                    if di + run > dst.len() {
                        return Err("rle output overflow");
                    }
                    dst[di..di + run].fill(dom);
                    di += run;
                } else {
                    if di >= dst.len() {
                        return Err("rle literal overflow");
                    }
                    dst[di] = b;
                    di += 1;
                }
            }
            if di != dst.len() {
                return Err("rle output underflow");
            }
            Ok(())
        }
        _ => Err("unknown pivco stream mode"),
    }
}

fn decode_chunks(
    mut body: &[u8],
    t: &safe_pivco::Table,
    dec: &mut safe_pivco::Decoder,
    dst: &mut [u8],
) -> Result<(), &'static str> {
    let mut off = 0usize;
    while off < dst.len() {
        let take = (dst.len() - off).min(safe_pivco::MAX_BLOCK_SIZE);
        if body.len() < 4 {
            return Err("truncated pivco chunk header");
        }
        let blen = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
        body = &body[4..];
        if body.len() < blen {
            return Err("truncated pivco chunk body");
        }
        dec.decode(&mut dst[off..off + take], &body[..blen], t)
            .map_err(|_| "pivco block decode failed")?;
        body = &body[blen..];
        off += take;
    }
    if !body.is_empty() {
        return Err("trailing pivco chunk bytes");
    }
    Ok(())
}
