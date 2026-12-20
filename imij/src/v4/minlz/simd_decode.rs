// Pure-safe (`#![forbid(unsafe_code)]`) MinLZ v1.1 SIMD block decoder.
// Uses `crate::v4::minlz::pivco` for Huffman streams and `simd_exec` for stats & chunk execution.

use super::Error;
use super::simd_exec::{Tier, exec_exact, ll_stats, load64, off_stats, tok_stats};
use super::{
    CLASS_LENS, CODE_BYTES, CODE_LENS, CURRENT, DELTA, DELTA_LENS, ESC, LAYOUTS, LITS, LL,
    MAX_CHUNK, MAX_CHUNKS, MAX_LEN, MAX_LIT_BLOCKS, OFF_TAB, OFFC, PAD, SLACK, STORED, TOK,
    get_uvarint, rvarint,
};
use crate::v4::minlz::pivco;
use alloc::vec::Vec;

#[derive(Default)]
struct Tables {
    pv: pivco::Decoder,
    tab: [pivco::Table; LITS + 1],
    have: [bool; LITS + 1],
}

#[derive(Clone, Copy)]
struct LitRun {
    at: usize,
    off: usize,
    n: usize,
}

#[derive(Default)]
struct Lits {
    buf: Vec<u8>,
    n: usize,
    blocks: usize,
    stored: Vec<LitRun>,
    run: usize,
}

pub(super) struct SimdDecoder {
    pub(super) tier: Tier,
    t: Tables,
    lits: Lits,
    tok: Vec<u8>,
    ll: Vec<u8>,
    offc: Vec<u8>,
    esc: Vec<u8>,
    raw_pad: Vec<u8>,
}

pub(super) struct Chunk<'a> {
    pub(super) tok: &'a [u8],
    pub(super) ll: &'a [u8],
    pub(super) offc: &'a [u8],
    pub(super) esc: &'a [u8],
    pub(super) raw: &'a [u8],
    pub(super) n_tok: usize,
    pub(super) n_ll: usize,
    pub(super) n_off: usize,
    pub(super) n_esc: usize,
    pub(super) bits: usize,
    pub(super) delta: bool,
    pub(super) flat: bool,
}

struct Reader<'a> {
    recs: &'a [u8],
    body: &'a [u8],
    pos: usize,
    end: usize,
}

const BAD_SIMD: Error = Error::Corrupt("invalid SIMD block");

#[inline]
fn grow_zeroed(buf: &mut Vec<u8>, need: usize) -> Result<(), Error> {
    if buf.len() < need {
        buf.try_reserve_exact(need - buf.len())
            .map_err(|_| Error::TooLarge)?;
        buf.resize(need, 0);
    }
    Ok(())
}

impl SimdDecoder {
    pub(super) fn new() -> Self {
        Self {
            tier: Tier::best(),
            t: Tables::default(),
            lits: Lits::default(),
            tok: Vec::new(),
            ll: Vec::new(),
            offc: Vec::new(),
            esc: Vec::new(),
            raw_pad: Vec::new(),
        }
    }

    fn ensure_chunk_bufs(&mut self, limit: usize) -> Result<(), Error> {
        let cap = limit + PAD;
        let esc_cap = 2 * limit + PAD;
        grow_zeroed(&mut self.tok, cap)?;
        grow_zeroed(&mut self.ll, cap)?;
        grow_zeroed(&mut self.offc, cap)?;
        grow_zeroed(&mut self.esc, esc_cap)?;
        Ok(())
    }

    pub(super) fn decode(&mut self, dst: &mut [u8], block: &[u8]) -> Result<(), Error> {
        if dst.is_empty() || block.is_empty() {
            return Err(BAD_SIMD);
        }
        let limit = (1024 << (block[0] & 7)).min(MAX_CHUNK);
        let body = &block[1..];
        let (lz, n) = rvarint(body).ok_or(BAD_SIMD)?;
        if lz > (body.len() - n) as u64 {
            return Err(BAD_SIMD);
        }
        let lz = lz as usize;
        let mut lr = self.literals(&body[lz..body.len() - n], dst.len())?;
        dst[0] = 0;
        let mut st = [0usize, 0, 1, 0];
        if lz > 0 {
            self.ensure_chunk_bufs(limit)?;
            self.ops(dst, body, lz, limit, &mut st, &mut lr)?;
        }
        if !lr.recs.is_empty() {
            self.lits
                .fill(&mut self.t, &mut lr, 0, usize::MAX, dst.len())?;
        }
        let (d, l, n_lits) = (st[0], st[1], self.lits.n);
        if n_lits == 0 || lr.pos != lr.end || d + n_lits - l != dst.len() {
            return Err(BAD_SIMD);
        }
        self.lits.copy_stored(lr.body, l, n_lits);
        dst[d..].copy_from_slice(&self.lits.buf[l..n_lits]);
        Ok(())
    }

    fn literals<'a>(&mut self, sec: &'a [u8], size: usize) -> Result<Reader<'a>, Error> {
        self.t.have = Default::default();
        let (t, n) = rvarint(sec).ok_or(BAD_SIMD)?;
        if t > (sec.len() - n) as u64 {
            return Err(BAD_SIMD);
        }
        let end = sec.len() - n - t as usize;
        grow_zeroed(&mut self.lits.buf, size + PAD)?;
        self.lits.n = 0;
        self.lits.blocks = 0;
        self.lits.run = 0;
        self.lits.stored.clear();
        Ok(Reader {
            recs: &sec[end..sec.len() - n],
            body: sec,
            pos: 0,
            end,
        })
    }

    fn ops(
        &mut self,
        dst: &mut [u8],
        body: &[u8],
        end: usize,
        limit: usize,
        st: &mut [usize; 4],
        lr: &mut Reader<'_>,
    ) -> Result<(), Error> {
        let (t, n) = rvarint(&body[..end]).ok_or(BAD_SIMD)?;
        if t > (end - n) as u64 {
            return Err(BAD_SIMD);
        }
        let t = t as usize;
        let mut r = Reader {
            recs: &body[end - n - t..end - n],
            body,
            pos: 0,
            end: end - n - t,
        };
        let tier = self.tier;
        let mut i = 0usize;
        while let Some((&flags, recs)) = r.recs.split_first() {
            r.recs = recs;
            if flags & 0xf0 != 0 || i == MAX_CHUNKS {
                return Err(BAD_SIMD);
            }
            let (n_tok, v) = self.t.stream(&mut r, TOK, 1, limit, &mut self.tok, true)?;
            let tok = v.unwrap_or(&self.tok[..]);
            let (mut out, n_lit, n_off, mut n_esc, ok) = tok_stats(tier, &tok[..n_tok]);
            if !ok || (i == 0 && tok[0] & 2 == 0) {
                return Err(BAD_SIMD);
            }

            let (n_ll, v) = self
                .t
                .stream(&mut r, LL, n_lit, n_lit, &mut self.ll, true)?;
            let ll = v.unwrap_or(&self.ll[..]);
            let (sum_ll, n_ll_esc, ok) = ll_stats(tier, &ll[..n_lit]);
            if !ok {
                return Err(BAD_SIMD);
            }

            let (_, v) = self
                .t
                .stream(&mut r, OFFC, n_off, n_off, &mut self.offc, true)?;
            let offc = v.unwrap_or(&self.offc[..]);
            let (bits, ok) = off_stats(tier, &offc[..n_off]);
            if !ok {
                return Err(BAD_SIMD);
            }

            n_esc += n_ll_esc;
            let (_, v) = self
                .t
                .stream(&mut r, ESC, n_esc, n_esc, &mut self.esc, true)?;
            let esc = v.unwrap_or(&self.esc[..]);
            let (sum_esc, _, _) = ll_stats(tier, &esc[..n_esc]);
            out += sum_ll + sum_esc;

            let (e, m) = get_uvarint(r.recs).ok_or(BAD_SIMD)?;
            let nb = bits.div_ceil(8);
            if e != (nb as u64) << 3 || nb > r.end - r.pos || st[0] + out > dst.len() || out < n_tok
            {
                return Err(BAD_SIMD);
            }
            r.recs = &r.recs[m..];

            let raw_body = &body[r.pos..];
            let raw: &[u8] = if raw_body.len() >= nb + PAD {
                raw_body
            } else {
                grow_zeroed(&mut self.raw_pad, nb + PAD)?;
                self.raw_pad[..nb].copy_from_slice(&body[r.pos..r.pos + nb]);
                self.raw_pad[nb..nb + PAD].fill(0);
                &self.raw_pad[..nb + PAD]
            };
            r.pos += nb;

            let c = Chunk {
                tok,
                ll,
                offc,
                esc,
                raw,
                n_tok,
                n_ll,
                n_off,
                n_esc,
                bits,
                delta: (flags & 1) != 0,
                flat: (flags & 2) != 0,
            };

            let need = sum_ll + sum_esc.min(255 * n_ll_esc);
            if st[1] + need > self.lits.n {
                self.lits.fill(&mut self.t, lr, st[1], need, dst.len())?;
            }
            let (lits, at) = self.lits.chunk_lits(lr.body, st[1], st[1] + need);
            st[1] -= at;
            c.run(tier, dst, lits, out, st);
            st[1] += at;
            if st[3] != 0 || st[1] > self.lits.n {
                return Err(BAD_SIMD);
            }
            i += 1;
        }
        if r.pos == r.end {
            Ok(())
        } else {
            Err(BAD_SIMD)
        }
    }
}

impl Lits {
    fn fill(
        &mut self,
        t: &mut Tables,
        r: &mut Reader<'_>,
        l: usize,
        need: usize,
        size: usize,
    ) -> Result<(), Error> {
        while !r.recs.is_empty() && self.n - l < need {
            if self.blocks == MAX_LIT_BLOCKS {
                return Err(BAD_SIMD);
            }
            self.blocks += 1;
            let (n, pos) = (self.n, r.pos);
            let hi = pivco::MAX_BLOCK_SIZE.min(size - n);
            let (nv, v) = t.stream(r, LITS, 1, hi, &mut self.buf[n..], false)?;
            if v.is_some() {
                let open = self.stored.len() > self.run;
                match self.stored.last_mut() {
                    Some(k) if open && k.off + k.n == pos => k.n += nv,
                    _ => {
                        self.stored.try_reserve(1).map_err(|_| Error::TooLarge)?;
                        self.stored.push(LitRun {
                            at: n,
                            off: pos,
                            n: nv,
                        });
                    }
                }
            }
            self.n += nv;
        }
        self.buf[self.n..self.n + PAD].fill(0);
        Ok(())
    }

    fn chunk_lits<'s>(&'s mut self, sec: &'s [u8], a: usize, b: usize) -> (&'s [u8], usize) {
        while self.stored.get(self.run).is_some_and(|r| r.at + r.n <= a) {
            self.run += 1;
        }
        if let Some(&r) = self.stored.get(self.run)
            && r.at <= a
            && b <= r.at + r.n
            && r.off + (b - r.at) + PAD <= sec.len()
        {
            return (&sec[r.off..], r.at);
        }
        self.copy_stored(sec, a, b + PAD);
        (&self.buf, 0)
    }

    fn copy_stored(&mut self, sec: &[u8], a: usize, b: usize) {
        for r in &self.stored[self.run..] {
            if r.at >= b {
                break;
            }
            let (from, to) = (r.at.max(a), (r.at + r.n).min(b));
            if from < to {
                let s = r.off + (from - r.at);
                self.buf[from..to].copy_from_slice(&sec[s..s + (to - from)]);
            }
        }
    }
}

impl Tables {
    fn stream<'a>(
        &mut self,
        r: &mut Reader<'a>,
        k: usize,
        lo: usize,
        hi: usize,
        buf: &mut [u8],
        ensure_pad: bool,
    ) -> Result<(usize, Option<&'a [u8]>), Error> {
        let (e, m) = get_uvarint(r.recs).ok_or(BAD_SIMD)?;
        if e >> 3 > (r.end - r.pos) as u64 {
            return Err(BAD_SIMD);
        }
        r.recs = &r.recs[m..];
        let (size, mode) = ((e >> 3) as usize, (e & 7) as usize);
        let data = &r.body[r.pos..];
        r.pos += size;
        match mode {
            STORED => {
                if size < lo || size > hi {
                    return Err(BAD_SIMD);
                }
                if ensure_pad && data.len() < size + PAD {
                    buf[..size].copy_from_slice(&data[..size]);
                    buf[size..size + PAD].fill(0);
                    return Ok((size, None));
                }
                return Ok((size, Some(data)));
            }
            CURRENT if !self.have[k] => return Err(BAD_SIMD),
            CURRENT => {}
            CODE_LENS | CLASS_LENS | DELTA_LENS => {
                if mode == DELTA_LENS && k != LITS {
                    return Err(BAD_SIMD);
                }
                let t = self.set_table(k, mode, r.recs).ok_or(BAD_SIMD)?;
                r.recs = &r.recs[t..];
            }
            _ => return Err(BAD_SIMD),
        }
        let (mut n, mut payload) = (lo, &data[..size]);
        if k == TOK || k == LITS {
            if size < 2 {
                return Err(BAD_SIMD);
            }
            n = u16::from_le_bytes([payload[0], payload[1]]) as usize;
            payload = &payload[2..];
            if n < lo || n > hi {
                return Err(BAD_SIMD);
            }
        }
        self.pv
            .decode(&mut buf[..n], payload, &self.tab[k])
            .map_err(|e| match e {
                pivco::Error::Alloc => Error::TooLarge,
                _ => BAD_SIMD,
            })?;
        Ok((n, None))
    }

    fn set_table(&mut self, k: usize, mode: usize, b: &[u8]) -> Option<usize> {
        let mut lens = [0u8; 256];
        let n = if mode == CODE_LENS {
            let n = CODE_BYTES[k];
            unpack(&mut lens, b.get(..n)?);
            if (k == LL || k == OFFC) && lens[0] != 0 {
                return None;
            }
            n
        } else if k == TOK {
            let mut g = [0u8; 22];
            let n = g.len() / 2;
            unpack(&mut g, b.get(..n)?);
            if !complete(&g[..14]) || !complete(&g[14..18]) || !complete(&g[18..]) {
                return None;
            }
            let grp = &LAYOUTS[TOK];
            for (v, l) in lens[..136].iter_mut().enumerate() {
                let ml = v >> 2;
                let (gl, f) = (g[grp.class[ml] as usize], g[14 + 4 * (v >> 7) + (v & 3)]);
                *l = (gl + grp.inlen[ml] + f)
                    & ((gl + 15) >> 4).wrapping_neg()
                    & ((f + 15) >> 4).wrapping_neg();
            }
            n
        } else {
            let lay = &LAYOUTS[if mode == DELTA_LENS { DELTA } else { k }];
            let mut cl = [0u8; 256];
            let n = lay.n.div_ceil(2);
            if b.len() < n || (lay.n & 1 != 0 && b[n - 1] >> 4 != 0) {
                return None;
            }
            unpack(&mut cl, &b[..n]);
            for (v, &c) in lay.class[..2 * CODE_BYTES[k.min(LITS)]].iter().enumerate() {
                let x = cl[c as usize];
                lens[v] = (x + lay.inlen[v]) & ((x + 15) >> 4).wrapping_neg();
            }
            n
        };
        let (mut used, mut sum) = (0u32, 0u64);
        for i in (0..2 * CODE_BYTES[k.min(LITS)]).step_by(8) {
            let x = load64(&lens, i);
            used += ((x + 0x0f0f0f0f0f0f0f0f) & 0x1010101010101010).count_ones();
            sum += x.wrapping_mul(0x0101010101010101) >> 56;
        }
        if (used == 1 && sum != 1) || self.tab[k].set_lengths(&lens).is_err() {
            return None;
        }
        self.have[k] = true;
        Some(n)
    }
}

fn unpack(l: &mut [u8], b: &[u8]) {
    for (i, &v) in b.iter().enumerate() {
        l[2 * i] = v & 15;
        l[2 * i + 1] = v >> 4;
    }
}

fn complete(l: &[u8]) -> bool {
    let k: usize = l.iter().filter(|&&v| v != 0).map(|&v| 1 << (15 - v)).sum();
    k == 1 << 15
}

impl Chunk<'_> {
    fn run(&self, tier: Tier, dst: &mut [u8], lits: &[u8], out: usize, st: &mut [usize; 4]) {
        let (mut k, mut cur) = (self.n_tok, [self.n_ll, self.n_off, self.n_esc, self.bits]);
        let end = st[0] + out;
        if end + SLACK > dst.len() {
            (k, cur) = self.split(end, dst.len());
        }
        if !self.flat {
            if k > 0 {
                tier.exec(dst, lits, self, k, st);
            }
        } else if k > 0 {
            let (mut k0, mut cur0) = (0usize, [0usize; 4]);
            if st[0] < MAX_LEN {
                (k0, cur0) = self.head(st[0], k);
                exec_exact(dst, lits, self, 0, k0, [0; 4], st);
            }
            if k > k0 {
                tier.exec_flat(dst, lits, self, k0, k, cur0, st);
            }
        }
        if k < self.n_tok {
            exec_exact(dst, lits, self, k, self.n_tok, cur, st);
        }
    }

    fn head(&self, mut d: usize, k: usize) -> (usize, [usize; 4]) {
        let (mut li, mut oi, mut gi, mut pos, mut n) = (0, 0, 0, 0, 0);
        while n < k && d < MAX_LEN {
            let t = self.tok[n];
            if t & 2 != 0 {
                let mut ll = usize::from(self.ll[li]);
                li += 1;
                if ll > MAX_LEN {
                    ll += usize::from(self.esc[gi]);
                    gi += 1;
                }
                d += ll;
            }
            let mut ml = usize::from(t >> 2);
            if ml > MAX_LEN {
                ml += usize::from(self.esc[gi]);
                gi += 1;
            }
            if t & 1 == 0 {
                pos += (OFF_TAB[usize::from(self.offc[oi])] >> 24) as usize;
                oi += 1;
            }
            d += ml;
            n += 1;
        }
        (n, [li, oi, gi, pos])
    }

    fn split(&self, mut end: usize, limit: usize) -> (usize, [usize; 4]) {
        let (mut li, mut oi, mut gi, mut pos) = (self.n_ll, self.n_off, self.n_esc, self.bits);
        let mut k = self.n_tok;
        while k > 0 && end + SLACK > limit {
            k -= 1;
            let t = self.tok[k];
            let mut n = usize::from(t >> 2);
            if n > MAX_LEN {
                gi -= 1;
                n += usize::from(self.esc[gi]);
            }
            if t & 2 != 0 {
                li -= 1;
                let mut ll = usize::from(self.ll[li]);
                if ll > MAX_LEN {
                    gi -= 1;
                    ll += usize::from(self.esc[gi]);
                }
                n += ll;
            }
            if t & 1 == 0 {
                oi -= 1;
                pos -= (OFF_TAB[usize::from(self.offc[oi])] >> 24) as usize;
            }
            end -= n;
        }
        (k, [li, oi, gi, pos])
    }
}
