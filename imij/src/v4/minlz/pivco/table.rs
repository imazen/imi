// PivCo coding table & compact nibble code-length header serialization
// (Apache-2.0, derived from MinIO `minlz::pivco::table` / Marcin Zukowski `pivco-huffman`).

use super::{
    ERR_CODE_LEN, ERR_KRAFT, ERR_NO_SYMBOLS, ERR_TRUNCATED, Error, KIND_BOTH, KIND_FLAT, KIND_FULL,
    KIND_LEAF_LEFT, MAX_CODE_LEN, R2S_LEN, Rec, load64, store64,
};
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct Table {
    pub(crate) lens: [u8; 256],
    pub(crate) s2r: [u8; 256],
    pub(crate) r2s: [u8; R2S_LEN],
    pub(crate) sched: [Rec; 255],
    pub(crate) nsched: u16,
    pub(crate) nranks: u16,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            lens: [0; 256],
            s2r: [0; 256],
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Chunk {
    depth: u8,
    bit: u8,
    idx: u8,
}

#[derive(Clone, Copy, Default)]
struct Open {
    this: usize,
    lrank: usize,
    rrec: usize,
    rrank: usize,
    depth: u8,
    right: bool,
}

impl Table {
    /// Builds the coding tree from `lens` (`0..=11`), matching upstream wire trees byte-for-byte.
    pub fn set_lengths(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        self.nsched = 0;
        let or = lens
            .as_chunks::<8>()
            .0
            .iter()
            .fold(0u64, |a, c| a | load64(c, 0));
        if or & 0xF0F0_F0F0_F0F0_F0F0 != 0 {
            return Err(ERR_CODE_LEN);
        }
        self.lens = *lens;
        self.build()
    }

    /// Compact nibble-packed table header: `1 byte max_sym + ceil((max_sym+1)/2) nibble bytes`.
    /// Supports arbitrary shared or per-strip PivCo tables without external dependencies.
    pub fn write_nibble_header(&self, out: &mut Vec<u8>) {
        let mut last = 0usize;
        for (i, &l) in self.lens.iter().enumerate() {
            if l != 0 {
                last = i;
            }
        }
        out.push(last as u8);
        let n = last + 1;
        let mut i = 0;
        while i < n {
            let lo = self.lens[i] & 15;
            let hi = if i + 1 < n { self.lens[i + 1] & 15 } else { 0 };
            out.push(lo | (hi << 4));
            i += 2;
        }
    }

    /// Reads a table written by [`Self::write_nibble_header`] and returns bytes consumed.
    pub fn read_nibble_header(&mut self, src: &[u8]) -> Result<usize, Error> {
        if src.is_empty() {
            return Err(ERR_TRUNCATED);
        }
        let n = usize::from(src[0]) + 1;
        let nb = n.div_ceil(2);
        if src.len() < 1 + nb {
            return Err(ERR_TRUNCATED);
        }
        let mut lens = [0u8; 256];
        for (i, &b) in src[1..1 + nb].iter().enumerate() {
            lens[2 * i] = b & 15;
            if 2 * i + 1 < n {
                lens[2 * i + 1] = b >> 4;
            } else if (b >> 4) != 0 {
                return Err(Error::Corrupt("non-zero table padding nibble"));
            }
        }
        self.set_lengths(&lens)?;
        Ok(1 + nb)
    }

    #[inline(always)]
    pub fn valid(&self) -> bool {
        self.nsched != 0
    }

    pub fn lens(&self) -> &[u8; 256] {
        &self.lens
    }

    /// Exact encoded block byte length for symbol histogram `h`.
    pub fn block_size(&self, h: &[u64]) -> Option<usize> {
        if !self.valid() {
            return None;
        }
        let mut cum = [0u64; 257];
        let (lens, s2r) = (&self.lens[..h.len()], &self.s2r[..h.len()]);
        for (s, &f) in h.iter().enumerate() {
            if f != 0 {
                if lens[s] == 0 {
                    return None;
                }
                cum[usize::from(s2r[s]) + 1] += f;
            }
        }
        let c = &mut cum[..usize::from(self.nranks) + 1];
        for r in 1..c.len() {
            c[r] += c[r - 1];
        }
        Some(self.node_size(&cum, 0, 0, usize::from(self.nranks)))
    }

    fn node_size(&self, cum: &[u64; 257], rec: usize, lo: usize, hi: usize) -> usize {
        let n = (cum[hi] - cum[lo]) as usize;
        if n == 0 {
            return 0;
        }
        let r = self.sched[rec];
        let bm = (n + 7) >> 3;
        match r.kind() {
            KIND_FLAT => (n * usize::from(r.flat_depth()) + 7) >> 3,
            KIND_BOTH => bm,
            KIND_LEAF_LEFT => 2 + bm + self.node_size(cum, rec + 1, lo + 1, hi),
            _ => {
                let mid = usize::from(r.param) + 1;
                2 + bm
                    + self.node_size(cum, rec + 1, lo, mid)
                    + self.node_size(cum, rec + usize::from(r.right), mid, hi)
            }
        }
    }

    fn build(&mut self) -> Result<(), Error> {
        let l = &self.lens;
        let mut q = 32;
        while q > 1 && load64(l, 8 * q - 8) == 0 {
            q -= 1;
        }
        let mut h = [[0u8; 16]; 8];
        for i in 0..q {
            for s in 0..8 {
                h[s][usize::from(l[s * q + i] & 15)] += 1;
            }
        }
        h[0][0] += (256 - 8 * q) as u8;

        let mut count = [0u16; MAX_CODE_LEN + 1];
        let mut base = [0u8; 16];
        let (mut n, mut kraft) = (0usize, 0usize);
        for ln in 1..=MAX_CODE_LEN {
            let c: usize = h.iter().map(|s| usize::from(s[ln])).sum();
            base[ln] = n as u8;
            count[ln] = c as u16;
            n += c;
            kraft += c << (MAX_CODE_LEN - ln);
        }
        let zeros: usize = h.iter().map(|s| usize::from(s[0])).sum();
        if n + zeros != 256 {
            return Err(ERR_CODE_LEN);
        }
        if n == 0 {
            return Err(ERR_NO_SYMBOLS);
        }

        let mut cur = [[0u8; 16]; 8];
        let (mut b0, mut b1, mut z) = (load64(&base, 0), load64(&base, 8), n as u8);
        for (c, hk) in cur.iter_mut().zip(&h) {
            store64(c, 0, b0);
            store64(c, 8, b1);
            c[0] = z;
            z = z.wrapping_add(hk[0]);
            b0 = b0.wrapping_add(load64(hk, 0));
            b1 = b1.wrapping_add(load64(hk, 8));
        }
        let mut items = [0u8; 256];
        for i in 0..q {
            for s in 0..8 {
                let ln = usize::from(l[s * q + i] & 15);
                let p = cur[s][ln];
                items[usize::from(p)] = (s * q + i) as u8;
                cur[s][ln] = p.wrapping_add(1);
            }
        }

        self.s2r = [0xFF; 256];
        if n == 1 {
            let s = items[0];
            self.sched[0] = Rec {
                op: KIND_BOTH,
                param: 0,
                right: 0,
            };
            self.r2s = [0; R2S_LEN];
            self.r2s[..2].fill(s);
            self.s2r[usize::from(s)] = 0;
            (self.nranks, self.nsched) = (2, 1);
            return Ok(());
        }
        if kraft != 1 << MAX_CODE_LEN {
            return Err(ERR_KRAFT);
        }

        let mut chunks = [Chunk::default(); MAX_CODE_LEN * 8];
        let (mut nc, mut idx) = (0, 0usize);
        for ln in 1..=MAX_CODE_LEN as u8 {
            let mut c = count[usize::from(ln)];
            while c != 0 {
                let b = (15 - c.leading_zeros()) as u8;
                let d = if b > 0 { ln - b } else { ln };
                chunks[nc] = Chunk {
                    depth: d,
                    bit: b,
                    idx: idx as u8,
                };
                nc += 1;
                idx += 1 << b;
                c &= !(1 << b);
            }
        }
        for i in 1..nc {
            let x = chunks[i];
            let mut j = i;
            while j > 0 && chunks[j - 1].depth > x.depth {
                chunks[j] = chunks[j - 1];
                j -= 1;
            }
            chunks[j] = x;
        }

        let mut stack = [Open::default(); MAX_CODE_LEN];
        let (mut sp, mut nrec, mut rank, mut depth) = (0, 0, 0usize, 0u8);
        for c in &chunks[..nc] {
            while depth < c.depth {
                stack[sp] = Open {
                    this: nrec,
                    lrank: rank,
                    depth,
                    ..Open::default()
                };
                sp += 1;
                nrec += 1;
                depth += 1;
            }
            if c.bit == 0 {
                let s = items[usize::from(c.idx)];
                self.r2s[rank] = s;
                self.s2r[usize::from(s)] = rank as u8;
                rank += 1;
            } else {
                let op = if c.bit > 1 {
                    KIND_FLAT | (c.bit << 2)
                } else {
                    KIND_BOTH
                };
                self.sched[nrec] = Rec {
                    op,
                    param: rank as u8,
                    right: 0,
                };
                nrec += 1;
                let syms = &items[usize::from(c.idx)..][..1 << c.bit];
                self.r2s[rank..rank + syms.len()].copy_from_slice(syms);
                for (i, &s) in syms.iter().enumerate() {
                    self.s2r[usize::from(s)] = (rank + i) as u8;
                }
                rank += syms.len();
            }
            while sp > 0 {
                let f = &mut stack[sp - 1];
                if !f.right {
                    (f.right, f.rrec, f.rrank) = (true, nrec, rank);
                    depth = f.depth + 1;
                    break;
                }
                let op = if f.rrec == f.this + 1 && f.rrank == f.lrank + 1 {
                    KIND_LEAF_LEFT
                } else {
                    KIND_FULL
                };
                self.sched[f.this] = Rec {
                    op,
                    param: (f.rrank - 1) as u8,
                    right: (f.rrec - f.this) as u8,
                };
                sp -= 1;
            }
        }
        self.r2s[rank..].fill(0);
        (self.nranks, self.nsched) = (rank as u16, nrec as u16);
        Ok(())
    }
}
