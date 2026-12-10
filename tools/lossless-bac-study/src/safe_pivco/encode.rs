// Pure-safe PivCo block encoder (wire-exact with `minlz::pivco::Encoder`).

use super::{
    Error, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, MAX_BLOCK_SIZE, MAX_CODE_LEN, Table, vert_split,
};

const STAGE_SLOTS: usize = MAX_CODE_LEN;
const RS: usize = MAX_BLOCK_SIZE;
const TS: usize = (MAX_CODE_LEN - 1) * MAX_BLOCK_SIZE;
const BS: usize = MAX_BLOCK_SIZE.div_ceil(8);

#[derive(Default)]
pub struct Encoder {
    ranks: Vec<u8>,
    tmp: Vec<u8>,
    stage: Vec<u8>,
}

impl Encoder {
    fn setup(&mut self) {
        if self.ranks.is_empty() {
            self.ranks = vec![0; RS];
            self.tmp = vec![0; TS];
            self.stage = vec![0; STAGE_SLOTS * BS];
        }
    }

    pub fn histogram(&mut self, hist: &mut [u64; 256], src: &[u8]) {
        let mut c = [[0u64; 256]; 4];
        let (chunks, rest) = src.as_chunks::<16>();
        for s in chunks {
            for k in 0..4 {
                c[0][usize::from(s[4 * k])] += 1;
                c[1][usize::from(s[4 * k + 1])] += 1;
                c[2][usize::from(s[4 * k + 2])] += 1;
                c[3][usize::from(s[4 * k + 3])] += 1;
            }
        }
        for &b in rest {
            c[0][usize::from(b)] += 1;
        }
        for (i, h) in hist.iter_mut().enumerate() {
            *h = h
                .wrapping_add(c[0][i])
                .wrapping_add(c[1][i])
                .wrapping_add(c[2][i])
                .wrapping_add(c[3][i]);
        }
    }

    /// Encodes `src` (`1..=65535` bytes) using `t`, appending to `out`.
    pub fn encode_vec(&mut self, src: &[u8], t: &Table) -> Result<Vec<u8>, Error> {
        let mut hist = [0u64; 256];
        self.histogram(&mut hist, src);
        let size = t.block_size(&hist).ok_or(Error::SymbolNotInTable)?;
        let mut dst = vec![0u8; size];
        self.encode(&mut dst, src, t)?;
        Ok(dst)
    }

    /// Encodes `src` (`1..=65535` bytes) into exact-sized `dst`.
    pub fn encode(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> Result<(), Error> {
        let n = src.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::BlockSize);
        }
        if !t.valid() {
            return Err(Error::InvalidTable);
        }
        self.setup();
        let ranks = &mut self.ranks[..n];
        let mut mx = 0u8;
        for (r, &s) in ranks.iter_mut().zip(src) {
            let v = t.s2r[usize::from(s)];
            *r = v;
            mx = mx.max(v);
        }
        if mx == 0xFF && t.nranks < 256 {
            return Err(Error::SymbolNotInTable);
        }
        let mut w = EncWalk {
            t,
            stage: &mut self.stage,
            out: dst,
            pos: 0,
        };
        w.node(0, ranks, &mut self.tmp, 0);
        debug_assert_eq!(
            w.pos,
            w.out.len(),
            "safe_pivco: dst is not exact block size"
        );
        Ok(())
    }
}

struct EncWalk<'a> {
    t: &'a Table,
    stage: &'a mut [u8],
    out: &'a mut [u8],
    pos: usize,
}

impl EncWalk<'_> {
    fn node(&mut self, rec: usize, ranks: &mut [u8], tmp: &mut [u8], depth: usize) {
        let n = ranks.len();
        if n == 0 {
            return;
        }
        let r = self.t.sched[rec];
        let kind = r.kind();
        if kind == KIND_FLAT {
            let d = r.flat_depth();
            let tb = (n * usize::from(d)).div_ceil(8);
            pack_safe(&mut self.out[self.pos..self.pos + tb], ranks, d, r.param);
            self.pos += tb;
            return;
        }
        let nb = n.div_ceil(8);
        let bm = &mut self.stage[depth * BS..depth * BS + nb];
        let nr = match kind {
            KIND_BOTH => part_none_safe(ranks, bm, r.param),
            KIND_LEAF_LEFT => part_right_safe(ranks, tmp, bm, r.param),
            _ => part_full_safe(ranks, tmp, bm, r.param),
        };
        let nl = n - nr;
        if kind != KIND_BOTH {
            self.out[self.pos..self.pos + 2].copy_from_slice(&(nr as u16).to_le_bytes());
            self.pos += 2;
            let (rr, sub) = tmp.split_at_mut(nr);
            let right = rec + usize::from(r.right);
            if kind == KIND_LEAF_LEFT {
                self.node(rec + 1, rr, sub, depth + 1);
            } else if nr > nl {
                self.node(right, rr, sub, depth + 1);
                self.node(rec + 1, &mut ranks[..nl], sub, depth + 1);
            } else {
                self.node(rec + 1, &mut ranks[..nl], sub, depth + 1);
                self.node(right, rr, sub, depth + 1);
            }
        }
        self.out[self.pos..self.pos + nb].copy_from_slice(&self.stage[depth * BS..depth * BS + nb]);
        self.pos += nb;
    }
}

fn part_full_safe(ranks: &mut [u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let right = &mut right[..n];
    let (mut nl, mut nr) = (0usize, 0usize);
    for (i, b) in bm.iter_mut().enumerate() {
        let mut m = 0u8;
        let rem = (n - i * 8).min(8);
        for k in 0..rem {
            let v = ranks[i * 8 + k];
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            right[nr] = v;
            ranks[nl] = v;
            nr += g;
            nl += g ^ 1;
        }
        *b = m;
    }
    nr
}

fn part_right_safe(ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let right = &mut right[..n];
    let mut nr = 0usize;
    for (b, g8) in bm.iter_mut().zip(ranks.chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            right[nr] = v;
            nr += g;
        }
        *b = m;
    }
    nr
}

fn part_none_safe(ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let mut nr = 0usize;
    for (b, g8) in bm.iter_mut().zip(ranks.chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            nr += g;
        }
        *b = m;
    }
    nr
}

fn pack_safe(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let (n, du) = (ranks.len(), usize::from(d));
    let dst = &mut dst[..(n * du).div_ceil(8)];
    let (n512, n128) = vert_split(n, d);
    vert_pack::<64>(dst, &ranks[..n512], d, base);
    let (dst, ranks) = (&mut dst[n512 * du / 8..], &ranks[n512..]);
    vert_pack::<16>(dst, &ranks[..n128], d, base);
    nat_pack(&mut dst[n128 * du / 8..], &ranks[n128..], d, base);
}

fn vert_pack<const LN: usize>(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() {
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (blk, src) in dst
        .chunks_exact_mut(LN * du)
        .zip(ranks.chunks_exact(8 * LN))
    {
        for l in 0..LN {
            let mut w = 0u64;
            for s in 0..8 {
                w |= (u64::from(src[s * LN + l].wrapping_sub(base)) & mask) << (s * du);
            }
            for j in 0..du {
                blk[j * LN + l] = (w >> (8 * j)) as u8;
            }
        }
    }
}

fn nat_pack(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if d == 8 {
        for (o, &r) in dst.iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (i, g) in ranks.chunks(8).enumerate() {
        let mut w = 0u64;
        for (k, &r) in g.iter().enumerate() {
            w |= (u64::from(r.wrapping_sub(base)) & mask) << (k * du);
        }
        let o = &mut dst[i * du..];
        if o.len() >= 8 {
            o[..8].copy_from_slice(&w.to_le_bytes());
        } else {
            for (j, x) in o[..(g.len() * du).div_ceil(8)].iter_mut().enumerate() {
                *x = (w >> (8 * j)) as u8;
            }
        }
    }
}
