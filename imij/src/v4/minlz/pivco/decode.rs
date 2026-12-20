// Pure-safe PivCo block decoder with strictly disjoint ping-pong arena banks.
//
// Every op's source bank (`buf0` or `buf1`) is strictly distinct from its output bank
// (`buf0`, `buf1`, or `dst`), so all scalar/AVX2/AVX-512/NEON merge kernels take disjoint
// `&[u8]` and `&mut [u8]` slices with zero raw pointers and zero `unsafe`.

use alloc::vec::Vec;
use archmage::SimdToken;

use super::{
    ARENA_SLACK, BANK_BUF0, BANK_BUF1, BANK_DST, ERR_GEOMETRY, ERR_MERGE, ERR_PADDING, ERR_SINGLE,
    ERR_SPLIT, ERR_TRAILING, ERR_TRUNCATED, Error, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT,
    MAX_BLOCK_SIZE, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, R2S_LEN, Rec,
    Table, Tier, load16, vert_split,
};

/// Each ping-pong bank holds up to `2 * MAX_BLOCK_SIZE + ARENA_SLACK` bytes so that even
/// on a maximally corrupt all-1s bitmap, `r_off + k + 64` stays strictly inside the slice
/// before the trailing `nr == op.kr` validation rejects the corrupt block. Only `[0..N]` is
/// touched during valid decoding, so active cache footprint remains `2 * N`.
const BANK_LEN: usize = 2 * MAX_BLOCK_SIZE + ARENA_SLACK + 64;
const MAX_OPS: usize = 384;

pub(crate) struct ExecBufs<'a> {
    pub buf0: &'a mut [u8],
    pub buf1: &'a mut [u8],
    pub dst: &'a mut [u8],
    pub input: &'a [u8],
    pub r2s: &'a [u8; R2S_LEN],
}

pub struct Decoder {
    tier: Tier,
    buf0: Vec<u8>,
    buf1: Vec<u8>,
    ops: Vec<Op>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            tier: Tier::Auto,
            buf0: Vec::new(),
            buf1: Vec::new(),
            ops: Vec::new(),
        }
    }

    pub fn with_tier(tier: Tier) -> Self {
        let mut d = Self::new();
        d.tier = tier;
        d
    }

    fn setup_for(&mut self, n: usize) -> Result<usize, Error> {
        // SIMD merge kernels witness a `65536 + 64`-byte slice starting at `lo`/`ro < n`.
        let bank_len = (n + MAX_BLOCK_SIZE + ARENA_SLACK + 64).min(BANK_LEN);
        let need = bank_len + 64;
        if self.buf0.len() < need {
            self.buf0
                .try_reserve_exact(need - self.buf0.len())
                .map_err(|_| Error::Alloc)?;
            self.buf0.resize(need, 0);
            self.buf1
                .try_reserve_exact(need - self.buf1.len())
                .map_err(|_| Error::Alloc)?;
            self.buf1.resize(need, 0);
        }
        if self.ops.is_empty() {
            self.ops
                .try_reserve_exact(MAX_OPS)
                .map_err(|_| Error::Alloc)?;
            self.ops.resize(MAX_OPS, Op::default());
        }
        Ok(bank_len)
    }

    /// Decodes exact PivCo block `src` using `t` into `dst` (`1..=65535` bytes).
    pub fn decode(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> Result<(), Error> {
        let n = dst.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::BlockSize);
        }
        if !t.valid() {
            return Err(Error::InvalidTable);
        }
        let bank_len = self.setup_for(n)?;
        let mut pl = Planner {
            t,
            input: src,
            ops: &mut self.ops,
            nops: 0,
            pos: 0,
        };
        pl.node(0, n as u32, BANK_DST, 0, BANK_BUF0, 0)?;
        if pl.pos != src.len() {
            return Err(ERR_TRAILING);
        }
        let nops = pl.nops;
        let ops = &self.ops[..nops];
        let off0 = self.buf0.as_ptr().align_offset(64).min(64);
        let off1 = self.buf1.as_ptr().align_offset(64).min(64);
        let mut bufs = ExecBufs {
            buf0: &mut self.buf0[off0..off0 + bank_len],
            buf1: &mut self.buf1[off1..off1 + bank_len],
            dst,
            input: src,
            r2s: &t.r2s,
        };
        exec_ops(self.tier, ops, &mut bufs).map_err(|_| ERR_MERGE)
    }
}

fn exec_ops(tier: Tier, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    match tier {
        Tier::Scalar => super::scalar::exec(ops, bufs),
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512 => {
            if let Some(tok) = archmage::X64V4xToken::summon() {
                super::simd_x86::exec_avx512(tok, ops, bufs)
            } else {
                super::scalar::exec(ops, bufs)
            }
        }
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            if let Some(tok) = archmage::X64V3Token::summon() {
                super::simd_x86::exec_avx2(tok, ops, bufs)
            } else {
                super::scalar::exec(ops, bufs)
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon => {
            if let Some(tok) = archmage::NeonToken::summon() {
                super::simd_neon::exec_neon(tok, ops, bufs)
            } else {
                super::scalar::exec(ops, bufs)
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128 => {
            if let Some(tok) = archmage::Wasm128Token::summon() {
                super::simd_wasm::exec_wasm(tok, ops, bufs)
            } else {
                super::scalar::exec(ops, bufs)
            }
        }
        Tier::Auto => {
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(tok) = archmage::X64V4xToken::summon() {
                    return super::simd_x86::exec_avx512(tok, ops, bufs);
                }
                if let Some(tok) = archmage::X64V3Token::summon() {
                    return super::simd_x86::exec_avx2(tok, ops, bufs);
                }
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                if let Some(tok) = archmage::NeonToken::summon() {
                    return super::simd_neon::exec_neon(tok, ops, bufs);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                if let Some(tok) = archmage::Wasm128Token::summon() {
                    return super::simd_wasm::exec_wasm(tok, ops, bufs);
                }
            }
            super::scalar::exec(ops, bufs)
        }
    }
}

struct Planner<'a> {
    t: &'a Table,
    input: &'a [u8],
    ops: &'a mut [Op],
    nops: usize,
    pos: usize,
}

impl<'a> Planner<'a> {
    /// Plans `rec` for `k` symbols into `(out_bank, out_off)` with disjoint scratch
    /// `(tmp_bank, tmp_off)`. Guarantees `out_bank != tmp_bank` for every child and every op.
    fn node(
        &mut self,
        rec: usize,
        k: u32,
        out_bank: u8,
        out_off: u32,
        tmp_bank: u8,
        tmp_off: u32,
    ) -> Result<(), Error> {
        if k == 0 {
            return Ok(());
        }
        let r = self.t.sched[rec];
        let kind = r.kind();
        match kind {
            KIND_FLAT => return self.flat(r, k, out_bank, out_off),
            KIND_BOTH => {
                let (b, bm) = self.bitmap(k)?;
                let (p, q) = (
                    self.t.r2s[usize::from(r.param)],
                    self.t.r2s[usize::from(r.param) + 1],
                );
                if p == q && ones(b) != 0 {
                    return Err(ERR_SINGLE);
                }
                *self.op()? = Op {
                    kind: OP_CC,
                    out_bank,
                    src_bank: 0,
                    p,
                    q,
                    k,
                    bm,
                    out: out_off,
                    ..Op::default()
                };
                return Ok(());
            }
            _ => {}
        }

        let kr = self.kr(k)?;
        let kl = k - kr;

        // Disjoint ping-pong bank assignment:
        // - If out_bank == DST: children write into BUF0[0..k], using BUF1[0..k] as scratch.
        // - Else: children write into tmp_bank[tmp_off..tmp_off+k], using out_bank[out_off..out_off+k] as scratch.
        let (child_bank, scratch_bank, c_off, s_off) = if out_bank == BANK_DST {
            (BANK_BUF0, BANK_BUF1, 0u32, 0u32)
        } else {
            (tmp_bank, out_bank, tmp_off, out_off)
        };

        let (opk, p, l, rr) = if kind == KIND_LEAF_LEFT {
            self.node(rec + 1, kr, child_bank, c_off, scratch_bank, s_off)?;
            (OP_CV, self.t.r2s[usize::from(r.param)], 0, c_off)
        } else {
            let right_first = kr > kl;
            let (mut first, mut second, mut kf, mut ks) =
                (rec + usize::from(r.right), rec + 1, kr, kl);
            if !right_first {
                (first, second, kf, ks) = (second, first, kl, kr);
            }
            // Place `first` at child_bank[c_off..c_off+kf] and `second` side-by-side at
            // child_bank[c_off+kf..c_off+k]. Decoding `second` only writes into
            // child_bank[c_off+kf..] and scratch_bank[s_off..], never clobbering `first`!
            self.node(first, kf, child_bank, c_off, scratch_bank, s_off)?;
            self.node(second, ks, child_bank, c_off + kf, scratch_bank, s_off)?;
            let (l, rr) = if right_first {
                (c_off + kf, c_off)
            } else {
                (c_off, c_off + kf)
            };
            (OP_VV, 0, l, rr)
        };

        let (_, bm) = self.bitmap(k)?;
        *self.op()? = Op {
            kind: opk,
            out_bank,
            src_bank: child_bank,
            p,
            k,
            kr,
            bm,
            out: out_off,
            l,
            r: rr,
            ..Op::default()
        };
        Ok(())
    }

    fn kr(&mut self, k: u32) -> Result<u32, Error> {
        if self.input.len() - self.pos < 2 {
            return Err(ERR_TRUNCATED);
        }
        let kr = u32::from(load16(self.input, self.pos));
        self.pos += 2;
        if kr > k {
            return Err(ERR_SPLIT);
        }
        Ok(kr)
    }

    fn bitmap(&mut self, k: u32) -> Result<(&'a [u8], u32), Error> {
        let nb = (k as usize).div_ceil(8);
        if self.input.len() - self.pos < nb {
            return Err(ERR_TRUNCATED);
        }
        let at = self.pos;
        self.pos += nb;
        padding(self.input[self.pos - 1], k)?;
        Ok((&self.input[at..self.pos], at as u32))
    }

    fn flat(&mut self, r: Rec, k: u32, out_bank: u8, mut out_off: u32) -> Result<(), Error> {
        let d = u32::from(r.flat_depth());
        let tb = (k as usize * d as usize).div_ceil(8);
        if self.input.len() - self.pos < tb {
            return Err(ERR_TRUNCATED);
        }
        let mut bm = self.pos as u32;
        self.pos += tb;
        padding(self.input[self.pos - 1], k * d)?;
        if d == 8 {
            *self.op()? = Op {
                kind: OP_COPY,
                out_bank,
                d: 8,
                p: r.param,
                k,
                bm,
                out: out_off,
                ..Op::default()
            };
            return Ok(());
        }
        let (n512, n128) = vert_split(k as usize, r.flat_depth());
        let (n512, n128) = (n512 as u32, n128 as u32);
        if n512 != 0 {
            *self.op()? = Op {
                kind: OP_V512,
                out_bank,
                d: d as u8,
                p: r.param,
                k: n512,
                bm,
                out: out_off,
                ..Op::default()
            };
            bm += n512 * d / 8;
            out_off += n512;
        }
        if n128 != 0 {
            *self.op()? = Op {
                kind: OP_V128,
                out_bank,
                d: d as u8,
                p: r.param,
                k: n128,
                bm,
                out: out_off,
                ..Op::default()
            };
            bm += n128 * d / 8;
            out_off += n128;
        }
        let nat = k - n512 - n128;
        if nat != 0 {
            *self.op()? = Op {
                kind: OP_NAT,
                out_bank,
                d: d as u8,
                p: r.param,
                k: nat,
                bm,
                out: out_off,
                ..Op::default()
            };
        }
        Ok(())
    }

    fn op(&mut self) -> Result<&mut Op, Error> {
        let i = self.nops;
        if i >= self.ops.len() {
            return Err(ERR_GEOMETRY);
        }
        self.nops = i + 1;
        Ok(&mut self.ops[i])
    }
}

fn padding(last: u8, nbits: u32) -> Result<(), Error> {
    let rem = nbits & 7;
    if rem != 0 && (last >> rem) != 0 {
        return Err(ERR_PADDING);
    }
    Ok(())
}

fn ones(b: &[u8]) -> usize {
    b.iter().map(|&x| x.count_ones() as usize).sum()
}
