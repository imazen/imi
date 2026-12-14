// Pure-safe PivCo block encoder (wire-exact with `minlz::pivco::Encoder`).

use super::{
    Error, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, MAX_BLOCK_SIZE, MAX_CODE_LEN, Table, Tier,
    vert_split,
};
use alloc::vec;
use alloc::vec::Vec;
use archmage::SimdToken;

const STAGE_SLOTS: usize = MAX_CODE_LEN;
/// Vector partition kernels store whole vectors and bitmap words past their valid
/// prefix. Keeping this much internal slack avoids per-store tail gymnastics.
const RANK_SLACK: usize = 64;
const RS: usize = MAX_BLOCK_SIZE + RANK_SLACK;
const TS: usize = (MAX_CODE_LEN - 1) * MAX_BLOCK_SIZE + MAX_CODE_LEN * RANK_SLACK;
const BS: usize = MAX_BLOCK_SIZE.div_ceil(8) + RANK_SLACK;
const SCRATCH_ALIGN: usize = 64;

#[derive(Default)]
pub struct Encoder {
    tier: Tier,
    slab: Vec<u8>,
    hscratch: Vec<u8>,
}

#[derive(Clone, Copy)]
enum EncTier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(archmage::X64V3Token),
    #[cfg(target_arch = "x86_64")]
    Avx512(archmage::X64V4xToken),
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon(archmage::NeonToken),
}

fn select_enc_tier(tier: Tier) -> EncTier {
    match tier {
        Tier::Scalar => EncTier::Scalar,
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512 => {
            if let Some(tok) = archmage::X64V4xToken::summon() {
                EncTier::Avx512(tok)
            } else {
                EncTier::Scalar
            }
        }
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            if let Some(tok) = archmage::X64V3Token::summon() {
                EncTier::Avx2(tok)
            } else {
                EncTier::Scalar
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon => {
            if let Some(tok) = archmage::NeonToken::summon() {
                EncTier::Neon(tok)
            } else {
                EncTier::Scalar
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128 => EncTier::Scalar,
        Tier::Auto => {
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(tok) = archmage::X64V4xToken::summon() {
                    return EncTier::Avx512(tok);
                }
                if let Some(tok) = archmage::X64V3Token::summon() {
                    return EncTier::Avx2(tok);
                }
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(tok) = archmage::NeonToken::summon() {
                return EncTier::Neon(tok);
            }
            EncTier::Scalar
        }
    }
}

impl Encoder {
    pub fn with_tier(tier: Tier) -> Self {
        Self {
            tier,
            slab: Vec::new(),
            hscratch: Vec::new(),
        }
    }

    pub(crate) fn setup(&mut self) -> Result<(), Error> {
        if self.slab.is_empty() {
            let n = RS + TS + STAGE_SLOTS * BS + SCRATCH_ALIGN;
            let mut slab = Vec::new();
            slab.try_reserve_exact(n).map_err(|_| Error::Alloc)?;
            slab.resize(n, 0);
            self.slab = slab;
        }
        #[cfg(target_arch = "x86_64")]
        if self.hscratch.is_empty() {
            let mut hscratch = Vec::new();
            hscratch
                .try_reserve_exact(super::simd_x86::HIST_SCRATCH)
                .map_err(|_| Error::Alloc)?;
            hscratch.resize(super::simd_x86::HIST_SCRATCH, 0);
            self.hscratch = hscratch;
        }
        Ok(())
    }

    /// Returns the aligned ranks/tmp/stage scratch regions. The vector partition kernels
    /// are most efficient when their 64-byte rows do not cross an extra cache line.
    fn scratch(&mut self) -> (&mut [u8], &mut [u8], &mut [u8]) {
        debug_assert!(!self.slab.is_empty());
        let align = (self.slab.as_ptr() as usize).wrapping_neg() & (SCRATCH_ALIGN - 1);
        let ranks_start = align;
        let tmp_start = ranks_start + RS;
        let stage_start = tmp_start + TS;
        let (head, stage) = self.slab.split_at_mut(stage_start);
        let (ranks_pad, tmp) = head.split_at_mut(tmp_start);
        (&mut ranks_pad[ranks_start..], tmp, stage)
    }

    pub fn histogram(&mut self, hist: &mut [u64; 256], src: &[u8]) {
        if src.len() < 512 {
            for &b in src {
                let h = &mut hist[usize::from(b)];
                *h = h.wrapping_add(1);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let EncTier::Avx512(tok) = select_enc_tier(self.tier) {
            if self.hscratch.is_empty() {
                for &b in src {
                    let h = &mut hist[usize::from(b)];
                    *h = h.wrapping_add(1);
                }
                return;
            }
            for src in src.chunks(u32::MAX as usize) {
                let mut c = [0u32; 256];
                super::simd_x86::histogram_avx512(tok, &mut c, src, &mut self.hscratch);
                for (i, h) in hist.iter_mut().enumerate() {
                    *h = h.wrapping_add(u64::from(c[i]));
                }
            }
            return;
        }
        // The kernels count in u32. Inputs here are far below u32::MAX in practice, but
        // chunking keeps the wrapping semantics exact for every slice length.
        for src in src.chunks(u32::MAX as usize) {
            let mut c = [[0u32; 256]; 4];
            let (chunks, rest) = src.as_chunks::<16>();
            for s in chunks {
                c[0][usize::from(s[0])] += 1;
                c[1][usize::from(s[1])] += 1;
                c[2][usize::from(s[2])] += 1;
                c[3][usize::from(s[3])] += 1;
                c[0][usize::from(s[4])] += 1;
                c[1][usize::from(s[5])] += 1;
                c[2][usize::from(s[6])] += 1;
                c[3][usize::from(s[7])] += 1;
                c[0][usize::from(s[8])] += 1;
                c[1][usize::from(s[9])] += 1;
                c[2][usize::from(s[10])] += 1;
                c[3][usize::from(s[11])] += 1;
                c[0][usize::from(s[12])] += 1;
                c[1][usize::from(s[13])] += 1;
                c[2][usize::from(s[14])] += 1;
                c[3][usize::from(s[15])] += 1;
            }
            for &b in rest {
                c[0][usize::from(b)] += 1;
            }
            for (i, h) in hist.iter_mut().enumerate() {
                *h = h
                    .wrapping_add(u64::from(c[0][i]))
                    .wrapping_add(u64::from(c[1][i]))
                    .wrapping_add(u64::from(c[2][i]))
                    .wrapping_add(u64::from(c[3][i]));
            }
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
        self.setup()?;
        let enc_tier = select_enc_tier(self.tier);
        let (ranks, tmp, stage) = self.scratch();
        // The kernels take n separately. Keep the full rank window: its 64 KiB +
        // slack length lets the vector partition stores prove their u16 offsets
        // in bounds, while recursive left partitions continue in the same prefix.
        let mx = match enc_tier {
            #[cfg(target_arch = "x86_64")]
            EncTier::Avx512(tok) => super::simd_x86::gather_avx512(tok, ranks, src, &t.s2r),
            #[cfg(target_arch = "x86_64")]
            EncTier::Avx2(tok) => super::simd_x86::gather_avx2(tok, ranks, src, &t.s2r),
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            EncTier::Neon(tok) => super::simd_neon_encode::gather_neon(tok, ranks, src, &t.s2r),
            EncTier::Scalar => {
                let mut mx = 0u8;
                for (r, &s) in ranks.iter_mut().zip(src) {
                    let v = t.s2r[usize::from(s)];
                    *r = v;
                    mx = mx.max(v);
                }
                mx
            }
        };
        if mx == 0xFF && t.nranks < 256 {
            return Err(Error::SymbolNotInTable);
        }
        let mut w = EncWalk {
            t,
            tier: enc_tier,
            stage,
            out: dst,
            pos: 0,
        };
        w.node(0, n, ranks, tmp, 0);
        debug_assert_eq!(w.pos, w.out.len(), "pivco: dst is not exact block size");
        Ok(())
    }
}

struct EncWalk<'a> {
    t: &'a Table,
    tier: EncTier,
    stage: &'a mut [u8],
    out: &'a mut [u8],
    pos: usize,
}

impl EncWalk<'_> {
    fn node(&mut self, rec: usize, n: usize, ranks: &mut [u8], tmp: &mut [u8], depth: usize) {
        if n == 0 {
            return;
        }
        let r = self.t.sched[rec];
        let kind = r.kind();
        if kind == KIND_FLAT {
            let d = r.flat_depth();
            let tb = (n * usize::from(d)).div_ceil(8);
            let dst = &mut self.out[self.pos..self.pos + tb];
            match self.tier {
                #[cfg(target_arch = "x86_64")]
                EncTier::Avx512(tok) => {
                    super::simd_x86::pack_avx512(tok, dst, &ranks[..n], d, r.param)
                }
                #[cfg(target_arch = "x86_64")]
                EncTier::Avx2(tok) => super::simd_x86::pack_avx2(tok, dst, &ranks[..n], d, r.param),
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                EncTier::Neon(tok) => {
                    super::simd_neon_encode::pack_neon(tok, dst, &ranks[..n], d, r.param)
                }
                _ => pack_safe(dst, &ranks[..n], d, r.param),
            }
            self.pos += tb;
            return;
        }
        let nb = n.div_ceil(8);
        // As with ranks, keep the remaining stage window rather than the logical
        // bitmap slice. Bitmap writes stay inside nb + RANK_SLACK; the longer
        // backing window lets fixed-width stores use their type-range proof.
        let bm = &mut self.stage[depth * BS..];
        let nr = match (kind, self.tier) {
            #[cfg(target_arch = "x86_64")]
            (KIND_BOTH, EncTier::Avx512(tok)) => {
                super::simd_x86::part_none_avx512(tok, n, ranks, bm, r.param)
            }
            #[cfg(target_arch = "x86_64")]
            (KIND_LEAF_LEFT, EncTier::Avx512(tok)) => {
                super::simd_x86::part_right_avx512(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(target_arch = "x86_64")]
            (_, EncTier::Avx512(tok)) => {
                super::simd_x86::part_full_avx512(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(target_arch = "x86_64")]
            (KIND_BOTH, EncTier::Avx2(tok)) => {
                super::simd_x86::part_none_avx2(tok, n, ranks, bm, r.param)
            }
            #[cfg(target_arch = "x86_64")]
            (KIND_LEAF_LEFT, EncTier::Avx2(tok)) => {
                super::simd_x86::part_right_avx2(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(target_arch = "x86_64")]
            (_, EncTier::Avx2(tok)) => {
                super::simd_x86::part_full_avx2(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            (KIND_BOTH, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_none_neon(tok, n, ranks, bm, r.param)
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            (KIND_LEAF_LEFT, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_right_neon(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            (_, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_full_neon(tok, n, ranks, tmp, bm, r.param)
            }
            (KIND_BOTH, _) => part_none_safe(n, ranks, bm, r.param),
            (KIND_LEAF_LEFT, _) => part_right_safe(n, ranks, tmp, bm, r.param),
            _ => part_full_safe(n, ranks, tmp, bm, r.param),
        };
        let nl = n - nr;
        if kind != KIND_BOTH {
            self.out[self.pos..self.pos + 2].copy_from_slice(&(nr as u16).to_le_bytes());
            self.pos += 2;
            let (rr, sub) = tmp.split_at_mut(nr + RANK_SLACK);
            let right = rec + usize::from(r.right);
            if kind == KIND_LEAF_LEFT {
                self.node(rec + 1, nr, rr, sub, depth + 1);
            } else if nr > nl {
                self.node(right, nr, rr, sub, depth + 1);
                self.node(rec + 1, nl, &mut *ranks, sub, depth + 1);
            } else {
                self.node(rec + 1, nl, &mut *ranks, sub, depth + 1);
                self.node(right, nr, rr, sub, depth + 1);
            }
        }
        self.out[self.pos..self.pos + nb].copy_from_slice(&self.stage[depth * BS..depth * BS + nb]);
        self.pos += nb;
    }
}

fn part_full_safe(n: usize, ranks: &mut [u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let right = &mut right[..n];
    let (mut nl, mut nr) = (0usize, 0usize);
    for (i, b) in bm[..n.div_ceil(8)].iter_mut().enumerate() {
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

fn part_right_safe(n: usize, ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let right = &mut right[..n];
    let mut nr = 0usize;
    for (b, g8) in bm[..n.div_ceil(8)].iter_mut().zip(ranks[..n].chunks(8)) {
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

fn part_none_safe(n: usize, ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let mut nr = 0usize;
    for (b, g8) in bm[..n.div_ceil(8)].iter_mut().zip(ranks[..n].chunks(8)) {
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

#[cfg(test)]
mod encode_kernel_tests {
    use super::{Encoder, pack_safe};
    use crate::v4::minlz::pivco::{Decoder, Table, Tier};

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn test_input(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    xorshift(&mut x) as u8
                } else {
                    (i.wrapping_mul(37) ^ (i >> 3)) as u8
                }
            })
            .collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_pack_matches_scalar() {
        use archmage::prelude::*;
        let Some(t) = X64V4xToken::summon() else {
            return;
        };
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        for n in [
            1, 7, 8, 15, 16, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 4095,
        ] {
            for d in 2..=8u8 {
                for base in [0u8, 17, 255] {
                    let max_base = 256usize - (1usize << d);
                    let base = (usize::from(base)).min(max_base) as u8;
                    // Within one packing node ranks are in base..base+2^d without
                    // wrapping; vertical packing relies on that tree invariant.
                    let mask = (1u64 << d) - 1;
                    let ranks: Vec<u8> = (0..n)
                        .map(|_| base.wrapping_add((xorshift(&mut rng) & mask) as u8))
                        .collect();
                    let bytes = (n * usize::from(d)).div_ceil(8);
                    let mut want = vec![0xAA; bytes + 128];
                    let mut got = vec![0xAA; bytes + 128];
                    pack_safe(&mut want, &ranks, d, base);
                    super::super::simd_x86::pack_avx512(t, &mut got, &ranks, d, base);
                    assert_eq!(
                        got[..bytes],
                        want[..bytes],
                        "avx512 pack mismatch n={n} d={d} base={base} rng={rng:x}"
                    );
                    if let Some(t2) = X64V3Token::summon() {
                        got.fill(0xAA);
                        super::super::simd_x86::pack_avx2(t2, &mut got, &ranks, d, base);
                        assert_eq!(
                            got[..bytes],
                            want[..bytes],
                            "avx2 pack mismatch n={n} d={d} base={base} rng={rng:x}"
                        );
                    }
                }
            }
        }
    }

    /// Cross-tier encode/decode equality on both a flat all-8 table and a
    /// skewed table that exercises recursive bitmap partitions at depths 1..7.
    #[test]
    fn simd_encoder_matches_scalar_and_roundtrips() {
        let mut flat = Table::default();
        flat.set_lengths(&[8u8; 256]).unwrap();
        let mut lens = [0u8; 256];
        for (i, v) in [1, 2, 3, 4, 5, 6, 7, 7].into_iter().enumerate() {
            lens[i] = v;
        }
        let mut skew = Table::default();
        skew.set_lengths(&lens).unwrap();

        for use_skew in [false, true] {
            let table = if use_skew { &skew } else { &flat };
            for n in [
                1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 4095,
                4096, 20000,
            ] {
                let mut src = test_input(n, 0x55aa + n as u64 + u64::from(use_skew));
                if use_skew {
                    for (i, b) in src.iter_mut().enumerate() {
                        // Strongly favor short-code symbols, while keeping every
                        // symbol present in longer inputs.
                        *b = if i < 8 {
                            i as u8
                        } else {
                            let x = usize::from(*b);
                            match x % 16 {
                                0..=7 => 0,
                                8..=11 => 1,
                                12 => 2,
                                13 => 3,
                                14 => 4,
                                _ => (x % 8) as u8,
                            }
                        };
                    }
                }
                let scalar = Encoder::with_tier(Tier::Scalar)
                    .encode_vec(&src, table)
                    .unwrap();
                let simd = Encoder::with_tier(Tier::Auto)
                    .encode_vec(&src, table)
                    .unwrap();
                assert_eq!(
                    simd, scalar,
                    "auto encoded block differs n={n} skew={use_skew}"
                );
                #[cfg(target_arch = "x86_64")]
                {
                    let avx2 = Encoder::with_tier(Tier::Avx2)
                        .encode_vec(&src, table)
                        .unwrap();
                    assert_eq!(
                        avx2, scalar,
                        "avx2 encoded block differs n={n} skew={use_skew}"
                    );
                }
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                {
                    let neon = Encoder::with_tier(Tier::Neon)
                        .encode_vec(&src, table)
                        .unwrap();
                    assert_eq!(
                        neon, scalar,
                        "neon encoded block differs n={n} skew={use_skew}"
                    );
                }
                let mut dec = vec![0u8; n];
                Decoder::with_tier(Tier::Auto)
                    .decode(&mut dec, &simd, table)
                    .unwrap();
                assert_eq!(dec, src, "auto decode failed n={n} skew={use_skew}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_encoder_matches_scalar_and_roundtrips() {
        use archmage::prelude::*;
        let Some(_) = X64V4xToken::summon() else {
            return;
        };
        let mut table = Table::default();
        table.set_lengths(&[8u8; 256]).unwrap();
        for n in [
            1, 2, 7, 64, 65, 127, 128, 129, 511, 512, 513, 4095, 4096, 20000,
        ] {
            let src = test_input(n, 0x55aa + n as u64);
            let scalar = Encoder::with_tier(Tier::Scalar)
                .encode_vec(&src, &table)
                .unwrap();
            let simd = Encoder::with_tier(Tier::Avx512)
                .encode_vec(&src, &table)
                .unwrap();
            assert_eq!(
                simd, scalar,
                "avx512 encoded block differs at input length {n}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let avx2 = Encoder::with_tier(Tier::Avx2)
                    .encode_vec(&src, &table)
                    .unwrap();
                assert_eq!(
                    avx2, scalar,
                    "avx2 encoded block differs at input length {n}"
                );
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                let neon = Encoder::with_tier(Tier::Neon)
                    .encode_vec(&src, &table)
                    .unwrap();
                assert_eq!(
                    neon, scalar,
                    "neon encoded block differs at input length {n}"
                );
            }
            let mut dec = vec![0u8; n];
            Decoder::with_tier(Tier::Scalar)
                .decode(&mut dec, &simd, &table)
                .unwrap();
            assert_eq!(dec, src, "scalar decode failed at input length {n}");
            let mut dec = vec![0u8; n];
            Decoder::with_tier(Tier::Avx512)
                .decode(&mut dec, &simd, &table)
                .unwrap();
            assert_eq!(dec, src, "avx512 decode failed at input length {n}");
        }
    }
}
