// Pure-safe portable scalar executor for `safe_pivco`.

use super::decode::ExecBufs;
use super::{
    ARENA_SLACK, BANK_BUF0, BANK_BUF1, BANK_DST, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512,
    OP_VV, Op, load64,
};

pub(crate) fn exec(ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op(bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn select_out<'a>(bufs: &'a mut ExecBufs<'_>, bank: u8) -> Option<&'a mut [u8]> {
    match bank {
        BANK_BUF0 => Some(bufs.buf0),
        BANK_BUF1 => Some(bufs.buf1),
        BANK_DST => Some(bufs.dst),
        _ => None,
    }
}

#[inline(always)]
pub(crate) fn select_src_out<'a>(
    bufs: &'a mut ExecBufs<'_>,
    src_bank: u8,
    out_bank: u8,
) -> Option<(&'a [u8], &'a mut [u8])> {
    match (src_bank, out_bank) {
        (BANK_BUF0, BANK_BUF1) => Some((&*bufs.buf0, &mut *bufs.buf1)),
        (BANK_BUF1, BANK_BUF0) => Some((&*bufs.buf1, &mut *bufs.buf0)),
        (BANK_BUF0, BANK_DST) => Some((&*bufs.buf0, &mut *bufs.dst)),
        (BANK_BUF1, BANK_DST) => Some((&*bufs.buf1, &mut *bufs.dst)),
        _ => None,
    }
}

fn exec_op(bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
    let (k, d, bm_off, out_off) = (
        op.k as usize,
        usize::from(op.d),
        op.bm as usize,
        op.out as usize,
    );
    match op.kind {
        OP_VV => {
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some((src_buf, out_buf)) = select_src_out(bufs, op.src_bank, op.out_bank) else {
                return false;
            };
            let alen = src_buf.len().saturating_sub(ARENA_SLACK);
            let (lo, ro) = (op.l as usize, op.r as usize);
            if lo + k > alen || ro + k > alen || out_off + k > out_buf.len() {
                return false;
            }
            let nr = merge_vv(
                &mut out_buf[out_off..out_off + k],
                bm,
                &src_buf[lo..lo + k + 8],
                &src_buf[ro..ro + k + 8],
            );
            nr == op.kr as usize
        }
        OP_CV => {
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some((src_buf, out_buf)) = select_src_out(bufs, op.src_bank, op.out_bank) else {
                return false;
            };
            let alen = src_buf.len().saturating_sub(ARENA_SLACK);
            let ro = op.r as usize;
            if ro + k > alen || out_off + k > out_buf.len() {
                return false;
            }
            let nr = merge_cv(
                &mut out_buf[out_off..out_off + k],
                bm,
                &src_buf[ro..ro + k + 8],
                op.p,
            );
            nr == op.kr as usize
        }
        OP_CC => {
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            merge_cc(out, bm, op.p, op.q);
            true
        }
        OP_V512 | OP_V128 => {
            let ln = if op.kind == OP_V512 { 64 } else { 16 };
            if !(2..=7).contains(&d) || !k.is_multiple_of(8 * ln) {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k * d / 8) else {
                return false;
            };
            let p = usize::from(op.p);
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            if ln == 64 {
                vert_unpack::<64>(out, region, op.d, lut);
            } else {
                vert_unpack::<16>(out, region, op.d, lut);
            }
            true
        }
        OP_NAT => {
            if !(2..=8).contains(&d) {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + (k * d).div_ceil(8)) else {
                return false;
            };
            let p = usize::from(op.p);
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            nat_unpack(out, region, op.d, lut);
            true
        }
        OP_COPY => {
            if d != 8 {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            out.copy_from_slice(region);
            true
        }
        _ => false,
    }
}

fn merge_vv(out: &mut [u8], bm: &[u8], l: &[u8], r: &[u8]) -> usize {
    let (mut nl, mut nr) = (0usize, 0usize);
    for (o, &b) in out.chunks_mut(8).zip(bm) {
        if o.len() == 8 {
            match b {
                0 => {
                    o.copy_from_slice(&l[nl..nl + 8]);
                    nl += 8;
                    continue;
                }
                0xFF => {
                    o.copy_from_slice(&r[nr..nr + 8]);
                    nr += 8;
                    continue;
                }
                _ => {}
            }
        }
        for (t, dst) in o.iter_mut().enumerate() {
            let g = usize::from((b >> t) & 1);
            *dst = if g != 0 { r[nr] } else { l[nl] };
            nr += g;
            nl += g ^ 1;
        }
    }
    nr
}

fn merge_cv(out: &mut [u8], bm: &[u8], r: &[u8], c: u8) -> usize {
    let mut nr = 0usize;
    for (o, &b) in out.chunks_mut(8).zip(bm) {
        if o.len() == 8 {
            match b {
                0 => {
                    o.fill(c);
                    continue;
                }
                0xFF => {
                    o.copy_from_slice(&r[nr..nr + 8]);
                    nr += 8;
                    continue;
                }
                _ => {}
            }
        }
        for (t, dst) in o.iter_mut().enumerate() {
            let g = usize::from((b >> t) & 1);
            *dst = if g != 0 { r[nr] } else { c };
            nr += g;
        }
    }
    nr
}

fn merge_cc(out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pp = u64::from(p) * 0x0101_0101_0101_0101;
    let qq = u64::from(q) * 0x0101_0101_0101_0101;
    for (o, &b) in out.chunks_mut(8).zip(bm) {
        if o.len() == 8 {
            let t = (u64::from(b) * 0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
            let m = (((t + 0x7f7f_7f7f_7f7f_7f7f) >> 7) & 0x0101_0101_0101_0101) * 0xff;
            o.copy_from_slice(&((pp & !m) | (qq & m)).to_le_bytes());
        } else {
            for (t, x) in o.iter_mut().enumerate() {
                *x = if ((b >> t) & 1) != 0 { q } else { p };
            }
        }
    }
}

fn vert_unpack<const LN: usize>(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
    let mask = (lut.len() - 1) as u64;
    let du = usize::from(d);
    for (o, blk) in out.chunks_exact_mut(8 * LN).zip(src.chunks_exact(LN * du)) {
        for l in 0..LN {
            let mut w = 0u64;
            for j in 0..du {
                w |= u64::from(blk[j * LN + l]) << (8 * j);
            }
            for s in 0..8 {
                o[s * LN + l] = lut[(w >> (s * du) & mask) as usize];
            }
        }
    }
}

fn nat_unpack(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
    let mask = (lut.len() - 1) as u64;
    let du = usize::from(d);
    for (i, o) in out.chunks_mut(8).enumerate() {
        let s = &src[i * du..];
        let w = if s.len() >= 8 {
            load64(s, 0)
        } else {
            s.iter()
                .enumerate()
                .fold(0u64, |w, (j, &c)| w | (u64::from(c) << (8 * j)))
        };
        for (k, x) in o.iter_mut().enumerate() {
            *x = lut[(w >> (k * du) & mask) as usize];
        }
    }
}
