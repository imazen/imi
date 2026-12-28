// Length-limited Huffman code-length builder matching PivCo-Huffman `PIVCO_EFFORT_PLAIN`
// (Apache-2.0, derived from MinIO `minlz::pivco::huffman` / Marcin Zukowski `pivco-huffman`).

use super::MAX_CODE_LEN;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Leaf {
    pub(super) freq: u64,
    pub(super) sym: u8,
}

/// Computes length-limited Huffman code lengths (`0..=MAX_CODE_LEN`) from `hist`.
pub fn build_lengths(hist: &[u64], lens: &mut [u8; 256]) -> bool {
    *lens = [0; 256];
    let mut leaves = [Leaf::default(); 256];
    let mut used = [0u8; 256];
    let mut n = 0usize;
    let mut bits = 0u64;
    for (s, &f) in hist.iter().enumerate().take(256) {
        leaves[usize::from(n as u8)] = Leaf {
            freq: f,
            sym: s as u8,
        };
        used[usize::from(n as u8)] = s as u8;
        n += ((f | f.wrapping_neg()) >> 63) as usize;
        bits |= f;
    }
    match n {
        0 => return false,
        1 => {
            lens[usize::from(used[0])] = 1;
            return true;
        }
        _ => {}
    }
    let l = &mut leaves[..n];
    sort_leaves(l, bits);

    let mut nfreq = [0u64; 511];
    let mut parent = [0u16; 511];
    for (f, x) in nfreq.iter_mut().zip(l.iter()) {
        *f = x.freq;
    }
    let (mut li, mut ih, mut ni) = (0, n, n);
    for _ in 0..n - 1 {
        let a = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        let b = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        nfreq[ni] = nfreq[a].wrapping_add(nfreq[b]);
        (parent[a], parent[b]) = (ni as u16, ni as u16);
        ni += 1;
    }
    let mut depth = [0u8; 511];
    let mut max_len = 0u8;
    for i in (0..ni - 1).rev() {
        depth[i] = depth[usize::from(parent[i])] + 1;
    }
    for (x, &d) in l.iter().zip(&depth) {
        lens[usize::from(x.sym)] = d;
        max_len = max_len.max(d);
    }
    if usize::from(max_len) > MAX_CODE_LEN {
        limit_lengths(lens, &used[..n]);
    }
    true
}

pub(super) fn sort_leaves(l: &mut [Leaf], bits: u64) {
    if l.len() <= 40 {
        for i in 1..l.len() {
            let cur = l[i];
            let mut j = i;
            while j > 0 && l[j - 1].freq > cur.freq {
                l[j] = l[j - 1];
                j -= 1;
            }
            l[j] = cur;
        }
        return;
    }
    let npass = (64 - bits.leading_zeros() as usize).div_ceil(8);
    let mut cnt = [[0u8; 256]; 8];
    for x in l.iter() {
        for (p, c) in cnt[..npass].iter_mut().enumerate() {
            let b = &mut c[usize::from((x.freq >> (8 * p)) as u8)];
            *b = b.wrapping_add(1);
        }
    }
    let len = l.len();
    let mut tmp = [Leaf::default(); 256];
    let (mut src, mut dst): (&mut [Leaf], &mut [Leaf]) = (l, &mut tmp[..len]);
    for (p, cp) in cnt[..npass].iter().enumerate() {
        let mut pos = [0u16; 256];
        let mut sum = 0u16;
        for (k, &c) in cp.iter().enumerate() {
            pos[k] = sum;
            sum += u16::from(c);
        }
        let sh = 8 * p;
        for x in src.iter() {
            let pk = &mut pos[usize::from((x.freq >> sh) as u8)];
            dst[usize::from(*pk)] = *x;
            *pk += 1;
        }
        core::mem::swap(&mut src, &mut dst);
    }
    if npass % 2 == 1 {
        dst.copy_from_slice(src);
    }
}

fn limit_lengths(lens: &mut [u8; 256], used: &[u8]) {
    const M: usize = MAX_CODE_LEN;
    let mut count = [0usize; M + 2];
    for &s in used {
        let l = usize::from(lens[usize::from(s)]).min(M + 1);
        count[l.min(M)] += 1;
    }
    let mut start = [0usize; M + 1];
    let mut sum = 0;
    for l in 1..=M {
        (start[l], sum) = (sum, sum + count[l]);
    }
    let mut kraft = 0usize;
    for (i, &c) in count.iter().enumerate().take(M + 1).skip(1) {
        kraft += c << (M - i);
    }
    const TARGET: usize = 1 << M;
    while kraft > TARGET {
        let mut best = M - 1;
        while count[best] == 0 {
            best -= 1;
        }
        count[best] -= 1;
        count[best + 1] += 1;
        kraft -= 1 << (M - best - 1);
    }
    while kraft < TARGET && count[M] > 0 {
        count[M] -= 1;
        count[M - 1] += 1;
        kraft += 1;
        if kraft < TARGET {
            if count[M] < 2 {
                break;
            }
            count[M] -= 1;
            count[M - 1] += 1;
            kraft += 1;
        }
    }
    let mut order = [0u8; 256];
    for &s in used {
        let c = usize::from(lens[usize::from(s)]).min(M);
        order[start[c]] = s;
        start[c] += 1;
    }
    let mut si = 0;
    for (l, &c) in count.iter().enumerate().take(M + 1).skip(1) {
        for _ in 0..c {
            lens[usize::from(order[si])] = l as u8;
            si += 1;
        }
    }
}
