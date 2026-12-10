// Pure-safe (`#![forbid(unsafe_code)]`) reversible RGB8/RGB16 image strip filters
// with single-pass fused SIMD reconstruction (AVX2/AVX-512 on x86_64, NEON on aarch64).

use archmage::SimdToken;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
use archmage::prelude::*;

/// Forward planar green-delta on packed RGB8 (`w * h * 3` bytes):
/// produces `[G_delta (w*h), (R-G)_delta (w*h), (B-G)_delta (w*h)]` where row `y >= 1`
/// stores wrapping vertical difference from row `y - 1`.
pub fn planar_green_delta_encode(rgb: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
    let plane_len = w * h;
    out.resize(plane_len * 3, 0);
    let (gp, rest) = out.split_at_mut(plane_len);
    let (rp, bp) = rest.split_at_mut(plane_len);

    // Row 0: transform to (G, R-G, B-G) directly.
    let mut prev_g = vec![0u8; w];
    let mut prev_dr = vec![0u8; w];
    let mut prev_db = vec![0u8; w];

    for x in 0..w {
        let r = rgb[3 * x];
        let g = rgb[3 * x + 1];
        let b = rgb[3 * x + 2];
        let dr = r.wrapping_sub(g);
        let db = b.wrapping_sub(g);
        gp[x] = g;
        rp[x] = dr;
        bp[x] = db;
        prev_g[x] = g;
        prev_dr[x] = dr;
        prev_db[x] = db;
    }

    for y in 1..h {
        let row_rgb = &rgb[y * w * 3..(y + 1) * w * 3];
        let row_g = &mut gp[y * w..(y + 1) * w];
        let row_r = &mut rp[y * w..(y + 1) * w];
        let row_b = &mut bp[y * w..(y + 1) * w];
        for x in 0..w {
            let r = row_rgb[3 * x];
            let g = row_rgb[3 * x + 1];
            let b = row_rgb[3 * x + 2];
            let dr = r.wrapping_sub(g);
            let db = b.wrapping_sub(g);
            row_g[x] = g.wrapping_sub(prev_g[x]);
            row_r[x] = dr.wrapping_sub(prev_dr[x]);
            row_b[x] = db.wrapping_sub(prev_db[x]);
            prev_g[x] = g;
            prev_dr[x] = dr;
            prev_db[x] = db;
        }
    }
}

/// Forward packed vertical byte delta (`row[y] - row[y-1]` wrapping mod 256).
pub fn packed_north_delta_encode(rgb: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
    let row_bytes = w * 3;
    out.resize(row_bytes * h, 0);
    if h == 0 || row_bytes == 0 {
        return;
    }
    out[..row_bytes].copy_from_slice(&rgb[..row_bytes]);
    for y in 1..h {
        let prev = &rgb[(y - 1) * row_bytes..y * row_bytes];
        let cur = &rgb[y * row_bytes..(y + 1) * row_bytes];
        let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
        for ((d, &c), &p) in dst.iter_mut().zip(cur).zip(prev) {
            *d = c.wrapping_sub(p);
        }
    }
}

/// Reusable 1-row L1 scratch for fused single-pass planar green-delta inverse.
#[derive(Default)]
pub struct PlanarReconScratch {
    prev_g: Vec<u8>,
    prev_dr: Vec<u8>,
    prev_db: Vec<u8>,
}

/// Fused single-pass inverse planar green-delta directly into packed RGB8 (`dst`).
/// Reads the 3 planar buffers once, keeps only 1 previous row in L1, and stores packed RGB8.
pub fn planar_green_delta_decode(
    planes: &[u8],
    w: usize,
    h: usize,
    dst: &mut [u8],
    scratch: &mut PlanarReconScratch,
) {
    let plane_len = w * h;
    debug_assert_eq!(planes.len(), plane_len * 3);
    debug_assert_eq!(dst.len(), plane_len * 3);
    if w == 0 || h == 0 {
        return;
    }
    if scratch.prev_g.len() < w {
        scratch.prev_g.resize(w, 0);
        scratch.prev_dr.resize(w, 0);
        scratch.prev_db.resize(w, 0);
    }
    let pg = &mut scratch.prev_g[..w];
    let pr = &mut scratch.prev_dr[..w];
    let pb = &mut scratch.prev_db[..w];
    let gp = &planes[..plane_len];
    let rp = &planes[plane_len..2 * plane_len];
    let bp = &planes[2 * plane_len..3 * plane_len];

    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = archmage::X64V3Token::summon() {
        planar_green_delta_decode_v3(tok, gp, rp, bp, w, h, dst, pg, pr, pb);
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = archmage::NeonToken::summon() {
        planar_green_delta_decode_neon(tok, gp, rp, bp, w, h, dst, pg, pr, pb);
        return;
    }

    planar_green_delta_decode_scalar(gp, rp, bp, w, h, dst, pg, pr, pb);
}

#[allow(clippy::too_many_arguments)]
fn planar_green_delta_decode_scalar(
    gp: &[u8],
    rp: &[u8],
    bp: &[u8],
    w: usize,
    h: usize,
    dst: &mut [u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
) {
    pg.fill(0);
    pr.fill(0);
    pb.fill(0);
    for y in 0..h {
        let g_row = &gp[y * w..(y + 1) * w];
        let r_row = &rp[y * w..(y + 1) * w];
        let b_row = &bp[y * w..(y + 1) * w];
        let out = &mut dst[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let g = pg[x].wrapping_add(g_row[x]);
            let dr = pr[x].wrapping_add(r_row[x]);
            let db = pb[x].wrapping_add(b_row[x]);
            pg[x] = g;
            pr[x] = dr;
            pb[x] = db;
            out[3 * x] = dr.wrapping_add(g);
            out[3 * x + 1] = g;
            out[3 * x + 2] = db.wrapping_add(g);
        }
    }
}

/// 16-pixel planar (R, G, B) -> 48-byte packed RGB8 shuffle masks (`0x80` = zero byte).
/// Works identically for SSSE3/AVX2 `pshufb` and NEON `vqtbl1q_u8` (`>= 16` outputs 0).
const SHUF_R0: [u8; 16] = [
    0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80, 0x80, 5,
];
const SHUF_G0: [u8; 16] = [
    0x80, 0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80, 0x80,
];
const SHUF_B0: [u8; 16] = [
    0x80, 0x80, 0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80,
];

const SHUF_R1: [u8; 16] = [
    0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80, 10, 0x80,
];
const SHUF_G1: [u8; 16] = [
    5, 0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80, 10,
];
const SHUF_B1: [u8; 16] = [
    0x80, 5, 0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80,
];

const SHUF_R2: [u8; 16] = [
    0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15, 0x80, 0x80,
];
const SHUF_G2: [u8; 16] = [
    0x80, 0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15, 0x80,
];
const SHUF_B2: [u8; 16] = [
    10, 0x80, 0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15,
];

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[attune(wrap, import_intrinsics)]
fn planar_green_delta_decode_v3(
    _t: X64V3Token,
    gp: &[u8],
    rp: &[u8],
    bp: &[u8],
    w: usize,
    h: usize,
    dst: &mut [u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
) {
    pg.fill(0);
    pr.fill(0);
    pb.fill(0);

    let dup256 = |m: &[u8; 16]| -> __m256i {
        let a = _mm_loadu_si128(m);
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), a)
    };
    let (mr0, mg0, mb0) = (dup256(&SHUF_R0), dup256(&SHUF_G0), dup256(&SHUF_B0));
    let (mr1, mg1, mb1) = (dup256(&SHUF_R1), dup256(&SHUF_G1), dup256(&SHUF_B1));
    let (mr2, mg2, mb2) = (dup256(&SHUF_R2), dup256(&SHUF_G2), dup256(&SHUF_B2));

    for y in 0..h {
        let g_row = &gp[y * w..(y + 1) * w];
        let r_row = &rp[y * w..(y + 1) * w];
        let b_row = &bp[y * w..(y + 1) * w];
        let out = &mut dst[y * w * 3..(y + 1) * w * 3];

        let mut x = 0usize;
        while x + 32 <= w {
            let g_in: &[u8; 32] = g_row[x..x + 32].try_into().unwrap();
            let r_in: &[u8; 32] = r_row[x..x + 32].try_into().unwrap();
            let b_in: &[u8; 32] = b_row[x..x + 32].try_into().unwrap();
            let pg_s: &mut [u8; 32] = (&mut pg[x..x + 32]).try_into().unwrap();
            let pr_s: &mut [u8; 32] = (&mut pr[x..x + 32]).try_into().unwrap();
            let pb_s: &mut [u8; 32] = (&mut pb[x..x + 32]).try_into().unwrap();

            let gv = _mm256_add_epi8(_mm256_loadu_si256(pg_s), _mm256_loadu_si256(g_in));
            let drv = _mm256_add_epi8(_mm256_loadu_si256(pr_s), _mm256_loadu_si256(r_in));
            let dbv = _mm256_add_epi8(_mm256_loadu_si256(pb_s), _mm256_loadu_si256(b_in));
            _mm256_storeu_si256(pg_s, gv);
            _mm256_storeu_si256(pr_s, drv);
            _mm256_storeu_si256(pb_s, dbv);

            let rv = _mm256_add_epi8(drv, gv);
            let bv = _mm256_add_epi8(dbv, gv);

            let o0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(rv, mr0), _mm256_shuffle_epi8(gv, mg0)),
                _mm256_shuffle_epi8(bv, mb0),
            );
            let o1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(rv, mr1), _mm256_shuffle_epi8(gv, mg1)),
                _mm256_shuffle_epi8(bv, mb1),
            );
            let o2 = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(rv, mr2), _mm256_shuffle_epi8(gv, mg2)),
                _mm256_shuffle_epi8(bv, mb2),
            );

            let ob = x * 3;
            let dst96: &mut [u8; 96] = (&mut out[ob..ob + 96]).try_into().unwrap();
            let s0: &mut [u8; 16] = (&mut dst96[0..16]).try_into().unwrap();
            _mm_storeu_si128(s0, _mm256_castsi256_si128(o0));
            let s1: &mut [u8; 16] = (&mut dst96[16..32]).try_into().unwrap();
            _mm_storeu_si128(s1, _mm256_castsi256_si128(o1));
            let s2: &mut [u8; 16] = (&mut dst96[32..48]).try_into().unwrap();
            _mm_storeu_si128(s2, _mm256_castsi256_si128(o2));
            let s3: &mut [u8; 16] = (&mut dst96[48..64]).try_into().unwrap();
            _mm_storeu_si128(s3, _mm256_extracti128_si256::<1>(o0));
            let s4: &mut [u8; 16] = (&mut dst96[64..80]).try_into().unwrap();
            _mm_storeu_si128(s4, _mm256_extracti128_si256::<1>(o1));
            let s5: &mut [u8; 16] = (&mut dst96[80..96]).try_into().unwrap();
            _mm_storeu_si128(s5, _mm256_extracti128_si256::<1>(o2));
            x += 32;
        }
        while x < w {
            let g = pg[x].wrapping_add(g_row[x]);
            let dr = pr[x].wrapping_add(r_row[x]);
            let db = pb[x].wrapping_add(b_row[x]);
            pg[x] = g;
            pr[x] = dr;
            pb[x] = db;
            out[3 * x] = dr.wrapping_add(g);
            out[3 * x + 1] = g;
            out[3 * x + 2] = db.wrapping_add(g);
            x += 1;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(clippy::too_many_arguments)]
#[attune(wrap, import_intrinsics)]
fn planar_green_delta_decode_neon(
    _t: NeonToken,
    gp: &[u8],
    rp: &[u8],
    bp: &[u8],
    w: usize,
    h: usize,
    dst: &mut [u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
) {
    pg.fill(0);
    pr.fill(0);
    pb.fill(0);

    let (mr0, mg0, mb0) = (vld1q_u8(&SHUF_R0), vld1q_u8(&SHUF_G0), vld1q_u8(&SHUF_B0));
    let (mr1, mg1, mb1) = (vld1q_u8(&SHUF_R1), vld1q_u8(&SHUF_G1), vld1q_u8(&SHUF_B1));
    let (mr2, mg2, mb2) = (vld1q_u8(&SHUF_R2), vld1q_u8(&SHUF_G2), vld1q_u8(&SHUF_B2));

    for y in 0..h {
        let g_row = &gp[y * w..(y + 1) * w];
        let r_row = &rp[y * w..(y + 1) * w];
        let b_row = &bp[y * w..(y + 1) * w];
        let out = &mut dst[y * w * 3..(y + 1) * w * 3];

        let mut x = 0usize;
        while x + 16 <= w {
            let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
            let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
            let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
            let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
            let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
            let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();

            let gv = vaddq_u8(vld1q_u8(pg_s), vld1q_u8(g_in));
            let drv = vaddq_u8(vld1q_u8(pr_s), vld1q_u8(r_in));
            let dbv = vaddq_u8(vld1q_u8(pb_s), vld1q_u8(b_in));
            vst1q_u8(pg_s, gv);
            vst1q_u8(pr_s, drv);
            vst1q_u8(pb_s, dbv);

            let rv = vaddq_u8(drv, gv);
            let bv = vaddq_u8(dbv, gv);

            let o0 = vorrq_u8(
                vorrq_u8(vqtbl1q_u8(rv, mr0), vqtbl1q_u8(gv, mg0)),
                vqtbl1q_u8(bv, mb0),
            );
            let o1 = vorrq_u8(
                vorrq_u8(vqtbl1q_u8(rv, mr1), vqtbl1q_u8(gv, mg1)),
                vqtbl1q_u8(bv, mb1),
            );
            let o2 = vorrq_u8(
                vorrq_u8(vqtbl1q_u8(rv, mr2), vqtbl1q_u8(gv, mg2)),
                vqtbl1q_u8(bv, mb2),
            );

            let ob = x * 3;
            vst1q_u8((&mut out[ob..ob + 16]).try_into().unwrap(), o0);
            vst1q_u8((&mut out[ob + 16..ob + 32]).try_into().unwrap(), o1);
            vst1q_u8((&mut out[ob + 32..ob + 48]).try_into().unwrap(), o2);
            x += 16;
        }
        while x < w {
            let g = pg[x].wrapping_add(g_row[x]);
            let dr = pr[x].wrapping_add(r_row[x]);
            let db = pb[x].wrapping_add(b_row[x]);
            pg[x] = g;
            pr[x] = dr;
            pb[x] = db;
            out[3 * x] = dr.wrapping_add(g);
            out[3 * x + 1] = g;
            out[3 * x + 2] = db.wrapping_add(g);
            x += 1;
        }
    }
}

/// In-place packed vertical byte delta inverse (`row[y] += row[y-1]`).
pub fn packed_north_delta_decode_inplace(buf: &mut [u8], w: usize, h: usize) {
    let row_bytes = w * 3;
    if h <= 1 || row_bytes == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = archmage::X64V3Token::summon() {
        packed_north_delta_decode_v3(tok, buf, row_bytes, h);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = archmage::NeonToken::summon() {
        packed_north_delta_decode_neon(tok, buf, row_bytes, h);
        return;
    }
    for y in 1..h {
        let (head, tail) = buf.split_at_mut(y * row_bytes);
        let prev = &head[(y - 1) * row_bytes..y * row_bytes];
        let cur = &mut tail[..row_bytes];
        for (c, &p) in cur.iter_mut().zip(prev) {
            *c = c.wrapping_add(p);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn packed_north_delta_decode_v3(_t: X64V3Token, buf: &mut [u8], row_bytes: usize, h: usize) {
    for y in 1..h {
        let (head, tail) = buf.split_at_mut(y * row_bytes);
        let prev = &head[(y - 1) * row_bytes..y * row_bytes];
        let cur = &mut tail[..row_bytes];
        let (p_chunks, p_rem) = prev.as_chunks::<32>();
        let (c_chunks, c_rem) = cur.as_chunks_mut::<32>();
        for (c, p) in c_chunks.iter_mut().zip(p_chunks) {
            let v = _mm256_add_epi8(_mm256_loadu_si256(c), _mm256_loadu_si256(p));
            _mm256_storeu_si256(c, v);
        }
        for (c, &p) in c_rem.iter_mut().zip(p_rem) {
            *c = c.wrapping_add(p);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn packed_north_delta_decode_neon(_t: NeonToken, buf: &mut [u8], row_bytes: usize, h: usize) {
    for y in 1..h {
        let (head, tail) = buf.split_at_mut(y * row_bytes);
        let prev = &head[(y - 1) * row_bytes..y * row_bytes];
        let cur = &mut tail[..row_bytes];
        let (p_chunks, p_rem) = prev.as_chunks::<16>();
        let (c_chunks, c_rem) = cur.as_chunks_mut::<16>();
        for (c, p) in c_chunks.iter_mut().zip(p_chunks) {
            let v = vaddq_u8(vld1q_u8(c), vld1q_u8(p));
            vst1q_u8(c, v);
        }
        for (c, &p) in c_rem.iter_mut().zip(p_rem) {
            *c = c.wrapping_add(p);
        }
    }
}
