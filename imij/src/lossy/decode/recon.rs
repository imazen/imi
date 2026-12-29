//! Lossy stripe entropy decoding, coefficient dequantization/IDCT,
//! shared-DC scheduling, color reconstruction, and frame decoding.

use crate::lossy::*;

/// Quantized DCs from DC-image sample bytes (U16 or I32).
/// Quantized DCs (and, for a 4-channel DC image, the per-block AQ step
/// multipliers `a / 64`, a clamped to 0..=255) from DC-image sample bytes.
/// 16-bit DC samples (value + 32768) -> quantized DC (no clamp needed).
#[archmage::autoversion]
pub(in crate::lossy) fn dc_u16(px: &[u8], out: &mut [i32]) {
    for (o, c) in out.iter_mut().zip(px.as_chunks::<2>().0) {
        *o = u16::from_ne_bytes(*c) as i32 - 32768;
    }
}

pub(in crate::lossy) fn resize_fallible<T: Clone>(
    v: &mut Vec<T>,
    n: usize,
    value: T,
) -> Result<(), Error> {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| Error::TooLarge)?;
    v.resize(n, value);
    Ok(())
}

/// DC values of nested DC rows and, with a fourth (control) channel,
/// per-block bypass flags: `0` = coded, `1` = bypass (exact or kept); any
/// other code is `Error::Corrupt`.
pub(in crate::lossy) fn dc_values(
    sample: SampleType,
    has_control: bool,
    px: &[u8],
    out: &mut Vec<i32>,
    skip: &mut Vec<u8>,
) -> Result<(), Error> {
    if sample == SampleType::U16 && !has_control {
        let start = out.len();
        resize_fallible(
            out,
            start.checked_add(px.len() / 2).ok_or(Error::TooLarge)?,
            0,
        )?;
        dc_u16(px, &mut out[start..]);
        return Ok(());
    }
    let lim = 1 << 22;
    let n = if has_control { 4 } else { 3 };
    let samples = px.len() / sample.bytes();
    let blocks = samples / n;
    out.try_reserve(blocks.checked_mul(3).ok_or(Error::TooLarge)?)
        .map_err(|_| Error::TooLarge)?;
    if has_control {
        skip.try_reserve(blocks).map_err(|_| Error::TooLarge)?;
    }
    let push_skip = |code: i32, skip: &mut Vec<u8>| -> Result<(), Error> {
        match code {
            0 => skip.push(0),
            1 => skip.push(1),
            _ => return Err(Error::Corrupt("block control code")),
        }
        Ok(())
    };
    if sample == SampleType::U16 {
        // U16 values minus 32768 are in -32768..=32767, always within [-lim, lim].
        for b in px.as_chunks::<2>().0.chunks_exact(n) {
            out.push(u16::from_ne_bytes(b[0]) as i32 - 32768);
            out.push(u16::from_ne_bytes(b[1]) as i32 - 32768);
            out.push(u16::from_ne_bytes(b[2]) as i32 - 32768);
            if has_control {
                push_skip(u16::from_ne_bytes(b[3]) as i32, skip)?;
            }
        }
    } else {
        for b in px.as_chunks::<4>().0.chunks_exact(n) {
            out.push(i32::from_ne_bytes(b[0]).clamp(-lim, lim));
            out.push(i32::from_ne_bytes(b[1]).clamp(-lim, lim));
            out.push(i32::from_ne_bytes(b[2]).clamp(-lim, lim));
            if has_control {
                push_skip(i32::from_ne_bytes(b[3]), skip)?;
            }
        }
    }
    Ok(())
}

/// Unpacks `nbc` block-channels starting at bit offsets `(om, os)` from flat
/// packed `wid` (with at least `PK_GROUPS` trailing padding bytes) into
/// `q[..nbc * 64]` (must start zeroed). Returns updated `(om, os, wi_used)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn split_unpack_range(
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    simd: bool,
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize) {
    let mut wi = 0usize;
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let done = if simd
        && !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
    {
        (om, os, wi) = split_avx512::unpack_range(t, mag, sgn, nbc, counts, wid, q, om, os);
        true
    } else {
        false
    };
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    let done = {
        let _ = simd;
        false
    };
    #[cfg(target_arch = "x86_64")]
    let done = done
        || (simd
            && !crate::v1::force_scalar()
            && match <archmage::X64V3Token as archmage::SimdToken>::summon() {
                Some(t) => {
                    (om, os, wi) =
                        split_avx2::unpack_range(t, mag, sgn, nbc, counts, wid, q, om, os);
                    true
                }
                None => false,
            });
    #[cfg(target_arch = "aarch64")]
    let done = done
        || (simd
            && !crate::v1::force_scalar()
            && match <archmage::NeonToken as archmage::SimdToken>::summon() {
                Some(t) => {
                    (om, os, wi) =
                        split_neon::unpack_range(t, mag, sgn, nbc, counts, wid, q, om, os);
                    true
                }
                None => false,
            });
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = done
        || (simd
            && !crate::v1::force_scalar()
            && match <archmage::Wasm128Token as archmage::SimdToken>::summon() {
                Some(t) => {
                    (om, os, wi) =
                        split_wasm::unpack_range(t, mag, sgn, nbc, counts, wid, q, om, os);
                    true
                }
                None => false,
            });
    if !done {
        for (bc, qb) in q[..nbc * 64].as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let n = (counts[bc] as usize).min(coef::PK_GROUPS);
            if n == 0 {
                continue;
            }
            let ws: &[u8; coef::PK_GROUPS] = wid[wi..wi + coef::PK_GROUPS].try_into().unwrap();
            wi += n;
            (om, os) = split_unpack_bc(mag, sgn, n, ws, qb, om, os);
        }
    }
    (om, os, wi)
}

/// Split-Huffman: magnitudes and signs of every coded group, blocks in
/// order.
/// Each group's magnitudes come from one 64-bit window (len * w <= 57; wider
/// groups take a per-coefficient path) and its signs from one window of the
/// sign stream, the i-th nonzero taking bit i.
#[inline(never)]
pub(in crate::lossy) fn split_unpack(
    mag: &[u8],
    sgn: &[u8],
    nblocks: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    simd: bool,
) -> Result<(), Error> {
    let nbc = nblocks * NCH;
    let (om, os, _) = split_unpack_range(mag, sgn, nbc, counts, wid, q, simd, 0, 0);
    if om > mag.len() as u64 * 8 || os > sgn.len() as u64 * 8 {
        return Err(Error::Corrupt("split bit stream overrun"));
    }
    Ok(())
}

/// One block-channel's `n` groups from bit offsets (`om`, `os`); returns
/// the offsets after it. Requires `qb` to start zeroed.
#[inline(always)]
pub(crate) fn split_unpack_bc(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    ws: &[u8; coef::PK_GROUPS],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64) {
    split_unpack_bc_from(mag, sgn, 0, n, ws, qb, om, os)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_unpack_bc_from(
    mag: &[u8],
    sgn: &[u8],
    gi_start: usize,
    n: usize,
    ws: &[u8; coef::PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64) {
    for gi in gi_start..n {
        let w = ws[gi] as u32;
        if w == 0 {
            continue;
        }
        if w == 1 {
            (om, os) = split_tables::split_width1(mag, sgn, gi, qb, om, os);
            continue;
        }
        (om, os) = split_group(mag, sgn, gi, w, qb, om, os);
    }
    (om, os)
}

/// Group `gi` (width `w`) of a block-channel from bit offsets (`om`, `os`);
/// returns the offsets after it.
#[inline(always)]
pub(crate) fn split_group(
    mag: &[u8],
    sgn: &[u8],
    gi: usize,
    w: u32,
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64) {
    // Group 15 has three coefficients.
    let len = 4 - (gi == coef::PK_GROUPS - 1) as u32;
    let field = len * w;
    let mask = (1u64 << w) - 1;
    let m: [u32; 4] = if field <= 57 {
        let f = rawbits::get(mag, om, field);
        core::array::from_fn(|j| ((f >> (j as u32 * w)) & mask) as u32)
    } else {
        core::array::from_fn(|j| {
            if (j as u32) < len {
                rawbits::get(mag, om + (j as u32 * w) as u64, w) as u32
            } else {
                0
            }
        })
    };
    om += field as u64;
    let nzm = m.map(|v| (v != 0) as u32);
    let nz = nzm[0] + nzm[1] + nzm[2] + nzm[3];
    let s = rawbits::get(sgn, os, nz) as u32;
    os += nz as u64;
    let mut rank = 0;
    for j in 0..4 {
        let neg = 0u32.wrapping_sub((s >> rank) & nzm[j]);
        rank += nzm[j];
        let v = ((m[j] ^ neg).wrapping_sub(neg)) as i32;
        if (j as u32) < len {
            qb[ZIGZAG[1 + 4 * gi + j] as usize & 63] = v;
        }
    }
    (om, os)
}

#[derive(Clone, Copy, Default)]
pub(in crate::lossy) struct Cursor {
    /// Block-row offset within the stripe and block column.
    pub(in crate::lossy) r: u32,
    pub(in crate::lossy) bx: u32,
    pub(in crate::lossy) ch: u8,
    /// Next AC index (0 = expecting the EOB token).
    pub(in crate::lossy) k: u8,
    pub(in crate::lossy) eob: u8,
    /// Luma EOB of the current block / previous luma EOB of the lane.
    pub(in crate::lossy) luma: u8,
    pub(in crate::lossy) done: bool,
}

/// Decodes only the Split-Huffman side streams (`eobs` and `wid`) and returns
/// the raw `(mag, sgn)` slices without unpacking coefficients into a stripe-wide `q`.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn decode_split_side<'a>(
    g: &Geom,
    s: usize,
    bytes: &'a [u8],
    huf_model: (&huf::HufTables, &huf::Dec, &huf::WidRows),
    eobs: &mut Vec<u8>,
    wid: &mut Vec<u8>,
    hs: &mut huf::Scratch,
) -> Result<(&'a [u8], &'a [u8]), Error> {
    let (by0, by1) = g.rows(s);
    let nby = by1 - by0;
    let bw = g.bw;
    let nb = nby * bw;
    eobs.clear();
    eobs.resize(nb * NCH + 1, 0);
    let (ht, d, rows) = huf_model;
    let t = prof::start();
    let mut r = ByteReader::new(bytes);
    let mut sec = [&[][..]; 3];
    for v in sec.iter_mut() {
        let n = r.var_usize()?;
        *v = r.bytes(n)?;
    }
    let n = r.var_usize()?;
    let mag = r.bytes(n)?;
    let sgn = r.bytes(r.remaining())?;
    huf::decode_side(ht, d, rows, sec, nb, eobs, wid, hs)?;
    t.add(4);
    Ok((mag, sgn))
}

/// Fused L1-resident Split-Huffman unpack + IDCT + color reconstruction for
/// plain 8x8 stripes (no merges, no 4x4 small transforms, no skips, default layouts).
///
/// Unpacks chunks of `16` blocks (12 KiB `q_chunk` + 13.5 KiB `planes` = 25.5 KiB,
/// fitting completely inside a 32 KiB L1d cache), injects DC directly into `q_chunk`,
/// runs IDCT (clearing `q_chunk` in L1), and runs color conversion immediately without
/// allocating or touching a stripe-wide `q` buffer.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn recon_stripe_split_fused(
    p: &Reconstruction<'_>,
    g: &Geom,
    s: usize,
    mag: &[u8],
    sgn: &[u8],
    dc: &[i32],
    out: &mut [&mut [u8]],
    simd: bool,
    q_chunk: &mut Vec<i32>,
    eobs: &[u8],
    wid: &[u8],
    planes: &mut Vec<f32>,
    lin: &mut Vec<f32>,
) -> Result<(), Error> {
    // 16 blocks (12 KiB q_chunk + 13.5 KiB planes = 25.5 KiB) fits inside 32 KiB L1d
    // on both x86-64 (Zen 4/5, Golden Cove) and ARM64.
    const FUSED_CHUNK: usize = 16;
    let (by0, by1) = g.rows(s);
    let cw = FUSED_CHUNK.min(g.bw);
    let pw = cw * 8;
    let ps = pw + 16;
    planes.resize(NCH * 8 * ps, 0.0);
    let q_need = cw * NCH * 64;
    if q_chunk.len() < q_need {
        resize_fallible(q_chunk, q_need, 0)?;
    }
    let q_buf = &mut q_chunk[..q_need];
    let linear_int = p.color == LossyColor::Xyb
        && !xyb_power::supports(p.info, p.color)
        && p.info.cicp.transfer_characteristics == 8
        && p.info
            .parametric_cicp()
            .is_none_or(|p| p.custom_gamma().is_none())
        && matches!(p.info.sample, SampleType::U8 | SampleType::U16);
    let float_out = matches!(p.info.sample, SampleType::F16 | SampleType::F32)
        || p.xfer16.is_some()
        || linear_int;
    lin.resize(if float_out { pw * 3 } else { 0 }, 0.0);
    let kind = InputKind::of(p.info).unwrap();
    let wide = kind == InputKind::U16;
    let xyb16 = p.xfer16.as_ref();
    let bps = p.info.sample.bytes();
    let bpp = if p.rgba8 { 4 } else { 3 * bps };
    let mag_bits = mag.len() as u64 * 8;
    let sgn_bits = sgn.len() as u64 * 8;
    let (mut om, mut os, mut wi) = (0u64, 0u64, 0usize);

    for r in 0..by1 - by0 {
        let y0 = (by0 + r) * 8;
        let rows = 8.min(g.h - y0);
        let r0 = y0 - by0 * 8;
        for bx0 in (0..g.bw).step_by(cw) {
            let bx1 = (bx0 + cw).min(g.bw);
            let n_blk = bx1 - bx0;
            let bc_start = (r * g.bw + bx0) * NCH;
            let nbc = n_blk * NCH;
            let x0 = bx0 * 8;
            let n = (bx1 * 8).min(g.w) - x0;
            let rb = n * bpp;

            // Fast flat path: when every block-channel in this chunk has eobs == 0,
            // neither `mag` nor `sgn` is consumed and `q_buf` stays untouched.
            if eobs[bc_start..bc_start + nbc].iter().all(|&v| v == 0) {
                let t = prof::start();
                let mut px = [0u8; 12];
                for i in 0..n_blk {
                    let bc = bc_start + i * NCH;
                    let (x, y, z) = (
                        [dc[bc] as f32 * p.dq[0][0]; 8],
                        [dc[bc + 1] as f32 * p.dq[1][0]; 8],
                        [dc[bc + 2] as f32 * p.dq[2][0]; 8],
                    );
                    color_chunk_row(
                        p,
                        kind,
                        wide,
                        xyb16,
                        simd,
                        &x,
                        &y,
                        &z,
                        lin,
                        &mut px[..bpp],
                        1,
                    );
                    for j in 0..(n - i * 8).min(8) {
                        out[r0][x0 * bpp + (i * 8 + j) * bpp..][..bpp].copy_from_slice(&px[..bpp]);
                    }
                }
                t.add(2);
                let t = prof::start();
                for y in 1..rows {
                    let (pre, post) = out.split_at_mut(r0 + y);
                    post[0][x0 * bpp..][..rb].copy_from_slice(&pre[r0][x0 * bpp..][..rb]);
                }
                t.add(3);
                continue;
            }

            let t = prof::start();
            let wi_used;
            (om, os, wi_used) = split_unpack_range(
                mag,
                sgn,
                nbc,
                &eobs[bc_start..bc_start + nbc],
                &wid[wi..],
                q_buf,
                simd,
                om,
                os,
            );
            wi += wi_used;
            t.add(5);
            if om > mag_bits || os > sgn_bits {
                q_buf[..nbc * 64].fill(0);
                return Err(Error::Corrupt("split bit stream overrun"));
            }

            let t = prof::start();
            if try_recon_qybr_u8_v4x::<false>(
                p,
                kind,
                simd,
                q_buf,
                &dc[bc_start..bc_start + nbc],
                &eobs[bc_start..bc_start + nbc],
                n_blk,
                n,
                out,
                r0,
                x0,
                rows,
                2,
            ) {
                t.add(2);
                continue;
            }
            for i in 0..nbc {
                q_buf[i * 64] = dc[bc_start + i];
            }
            if simd {
                simd::recon_block_row_with_mode(
                    q_buf,
                    &eobs[bc_start..bc_start + nbc],
                    0,
                    n_blk,
                    0,
                    n_blk,
                    p.dq,
                    planes,
                    ps,
                    simd::Small::NONE,
                    true,
                    LossyEntropy::SplitHuf,
                );
            } else {
                superblock::recon8(
                    p,
                    q_buf,
                    &eobs[bc_start..bc_start + nbc],
                    0,
                    n_blk,
                    (0, n_blk),
                    planes,
                    0,
                    ps,
                    false,
                    simd::Small::NONE,
                );
            }
            t.add(2);

            let t = prof::start();
            color_chunk_block_rows(
                p, kind, wide, xyb16, simd, planes, ps, 0, pw, lin, out, r0, x0, rows, n,
            );
            t.add(3);
        }
    }
    debug_assert!(q_buf.iter().all(|&v| v == 0));
    if om > mag_bits || os > sgn_bits {
        return Err(Error::Corrupt("split bit stream overrun"));
    }
    Ok(())
}

/// Decodes only the Ternary-Huffman side streams (`eobs`, `tris`, and `w2`) and
/// returns the raw `(mag, sgn)` slices for fused reconstruction.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn decode_ternary_side<'a>(
    g: &Geom,
    s: usize,
    bytes: &'a [u8],
    model: (
        &super::super::ternary::TernaryTables,
        &super::super::ternary::TernaryDec,
        &super::super::ternary::TernaryRows,
    ),
    eobs: &mut Vec<u8>,
    w2: &mut Vec<u8>,
    sc: &mut super::super::ternary::Scratch,
) -> Result<(&'a [u8], &'a [u8]), Error> {
    let (by0, by1) = g.rows(s);
    let nb = (by1 - by0) * g.bw;
    eobs.clear();
    eobs.resize(nb * NCH + 1, 0);
    let (tt, d, rows) = model;
    let t = prof::start();
    let mut r = ByteReader::new(bytes);
    let mut sec = [&[][..]; 4];
    for v in sec.iter_mut() {
        let n = r.var_usize()?;
        *v = r.bytes(n)?;
    }
    let n = r.var_usize()?;
    let mag = r.bytes(n)?;
    let sgn = r.bytes(r.remaining())?;
    super::super::ternary::decode_side(tt, d, rows, sec, nb, eobs, w2, sc)?;
    t.add(4);
    Ok((mag, sgn))
}

/// Fused L1-resident Ternary-Huffman unpack + IDCT + color reconstruction for
/// plain 8x8 stripes.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn recon_stripe_ternary_fused(
    p: &Reconstruction<'_>,
    g: &Geom,
    s: usize,
    mag: &[u8],
    sgn: &[u8],
    dc: &[i32],
    out: &mut [&mut [u8]],
    simd: bool,
    q_chunk: &mut Vec<i32>,
    eobs: &[u8],
    tris: &[u8],
    w2: &[u8],
    planes: &mut Vec<f32>,
    lin: &mut Vec<f32>,
) -> Result<(), Error> {
    const FUSED_CHUNK: usize = 16;
    let (by0, by1) = g.rows(s);
    let cw = FUSED_CHUNK.min(g.bw);
    let pw = cw * 8;
    let ps = pw + 16;
    planes.resize(NCH * 8 * ps, 0.0);
    let q_need = cw * NCH * 64;
    if q_chunk.len() < q_need {
        resize_fallible(q_chunk, q_need, 0)?;
    }
    let q_buf = &mut q_chunk[..q_need];
    let linear_int = p.color == LossyColor::Xyb
        && !xyb_power::supports(p.info, p.color)
        && p.info.cicp.transfer_characteristics == 8
        && p.info
            .parametric_cicp()
            .is_none_or(|p| p.custom_gamma().is_none())
        && matches!(p.info.sample, SampleType::U8 | SampleType::U16);
    let float_out = matches!(p.info.sample, SampleType::F16 | SampleType::F32)
        || p.xfer16.is_some()
        || linear_int;
    lin.resize(if float_out { pw * 3 } else { 0 }, 0.0);
    let kind = InputKind::of(p.info).unwrap();
    let wide = kind == InputKind::U16;
    let xyb16 = p.xfer16.as_ref();
    let bps = p.info.sample.bytes();
    let bpp = if p.rgba8 { 4 } else { 3 * bps };
    let mag_bits = mag.len() as u64 * 8;
    let sgn_bits = sgn.len() as u64 * 8;
    let (mut om, mut os, mut ti, mut wi) = (0u64, 0u64, 0usize, 0usize);

    for r in 0..by1 - by0 {
        let y0 = (by0 + r) * 8;
        let rows = 8.min(g.h - y0);
        let r0 = y0 - by0 * 8;
        for bx0 in (0..g.bw).step_by(cw) {
            let bx1 = (bx0 + cw).min(g.bw);
            let n_blk = bx1 - bx0;
            let bc_start = (r * g.bw + bx0) * NCH;
            let nbc = n_blk * NCH;
            let x0 = bx0 * 8;
            let n = (bx1 * 8).min(g.w) - x0;
            let rb = n * bpp;

            if eobs[bc_start..bc_start + nbc].iter().all(|&v| v == 0) {
                let t = prof::start();
                let mut px = [0u8; 12];
                for i in 0..n_blk {
                    let bc = bc_start + i * NCH;
                    let (x, y, z) = (
                        [dc[bc] as f32 * p.dq[0][0]; 8],
                        [dc[bc + 1] as f32 * p.dq[1][0]; 8],
                        [dc[bc + 2] as f32 * p.dq[2][0]; 8],
                    );
                    color_chunk_row(
                        p,
                        kind,
                        wide,
                        xyb16,
                        simd,
                        &x,
                        &y,
                        &z,
                        lin,
                        &mut px[..bpp],
                        1,
                    );
                    for j in 0..(n - i * 8).min(8) {
                        out[r0][x0 * bpp + (i * 8 + j) * bpp..][..bpp].copy_from_slice(&px[..bpp]);
                    }
                }
                t.add(2);
                let t = prof::start();
                for y in 1..rows {
                    let (pre, post) = out.split_at_mut(r0 + y);
                    post[0][x0 * bpp..][..rb].copy_from_slice(&pre[r0][x0 * bpp..][..rb]);
                }
                t.add(3);
                continue;
            }

            let t = prof::start();
            let (ti_used, wi_used);
            (om, os, ti_used, wi_used) = super::super::ternary::unpack_range(
                mag,
                sgn,
                nbc,
                &eobs[bc_start..bc_start + nbc],
                &tris[ti..],
                &w2[wi..],
                q_buf,
                simd,
                om,
                os,
            );
            ti += ti_used;
            wi += wi_used;
            t.add(5);
            if om > mag_bits || os > sgn_bits {
                q_buf[..nbc * 64].fill(0);
                return Err(Error::Corrupt("ternary bit stream overrun"));
            }

            let t = prof::start();
            if try_recon_qybr_u8_v4x::<false>(
                p,
                kind,
                simd,
                q_buf,
                &dc[bc_start..bc_start + nbc],
                &eobs[bc_start..bc_start + nbc],
                n_blk,
                n,
                out,
                r0,
                x0,
                rows,
                2,
            ) {
                t.add(2);
                continue;
            }
            for i in 0..nbc {
                q_buf[i * 64] = dc[bc_start + i];
            }
            if simd {
                simd::recon_block_row_with_mode(
                    q_buf,
                    &eobs[bc_start..bc_start + nbc],
                    0,
                    n_blk,
                    0,
                    n_blk,
                    p.dq,
                    planes,
                    ps,
                    simd::Small::NONE,
                    true,
                    LossyEntropy::TernaryHuf,
                );
            } else {
                superblock::recon8(
                    p,
                    q_buf,
                    &eobs[bc_start..bc_start + nbc],
                    0,
                    n_blk,
                    (0, n_blk),
                    planes,
                    0,
                    ps,
                    false,
                    simd::Small::NONE,
                );
            }
            t.add(2);

            let t = prof::start();
            color_chunk_block_rows(
                p, kind, wide, xyb16, simd, planes, ps, 0, pw, lin, out, r0, x0, rows, n,
            );
            t.add(3);
        }
    }
    debug_assert!(q_buf.iter().all(|&v| v == 0));
    if om > mag_bits || os > sgn_bits {
        return Err(Error::Corrupt("ternary bit stream overrun"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn decode_coefficient_unit(
    g: &Geom,
    s: usize,
    model: &v4::DecodedAc,
    bytes: &[u8],
    grp: Group,
    simd: bool,
    q: &mut Vec<i32>,
    eobs: &mut Vec<u8>,
    wid: &mut Vec<u8>,
    hs: &mut huf::Scratch,
    ts: &mut super::super::ternary::Scratch,
) -> Result<(usize, usize), Error> {
    let (by0, by1) = g.rows(s);
    let nby = by1 - by0;
    let bw = g.bw;
    // `q` arrives all zero (any length); size it to this stripe plus the
    // 64 spare slots.
    let nch = grp.nch;
    let (ch0, nchu) = (grp.ch0 as u32, nch as u32);
    q.resize(nby * bw * nch * 64 + 64, 0);
    eobs.clear();
    eobs.resize(nby * bw * nch + 1, 0);
    let active = g.active_lanes();
    let (tables, rans) = match model {
        v4::DecodedAc::SplitHuf(ht, d, rows) => {
            let _ = (ch0, nchu, active);
            let t = prof::start();
            let mut r = ByteReader::new(bytes);
            let mut sec = [&[][..]; 3];
            for v in sec.iter_mut() {
                let n = r.var_usize()?;
                *v = r.bytes(n)?;
            }
            let n = r.var_usize()?;
            let mag = r.bytes(n)?;
            let sgn = r.bytes(r.remaining())?;
            let nb = nby * bw;
            huf::decode_side(ht, d, rows, sec, nb, eobs, wid, hs)?;
            t.add(4);
            let t = prof::start();
            split_unpack(mag, sgn, nb, eobs, wid, q, simd)?;
            t.add(5);
            return Ok((0, 0));
        }
        v4::DecodedAc::TernaryHuf(tt, d, rows) => {
            let _ = (ch0, nchu, active);
            let t = prof::start();
            let mut r = ByteReader::new(bytes);
            let mut sec = [&[][..]; 4];
            for v in sec.iter_mut() {
                let n = r.var_usize()?;
                *v = r.bytes(n)?;
            }
            let n = r.var_usize()?;
            let mag = r.bytes(n)?;
            let sgn = r.bytes(r.remaining())?;
            let nb = nby * bw;
            super::super::ternary::decode_side(tt, d, rows, sec, nb, eobs, wid, ts)?;
            t.add(4);
            let t = prof::start();
            super::super::ternary::unpack(mag, sgn, nb, eobs, &ts.tris, wid, q, simd)?;
            t.add(5);
            return Ok((0, 0));
        }
        v4::DecodedAc::RunLevel(tables, rans) => (tables, rans),
    };
    let (mut x, body) = compact::states(bytes, active)?;
    let words = Words::from_body(body)?;
    #[cfg(target_arch = "x86_64")]
    if simd && !crate::v1::force_scalar() {
        use archmage::SimdToken;
        if !crate::v1::force_avx2()
            && let Some(t) = archmage::X64V4Token::summon()
            && kernel_choice::choice().rl != kernel_choice::Rl::Avx2
        {
            let m = entropy_avx512::Maps {
                cmap: &rans.cmap,
                cmap32: &rans.cmap32,
                dec: &rans.dec,
            };
            let hw = kernel_choice::choice().rl == kernel_choice::Rl::Avx512Hw;
            let bk = eob_bucket_proxy(nby * bw, bw);
            let wp = entropy_avx512::decode_stripe(
                t,
                hw,
                &words,
                x,
                &m,
                bw,
                nby,
                active,
                ch0,
                nchu,
                q,
                eobs,
                bk.as_deref(),
            );
            return Ok((wp, words.len));
        }
        if let Some(t) = archmage::X64V3Token::summon() {
            let wp = entropy_avx2::decode_stripe(
                t, &words, x, &rans.cmap, &rans.dec, bw, nby, active, ch0, nchu, q, eobs,
            );
            return Ok((wp, words.len));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if simd && !crate::v1::force_scalar() {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            let bk = eob_bucket_proxy(nby * bw, bw);
            let wp = entropy_neon::decode_stripe(
                t,
                &words,
                x,
                &rans.cmap,
                &rans.dec,
                bw,
                nby,
                active,
                ch0,
                nchu,
                q,
                eobs,
                bk.as_deref(),
            );
            return Ok((wp, words.len));
        }
    }
    #[cfg(target_arch = "wasm32")]
    if simd && !crate::v1::force_scalar() {
        let wp = entropy_portable::decode_stripe(
            &words, x, &rans.cmap, &rans.dec, bw, nby, active, ch0, nchu, q, eobs,
        );
        return Ok((wp, words.len));
    }
    let _ = simd;
    let mut wp = 0usize;
    let mut cur = [Cursor::default(); NL];
    for (l, c) in cur.iter_mut().enumerate() {
        c.bx = l as u32;
        c.done = l >= active || nby == 0;
    }
    let renorm = |x: &mut u32, wp: &mut usize| {
        if *x < RANS_L {
            *x = (*x << 16) | words.word(*wp) as u32;
            *wp += 1;
        }
    };
    let mut sym = [0u32; NL];
    let mut nbits = [0u32; NL];
    let mut live = [false; NL];
    loop {
        let mut any = false;
        // Token phase.
        for l in 0..NL {
            live[l] = !cur[l].done;
            if !live[l] {
                continue;
            }
            any = true;
            let c = cur[l];
            let ch = c.ch as usize;
            let raw = if c.k == 0 {
                eob_ctx(grp.ch0 + ch, c.luma as u32)
            } else {
                ac_ctx(grp.ch0 + ch, c.k as u32, c.eob as u32)
            };
            let t = tables.ctx_map[raw] as usize;
            let xs = x[l];
            let e = rans.dec[(t << LOG_M) | (xs & (M - 1)) as usize];
            let mut nx = ((e & 1023) + 1) * (xs >> LOG_M) + ((e >> 10) & 1023);
            renorm(&mut nx, &mut wp);
            x[l] = nx;
            sym[l] = (e >> 20) & 127;
            nbits[l] = e >> 27;
        }
        if !any {
            break;
        }
        // Extra bits: low part (<= 16), then high part.
        let mut extra = [0u32; NL];
        for l in 0..NL {
            if live[l] && nbits[l] > 0 {
                let n = nbits[l].min(16);
                extra[l] = x[l] & crate::mask_of(n);
                x[l] >>= n;
                renorm(&mut x[l], &mut wp);
            }
        }
        for l in 0..NL {
            if live[l] && nbits[l] > 16 {
                let n = nbits[l] - 16;
                extra[l] |= (x[l] & crate::mask_of(n)) << 16;
                x[l] >>= n;
                renorm(&mut x[l], &mut wp);
            }
        }
        // Apply.
        for l in 0..NL {
            if !live[l] {
                continue;
            }
            let c = &mut cur[l];
            let b = c.r as usize * bw + c.bx as usize;
            let ch = c.ch as usize;
            let mut next_channel = false;
            if c.k == 0 {
                c.eob = sym[l] as u8;
                eobs[b * nch + ch] = c.eob;
                if ch == 0 {
                    c.luma = c.eob;
                }
                if c.eob == 0 {
                    next_channel = true;
                } else {
                    c.k = 1;
                }
            } else if sym[l] == coef::ZRL {
                let k = c.k as u32 + 4;
                if k > c.eob as u32 {
                    next_channel = true;
                } else {
                    c.k = k as u8;
                }
            } else {
                let pos = c.k as u32 + (sym[l] >> 5);
                let e = c.eob as u32;
                if pos <= e {
                    q[(b * nch + ch) * 64 + ZIGZAG[pos as usize] as usize] =
                        rl_value(sym[l] & 31, extra[l]);
                }
                if pos >= e {
                    next_channel = true;
                } else {
                    c.k = (pos + 1) as u8;
                }
            }
            if next_channel {
                c.k = 0;
                c.ch += 1;
                if c.ch as usize == nch {
                    c.ch = 0;
                    c.bx += NL as u32;
                    if c.bx as usize >= bw {
                        c.bx = l as u32;
                        c.r += 1;
                        if c.r as usize == nby {
                            c.done = true;
                        }
                    }
                }
            }
        }
        // Past the end of the stream the decode is already invalid.
        if wp > words.len {
            break;
        }
    }
    Ok((wp, words.len))
}

/// Copies the stripe's DCs (`dc`: the stripe's rows of the DC image) into
/// `q`.
pub(in crate::lossy) fn fill_dc(q: &mut [i32], dc: &[i32], nby: usize, bw: usize) {
    for r in 0..nby {
        for bx in 0..bw {
            for ch in 0..NCH {
                q[((r * bw + bx) * NCH + ch) * 64] = dc[(r * bw + bx) * NCH + ch];
            }
        }
    }
}

/// Reconstructs stripe `s` from its decoded coefficients (`q`, zeroed as
/// read when `p.clear_q` is true, and `eobs`) into `out`.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn recon_stripe<const BOUNDED: bool>(
    p: &Reconstruction<'_>,
    g: &Geom,
    s: usize,
    skip: &[u8],
    out: &mut [&mut [u8]],
    simd: bool,
    q: &mut [i32],
    eobs: &[u8],
    planes: &mut Vec<f32>,
    lin: &mut Vec<f32>,
    small: simd::Small<'_>,
) {
    let (by0, by1) = g.rows(s);
    // Each block row is reconstructed and color converted in chunks of
    // `cw` blocks, so the planes chunk written by the IDCT is still in L1
    // when the color kernel reads it.
    let cw = if BOUNDED {
        RECON_CHUNK
    } else {
        recon_chunk_blocks()
    }
    .min(g.bw);
    let pw = cw * 8;
    // Plane row stride: padded by 64 bytes so the 8 rows a block writes do
    // not share their low 12 address bits (4K aliasing) for widths whose
    // rows are a multiple of 4 KiB.
    let ps = pw + 16;
    planes.resize(NCH * 8 * ps, 0.0);
    let linear_int = p.color == LossyColor::Xyb
        && !xyb_power::supports(p.info, p.color)
        && p.info.cicp.transfer_characteristics == 8
        && p.info
            .parametric_cicp()
            .is_none_or(|p| p.custom_gamma().is_none())
        && matches!(p.info.sample, SampleType::U8 | SampleType::U16);
    let float_out = matches!(p.info.sample, SampleType::F16 | SampleType::F32)
        || p.xfer16.is_some()
        || linear_int;
    lin.resize(if float_out { pw * 3 } else { 0 }, 0.0);
    let kind = InputKind::of(p.info).unwrap();
    let wide = kind == InputKind::U16;
    let xyb16 = p.xfer16.as_ref();
    let has_skip = !skip.is_empty();
    for r in 0..by1 - by0 {
        let skipr = if has_skip {
            &skip[r * g.bw..(r + 1) * g.bw]
        } else {
            &[][..]
        };
        let y0 = (by0 + r) * 8;
        let rows = 8.min(g.h - y0);
        for (bx0, bx1) in coded_runs(skipr, g.bw, cw) {
            let t = prof::start();
            if has_skip && p.clear_q {
                // Bypassed blocks: clear their coefficients (left all zero for
                // the next stripe).
                let end = runs_end(bx1, skipr, g.bw);
                for bx in bx1..end {
                    let b = r * g.bw + bx;
                    q[b * NCH * 64..(b + 1) * NCH * 64].fill(0);
                }
            }
            // Pixel columns x0..x0 + n of this chunk.
            let x0 = bx0 * 8;
            let n = (bx1 * 8).min(g.w) - x0;
            let Err(t) = flat_run(
                p,
                g,
                by0,
                r,
                (bx0, bx1),
                q,
                None,
                eobs,
                out,
                lin,
                (kind, wide, xyb16, simd),
                t,
            ) else {
                continue;
            };
            if simd && small.split.is_empty() {
                let n_blk = bx1 - bx0;
                let bc_start = (r * g.bw + bx0) * NCH;
                let nbc = n_blk * NCH;
                let eob_4x4_max = match p.mode {
                    LossyEntropy::RunLevel => 9,
                    _ => 2,
                };
                if p.clear_q
                    && try_recon_qybr_u8_v4x::<true>(
                        p,
                        kind,
                        simd,
                        &mut q[bc_start * 64..(bc_start + nbc) * 64],
                        &[],
                        &eobs[bc_start..bc_start + nbc],
                        n_blk,
                        n,
                        out,
                        y0 - by0 * 8,
                        x0,
                        rows,
                        eob_4x4_max,
                    )
                {
                    t.add(2);
                    continue;
                }
                simd::recon_block_row_with_mode(
                    q,
                    eobs,
                    r,
                    g.bw,
                    bx0,
                    bx1,
                    p.dq,
                    planes,
                    ps,
                    simd::Small::NONE,
                    p.clear_q,
                    p.mode,
                );
            } else {
                // 4x4 planes (small transforms), or the scalar route of 8x8
                // blocks: the reference.
                superblock::recon8(p, q, eobs, r, g.bw, (bx0, bx1), planes, 0, ps, simd, small);
            }
            t.add(2);
            let t = prof::start();
            color_chunk_block_rows(
                p,
                kind,
                wide,
                xyb16,
                simd,
                planes,
                ps,
                0,
                pw,
                lin,
                out,
                y0 - by0 * 8,
                x0,
                rows,
                n,
            );
            t.add(3);
        }
    }
}

/// Attempts fused AVX-512 (v4x) dequantization + inverse 8x8 DCT + `QYbr` -> RGB8
/// directly into `out`, skipping the `planes` buffer round-trip. Returns `true`
/// when handled. (`XybPower` stays on the 32-pixel 2x-ILP `color_v4x` path whose
/// dual-vector latency hiding beats 16-pixel fusion.)
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_recon_qybr_u8_v4x<const INLINE_DC: bool>(
    p: &Reconstruction<'_>,
    kind: InputKind,
    simd: bool,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    n: usize,
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if simd
        && p.color == LossyColor::QYbr
        && !p.rgba8
        && !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && kind == InputKind::U8
        && !precision::custom_color(p.info)
        && n == n_blk * 8
        && n_blk.is_multiple_of(2)
        && let Some(tok) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
    {
        let sp = qybr::ScaledParams::new(p.qybr, 255.0);
        #[cfg(feature = "lab")]
        let use_fma = super::super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "lab"))]
        let use_fma = false;
        if use_fma {
            recon_v4::recon_qybr_u8_v4x::<true, INLINE_DC>(
                tok,
                q,
                dc,
                eobs,
                n_blk,
                p.dq,
                sp,
                p.inv_scale,
                out,
                r0,
                x0,
                rows,
                eob_4x4_max,
            );
        } else {
            recon_v4::recon_qybr_u8_v4x::<false, INLINE_DC>(
                tok,
                q,
                dc,
                eobs,
                n_blk,
                p.dq,
                sp,
                p.inv_scale,
                out,
                r0,
                x0,
                rows,
                eob_4x4_max,
            );
        }
        return true;
    }

    // Fused L1 XYB -> linear F32 RGB (0-ULP bit-identical, skips planes + lin buffers).
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    ))]
    if simd
        && p.color == LossyColor::Xyb
        && !p.rgba8
        && !crate::v1::force_scalar()
        && kind == InputKind::F32
        && !precision::custom_color(p.info)
        && n == n_blk * 8
    {
        #[cfg(feature = "lab")]
        let use_fma = super::super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "lab"))]
        let use_fma = false;

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if !crate::v1::force_avx2()
            && n_blk.is_multiple_of(2)
            && let Some(tok) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
        {
            if use_fma {
                recon_xyb_f32::recon_xyb_f32_v4x::<true, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            } else {
                recon_xyb_f32::recon_xyb_f32_v4x::<false, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            }
            return true;
        }

        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
            if use_fma {
                recon_xyb_f32::recon_xyb_f32_v3::<true, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            } else {
                recon_xyb_f32::recon_xyb_f32_v3::<false, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            }
            return true;
        }

        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = <archmage::NeonToken as archmage::SimdToken>::summon() {
            if use_fma {
                recon_xyb_f32::recon_xyb_f32_neon::<true, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            } else {
                recon_xyb_f32::recon_xyb_f32_neon::<false, INLINE_DC>(
                    tok,
                    q,
                    dc,
                    eobs,
                    n_blk,
                    p.dq,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    eob_4x4_max,
                );
            }
            return true;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (
        p,
        kind,
        simd,
        q,
        dc,
        eobs,
        n_blk,
        n,
        out,
        r0,
        x0,
        rows,
        eob_4x4_max,
    );
    false
}

/// The flat fast path of the reconstruction of run `bx0..bx1` of block row
/// `r` (stripe-local; the stripe starts at block row `by0`). When every
/// visible block of the run has `eobs == 0` in all three channels, each
/// channel plane is a per-block constant `q[DC] * dq[0]`, so every output
/// pixel of an 8px group, in every row, is identical: compute one pixel per
/// group, expand its bytes into the run's first output row, then copy it to
/// the other rows; recon and the planes roundtrip are skipped entirely.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(in crate::lossy) fn flat_run(
    p: &Reconstruction<'_>,
    g: &Geom,
    by0: usize,
    r: usize,
    (bx0, bx1): (usize, usize),
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    out: &mut [&mut [u8]],
    lin: &mut [f32],
    (kind, wide, xyb16, simd): (InputKind, bool, Option<&(Vec<f32>, f32)>, bool),
    t: prof::T,
) -> Result<(), prof::T> {
    let y0 = (by0 + r) * 8;
    let rows = 8.min(g.h - y0);
    let bps = p.info.sample.bytes();
    let bpp = if p.rgba8 { 4 } else { 3 * bps };
    // Pixel columns x0..x0 + n of this chunk.
    let x0 = bx0 * 8;
    let n = (bx1 * 8).min(g.w) - x0;
    let rb = n * bpp;
    let ng = n.div_ceil(8);
    let flat = ng <= 64
        && (bx0..bx0 + ng).all(|bx| eobs[(r * g.bw + bx) * NCH..][..NCH].iter().all(|&v| v == 0));
    if !flat {
        return Err(t);
    }
    // Expand each group's pixel into the first output row of the block
    // row; remaining rows copy it verbatim.
    let mut px = [0u8; 12];
    let r0 = y0 - by0 * 8;
    for i in 0..ng {
        let b = r * g.bw + bx0 + i;
        let (d0, d1, d2) = if let Some(dc) = dc {
            (dc[b * NCH], dc[b * NCH + 1], dc[b * NCH + 2])
        } else {
            (
                q[b * NCH * 64],
                q[(b * NCH + 1) * 64],
                q[(b * NCH + 2) * 64],
            )
        };
        // Plane slices padded to a full vector: the kernels' tail path loads
        // a whole 8-wide chunk for `n < 8`.
        let (x, y, z) = (
            [d0 as f32 * p.dq[0][0]; 8],
            [d1 as f32 * p.dq[1][0]; 8],
            [d2 as f32 * p.dq[2][0]; 8],
        );
        color_chunk_row(
            p,
            kind,
            wide,
            xyb16,
            simd,
            &x,
            &y,
            &z,
            lin,
            &mut px[..bpp],
            1,
        );
        for j in 0..(n - i * 8).min(8) {
            out[r0][x0 * bpp + (i * 8 + j) * bpp..][..bpp].copy_from_slice(&px[..bpp]);
        }
    }
    if p.clear_q && dc.is_none() {
        // Keep the coefficient-zero invariant: recon clears each DC it
        // consumed.
        for bx in bx0..bx1 {
            let b = r * g.bw + bx;
            for ch in 0..NCH {
                q[(b * NCH + ch) * 64] = 0;
            }
        }
    }
    t.add(2);
    let t = prof::start();
    for y in 1..rows {
        let (pre, post) = out.split_at_mut(r0 + y);
        post[0][x0 * bpp..][..rb].copy_from_slice(&pre[r0][x0 * bpp..][..rb]);
    }
    t.add(3);
    Ok(())
}

pub(in crate::lossy) struct CodedRuns<'a> {
    skipr: &'a [u8],
    bw: usize,
    cw: usize,
    bx: usize,
    leading: bool,
}

impl Iterator for CodedRuns<'_> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.skipr.is_empty() {
            if self.bx >= self.bw {
                return None;
            }
            let a = self.bx;
            let b = (a + self.cw).min(self.bw);
            self.bx = b;
            return Some((a, b));
        }
        if self.leading {
            self.leading = false;
            return Some((0, 0));
        }
        while self.bx < self.bw && self.skipr[self.bx] != 0 {
            self.bx += 1;
        }
        if self.bx >= self.bw {
            return None;
        }
        let a = self.bx;
        while self.bx < self.bw && self.skipr[self.bx] == 0 && self.bx - a < self.cw {
            self.bx += 1;
        }
        Some((a, self.bx))
    }
}

pub(in crate::lossy) fn coded_runs(skipr: &[u8], bw: usize, cw: usize) -> CodedRuns<'_> {
    CodedRuns {
        skipr,
        bw,
        cw,
        bx: 0,
        leading: !skipr.is_empty() && (bw == 0 || skipr[0] != 0),
    }
}

/// End of the bypassed blocks after a run ending at `b`.
pub(in crate::lossy) fn runs_end(b: usize, skipr: &[u8], bw: usize) -> usize {
    let mut e = b;
    while e < bw && skipr[e] != 0 {
        e += 1;
    }
    e
}

#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
static DC_SPLIT_LAB: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

// Decodes on this thread that shared DC units (tests check coverage).

/// LAB: lossy stripes per work item within a DC stripe (0 = automatic).
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) fn set_dc_split(n: usize) {
    DC_SPLIT_LAB.store(n, core::sync::atomic::Ordering::Relaxed);
}

#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
static PAIRS_LAB: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// LAB: stripe pairing (0 automatic, 1 always, 2 never).
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) fn set_pairs(v: u8) {
    PAIRS_LAB.store(v, core::sync::atomic::Ordering::Relaxed);
}

/// LAB: keep per-thread scratch buffers across decodes.
#[cfg(all(feature = "std", feature = "lab"))]
pub(crate) fn set_keep_scratch(on: bool) {
    let _ = on;
}

/// Default reconstruction chunk width in blocks (see `decode_stripe`).
pub(in crate::lossy) const RECON_CHUNK: usize = 32;

#[cfg(feature = "lab")]
pub(crate) static IDCT_FMA: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
static RECON_CHUNK_LAB: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Serialize test override writers while permitting ordinary parallel readers.
/// The guard restores the default even when an assertion unwinds.
#[cfg(all(all(test, feature = "encode"), feature = "lab", feature = "std"))]
pub(crate) fn scoped_recon_chunk_override() -> impl Drop {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct Restore {
        _guard: std::sync::MutexGuard<'static, ()>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            set_recon_chunk(0);
        }
    }
    let guard = LOCK.lock().unwrap();
    set_recon_chunk(0);
    Restore { _guard: guard }
}

/// LAB: overrides the reconstruction chunk width in blocks (0 = default;
/// `usize::MAX` = whole block rows, the unfused order).
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) fn set_recon_chunk(n: usize) {
    RECON_CHUNK_LAB.store(n, core::sync::atomic::Ordering::Relaxed);
}

pub(in crate::lossy) fn recon_chunk_blocks() -> usize {
    #[cfg(any(all(test, feature = "encode"), feature = "lab"))]
    {
        let n = RECON_CHUNK_LAB.load(core::sync::atomic::Ordering::Relaxed);
        if n != 0 {
            return n;
        }
    }
    RECON_CHUNK
}

/// Expands `width` packed RGB8 pixels in `dst[..width * 3]` backwards in place
/// into opaque RGBA8 pixels in `dst[..width * 4]`.
#[inline]
pub(in crate::lossy) fn expand_rgb8_to_rgba8_in_place(dst: &mut [u8], width: usize) {
    for i in (0..width).rev() {
        let r = dst[i * 3];
        let g = dst[i * 3 + 1];
        let b = dst[i * 3 + 2];
        dst[i * 4] = r;
        dst[i * 4 + 1] = g;
        dst[i * 4 + 2] = b;
        dst[i * 4 + 3] = 255;
    }
}

/// Color-converts `rows` (1..=8) rows of one plane chunk (`planes` with row
/// stride `ps` and column offset `xb`) into `out[r0..r0 + rows]` starting at
/// pixel column `x0`. On `wasm32 + simd128`, QYbr U8 hoists `ScaledParams`
/// division and SIMD constants once across all rows in the block row.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn color_chunk_block_rows(
    p: &Reconstruction<'_>,
    kind: InputKind,
    wide: bool,
    xyb16: Option<&(alloc::vec::Vec<f32>, f32)>,
    simd: bool,
    planes: &[f32],
    ps: usize,
    xb: usize,
    pw: usize,
    lin: &mut [f32],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    n: usize,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd
        && !crate::v1::force_scalar()
        && kind == InputKind::U8
        && !precision::custom_color(p.info)
        && let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon()
    {
        if p.color == LossyColor::QYbr {
            if p.rgba8 {
                qybr::block_rows_u8_wasm128::<true>(
                    t,
                    p.qybr,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
            } else {
                qybr::block_rows_u8_wasm128::<false>(
                    t,
                    p.qybr,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
            }
            return;
        }
        if xyb_power::supports(p.info, p.color) {
            if p.rgba8 {
                xyb_power::block_rows_u8_wasm128::<true>(
                    t,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
            } else {
                xyb_power::block_rows_u8_wasm128::<false>(
                    t,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if simd
        && !p.rgba8
        && !crate::v1::force_scalar()
        && kind == InputKind::U8
        && !precision::custom_color(p.info)
        && let Some(t) = <archmage::NeonToken as archmage::SimdToken>::summon()
    {
        if p.color == LossyColor::QYbr {
            qybr::block_rows_u8_neon(t, p.qybr, planes, ps, xb, p.inv_scale, out, r0, x0, rows, n);
            return;
        }
        if xyb_power::supports(p.info, p.color) {
            xyb_power::block_rows_u8_neon(t, planes, ps, xb, p.inv_scale, out, r0, x0, rows, n);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if simd
        && !p.rgba8
        && !crate::v1::force_scalar()
        && kind == InputKind::U8
        && !precision::custom_color(p.info)
    {
        #[cfg(feature = "avx512")]
        if !crate::v1::force_avx2()
            && let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
        {
            if p.color == LossyColor::QYbr {
                let sp = qybr::ScaledParams::new(p.qybr, 255.0);
                let done = color_v4x::qybr_block_rows_u8(
                    t,
                    sp,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
                if done == n {
                    return;
                }
                let rem = n - done;
                for y in 0..rows {
                    let row = &mut out[r0 + y][(x0 + done) * 3..][..rem * 3];
                    let pl = |c: usize| &planes[(c * 8 + y) * ps + xb + done..][..pw - xb - done];
                    qybr::row_u8(true, p.qybr, pl(0), pl(1), pl(2), p.inv_scale, row, rem);
                }
                return;
            }
            if xyb_power::supports(p.info, p.color) {
                let done = color_v4x::xyb_block_rows_u8(
                    t,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
                if done == n {
                    return;
                }
                let rem = n - done;
                for y in 0..rows {
                    let row = &mut out[r0 + y][(x0 + done) * 3..][..rem * 3];
                    let pl = |c: usize| &planes[(c * 8 + y) * ps + xb + done..][..pw - xb - done];
                    xyb_power::row_u8(true, pl(0), pl(1), pl(2), p.inv_scale, row, rem);
                }
                return;
            }
        }
        if let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
            if p.color == LossyColor::QYbr {
                qybr::block_rows_u8_v3(
                    t,
                    p.qybr,
                    planes,
                    ps,
                    xb,
                    p.inv_scale,
                    out,
                    r0,
                    x0,
                    rows,
                    n,
                );
                return;
            }
            if xyb_power::supports(p.info, p.color) {
                xyb_power::block_rows_u8_v3(t, planes, ps, xb, p.inv_scale, out, r0, x0, rows, n);
                return;
            }
        }
    }
    let bps = p.info.sample.bytes();
    let bpp = if p.rgba8 { 4 } else { 3 * bps };
    let rb = n * bpp;
    for y in 0..rows {
        let row = &mut out[r0 + y][x0 * bpp..][..rb];
        let pl = |c: usize| &planes[(c * 8 + y) * ps + xb..][..pw - xb];
        color_chunk_row(p, kind, wide, xyb16, simd, pl(0), pl(1), pl(2), lin, row, n);
    }
}

/// Color-converts `n` pixels of one plane row (`p0..p2`) into `row`
/// (RGB of the output sample type, or opaque RGBA8 when `p.rgba8` is set).
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn color_chunk_row(
    p: &Reconstruction<'_>,
    kind: InputKind,
    wide: bool,
    xyb16: Option<&(alloc::vec::Vec<f32>, f32)>,
    simd: bool,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    lin: &mut [f32],
    row: &mut [u8],
    n: usize,
) {
    if p.rgba8 {
        debug_assert!(kind == InputKind::U8 && !precision::custom_color(p.info));
        if p.color == LossyColor::QYbr {
            qybr::row_rgba8(simd, p.qybr, p0, p1, p2, p.inv_scale, row, n);
            return;
        }
        if xyb_power::supports(p.info, p.color) {
            xyb_power::row_rgba8(simd, p0, p1, p2, p.inv_scale, row, n);
            return;
        }
        let mut rgb_p = *p;
        rgb_p.rgba8 = false;
        color_chunk_row(
            &rgb_p,
            kind,
            wide,
            xyb16,
            simd,
            p0,
            p1,
            p2,
            lin,
            &mut row[..n * 3],
            n,
        );
        expand_rgb8_to_rgba8_in_place(row, n);
        return;
    }
    let pl = [p0, p1, p2];
    if kind == InputKind::U32 {
        precision::output_row(p.info, p.color, p.qybr, p.inv_scale, pl, xyb16, row, n);
        return;
    }
    let srgb_power = xyb_power::supports(p.info, p.color);
    let linear_int = p.color == LossyColor::Xyb
        && !srgb_power
        && p.info.cicp.transfer_characteristics == 8
        && p.info
            .parametric_cicp()
            .is_none_or(|p| p.custom_gamma().is_none());
    if precision::custom_color(p.info) {
        if simd {
            let ranges = color_index(p.info.channels)
                .map(|c| crate::mask_of(p.info.channel_bits(c).unwrap() as u32) as f32);
            let bps = p.info.sample.bytes();
            let full = crate::mask_of(p.info.sample.depth()) as f32;
            if p.color == LossyColor::QYbr {
                qybr::row_range(
                    true,
                    p.qybr,
                    p0,
                    p1,
                    p2,
                    p.inv_scale,
                    ranges,
                    full,
                    bps,
                    row,
                    n,
                );
            } else if srgb_power {
                xyb_power::row_range_srgb_power(true, p0, p1, p2, p.inv_scale, ranges, bps, row, n);
            } else if linear_int {
                xyb_power::row_range_linear(true, p0, p1, p2, p.inv_scale, ranges, bps, row, n);
            } else if let Some((table, lmax)) = xyb16 {
                let lin = &mut lin[..n * 3];
                simd::xyb_row_linear(p0, p1, p2, p.inv_scale, lin, n);
                simd::encode_range_row(lin, table, *lmax, row, ranges, bps);
            } else {
                unreachable!("V4 custom-precision XYB requires a known CICP transfer");
            }
        } else {
            precision::output_row(p.info, p.color, p.qybr, p.inv_scale, pl, xyb16, row, n);
        }
        return;
    }
    if p.color == LossyColor::QYbr {
        match kind {
            InputKind::U8 => qybr::row_u8(simd, p.qybr, p0, p1, p2, p.inv_scale, row, n),
            InputKind::U16 => qybr::row_u16(simd, p.qybr, p0, p1, p2, p.inv_scale, row, n),
            _ => unreachable!("V4 QYbr full-precision path only admits U8 and U16"),
        }
        return;
    }
    if srgb_power {
        match kind {
            InputKind::U8 => xyb_power::row_u8(simd, p0, p1, p2, p.inv_scale, row, n),
            InputKind::U16 => xyb_power::row_u16(simd, p0, p1, p2, p.inv_scale, row, n),
            _ => unreachable!("V4 XYB SrgbPower full-precision path only admits U8 and U16"),
        }
        return;
    }
    if linear_int && matches!(kind, InputKind::U8 | InputKind::U16) {
        let max_v = if wide { 65535.0 } else { 255.0 };
        let bps = if wide { 2 } else { 1 };
        xyb_power::row_range_linear(simd, p0, p1, p2, p.inv_scale, [max_v; 3], bps, row, n);
        return;
    }
    debug_assert!(matches!(kind, InputKind::F16 | InputKind::F32) || xyb16.is_some());
    // Linear-light output straight from the XYB inverse.
    let lin = &mut lin[..n * 3];
    if simd {
        simd::xyb_row_linear(p0, p1, p2, p.inv_scale, lin, n);
    } else {
        for x in 0..n {
            let v = [pl[0][x], pl[1][x], pl[2][x]];
            lin[x * 3..x * 3 + 3].copy_from_slice(&color::inverse_xyb_linear(p.inv_scale, v));
        }
    }
    if let Some((table, lmax)) = xyb16 {
        if wide {
            if simd {
                simd::encode16_row(lin, table, *lmax, row);
            } else {
                for (o, v) in row.as_chunks_mut::<2>().0.iter_mut().zip(lin.iter()) {
                    *o = transfer::encode16(table, *lmax, *v).to_ne_bytes();
                }
            }
        } else if simd {
            simd::encode_range_row(lin, table, *lmax, row, [255.0; 3], 1);
        } else {
            for (o, v) in row[..n * 3].iter_mut().zip(lin.iter()) {
                *o = transfer::encode_code(table, *lmax, *v, 255.0) as u8;
            }
        }
    } else if kind == InputKind::F32 {
        for (o, v) in row.as_chunks_mut::<4>().0.iter_mut().zip(lin.iter()) {
            *o = v.to_ne_bytes();
        }
    } else {
        for (o, v) in row.as_chunks_mut::<2>().0.iter_mut().zip(lin.iter()) {
            *o = color::f32_to_f16_rne(*v).to_ne_bytes();
        }
    }
}

/// Packs `rows` color rows (RGB of the sample type, tightly packed) and
/// optional alpha rows into the image's channel layout. Gray takes the
/// green sample (gray input decodes to R = G = B up to rounding).
pub(in crate::lossy) fn pack_rows(
    info: &ImageInfo,
    w: usize,
    rgb: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [&mut [u8]],
) {
    match info.sample.bytes() {
        1 => pack_rows_typed::<1>(info.channels, w, rgb, alpha, out),
        2 => pack_rows_typed::<2>(info.channels, w, rgb, alpha, out),
        4 => pack_rows_typed::<4>(info.channels, w, rgb, alpha, out),
        _ => unreachable!("unsupported sample size"),
    }
}

pub(in crate::lossy) fn pack_rows_typed<const BPS: usize>(
    channels: Channels,
    w: usize,
    rgb: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [&mut [u8]],
) {
    let nco = channels.count();
    let gray = matches!(channels, Channels::Gray | Channels::GrayAlpha);
    // Callers supply decoded alpha exactly when the image layout includes it.
    debug_assert_eq!(channels.has_alpha(), alpha.is_some());
    for (y, row) in out.iter_mut().enumerate() {
        let src = rgb[y * w * 3 * BPS..][..w * 3 * BPS]
            .as_chunks::<BPS>()
            .0
            .as_chunks::<3>()
            .0;
        let dst = row[..w * nco * BPS].as_chunks_mut::<BPS>().0;
        let arow = alpha.map(|a| a[y * w * BPS..][..w * BPS].as_chunks::<BPS>().0);
        // Samples stay byte arrays, preserving native endian and float payloads.
        // Fixed-size assignments expose the same vectorizable loops at all BPS.
        match (gray, arow) {
            (true, None) => {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = s[1];
                }
            }
            (true, Some(a)) => {
                for ((d, s), &a) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src).zip(a) {
                    *d = [s[1], a];
                }
            }
            (false, Some(a)) => {
                for ((d, s), &a) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src).zip(a) {
                    *d = [s[0], s[1], s[2], a];
                }
            }
            (false, None) => dst.as_chunks_mut::<3>().0.copy_from_slice(src),
        }
    }
}

/// Decode stage timers for imij-bench (`lab` + `std`); no-ops otherwise.
/// Stages: 0 DC image, 1 entropy, 2 IDCT, 3 color.
#[cfg(all(feature = "lab", feature = "std"))]
pub(crate) mod prof {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub(crate) static NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    /// Stage timing on (default); A/B timing turns it off.
    pub(crate) static ON: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(true);
    pub(crate) struct T(Option<std::time::Instant>);
    pub(crate) fn start() -> T {
        T(ON.load(Relaxed).then(std::time::Instant::now))
    }
    impl T {
        pub(crate) fn add(self, i: usize) {
            if let Some(t) = self.0 {
                NS[i].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
        }
    }
    pub(crate) fn take() -> [u64; 6] {
        core::array::from_fn(|i| NS[i].swap(0, Relaxed))
    }
    /// Encoder token counts: tokens, lockstep slots (16 x longest lane per
    /// stripe).
    pub(crate) static TOK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(crate) fn tokens(lens: &[u32]) {
        TOK[0].fetch_add(lens.iter().map(|&v| v as u64).sum(), Relaxed);
        TOK[1].fetch_add(
            *lens.iter().max().unwrap_or(&0) as u64 * lens.len() as u64,
            Relaxed,
        );
    }
    static SIDE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub(crate) fn side_stats(s: &[u64; 3]) {
        for (a, &v) in SIDE.iter().zip(s) {
            a.store(v, Relaxed);
        }
    }
    pub(crate) fn take_side_stats() -> [u64; 3] {
        core::array::from_fn(|i| SIDE[i].load(Relaxed))
    }
    // The entropy-table section `encode_lossy_frame` wrote to its file:
    // `(entropy mode byte, table payload bytes)`, `(u8::MAX, 0)` before any
    // encode on this thread (split-bound seed-table study, 2026-10-10).
    // Thread-local: a harness that encodes on worker threads reads it on the
    // thread that ran the encode.
    std::thread_local! {
        static AC_TABLES: core::cell::Cell<(u64, u64)> =
            const { core::cell::Cell::new((u8::MAX as u64, 0)) };
    }
    pub(crate) fn ac_tables(mode: u8, bytes: u64) {
        AC_TABLES.with(|c| c.set((mode as u64, bytes)));
    }
    pub(crate) fn take_ac_tables() -> [u64; 2] {
        AC_TABLES.with(|c| {
            let v = c.get();
            c.set((u8::MAX as u64, 0));
            [v.0, v.1]
        })
    }
    pub(crate) fn take_tokens() -> [u64; 2] {
        core::array::from_fn(|i| TOK[i].swap(0, Relaxed))
    }
}
#[cfg(not(all(feature = "lab", feature = "std")))]
pub(crate) mod prof {
    pub(crate) struct T;
    #[inline(always)]
    pub(crate) fn start() -> T {
        T
    }
    impl T {
        #[inline(always)]
        pub(crate) fn add(self, _: usize) {}
    }
}

/// Forces the AVX-512 entropy kernel's lookup style (`None`: automatic).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) fn force_gather(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    entropy_avx512::FORCE.store(v, core::sync::atomic::Ordering::Relaxed);
}

/// The entropy kernel chosen for this CPU (None without AVX-512): the
/// run-level kernel's lookup style.
#[cfg(all(target_arch = "x86_64", feature = "lab"))]
pub(crate) fn kernel_choice_str() -> Option<alloc::string::String> {
    use archmage::SimdToken;
    archmage::X64V4Token::summon()
        .map(|_| alloc::format!("run-level {:?}", kernel_choice::choice().rl))
}

/// Shared transfer lookup allocation, separate from per-worker row scratch.
pub(crate) fn decoder_transfer_table_bytes(info: &ImageInfo, color: LossyColor) -> u128 {
    let uses_table = color.uses_linear_light()
        && !xyb_power::supports(info, color)
        && matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::U32
        )
        && transfer::Transfer::from_info(info).is_some_and(|t| t.uses_table());
    if uses_table {
        (transfer::TABLE_N as u128 + 1) * core::mem::size_of::<f32>() as u128
    } else {
        0
    }
}

#[cfg(test)]
mod split_and_runs_tests {
    use super::*;
    use alloc::vec;

    fn split_reference(
        mag: &[u8],
        sgn: &[u8],
        nbc: usize,
        counts: &[u8],
        wid: &[u8],
        q: &mut [i32],
    ) -> (u64, u64) {
        let (mut om, mut os, mut wi) = (0u64, 0u64, 0usize);
        for (bc, qb) in q[..nbc * 64].as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let n = (counts[bc] as usize).min(coef::PK_GROUPS);
            for gi in 0..n {
                (om, os) = split_group(mag, sgn, gi, wid[wi + gi] as u32, qb, om, os);
            }
            wi += n;
        }
        (om, os)
    }

    #[test]
    fn split_unpack_matches_reference_across_widths_alignments_and_tiers() {
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // 1. Exhaustive width-1 patterns for both len=4 (gi<15) and len=3 (gi=15).
        let nblocks = 128;
        let nbc = nblocks * NCH;
        let mut counts = vec![0u8; nbc];
        let mut wid = Vec::new();
        let mut mag = vec![0u8; 32768];
        let mut sgn = vec![0u8; 8192];
        for b in &mut mag {
            *b = next() as u8;
        }
        for b in &mut sgn {
            *b = next() as u8;
        }

        // Cover every width 0..=22, every count 0..=17 (clamped to 16), and mixed streams.
        for bc in 0..nbc {
            let c = match bc % 20 {
                0 => 0,
                1 => 1,
                2 => 16,
                3 => 17,
                k => (k % 16) as u8 + 1,
            };
            counts[bc] = c;
            let n = (c as usize).min(coef::PK_GROUPS);
            for gi in 0..n {
                let w = match (bc, gi) {
                    (b, _) if b < 23 => b as u8,
                    (b, g) if b < 46 => ((b + g) % 23) as u8,
                    (b, 15) => (b % 13) as u8,
                    _ => match next() % 10 {
                        0 | 1 => 0,
                        2..=5 => 1,
                        6 | 7 => (2 + next() % 7) as u8,
                        8 => (9 + next() % 6) as u8,
                        _ => (15 + next() % 8) as u8,
                    },
                };
                wid.push(w);
            }
        }
        wid.resize(wid.len() + coef::PK_GROUPS, 0);

        let mut expected = vec![0i32; nbc * 64];
        let (exp_om, exp_os) = split_reference(&mag, &sgn, nbc, &counts, &wid, &mut expected);
        // Exact bit-length buffers verify boundary handling too.
        let mag_exact = &mag[..(exp_om as usize).div_ceil(8)];
        let sgn_exact = &sgn[..(exp_os as usize).div_ceil(8)];

        // Scalar fast path (w == 0 / w == 1 + split_group).
        let mut q_scalar = vec![0i32; nbc * 64];
        split_unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &wid,
            &mut q_scalar,
            false,
        )
        .unwrap();
        assert_eq!(q_scalar, expected, "scalar split_unpack mismatch");

        // Active SIMD dispatch.
        let mut q_simd = vec![0i32; nbc * 64];
        split_unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &wid,
            &mut q_simd,
            true,
        )
        .unwrap();
        assert_eq!(q_simd, expected, "SIMD split_unpack mismatch");

        // Chunked range unpack (as used by recon_stripe_split_fused) must advance `wi` identically.
        let mut q_chunked = vec![0i32; nbc * 64];
        let (mut c_om, mut c_os, mut c_wi) = (0u64, 0u64, 0usize);
        for chunk_start in (0..nbc).step_by(9) {
            let chunk_n = (nbc - chunk_start).min(9);
            let wi_used;
            (c_om, c_os, wi_used) = split_unpack_range(
                mag_exact,
                sgn_exact,
                chunk_n,
                &counts[chunk_start..chunk_start + chunk_n],
                &wid[c_wi..],
                &mut q_chunked[chunk_start * 64..(chunk_start + chunk_n) * 64],
                true,
                c_om,
                c_os,
            );
            c_wi += wi_used;
        }
        assert_eq!((c_om, c_os), (exp_om, exp_os), "chunked bit offsets");
        assert_eq!(c_wi + coef::PK_GROUPS, wid.len(), "chunked wi total");
        assert_eq!(q_chunked, expected, "chunked split_unpack_range mismatch");

        // Verify DC slot qb[0] is never overwritten even on gi == 15.
        for bc in 0..nbc {
            assert_eq!(q_scalar[bc * 64], 0);
            assert_eq!(q_simd[bc * 64], 0);
        }

        // Direct tier verification.
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
            let mut q_v3 = vec![0i32; nbc * 64];
            let (om, os) =
                split_avx2::unpack(t, mag_exact, sgn_exact, nbc, &counts, &wid, &mut q_v3);
            assert_eq!((om, os), (exp_om, exp_os), "avx2 bit offsets");
            assert_eq!(q_v3, expected, "avx2 split_unpack mismatch");
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon() {
            let mut q_v4x = vec![0i32; nbc * 64];
            let (om, os) =
                split_avx512::unpack(t, mag_exact, sgn_exact, nbc, &counts, &wid, &mut q_v4x);
            assert_eq!((om, os), (exp_om, exp_os), "avx512 bit offsets");
            assert_eq!(q_v4x, expected, "avx512 split_unpack mismatch");
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = <archmage::NeonToken as archmage::SimdToken>::summon() {
            let mut q_neon = vec![0i32; nbc * 64];
            let (om, os) =
                split_neon::unpack(t, mag_exact, sgn_exact, nbc, &counts, &wid, &mut q_neon);
            assert_eq!((om, os), (exp_om, exp_os), "neon bit offsets");
            assert_eq!(q_neon, expected, "neon split_unpack mismatch");
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon() {
            let mut q_wasm = vec![0i32; nbc * 64];
            let (om, os) =
                split_wasm::unpack(t, mag_exact, sgn_exact, nbc, &counts, &wid, &mut q_wasm);
            assert_eq!((om, os), (exp_om, exp_os), "wasm128 bit offsets");
            assert_eq!(q_wasm, expected, "wasm128 split_unpack mismatch");
        }

        // Overrun checks: truncating either stream by 1 byte must error.
        if !mag_exact.is_empty() {
            let mut q_err = vec![0i32; nbc * 64];
            assert!(
                split_unpack(
                    &mag_exact[..mag_exact.len() - 1],
                    sgn_exact,
                    nblocks,
                    &counts,
                    &wid,
                    &mut q_err,
                    true,
                )
                .is_err()
            );
        }
        if !sgn_exact.is_empty() {
            let mut q_err = vec![0i32; nbc * 64];
            assert!(
                split_unpack(
                    mag_exact,
                    &sgn_exact[..sgn_exact.len() - 1],
                    nblocks,
                    &counts,
                    &wid,
                    &mut q_err,
                    true,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn coded_runs_iterator_matches_reference_cases() {
        assert_eq!(coded_runs(&[], 0, 4).collect::<Vec<_>>(), vec![]);
        assert_eq!(
            coded_runs(&[], 10, 4).collect::<Vec<_>>(),
            vec![(0, 4), (4, 8), (8, 10)]
        );
        assert_eq!(
            coded_runs(&[1, 1, 1], 3, 4).collect::<Vec<_>>(),
            vec![(0, 0)]
        );
        assert_eq!(
            coded_runs(&[1, 0, 0, 1, 0], 5, 4).collect::<Vec<_>>(),
            vec![(0, 0), (1, 3), (4, 5)]
        );
        assert_eq!(
            coded_runs(&[0, 0, 1, 0], 4, 4).collect::<Vec<_>>(),
            vec![(0, 2), (3, 4)]
        );
        assert_eq!(
            coded_runs(&[0; 5], 5, 2).collect::<Vec<_>>(),
            vec![(0, 2), (2, 4), (4, 5)]
        );
    }
}
