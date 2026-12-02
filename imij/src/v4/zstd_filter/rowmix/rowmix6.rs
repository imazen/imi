use super::*;

pub(in crate::v4::zstd_filter) fn build_three_planes_rowmix6(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    width: usize,
    height: usize,
) -> Candidate {
    let modes_len = row_modes4_bytes(height);
    let n = width * height;
    let mut body = vec![0u8; modes_len + n * 3];
    let (modes, payload) = body.split_at_mut(modes_len);
    let mut bufs0 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut bufs1 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];
    let mut bufs2 = [
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
        vec![0u8; width],
    ];

    for y in 0..height {
        let cur = y * width;
        let r0 = &p0[cur..cur + width];
        let r1 = &p1[cur..cur + width];
        let r2 = &p2[cur..cur + width];
        bufs0[0].copy_from_slice(r0);
        bufs1[0].copy_from_slice(r1);
        bufs2[0].copy_from_slice(r2);
        filter_row_plane(ROW_SUB, r0, None, &mut bufs0[1]);
        filter_row_plane(ROW_SUB, r1, None, &mut bufs1[1]);
        filter_row_plane(ROW_SUB, r2, None, &mut bufs2[1]);
        let max_m = if y == 0 { 2 } else { 7 };
        if y > 0 {
            let prev = cur - width;
            let pr0 = &p0[prev..prev + width];
            let pr1 = &p1[prev..prev + width];
            let pr2 = &p2[prev..prev + width];
            for m in 2..7u8 {
                filter_row_plane(m, r0, Some(pr0), &mut bufs0[m as usize]);
                filter_row_plane(m, r1, Some(pr1), &mut bufs1[m as usize]);
                filter_row_plane(m, r2, Some(pr2), &mut bufs2[m as usize]);
            }
        }
        let mut best_m = 0usize;
        let mut best_cost = u64::MAX;
        for m in 0..max_m {
            let c = residual_cost(&bufs0[m]) + residual_cost(&bufs1[m]) + residual_cost(&bufs2[m]);
            if c < best_cost {
                best_cost = c;
                best_m = m;
            }
        }
        set_row_mode4(modes, y, best_m as u8);
        payload[cur..cur + width].copy_from_slice(&bufs0[best_m]);
        payload[n + cur..n + cur + width].copy_from_slice(&bufs1[best_m]);
        payload[2 * n + cur..2 * n + cur + width].copy_from_slice(&bufs2[best_m]);
    }
    Candidate {
        header: vec![FILTER_MODE, KIND_SG_ROWMIX6_PLANES],
        body,
    }
}

pub(in crate::v4::zstd_filter) fn build_packed_rgb_rowmix6(
    pixels: &[u32],
    width: usize,
    height: usize,
    sg: bool,
) -> Candidate {
    let row_bytes = width * 3;
    let mut packed = vec![0u8; height * row_bytes];
    for (p, dst) in pixels.iter().zip(packed.as_chunks_mut::<3>().0) {
        let [r, g, b, _] = p.to_le_bytes();
        *dst = if sg {
            [r.wrapping_sub(g), g, b.wrapping_sub(g)]
        } else {
            [r, g, b]
        };
    }
    let modes_len = row_modes4_bytes(height);
    let mut body = vec![0u8; modes_len + height * row_bytes];
    let (modes, out) = body.split_at_mut(modes_len);
    let mut bufs = [
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
        vec![0u8; row_bytes],
    ];
    for y in 0..height {
        let off = y * row_bytes;
        let cur = &packed[off..off + row_bytes];
        bufs[0].copy_from_slice(cur);
        for i in 0..row_bytes {
            let left = if i >= 3 { cur[i - 3] } else { 0 };
            bufs[1][i] = cur[i].wrapping_sub(left);
        }
        let max_m = if y == 0 { 2 } else { 7 };
        if y > 0 {
            let prev = &packed[off - row_bytes..off];
            for i in 0..row_bytes {
                let u = cur[i].wrapping_sub(prev[i]);
                bufs[2][i] = u;
                let left = if i >= 3 { cur[i - 3] } else { 0 };
                let up_left = if i >= 3 { prev[i - 3] } else { 0 };
                let left_u = if i >= 3 { bufs[2][i - 3] } else { 0 };
                bufs[3][i] = u.wrapping_sub(left_u);
                bufs[4][i] = cur[i].wrapping_sub(paeth_u8(left, prev[i], up_left));
                bufs[5][i] = cur[i].wrapping_sub(med_u8(left, prev[i], up_left));
                bufs[6][i] = cur[i].wrapping_sub(avg_u8(left, prev[i]));
            }
        }
        let mut best_m = 0usize;
        let mut best_cost = u64::MAX;
        for (m, buf) in bufs[..max_m].iter().enumerate() {
            let c = residual_cost(buf);
            if c < best_cost {
                best_cost = c;
                best_m = m;
            }
        }
        set_row_mode4(modes, y, best_m as u8);
        out[off..off + row_bytes].copy_from_slice(&bufs[best_m]);
    }
    Candidate {
        header: vec![FILTER_MODE, KIND_PACKED_ROWMIX6, u8::from(sg)],
        body,
    }
}
