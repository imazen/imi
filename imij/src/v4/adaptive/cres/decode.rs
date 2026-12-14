use super::*;
use crate::rans::core_scalar::{all_run_skip_scalar, decode_sym_scalar};
use crate::rans::renorm_one;

#[allow(clippy::too_many_arguments)]
fn decode_row_scalar<const LOG_M: u32, const IS_U16: bool>(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut OutRow<'_>,
) {
    let dec = md.dec.as_slice();
    let tbl_mask = dec.len() - 1;
    let has_cross = cross.is_some();
    let shift = md.ctx_shift;
    let mut sym_l = [0u32; NL];
    let mut extra = [0u32; NL];
    let mut act = [false; NL];
    let mut prev_w = [0u32; NL];
    let mut x = 0usize;
    while x < lw {
        // Fast all-run skip when every active lane is inside a zero run.
        let min_run = all_run_skip_scalar(widths, &mut st.run, x, lw);
        if min_run > 0 {
            for step in &mut out.ctx8[x..x + min_run] {
                *step = [0u8; NL];
            }
            if IS_U16 {
                for step in &mut out.raw16[x..x + min_run] {
                    *step = [0u16; NL];
                }
            }
            prev_w = [0u32; NL];
            x += min_run;
            continue;
        }

        let x_prev = x.saturating_sub(1);
        let x_next = (x + 1).min(lw - 1);
        let mut any_extra = false;
        for l in 0..NL {
            act[l] = false;
            if x as u32 >= widths[l] {
                out.ctx8[x][l] = 0;
                if IS_U16 {
                    out.raw16[x][l] = 0;
                }
                prev_w[l] = 0;
                continue;
            }
            if st.run[l] > 0 {
                st.run[l] -= 1;
                out.ctx8[x][l] = 0;
                if IS_U16 {
                    out.raw16[x][l] = 0;
                }
                prev_w[l] = 0;
                continue;
            }
            act[l] = true;
            let uw = if x > 0 { prev_w[l] } else { 0 };
            let un = if row > 0 { u32::from(prev[x][l]) } else { 0 };
            let unw = if row > 0 {
                if x > 0 {
                    u32::from(prev[x_prev][l])
                } else {
                    un
                }
            } else {
                0
            };
            let une = if row > 0 {
                if (x + 1) < widths[l] as usize {
                    u32::from(prev[x_next][l])
                } else {
                    un
                }
            } else {
                0
            };
            let u_cr = cross.map_or(0, |c| u32::from(c[x][l]));
            let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, x, row);
            let ctx = md.ctx_map[raw] as usize;
            let e = decode_sym_scalar::<LOG_M>(dec, tbl_mask, ctx, &mut st.x[l], &mut st.wp, words);
            sym_l[l] = (e >> 20) & 255;
            extra[l] = 0;
            if (e >> 28) != 0 {
                any_extra = true;
            }
        }
        if any_extra {
            for l in 0..NL {
                if !act[l] {
                    continue;
                }
                let nb = md.tok[sym_l[l] as usize].1;
                if nb > 0 {
                    extra[l] = st.x[l] & crate::mask_of(nb);
                    st.x[l] >>= nb;
                    renorm_one(&mut st.x[l], &mut st.wp, words);
                }
            }
        }
        for l in 0..NL {
            if !act[l] {
                continue;
            }
            let (base, _, is_run) = md.tok[sym_l[l] as usize];
            let u = base.wrapping_add(extra[l]);
            if is_run {
                st.run[l] = u;
                out.ctx8[x][l] = 0;
                if IS_U16 {
                    out.raw16[x][l] = 0;
                }
                prev_w[l] = 0;
            } else if IS_U16 {
                out.raw16[x][l] = u as u16;
                let q = res_ctx8(u, shift);
                out.ctx8[x][l] = q;
                prev_w[l] = u32::from(q);
            } else {
                out.ctx8[x][l] = u as u8;
                prev_w[l] = u;
            }
        }
        x += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_dispatch(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut OutRow<'_>,
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V4xToken::summon() {
            avx512::decode_row_avx512_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86::decode_row_avx2_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon_rans::decode_row_neon_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            wasm_rans::decode_row_wasm_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    match (&md.dec, md.depth > 8) {
        (DecTableV2::M8(_), false) => {
            decode_row_scalar::<8, false>(md, words, st, widths, lw, row, prev, cross, out)
        }
        (DecTableV2::M9(_), false) => {
            decode_row_scalar::<9, false>(md, words, st, widths, lw, row, prev, cross, out)
        }
        (DecTableV2::M9(_), true) => {
            decode_row_scalar::<9, true>(md, words, st, widths, lw, row, prev, cross, out)
        }
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row2_dispatch(
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut OutRow<'_>; 2],
) {
    if md[0].dec.is_m8() == md[1].dec.is_m8() && md[0].depth == md[1].depth {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        {
            use archmage::SimdToken;
            if let Some(t) = archmage::X64V4xToken::summon() {
                avx512::decode_row2_avx512_dispatch(
                    t, md, words, st, widths, lw, row, prev, cross, out,
                );
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            use archmage::SimdToken;
            if let Some(t) = archmage::X64V3Token::summon() {
                x86::decode_row2_avx2_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use archmage::SimdToken;
            if let Some(t) = archmage::NeonToken::summon() {
                neon_rans::decode_row2_neon_dispatch(
                    t, md, words, st, widths, lw, row, prev, cross, out,
                );
                return;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use archmage::SimdToken;
            if let Some(t) = archmage::Wasm128Token::summon() {
                wasm_rans::decode_row2_wasm_dispatch(
                    t, md, words, st, widths, lw, row, prev, cross, out,
                );
                return;
            }
        }
    }
    let [sa, sb] = st;
    let [oa, ob] = out;
    decode_row_dispatch(md[0], words[0], sa, widths, lw, row, prev[0], cross, oa);
    decode_row_dispatch(md[1], words[1], sb, widths, lw, row, prev[1], cross, ob);
}

#[inline(always)]
fn unorder_u16(v: u16, is_f16: bool) -> u16 {
    if is_f16 {
        crate::mapping::f16_order(v)
    } else {
        v
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const NO_LUTS16: [alloc::vec::Vec<u16>; 4] = [
    alloc::vec::Vec::new(),
    alloc::vec::Vec::new(),
    alloc::vec::Vec::new(),
    alloc::vec::Vec::new(),
];

#[allow(clippy::too_many_arguments)]
fn write_row_u16(
    channels: Channels,
    is_f16: bool,
    planes: [&[[u16; NL]]; 4],
    undecor: &mut [alloc::vec::Vec<[u16; NL]>; 2],
    decor: u8,
    widths: &[u32; NL],
    active: usize,
    lw: usize,
    dst: &mut [u8],
) {
    // Fast path on x86_64 AVX-512: fused SubGreen + F16 unorder + 8-ZMM 16x16
    // transpose with zero temporary buffer traffic for Gray16 and RGB16/RGBF16.
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if matches!(channels, Channels::Gray | Channels::Rgb) {
        use archmage::SimdToken;
        if let Some(t4) = archmage::X64V4Token::summon() {
            if channels == Channels::Gray {
                let c_g: &[u16] = bytemuck::cast_slice(&planes[0][..lw]);
                if is_f16 {
                    crate::recon::out_v4x::write_row16_gray_mode::<true>(t4, c_g, widths, lw, dst);
                } else {
                    crate::recon::out_v4x::write_row16_gray_mode::<false>(t4, c_g, widths, lw, dst);
                }
                return;
            }
            let c_r: &[u16] = bytemuck::cast_slice(&planes[1][..lw]);
            let c_g: &[u16] = bytemuck::cast_slice(&planes[0][..lw]);
            let c_b: &[u16] = bytemuck::cast_slice(&planes[2][..lw]);
            match (decor == 1, is_f16) {
                (false, false) => crate::recon::out_v4x::write_row16_rgb_mode::<false, false>(
                    t4, c_r, c_g, c_b, widths, lw, dst,
                ),
                (true, false) => crate::recon::out_v4x::write_row16_rgb_mode::<true, false>(
                    t4, c_r, c_g, c_b, widths, lw, dst,
                ),
                (false, true) => crate::recon::out_v4x::write_row16_rgb_mode::<false, true>(
                    t4, c_r, c_g, c_b, widths, lw, dst,
                ),
                (true, true) => crate::recon::out_v4x::write_row16_rgb_mode::<true, true>(
                    t4, c_r, c_g, c_b, widths, lw, dst,
                ),
            }
            return;
        }
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        use crate::recon::{Ord16, OutKind};
        use archmage::SimdToken;

        #[cfg(target_arch = "x86_64")]
        let tok = archmage::X64V3Token::summon();
        #[cfg(target_arch = "aarch64")]
        let tok = archmage::NeonToken::summon();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let tok = archmage::Wasm128Token::summon();

        if let Some(t) = tok {
            let ord = if is_f16 { Ord16::Float } else { Ord16::Plain };
            let (cur_arr, nch): ([&[u16]; 4], usize) = match channels {
                Channels::Gray => ([bytemuck::cast_slice(&planes[0][..lw]), &[], &[], &[]], 1),
                Channels::Rgb | Channels::Rgba => {
                    let (r_src, b_src): (&[[u16; NL]], &[[u16; NL]]) = if decor == 1 {
                        let [ur, ub] = undecor;
                        for ((dr, &r), &g) in ur[..lw]
                            .iter_mut()
                            .zip(&planes[1][..lw])
                            .zip(&planes[0][..lw])
                        {
                            for l in 0..NL {
                                dr[l] = r[l].wrapping_add(g[l]);
                            }
                        }
                        for ((db, &b), &g) in ub[..lw]
                            .iter_mut()
                            .zip(&planes[2][..lw])
                            .zip(&planes[0][..lw])
                        {
                            for l in 0..NL {
                                db[l] = b[l].wrapping_add(g[l]);
                            }
                        }
                        (&ur[..lw], &ub[..lw])
                    } else {
                        (&planes[1][..lw], &planes[2][..lw])
                    };
                    let nch = if channels == Channels::Rgba { 4 } else { 3 };
                    (
                        [
                            bytemuck::cast_slice(r_src),
                            bytemuck::cast_slice(&planes[0][..lw]),
                            bytemuck::cast_slice(b_src),
                            if nch == 4 {
                                bytemuck::cast_slice(&planes[3][..lw])
                            } else {
                                &[]
                            },
                        ],
                        nch,
                    )
                }
                _ => unreachable!(),
            };
            const SLOTS: [Option<usize>; 4] = [Some(0), Some(1), Some(2), Some(3)];
            const KINDS: [OutKind; 4] = [OutKind::Ident; 4];
            #[cfg(target_arch = "x86_64")]
            crate::recon::out_avx2::write_row16::<false>(
                t,
                &cur_arr[..nch],
                &SLOTS[..nch],
                &KINDS[..nch],
                &NO_LUTS16[..nch],
                ord,
                widths,
                lw,
                dst,
            );
            #[cfg(target_arch = "aarch64")]
            crate::recon::out_neon::write_row16(
                t,
                &cur_arr[..nch],
                &SLOTS[..nch],
                &KINDS[..nch],
                &NO_LUTS16[..nch],
                ord,
                widths,
                lw,
                dst,
            );
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            crate::recon::out_wasm128::write_row16(
                t,
                &cur_arr[..nch],
                &SLOTS[..nch],
                &KINDS[..nch],
                &NO_LUTS16[..nch],
                ord,
                widths,
                lw,
                dst,
            );
            return;
        }
    }
    let _ = undecor;
    match channels {
        Channels::Gray => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                for lx in 0..w_l {
                    let v = unorder_u16(planes[0][lx][l], is_f16);
                    let p = (x0 + lx) * 2;
                    dst[p..p + 2].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
        Channels::Rgb => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                for lx in 0..w_l {
                    let g = planes[0][lx][l];
                    let (r, b) = if decor == 1 {
                        (
                            planes[1][lx][l].wrapping_add(g),
                            planes[2][lx][l].wrapping_add(g),
                        )
                    } else {
                        (planes[1][lx][l], planes[2][lx][l])
                    };
                    let p = (x0 + lx) * 6;
                    dst[p..p + 2].copy_from_slice(&unorder_u16(r, is_f16).to_ne_bytes());
                    dst[p + 2..p + 4].copy_from_slice(&unorder_u16(g, is_f16).to_ne_bytes());
                    dst[p + 4..p + 6].copy_from_slice(&unorder_u16(b, is_f16).to_ne_bytes());
                }
            }
        }
        Channels::Rgba => {
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                for lx in 0..w_l {
                    let g = planes[0][lx][l];
                    let (r, b) = if decor == 1 {
                        (
                            planes[1][lx][l].wrapping_add(g),
                            planes[2][lx][l].wrapping_add(g),
                        )
                    } else {
                        (planes[1][lx][l], planes[2][lx][l])
                    };
                    let a = planes[3][lx][l];
                    let p = (x0 + lx) * 8;
                    dst[p..p + 2].copy_from_slice(&unorder_u16(r, is_f16).to_ne_bytes());
                    dst[p + 2..p + 4].copy_from_slice(&unorder_u16(g, is_f16).to_ne_bytes());
                    dst[p + 4..p + 6].copy_from_slice(&unorder_u16(b, is_f16).to_ne_bytes());
                    dst[p + 6..p + 8].copy_from_slice(&unorder_u16(a, is_f16).to_ne_bytes());
                }
            }
        }
        _ => unreachable!(),
    }
}

// =============================================================================
// Full Group Decoder (Section 2.6 layout after `model_select`)
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group_after_select(
    r: &mut ByteReader<'_>,
    info: &ImageInfo,
    layout: &Layout,
    adaptive_color_allowed: bool,
    slot_models: &[&DecModelV2],
    (width, rows): (usize, usize),
    output: &mut [u8],
    stride: usize,
    scratch: &mut CresScratch,
    check_row: &dyn Fn() -> Result<(), Error>,
) -> Result<(), Error> {
    let channels = info.channels;
    let out_ch = channels.count();
    let ns = slot_models.len();
    let is_u16 = matches!(info.sample, SampleType::U16 | SampleType::F16);
    let is_f16 = info.sample == SampleType::F16;
    let bps = if is_u16 { 2usize } else { 1usize };
    let max_const = if is_u16 { 65535u32 } else { 255u32 };
    let const_alpha: Option<u16> = if channels == Channels::Rgba
        && ns == 3
        && layout.maps.len() == 4
        && layout.maps[3].mode == crate::mapping::MapMode::Const
        && layout.maps[3].value <= max_const
    {
        Some(layout.maps[3].value as u16)
    } else {
        None
    };
    let valid_shape = match channels {
        Channels::Gray => ns == 1,
        Channels::Rgb => ns == 3,
        Channels::Rgba => ns == 4 || const_alpha.is_some(),
        _ => false,
    };
    if !valid_shape || width == 0 || rows == 0 {
        return Err(BAD_ADAPTIVE);
    }
    let row_bytes = width
        .checked_mul(out_ch)
        .and_then(|n| n.checked_mul(bps))
        .ok_or(Error::TooLarge)?;
    let extent = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(Error::TooLarge)?;
    if stride < row_bytes || output.len() < extent {
        return Err(Error::InvalidInput("V4 adaptive output extent/stride"));
    }
    let (lw, widths, active) = lane_widths(width);

    // 2. decor & 3. optional adapt_weights
    let decor = r.u8()?;
    let adapt = match decor {
        0 => None,
        1 if ns >= 3 => None,
        DECOR_ADAPT_PIX if ns >= 3 && !is_u16 => {
            if !adaptive_color_allowed {
                return Err(Error::Corrupt(
                    "adaptive color stripe without the feature adaptive_color",
                ));
            }
            Some(AdaptWeights::read_from(r, active)?)
        }
        _ => return Err(Error::Corrupt("bad decorrelation mode")),
    };

    if is_u16 {
        scratch.prepare_u16(out_ch, lw, rows)?;
        if let Some(a) = const_alpha {
            scratch.pix_cur16[3][..lw].fill([a; NL]);
        }
    } else {
        scratch.prepare(out_ch, lw, rows)?;
        if let Some(a) = const_alpha {
            scratch.pix_cur[3][..lw].fill([a as u8; NL]);
        }
    }
    let pred_bytes = rows.saturating_sub(1).div_ceil(2);

    // 4. Per-slot (4a. predictors + 4c. rANS stream) per Section 2.6
    let mut states: [LaneState; 4] = core::array::from_fn(|_| LaneState::new());
    let mut word_slices: [&[u8]; 4] = [&[]; 4];
    let mut n_words = [0usize; 4];
    for s in 0..ns {
        scratch.preds[s][0] = P_W;
        if pred_bytes > 0 {
            let pb = r.bytes(pred_bytes)?;
            if (rows - 1) & 1 != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
                return Err(Error::Corrupt("nonzero unused predictor nibble"));
            }
            for dy in 1..rows {
                let idx = dy - 1;
                let nib = if idx & 1 == 0 {
                    pb[idx >> 1] & 0x0f
                } else {
                    pb[idx >> 1] >> 4
                };
                if !PredSet::Mod10.admits(nib, false) {
                    return Err(Error::Corrupt("bad predictor"));
                }
                scratch.preds[s][dy] = nib;
            }
        }
        let init_raw = r.bytes(active * 4)?;
        for l in 0..active {
            let v = u32::from_le_bytes(init_raw[l * 4..l * 4 + 4].try_into().unwrap());
            if v < RANS_L {
                return Err(Error::Corrupt("bad initial state"));
            }
            states[s].x[l] = v;
        }
        let nw = r.var_usize()?;
        let wb = r.bytes(
            nw.checked_mul(2)
                .ok_or(Error::Corrupt("V4 adaptive word count overflow"))?,
        )?;
        word_slices[s] = wb;
        n_words[s] = nw;
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("V4 adaptive group trailing bytes"));
    }

    let words: [Words<'_>; 4] = [
        Words::from_body(word_slices[0])?,
        Words::from_body(word_slices[1])?,
        Words::from_body(word_slices[2])?,
        Words::from_body(word_slices[3])?,
    ];

    // Homogeneous log_m across all slots in this group (true for all normal files)
    // enables overlapped 3-way / 4-way SIMD gather pipelines without runtime checks
    // inside row kernels. Heterogeneous L8+L9 mixes fall back cleanly per slot.
    #[cfg(any(
        all(target_arch = "x86_64", feature = "avx512"),
        target_arch = "aarch64"
    ))]
    let same_log_m = slot_models[1..ns]
        .iter()
        .all(|m| m.dec.is_m8() == slot_models[0].dec.is_m8());

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let avx512_tok = if same_log_m && ns >= 3 {
        use archmage::SimdToken;
        archmage::X64V4xToken::summon()
    } else {
        None
    };
    #[cfg(target_arch = "aarch64")]
    let neon_row3_tok = if same_log_m && ns == 3 {
        use archmage::SimdToken;
        archmage::NeonToken::summon()
    } else {
        None
    };
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let use_row3 = avx512_tok.is_some();
    #[cfg(target_arch = "aarch64")]
    let use_row3 = neon_row3_tok.is_some();
    #[cfg(not(any(
        all(target_arch = "x86_64", feature = "avx512"),
        target_arch = "aarch64"
    )))]
    let use_row3 = false;

    if use_row3 {
        let mut o0 = if is_u16 {
            OutRow::u16(&mut scratch.res_cur[0], &mut scratch.res_cur16[0])
        } else {
            OutRow::u8(&mut scratch.res_cur[0])
        };
        decode_row_dispatch(
            slot_models[0],
            &words[0],
            &mut states[0],
            &widths,
            lw,
            0,
            &scratch.res_prev[0],
            None,
            &mut o0,
        );
    }

    for dy in 0..rows {
        check_row()?;
        if ns == 1 {
            let mut o0 = if is_u16 {
                OutRow::u16(&mut scratch.res_cur[0], &mut scratch.res_cur16[0])
            } else {
                OutRow::u8(&mut scratch.res_cur[0])
            };
            decode_row_dispatch(
                slot_models[0],
                &words[0],
                &mut states[0],
                &widths,
                lw,
                dy,
                &scratch.res_prev[0],
                None,
                &mut o0,
            );
            if is_u16 {
                crate::predict::unpredict_row_u16::<true>(
                    scratch.preds[0][dy],
                    lw,
                    dy,
                    &widths,
                    &scratch.res_cur16[0],
                    &scratch.pix_prev16[0],
                    &mut scratch.pix_cur16[0],
                );
            } else {
                crate::predict::unpredict_row_u8::<true>(
                    scratch.preds[0][dy],
                    lw,
                    dy,
                    &widths,
                    &scratch.res_cur[0],
                    &scratch.pix_prev[0],
                    &mut scratch.pix_cur[0],
                );
            }
        } else if ns == 3 {
            // Slot 0 (G) first so slots 1 & 2 can use it as cross-channel context.
            if !use_row3 {
                let mut o0 = if is_u16 {
                    OutRow::u16(&mut scratch.res_cur[0], &mut scratch.res_cur16[0])
                } else {
                    OutRow::u8(&mut scratch.res_cur[0])
                };
                decode_row_dispatch(
                    slot_models[0],
                    &words[0],
                    &mut states[0],
                    &widths,
                    lw,
                    dy,
                    &scratch.res_prev[0],
                    None,
                    &mut o0,
                );
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            let decoded_row3 = if let Some(t512) = avx512_tok
                && dy + 1 < rows
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, r16_1, r16_2, _] = &mut scratch.res_cur16;
                let [st0, st1, st2, _] = &mut states;
                let (mut o1, mut o2, mut o0n) = if is_u16 {
                    (
                        OutRow::u16(rc1, r16_1),
                        OutRow::u16(rc2, r16_2),
                        OutRow::u16(&mut scratch.res_next0, &mut scratch.res_next0_16),
                    )
                } else {
                    (
                        OutRow::u8(rc1),
                        OutRow::u8(rc2),
                        OutRow::u8(&mut scratch.res_next0),
                    )
                };
                avx512::decode_row3_avx512_dispatch(
                    t512,
                    [slot_models[1], slot_models[2], slot_models[0]],
                    [&words[1], &words[2], &words[0]],
                    [st1, st2, st0],
                    &widths,
                    lw,
                    [dy, dy, dy + 1],
                    [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                    [Some(rc0), Some(rc0), None],
                    [&mut o1, &mut o2, &mut o0n],
                );
                true
            } else {
                false
            };
            #[cfg(target_arch = "aarch64")]
            let decoded_row3 = if let Some(tneon) = neon_row3_tok
                && dy + 1 < rows
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, r16_1, r16_2, _] = &mut scratch.res_cur16;
                let [st0, st1, st2, _] = &mut states;
                let (mut o1, mut o2, mut o0n) = if is_u16 {
                    (
                        OutRow::u16(rc1, r16_1),
                        OutRow::u16(rc2, r16_2),
                        OutRow::u16(&mut scratch.res_next0, &mut scratch.res_next0_16),
                    )
                } else {
                    (
                        OutRow::u8(rc1),
                        OutRow::u8(rc2),
                        OutRow::u8(&mut scratch.res_next0),
                    )
                };
                neon_rans::decode_row3_neon_dispatch(
                    tneon,
                    [slot_models[1], slot_models[2], slot_models[0]],
                    [&words[1], &words[2], &words[0]],
                    [st1, st2, st0],
                    &widths,
                    lw,
                    [dy, dy, dy + 1],
                    [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                    [Some(rc0), Some(rc0), None],
                    [&mut o1, &mut o2, &mut o0n],
                );
                true
            } else {
                false
            };
            #[cfg(not(any(
                all(target_arch = "x86_64", feature = "avx512"),
                target_arch = "aarch64"
            )))]
            let decoded_row3 = false;
            if !decoded_row3 {
                // Lockstep 2-slot decode for R' (slot 1) and B' (slot 2) sharing cross = slot 0!
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, r16_1, r16_2, _] = &mut scratch.res_cur16;
                let [_, st1, st2, _] = &mut states;
                let (mut o1, mut o2) = if is_u16 {
                    (OutRow::u16(rc1, r16_1), OutRow::u16(rc2, r16_2))
                } else {
                    (OutRow::u8(rc1), OutRow::u8(rc2))
                };
                decode_row2_dispatch(
                    [slot_models[1], slot_models[2]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [&mut o1, &mut o2],
                );
            }
            if is_u16 {
                let [pc0, pc1, pc2, _] = &mut scratch.pix_cur16;
                crate::predict::unpredict_rgb_u16::<true>(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur16[0],
                        &scratch.res_cur16[1],
                        &scratch.res_cur16[2],
                    ],
                    [
                        &scratch.pix_prev16[0],
                        &scratch.pix_prev16[1],
                        &scratch.pix_prev16[2],
                    ],
                    [pc0, pc1, pc2],
                );
            } else {
                let [pc0, pc1, pc2, _] = &mut scratch.pix_cur;
                crate::predict::unpredict_rgb_u8::<true>(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur[0],
                        &scratch.res_cur[1],
                        &scratch.res_cur[2],
                    ],
                    [
                        &scratch.pix_prev[0],
                        &scratch.pix_prev[1],
                        &scratch.pix_prev[2],
                    ],
                    [pc0, pc1, pc2],
                );
            }
        } else {
            // 4-channel RGBA8/RGBA16: whole-row zero-run Alpha fastpath + 4-way AVX-512 / 2x2 decode
            // + 4-way interleaved spatial reconstruction.
            let alpha_all_zero = (0..active).all(|l| states[3].run[l] >= widths[l]);
            if alpha_all_zero {
                for l in 0..active {
                    states[3].run[l] -= widths[l];
                }
                scratch.res_cur[3][..lw].fill([0u8; NL]);
                if is_u16 {
                    scratch.res_cur16[3][..lw].fill([0u16; NL]);
                }
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            let decoded_avx512 = if let Some(t512) = avx512_tok {
                let [rc0, rc1, rc2, rc3] = &mut scratch.res_cur;
                let [_, r16_1, r16_2, r16_3] = &mut scratch.res_cur16;
                let [st0, st1, st2, st3] = &mut states;
                if dy + 1 < rows {
                    if !alpha_all_zero {
                        let (mut o1, mut o2, mut o0n, mut o3) = if is_u16 {
                            (
                                OutRow::u16(rc1, r16_1),
                                OutRow::u16(rc2, r16_2),
                                OutRow::u16(&mut scratch.res_next0, &mut scratch.res_next0_16),
                                OutRow::u16(rc3, r16_3),
                            )
                        } else {
                            (
                                OutRow::u8(rc1),
                                OutRow::u8(rc2),
                                OutRow::u8(&mut scratch.res_next0),
                                OutRow::u8(rc3),
                            )
                        };
                        avx512::decode_row4_avx512_dispatch(
                            t512,
                            [
                                slot_models[1],
                                slot_models[2],
                                slot_models[0],
                                slot_models[3],
                            ],
                            [&words[1], &words[2], &words[0], &words[3]],
                            [st1, st2, st0, st3],
                            &widths,
                            lw,
                            [dy, dy, dy + 1, dy],
                            [
                                &scratch.res_prev[1],
                                &scratch.res_prev[2],
                                rc0,
                                &scratch.res_prev[3],
                            ],
                            [Some(rc0), Some(rc0), None, None],
                            [&mut o1, &mut o2, &mut o0n, &mut o3],
                        );
                    } else {
                        let (mut o1, mut o2, mut o0n) = if is_u16 {
                            (
                                OutRow::u16(rc1, r16_1),
                                OutRow::u16(rc2, r16_2),
                                OutRow::u16(&mut scratch.res_next0, &mut scratch.res_next0_16),
                            )
                        } else {
                            (
                                OutRow::u8(rc1),
                                OutRow::u8(rc2),
                                OutRow::u8(&mut scratch.res_next0),
                            )
                        };
                        avx512::decode_row3_avx512_dispatch(
                            t512,
                            [slot_models[1], slot_models[2], slot_models[0]],
                            [&words[1], &words[2], &words[0]],
                            [st1, st2, st0],
                            &widths,
                            lw,
                            [dy, dy, dy + 1],
                            [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                            [Some(rc0), Some(rc0), None],
                            [&mut o1, &mut o2, &mut o0n],
                        );
                    }
                } else if !alpha_all_zero {
                    let (mut o1, mut o2, mut o3) = if is_u16 {
                        (
                            OutRow::u16(rc1, r16_1),
                            OutRow::u16(rc2, r16_2),
                            OutRow::u16(rc3, r16_3),
                        )
                    } else {
                        (OutRow::u8(rc1), OutRow::u8(rc2), OutRow::u8(rc3))
                    };
                    avx512::decode_row3_avx512_dispatch(
                        t512,
                        [slot_models[1], slot_models[2], slot_models[3]],
                        [&words[1], &words[2], &words[3]],
                        [st1, st2, st3],
                        &widths,
                        lw,
                        [dy, dy, dy],
                        [
                            &scratch.res_prev[1],
                            &scratch.res_prev[2],
                            &scratch.res_prev[3],
                        ],
                        [Some(rc0), Some(rc0), None],
                        [&mut o1, &mut o2, &mut o3],
                    );
                } else {
                    let (mut o1, mut o2) = if is_u16 {
                        (OutRow::u16(rc1, r16_1), OutRow::u16(rc2, r16_2))
                    } else {
                        (OutRow::u8(rc1), OutRow::u8(rc2))
                    };
                    avx512::decode_row2_avx512_dispatch(
                        t512,
                        [slot_models[1], slot_models[2]],
                        [&words[1], &words[2]],
                        [st1, st2],
                        &widths,
                        lw,
                        dy,
                        [&scratch.res_prev[1], &scratch.res_prev[2]],
                        Some(rc0),
                        [&mut o1, &mut o2],
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
            let decoded_avx512 = false;
            if !decoded_avx512 {
                // Non-AVX-512 (AVX2 / NEON / scalar): pair [G, A] (both cross=None), then [R', B'].
                if !alpha_all_zero {
                    let [rc0, _, _, rc3] = &mut scratch.res_cur;
                    let [r16_0, _, _, r16_3] = &mut scratch.res_cur16;
                    let [st0, _, _, st3] = &mut states;
                    let (mut o0, mut o3) = if is_u16 {
                        (OutRow::u16(rc0, r16_0), OutRow::u16(rc3, r16_3))
                    } else {
                        (OutRow::u8(rc0), OutRow::u8(rc3))
                    };
                    decode_row2_dispatch(
                        [slot_models[0], slot_models[3]],
                        [&words[0], &words[3]],
                        [st0, st3],
                        &widths,
                        lw,
                        dy,
                        [&scratch.res_prev[0], &scratch.res_prev[3]],
                        None,
                        [&mut o0, &mut o3],
                    );
                } else {
                    let mut o0 = if is_u16 {
                        OutRow::u16(&mut scratch.res_cur[0], &mut scratch.res_cur16[0])
                    } else {
                        OutRow::u8(&mut scratch.res_cur[0])
                    };
                    decode_row_dispatch(
                        slot_models[0],
                        &words[0],
                        &mut states[0],
                        &widths,
                        lw,
                        dy,
                        &scratch.res_prev[0],
                        None,
                        &mut o0,
                    );
                }
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, r16_1, r16_2, _] = &mut scratch.res_cur16;
                let [_, st1, st2, _] = &mut states;
                let (mut o1, mut o2) = if is_u16 {
                    (OutRow::u16(rc1, r16_1), OutRow::u16(rc2, r16_2))
                } else {
                    (OutRow::u8(rc1), OutRow::u8(rc2))
                };
                decode_row2_dispatch(
                    [slot_models[1], slot_models[2]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [&mut o1, &mut o2],
                );
            }

            let alpha_pred = scratch.preds[3][dy];
            if is_u16 {
                if alpha_all_zero && (dy == 0 || alpha_pred == P_N || alpha_pred == P_W) {
                    let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur16;
                    crate::predict::unpredict_rgb_u16::<true>(
                        [
                            scratch.preds[0][dy],
                            scratch.preds[1][dy],
                            scratch.preds[2][dy],
                        ],
                        lw,
                        dy,
                        &widths,
                        [
                            &scratch.res_cur16[0],
                            &scratch.res_cur16[1],
                            &scratch.res_cur16[2],
                        ],
                        [
                            &scratch.pix_prev16[0],
                            &scratch.pix_prev16[1],
                            &scratch.pix_prev16[2],
                        ],
                        [pc0, pc1, pc2],
                    );
                    if dy == 0 {
                        pc3[..lw].fill([0u16; NL]);
                    } else if alpha_pred == P_N {
                        pc3[..lw].copy_from_slice(&scratch.pix_prev16[3][..lw]);
                    } else {
                        let first = scratch.pix_prev16[3][0];
                        pc3[..lw].fill(first);
                    }
                } else {
                    let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur16;
                    crate::predict::unpredict_rgba_u16::<true>(
                        [
                            scratch.preds[0][dy],
                            scratch.preds[1][dy],
                            scratch.preds[2][dy],
                            alpha_pred,
                        ],
                        lw,
                        dy,
                        &widths,
                        [
                            &scratch.res_cur16[0],
                            &scratch.res_cur16[1],
                            &scratch.res_cur16[2],
                            &scratch.res_cur16[3],
                        ],
                        [
                            &scratch.pix_prev16[0],
                            &scratch.pix_prev16[1],
                            &scratch.pix_prev16[2],
                            &scratch.pix_prev16[3],
                        ],
                        [pc0, pc1, pc2, pc3],
                    );
                }
            } else if alpha_all_zero && (dy == 0 || alpha_pred == P_N || alpha_pred == P_W) {
                let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur;
                crate::predict::unpredict_rgb_u8::<true>(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur[0],
                        &scratch.res_cur[1],
                        &scratch.res_cur[2],
                    ],
                    [
                        &scratch.pix_prev[0],
                        &scratch.pix_prev[1],
                        &scratch.pix_prev[2],
                    ],
                    [pc0, pc1, pc2],
                );
                if dy == 0 {
                    pc3[..lw].fill([0u8; NL]);
                } else if alpha_pred == P_N {
                    pc3[..lw].copy_from_slice(&scratch.pix_prev[3][..lw]);
                } else {
                    let first = scratch.pix_prev[3][0];
                    pc3[..lw].fill(first);
                }
            } else {
                let [pc0, pc1, pc2, pc3] = &mut scratch.pix_cur;
                crate::predict::unpredict_rgba_u8::<true>(
                    [
                        scratch.preds[0][dy],
                        scratch.preds[1][dy],
                        scratch.preds[2][dy],
                        alpha_pred,
                    ],
                    lw,
                    dy,
                    &widths,
                    [
                        &scratch.res_cur[0],
                        &scratch.res_cur[1],
                        &scratch.res_cur[2],
                        &scratch.res_cur[3],
                    ],
                    [
                        &scratch.pix_prev[0],
                        &scratch.pix_prev[1],
                        &scratch.pix_prev[2],
                        &scratch.pix_prev[3],
                    ],
                    [pc0, pc1, pc2, pc3],
                );
            }
        }

        // Write de-interleaved + inverse-color-lifted output row.
        let dst = &mut output[dy * stride..][..row_bytes];
        if is_u16 {
            write_row_u16(
                channels,
                is_f16,
                [
                    &scratch.pix_cur16[0],
                    &scratch.pix_cur16[1],
                    &scratch.pix_cur16[2],
                    &scratch.pix_cur16[3],
                ],
                &mut scratch.undecor16,
                decor,
                &widths,
                active,
                lw,
                dst,
            );
            for s in 0..ns {
                core::mem::swap(&mut scratch.res_prev[s], &mut scratch.res_cur[s]);
                core::mem::swap(&mut scratch.pix_prev16[s], &mut scratch.pix_cur16[s]);
            }
            if use_row3 && dy + 1 < rows {
                core::mem::swap(&mut scratch.res_cur[0], &mut scratch.res_next0);
                core::mem::swap(&mut scratch.res_cur16[0], &mut scratch.res_next0_16);
            }
        } else {
            crate::predict::write_row_u8(
                channels,
                [
                    &scratch.pix_cur[0],
                    &scratch.pix_cur[1],
                    &scratch.pix_cur[2],
                    &scratch.pix_cur[3],
                ],
                decor,
                adapt.as_ref(),
                &widths,
                active,
                lw,
                dst,
            )?;
            for s in 0..ns {
                core::mem::swap(&mut scratch.res_prev[s], &mut scratch.res_cur[s]);
                core::mem::swap(&mut scratch.pix_prev[s], &mut scratch.pix_cur[s]);
            }
            if use_row3 && dy + 1 < rows {
                core::mem::swap(&mut scratch.res_cur[0], &mut scratch.res_next0);
            }
        }
    }

    // Mandatory strict terminal-state validation across all slots and all 16 lanes.
    for s in 0..ns {
        if states[s].wp != n_words[s] {
            return Err(Error::Corrupt("V4 adaptive rANS word count mismatch"));
        }
        for l in 0..NL {
            if states[s].run[l] != 0 || states[s].x[l] != RANS_L {
                return Err(Error::Corrupt("V4 adaptive rANS terminal state mismatch"));
            }
        }
    }
    Ok(())
}
