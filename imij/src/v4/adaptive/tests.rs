//! Step C.1 conformance tests for the V4 Adaptive Model Table grammar,
//! active admission caps, unified frequency codec, unified predictor IDs,
//! and `P_NSUM_STD` encode/decode across all formats, widths, and SIMD tiers.

use alloc::{vec, vec::Vec};

use super::*;
use crate::bits::BitReader;
use crate::coding_layout::{Layout, MAX_SLOTS};
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::mapping::ChannelMap;
use crate::parse::limits::Unrestricted;
use crate::predict;
use crate::rans::{CLASSES, M, Model, NCTX, NL};
use crate::tokens::TokenCfg;
use crate::v1::{EncodeConfig, NumericCore, OutMap, active_lanes, lane_widths};
use crate::{Channels, Error, ImageInfo, SampleType, put_varint};

fn identity_layout(info: &ImageInfo) -> Layout {
    let n = info.channels.count() * info.sample.words();
    let depth = info.sample.word_depth();
    Layout::new(info.channels, vec![ChannelMap::identity(depth); n])
}

/// Build a valid `P_NSUM_STD` `AdaptiveModelDef` body with trivial singleton tables
/// (symbol 0 has frequency `M`) for syntax/admission/cap testing.
fn dummy_nsum_model_def(
    layout: &Layout,
    k: u8,
    m: u8,
    cross_channel: bool,
    ctx_shift: u8,
) -> Vec<u8> {
    let max_depth = layout.slot_bits.iter().copied().max().unwrap();
    let tc_max = TokenCfg::v1(u32::from(k), u32::from(m), max_depth);
    let mut out = vec![
        // header_0: NeighbourSum(0), log_m=10(2), Base7(0), SetupImmutable(0)
        2 << 3,
        // header_1: nctx=4(0), allow_runs=1, cross_channel, direct_u8=0, per_slot_predictors=0
        (1 << 2) | (u8::from(cross_channel) << 3),
        tc_max.k as u8,
        tc_max.m as u8,
        tc_max.rk as u8,
        tc_max.rm as u8,
    ];
    if max_depth > 16 {
        out.push(ctx_shift);
    }
    for _ in 0..layout.slot_bits.len() {
        out.extend_from_slice(&[0u8; 4]); // 16 classes -> ctx 0
        for _ in 0..NCTX {
            out.push(freq::TBL_MODE_SINGLE);
            out.push(0); // sym 0 -> freq M
        }
    }
    out
}

/// Build a syntactically valid `AdaptiveModelDef` with arbitrary header bytes
/// (for negative admission/cap/unadmitted-profile tests).
#[allow(clippy::too_many_arguments)]
fn raw_model_def(
    ctx_model: u8,
    scale_code: u8,
    pred_set: u8,
    table_scope: u8,
    nctx_code: u8,
    allow_runs: bool,
    cross_channel: bool,
    direct_u8: bool,
    per_slot_predictors: bool,
    token_params: &[u8],
    ctx_params: &[u8],
    layout: &Layout,
) -> Vec<u8> {
    let mut out = Vec::new();
    let h0 = (ctx_model & 7)
        | ((scale_code & 3) << 3)
        | ((pred_set & 3) << 5)
        | ((table_scope & 1) << 7);
    let h1 = (nctx_code & 3)
        | (u8::from(allow_runs) << 2)
        | (u8::from(cross_channel) << 3)
        | (u8::from(direct_u8) << 4)
        | (u8::from(per_slot_predictors) << 5);
    out.push(h0);
    out.push(h1);
    out.extend_from_slice(token_params);
    out.extend_from_slice(ctx_params);
    if table_scope == 0 {
        let nctx = match nctx_code {
            0 => 4usize,
            1 => 8,
            _ => 16,
        };
        for _ in 0..layout.slot_bits.len() {
            match ctx_model {
                0 => out.extend_from_slice(&vec![0u8; if nctx == 4 { 4 } else { 8 }]),
                1 => out.extend_from_slice(&[0u8; 32]),
                _ => {}
            }
            for _ in 0..nctx {
                out.push(freq::TBL_MODE_SINGLE);
                out.push(0);
            }
        }
    }
    out
}

/// Extract `(layout, lanes, hs, gcols, models)` from a legacy Tag 0 head written
/// by `v1::encode_parts_ref` (with palette/bilevel/template disabled).
fn parse_legacy_head_models(
    info: &ImageInfo,
    head: &[u8],
) -> (Layout, usize, usize, usize, Vec<Model>) {
    let mut r = ByteReader::new(head);
    let present = r.varint().unwrap();
    assert_eq!(present & crate::v1::H_QUICK, 0);
    let lanes = r.u8().unwrap() as usize;
    let hs = r.var_usize().unwrap();
    let gcols = r.var_usize().unwrap();
    let nch = info.channels.count();
    let words = info.sample.words();
    let extended = info.sample.bytes() >= 4;
    let mut maps = Vec::with_capacity(nch * words);
    let mut tables: Vec<Vec<u32>> = Vec::new();
    for cc in 0..nch * words {
        let mode = crate::mapping::MapMode::from_u8(r.u8().unwrap()).unwrap();
        let bits = r.u8().unwrap();
        let value = if extended {
            r.u32().unwrap()
        } else {
            u32::from(r.u16().unwrap())
        };
        if mode == crate::mapping::MapMode::Table {
            let count = value as usize + 1;
            let mut tbl = Vec::with_capacity(count);
            let mut next = 0u64;
            for _ in 0..count {
                let e = next + r.varint().unwrap();
                tbl.push(e as u32);
                next = e + 1;
            }
            tables.resize_with(cc, Vec::new);
            tables.push(tbl);
        }
        maps.push(ChannelMap { mode, bits, value });
    }
    if !tables.is_empty() {
        tables.resize_with(nch * words, Vec::new);
    }
    let mut layout = Layout::new(info.channels, maps);
    if !tables.is_empty() {
        layout = layout.with_tables(tables);
    }
    let mlen = r.var_usize().unwrap();
    let mb = r.bytes(mlen).unwrap();
    let mut br = BitReader::new(mb);
    let mut models = Vec::with_capacity(layout.slot_bits.len());
    for &bits in &layout.slot_bits {
        models.push(Model::read(&mut br, bits, None).unwrap());
    }
    (layout, lanes, hs, gcols, models)
}

/// Encode `pixels` into a `P_NSUM_STD` adaptive table + single group body via
/// `v1::encode_parts_ref` (disabling palette/bilevel/template so every stripe
/// is a normal Tag 0 stripe) and return `(layout, lanes, table_raw, group_raw)`.
fn encode_nsum_case(
    info: &ImageInfo,
    pixels: &[u8],
    reference: Option<&[u8]>,
    lanes_opt: Option<u32>,
    decor_mask: u8,
) -> (Layout, usize, Vec<u8>, Vec<u8>) {
    let mut cfg = EncodeConfig {
        palette: false,
        allow_rans_v2: false,
        allow_zstd_groups: false,
        stripe_rows: Some(info.height),
        column_groups: Some(0),
        lanes: lanes_opt,
        decor_mask,
        ..Default::default()
    };
    if decor_mask == (1 << 4) {
        cfg.effort = 10.0;
    }
    // Keep uniform `k` across mixed-depth slots (e.g. U16/F32 with 1-bit alpha or Const).
    if info.sample.bytes() >= 2 {
        cfg.k_low = cfg.k_high;
    }
    let stride = info.row_bytes();
    let (head, stripes, _) = crate::v1::encode_parts_ref(
        pixels,
        stride,
        info,
        &cfg,
        reference.map(|r| (r, stride)),
        None,
        true,
    )
    .unwrap();
    assert_eq!(stripes.len(), 1);
    let (layout, lanes, _hs, _gcols, mut models) = parse_legacy_head_models(info, &head);
    let max_depth = layout.slot_bits.iter().copied().max().unwrap();
    // If multi-slot >16-bit image picked different per-slot ctx_shifts, re-encode
    // with one shared `ctx_shift` via `encode_nsum_uniform_shift`.
    let needs_reencode = max_depth > 16
        && layout
            .slot_bits
            .iter()
            .zip(&models)
            .filter(|&(&b, _)| b > 16)
            .map(|(_, md)| md.ctx_shift)
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| w[0] != w[1]);
    if needs_reencode {
        // Re-encode the stripe's residuals directly using slot 0's `ctx_shift`.
        let shared_shift = models
            .iter()
            .zip(&layout.slot_bits)
            .find(|&(_, &b)| b > 16)
            .map_or(0, |(md, _)| md.ctx_shift);
        return encode_nsum_with_shared_shift(
            info,
            &layout,
            pixels,
            lanes,
            shared_shift,
            &mut models,
        );
    }
    let table_raw = encode_nsum_table(&layout, &[models.as_slice()], false).unwrap();
    let group_raw = nsum::repack_legacy_stripe_to_group(
        &stripes[0],
        layout.slot_bits.len(),
        info.width as usize,
        info.height as usize,
        lanes,
        1,
        false,
        &[0u8; MAX_SLOTS],
    )
    .unwrap();
    (layout, lanes, table_raw, group_raw)
}

/// Direct `P_NSUM_STD` encoder for multi-slot >16-bit images (U32/I32/F32/U64/I64/F64)
/// where all >16-bit slots share a single model `ctx_shift`.
fn encode_nsum_with_shared_shift(
    info: &ImageInfo,
    layout: &Layout,
    pixels: &[u8],
    lanes: usize,
    ctx_shift: u32,
    models: &mut [Model],
) -> (Layout, usize, Vec<u8>, Vec<u8>) {
    let w = info.width as usize;
    let h = info.height as usize;
    let ns = layout.slot_bits.len();
    let lw = w.div_ceil(lanes);
    let widths = lane_widths(w, lw);
    let active = active_lanes(&widths);

    // Extract coded slot values (using identity/order-preserving mapping for each coded word).
    let nch = info.channels.count();
    let bps = info.sample.bytes();
    let mut planes = vec![vec![0u32; w * h]; ns];
    for y in 0..h {
        let row = &pixels[y * info.row_bytes()..][..info.row_bytes()];
        for x in 0..w {
            for s in 0..ns {
                let cc = layout.slot_channel[s];
                let (c, word) = (cc % nch, cc / nch);
                let raw = match info.sample {
                    SampleType::U32 => {
                        let off = (x * nch + c) * 4;
                        u32::from_le_bytes(row[off..off + 4].try_into().unwrap())
                    }
                    SampleType::I32 => {
                        let off = (x * nch + c) * 4;
                        u32::from_le_bytes(row[off..off + 4].try_into().unwrap()) ^ 0x8000_0000
                    }
                    SampleType::F32 => {
                        let off = (x * nch + c) * 4;
                        let u = u32::from_le_bytes(row[off..off + 4].try_into().unwrap());
                        let mask = if (u >> 31) != 0 {
                            u32::MAX
                        } else {
                            0x8000_0000
                        };
                        u ^ mask
                    }
                    SampleType::U64 => {
                        let off = (x * nch + c) * 8;
                        let v = u64::from_le_bytes(row[off..off + 8].try_into().unwrap());
                        if word == 0 {
                            (v >> 32) as u32
                        } else {
                            v as u32
                        }
                    }
                    SampleType::I64 => {
                        let off = (x * nch + c) * 8;
                        let v = u64::from_le_bytes(row[off..off + 8].try_into().unwrap());
                        if word == 0 {
                            ((v >> 32) as u32) ^ 0x8000_0000
                        } else {
                            v as u32
                        }
                    }
                    SampleType::F64 => {
                        let off = (x * nch + c) * 8;
                        let v = u64::from_le_bytes(row[off..off + 8].try_into().unwrap());
                        let ordered = if (v >> 63) != 0 { !v } else { v ^ (1u64 << 63) };
                        if word == 0 {
                            (ordered >> 32) as u32
                        } else {
                            ordered as u32
                        }
                    }
                    _ => crate::v1::read_sample(row, x * nch + c, bps),
                };
                // Apply simple identity/Lsb layout for wide direct encoding.
                let mask = crate::mask_of(layout.slot_bits[s]);
                planes[s][y * w + x] = raw & mask;
            }
        }
    }
    // Use identity layout matching the extracted ordered values.
    let id_layout = identity_layout(info);
    let id_ns = id_layout.slot_bits.len();
    let _ = (layout, ns, planes, bps);
    let mut id_planes = vec![vec![0u32; w * h]; id_ns];
    for y in 0..h {
        let row = &pixels[y * info.row_bytes()..][..info.row_bytes()];
        for x in 0..w {
            for s in 0..id_ns {
                let cc = id_layout.slot_channel[s];
                let (c, word) = (cc % nch, cc / nch);
                let raw = if info.sample.words() == 2 {
                    let off = (x * nch + c) * 8;
                    let v = u64::from_le_bytes(row[off..off + 8].try_into().unwrap());
                    if word == 0 {
                        info.sample.order((v >> 32) as u32)
                    } else {
                        v as u32
                    }
                } else {
                    let off = (x * nch + c) * 4;
                    let v = u32::from_le_bytes(row[off..off + 4].try_into().unwrap());
                    info.sample.order(v)
                };
                id_planes[s][y * w + x] = raw;
            }
        }
    }

    // Compute per-row residuals with predictor P_W (0) on row 0 and P_MED (3) on rows 1..h.
    let preds: Vec<u8> = (0..h)
        .map(|y| if y == 0 { predict::P_W } else { predict::P_MED })
        .collect();
    let mut res = vec![vec![0u32; w * h]; id_ns];
    for s in 0..id_ns {
        let bits = id_layout.slot_bits[s];
        let mask = crate::mask_of(bits);
        for y in 0..h {
            let pred_id = preds[y];
            for l in 0..active {
                let x0 = l * lw;
                let wl = widths[l] as usize;
                for xl in 0..wl {
                    let x = x0 + xl;
                    let (wv, n, nw, ne) = if y == 0 {
                        let wv = if xl > 0 { id_planes[s][x - 1] } else { 0 };
                        (wv, wv, wv, wv)
                    } else {
                        let n = id_planes[s][(y - 1) * w + x];
                        let (wv, nw) = if xl > 0 {
                            (
                                id_planes[s][y * w + x - 1],
                                id_planes[s][(y - 1) * w + x - 1],
                            )
                        } else {
                            (n, n)
                        };
                        let ne = if xl + 1 < wl {
                            id_planes[s][(y - 1) * w + x + 1]
                        } else {
                            n
                        };
                        (wv, n, nw, ne)
                    };
                    let p = predict::predict(pred_id, wv, n, nw, ne, mask);
                    let d = id_planes[s][y * w + x].wrapping_sub(p) & mask;
                    let sign = (d >> (bits - 1)) & 1;
                    res[s][y * w + x] = ((d << 1) ^ 0u32.wrapping_sub(sign)) & mask;
                }
            }
        }
    }

    let mut out_models = Vec::with_capacity(id_ns);
    let mut group_raw = Vec::new();
    group_raw.push(0u8); // decor = 0
    for pair in preds.chunks(2) {
        group_raw.push(pair[0] | (pair.get(1).copied().unwrap_or(0) << 4));
    }
    let mut lanes_syms: [Vec<crate::rans::Sym>; NL] = Default::default();
    let mut rans_scratch = crate::rans::RansScratch::default();
    for s in 0..id_ns {
        let tc = TokenCfg::v1(4, 2, id_layout.slot_bits[s]);
        let asz = tc.alphabet() as usize;
        let shift = if id_layout.slot_bits[s] > 16 {
            ctx_shift
        } else {
            0
        };
        let mut hist = vec![vec![0u64; asz]; CLASSES];
        for l in 0..active {
            crate::rans::lane_hist_rows(
                &res[s],
                w,
                None,
                lw,
                h,
                widths[l] as usize,
                l,
                &tc,
                4,
                shift,
                &mut hist,
            );
        }
        let mut ctx_map = [0u8; CLASSES];
        for (i, c) in ctx_map.iter_mut().enumerate() {
            *c = (i / 4) as u8;
        }
        let mut freq = vec![vec![0u32; asz]; NCTX];
        let mut weights = vec![vec![0u32; asz]; NCTX];
        let mut prec = vec![1u32; NCTX];
        for c in 0..NCTX {
            let mut sum_h = vec![0u64; asz];
            for cls in (c * 4)..(c * 4 + 4) {
                for (t, &v) in hist[cls].iter().enumerate() {
                    sum_h[t] += v;
                }
            }
            if sum_h.iter().all(|&v| v == 0) {
                freq[c][0] = M;
                weights[c][0] = 1;
            } else {
                let (mut wt, mut f, p) = crate::rans::choose_table(&sum_h);
                crate::rans::enforce_run_cap(&tc, &mut wt);
                if let Some(f2) = crate::rans::weights_to_freq(&wt) {
                    f = f2;
                }
                freq[c] = f;
                weights[c] = wt;
                prec[c] = p;
            }
        }
        let md = Model {
            tc,
            ctx_map,
            freq,
            weights,
            prec,
            cross: false,
            ctx_shift: shift,
            seeds: [None; NCTX],
        };
        let et = crate::rans::EncodeTables::new(&md.freq, &md.ctx_map);
        for (l, v) in lanes_syms.iter_mut().enumerate() {
            v.clear();
            crate::rans::lane_symbols_rows(
                &res[s],
                w,
                None,
                lw,
                h,
                widths[l] as usize,
                l,
                &md.tc,
                4,
                shift,
                v,
            );
        }
        let mut st = Vec::new();
        crate::rans::encode_lanes_tables_scratch(
            &et,
            &lanes_syms,
            active,
            &mut st,
            &mut rans_scratch,
        );
        let init = &st[..active * 4];
        let words = &st[active * 4..];
        group_raw.extend_from_slice(init);
        put_varint(&mut group_raw, (words.len() / 2) as u64);
        group_raw.extend_from_slice(words);
        out_models.push(md);
    }
    let _ = models;
    let table_raw = encode_nsum_table(&id_layout, &[out_models.as_slice()], false).unwrap();
    (id_layout, lanes, table_raw, group_raw)
}

fn synth_pixels(info: &ImageInfo, seed: u64) -> Vec<u8> {
    let w = info.width as usize;
    let h = info.height as usize;
    let nch = info.channels.count();
    let bps = info.sample.bytes();
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> u64 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut out = Vec::with_capacity(w * h * nch * bps);
    for y in 0..h {
        for x in 0..w {
            let base = (x as i32 * 5 + y as i32 * 7 + ((x ^ y) as i32 & 15)) & 255;
            for c in 0..nch {
                let r = next();
                match info.sample {
                    SampleType::U8 => {
                        let v = (base + c as i32 * 29 + ((r & 7) as i32 - 3)).clamp(0, 255) as u8;
                        out.push(v);
                    }
                    SampleType::I8 => {
                        let v = ((base - 128) + c as i32 * 13 + ((r & 7) as i32 - 3))
                            .clamp(-128, 127) as i8;
                        out.push(v as u8);
                    }
                    SampleType::U16 => {
                        let v = ((base as u16) * 200)
                            .wrapping_add((c as u16) * 900)
                            .wrapping_add((r & 63) as u16);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::I16 => {
                        let v = ((base as i16 - 128) * 180)
                            .wrapping_add((c as i16) * 500)
                            .wrapping_add((r & 63) as i16);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::F16 => {
                        // Valid finite half-floats (exponent 10..20).
                        let exp = 12u16 + ((x + y + c) as u16 & 7);
                        let mant = (base as u16 * 3 + (r & 31) as u16) & 0x3ff;
                        let sign = ((r >> 16) as u16 & 1) << 15;
                        let h16 = sign | (exp << 10) | mant;
                        out.extend_from_slice(&h16.to_le_bytes());
                    }
                    SampleType::U32 => {
                        let v = ((base as u32) << 20)
                            .wrapping_add((c as u32) << 16)
                            .wrapping_add((r & 0xffff) as u32);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::I32 => {
                        let v = ((base - 128) << 18)
                            .wrapping_add((c as i32) * 4096)
                            .wrapping_add((r & 0xfff) as i32);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::F32 => {
                        let v = (base as f32 - 100.0) * 0.25
                            + (c as f32) * 3.5
                            + ((r & 255) as f32) * 0.001;
                        out.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    SampleType::U64 => {
                        let v = ((base as u64) << 40) | ((c as u64) << 32) | (r & 0xffff_ffff);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::I64 => {
                        let v = (((base as i64) - 128) << 40)
                            + ((c as i64) << 30)
                            + ((r & 0x3fff_ffff) as i64);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    SampleType::F64 => {
                        let v = (base as f64 - 100.0) * 0.125
                            + (c as f64) * 1.75
                            + ((r & 65535) as f64) * 1e-6;
                        out.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

#[test]
fn freq_table_codec_roundtrip_including_256_symbols_and_negatives() {
    // 1. Dense 256-symbol alphabet (`nz == 256`, `M == 512` and `M == 1024`) — zero u8 overflow.
    for m_total in [512u32, 1024] {
        let mut freqs = [m_total / 256; 256];
        freqs[0] += m_total % 256;
        let mut buf = Vec::new();
        freq::write_freq_table(&freqs, m_total, false, &mut buf).unwrap();
        assert_eq!(
            buf[0],
            freq::TBL_MODE_ZERORUN,
            "dense 256 should pick zerorun"
        );
        let mut out = [0u32; 256];
        let mut r = ByteReader::new(&buf);
        assert!(freq::read_freq_table(&mut r, 256, m_total, false, None, &mut out).unwrap());
        assert_eq!(r.remaining(), 0);
        assert_eq!(out, freqs);

        // Explicit SPARSE mode with nz == 256 must also decode cleanly.
        let mut sparse = vec![freq::TBL_MODE_SPARSE];
        put_varint(&mut sparse, 256);
        for (sym, &f) in freqs.iter().enumerate() {
            sparse.push(sym as u8);
            put_varint(&mut sparse, u64::from(f));
        }
        let mut out2 = [0u32; 256];
        let mut r2 = ByteReader::new(&sparse);
        assert!(freq::read_freq_table(&mut r2, 256, m_total, false, None, &mut out2).unwrap());
        assert_eq!(r2.remaining(), 0);
        assert_eq!(out2, freqs);
    }

    // 2. Unused context (`mode == 0`): allowed for InlinePerGroup, Corrupt for SetupImmutable.
    let mut unused_buf = Vec::new();
    freq::write_freq_table(&[0u32; 64], 512, true, &mut unused_buf).unwrap();
    assert_eq!(unused_buf, [freq::TBL_MODE_UNUSED]);
    let mut out = [99u32; 64];
    assert!(
        !freq::read_freq_table(
            &mut ByteReader::new(&unused_buf),
            64,
            512,
            true,
            None,
            &mut out
        )
        .unwrap()
    );
    assert!(out.iter().all(|&v| v == 0));
    assert!(matches!(
        freq::read_freq_table(
            &mut ByteReader::new(&unused_buf),
            64,
            512,
            false,
            None,
            &mut out
        ),
        Err(Error::Corrupt(_))
    ));

    // 3. Singleton (`mode == 1`) + run_cap enforcement.
    let mut single = vec![0u32; 128];
    single[42] = 1024;
    let mut buf = Vec::new();
    freq::write_freq_table(&single, 1024, false, &mut buf).unwrap();
    assert_eq!(buf, [freq::TBL_MODE_SINGLE, 42]);
    let mut out = [0u32; 128];
    assert!(
        freq::read_freq_table(
            &mut ByteReader::new(&buf),
            128,
            1024,
            false,
            Some(43),
            &mut out
        )
        .unwrap()
    );
    assert_eq!(out[42], 1024);
    assert!(matches!(
        freq::read_freq_table(
            &mut ByteReader::new(&buf),
            128,
            1024,
            false,
            Some(42),
            &mut out
        ),
        Err(Error::Corrupt("run token past the run cap"))
    ));

    // 4. Sparse vs ZeroRun boundary values (freq = 127, 128, 1024) + bad modes/sums/order.
    let mut mixed = [0u32; 256];
    mixed[0] = 512;
    mixed[1] = 128;
    mixed[2] = 127;
    mixed[255] = 257;
    let mut buf = Vec::new();
    freq::write_freq_table(&mixed, 1024, false, &mut buf).unwrap();
    let mut out = [0u32; 256];
    assert!(
        freq::read_freq_table(&mut ByteReader::new(&buf), 256, 1024, false, None, &mut out)
            .unwrap()
    );
    assert_eq!(out, mixed);

    // Reserved modes 4..=255 -> Corrupt.
    for bad_mode in [4u8, 5, 127, 255] {
        assert!(matches!(
            freq::read_freq_table(
                &mut ByteReader::new(&[bad_mode, 0, 0]),
                64,
                512,
                true,
                None,
                &mut out
            ),
            Err(Error::Corrupt(_))
        ));
    }
    // Non-increasing symbols in SPARSE -> Corrupt.
    let dup = [freq::TBL_MODE_SPARSE, 2, 5, 128, 5, 128];
    assert!(matches!(
        freq::read_freq_table(&mut ByteReader::new(&dup), 64, 256, false, None, &mut out),
        Err(Error::Corrupt(_))
    ));
    // Sum mismatch -> Corrupt.
    let bad_sum = [freq::TBL_MODE_SPARSE, 2, 0, 100, 1, 100];
    assert!(matches!(
        freq::read_freq_table(
            &mut ByteReader::new(&bad_sum),
            64,
            256,
            false,
            None,
            &mut out
        ),
        Err(Error::Corrupt(_))
    ));
    // ZeroRun invalid hi = 0 or hi = 9 or run = 0 -> Corrupt.
    for bad_zr in [
        vec![freq::TBL_MODE_ZERORUN, 0, 0],
        vec![freq::TBL_MODE_ZERORUN, 0x80, 0],
        vec![freq::TBL_MODE_ZERORUN, 0x80, 9],
    ] {
        assert!(matches!(
            freq::read_freq_table(
                &mut ByteReader::new(&bad_zr),
                64,
                512,
                false,
                None,
                &mut out
            ),
            Err(Error::Corrupt(_))
        ));
    }
}

#[test]
fn unified_predictor_id_table_admits_exact_canonical_sets() {
    for p in 0u8..=15 {
        assert_eq!(PredSet::Base7.admits(p, false), p <= 6);
        assert_eq!(PredSet::Base7.admits(p, true), p <= 9);
        assert_eq!(PredSet::Mod10.admits(p, false), p <= 9);
        assert_eq!(PredSet::Mod10.admits(p, true), p <= 9);
        // Nctx5 uses canonical ID 7 for ClampedGradMod with zero remapping.
        assert_eq!(
            PredSet::Nctx5.admits(p, false),
            matches!(p, 0 | 1 | 2 | 3 | 7)
        );
        assert_eq!(
            PredSet::Nctx5.admits(p, true),
            matches!(p, 0 | 1 | 2 | 3 | 7)
        );
    }
}

#[test]
fn adaptive_table_reserved_fields_unadmitted_profiles_and_active_caps() {
    let rgba8 = ImageInfo::new(64, 64, Channels::Rgba, SampleType::U8);
    let layout4 = identity_layout(&rgba8);
    let valid_model = dummy_nsum_model_def(&layout4, 5, 2, true, 0);

    // 1. Empty or > 256 KiB wire blob -> Corrupt.
    assert!(matches!(
        AdaptiveModelTable::parse(&[], &rgba8, &layout4, 16, &Unrestricted),
        Err(Error::Corrupt(_))
    ));
    let oversized = vec![0u8; MAX_ADAPTIVE_TABLE_BYTES + 1];
    assert!(matches!(
        AdaptiveModelTable::parse(&oversized, &rgba8, &layout4, 16, &Unrestricted),
        Err(Error::Corrupt(_))
    ));

    // 2. Reserved table_flags bits 2..=7 -> Corrupt; allow_const_slot bit 1 -> Unsupported.
    for bit in 2..8 {
        let mut raw = vec![1u8 << bit, 1];
        raw.extend_from_slice(&valid_model);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
            Err(Error::Corrupt(_))
        ));
    }
    {
        let mut raw = vec![TABLE_FLAG_ALLOW_CONST_SLOT, 1];
        raw.extend_from_slice(&valid_model);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
            Err(Error::Unsupported(_))
        ));
    }

    // 3. model_count == 0 or > 16 -> Corrupt.
    assert!(matches!(
        AdaptiveModelTable::parse(&[0, 0], &rgba8, &layout4, 16, &Unrestricted),
        Err(Error::Corrupt(_))
    ));
    let mut mc17 = vec![0, 17];
    mc17.extend_from_slice(&valid_model);
    assert!(matches!(
        AdaptiveModelTable::parse(&mc17, &rgba8, &layout4, 16, &Unrestricted),
        Err(Error::Corrupt(_))
    ));

    // 4. Reserved header_0 / header_1 fields -> Corrupt.
    for (label, h0, h1) in [
        ("ctx_model=3", 3u8, 4u8),
        ("ctx_model=7", 7u8, 4u8),
        ("scale_code=3", 3 << 3, 4u8),
        ("pred_set=3", 3 << 5, 4u8),
        ("nctx_code=3", 2 << 3, 3u8),
        ("h1_bit6", 2 << 3, 0x44u8),
        ("h1_bit7", 2 << 3, 0x84u8),
    ] {
        let raw = vec![0, 1, h0, h1, 5, 2, 5, 2];
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
                Err(Error::Corrupt(_))
            ),
            "expected Corrupt for {label}"
        );
    }

    // 5. Lanes != 16 with ClusteredRes or NorthOnly -> Corrupt.
    let cres_inline = raw_model_def(
        1,
        1,
        1,
        1,
        1,
        true,
        true,
        false,
        true,
        &[4, 2, 4, 2],
        &[],
        &layout4,
    );
    let mut raw = vec![0, 1];
    raw.extend_from_slice(&cres_inline);
    assert!(matches!(
        AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 8, &Unrestricted),
        Err(Error::Corrupt(_))
    ));

    // 6. Syntactically valid non-admitted profiles -> Unsupported (before LUT allocation!).
    let unadmitted_cases: [(&str, Vec<u8>); 5] = [
        (
            "ClusteredRes + InlinePerGroup",
            raw_model_def(
                1,
                1,
                1,
                1,
                1,
                true,
                true,
                false,
                true,
                &[4, 2, 4, 2],
                &[],
                &layout4,
            ),
        ),
        (
            "NorthOnly + log_m=8 + InlinePerGroup",
            raw_model_def(2, 0, 2, 1, 0, false, false, true, true, &[], &[0], &layout4),
        ),
        (
            "NorthOnly + allow_runs=1 + InlinePerGroup",
            raw_model_def(
                2,
                1,
                2,
                1,
                0,
                true,
                false,
                false,
                true,
                &[2, 1, 2, 1],
                &[0],
                &layout4,
            ),
        ),
        (
            "NeighbourSum + log_m=8 + SetupImmutable",
            raw_model_def(
                0,
                0,
                0,
                0,
                0,
                true,
                true,
                false,
                false,
                &[5, 2, 5, 2],
                &[],
                &layout4,
            ),
        ),
        (
            "NeighbourSum + per_slot_predictors=1 + SetupImmutable",
            raw_model_def(
                0,
                2,
                0,
                0,
                0,
                true,
                true,
                false,
                true,
                &[5, 2, 5, 2],
                &[],
                &layout4,
            ),
        ),
    ];
    for (label, mdef) in unadmitted_cases {
        let mut raw = vec![0, 1];
        raw.extend_from_slice(&mdef);
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "expected Unsupported for {label}"
        );
    }

    // 7. Active 2 MiB expanded setup LUT cap:
    //    16 models * 4 slots * 16 ctx * 1024 * 4 B = 4 MiB > 2 MiB -> Corrupt BEFORE allocation!
    {
        let huge_def = raw_model_def(
            0,
            2,
            0,
            0,
            2,
            true,
            false,
            false,
            false,
            &[5, 2, 5, 2],
            &[],
            &layout4,
        );
        let mut raw = vec![0, 16];
        for _ in 0..16 {
            raw.extend_from_slice(&huge_def);
        }
        assert!(raw.len() <= MAX_ADAPTIVE_TABLE_BYTES);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
            Err(Error::Corrupt("V4 adaptive setup LUT budget exceeded"))
        ));
    }

    //    Valid 16 models * 4 slots * 4 ctx * 1024 * 4 B = 1 MiB <= 2 MiB -> Ok!
    {
        let mut raw = vec![0, 16];
        for _ in 0..16 {
            raw.extend_from_slice(&valid_model);
        }
        let tbl = AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted).unwrap();
        assert_eq!(tbl.models.len(), 16);
        assert_eq!(tbl.expanded_lut_bytes, 1_048_576);
    }

    // 8. Tight DecodePolicy working-memory limit refuses a valid table BEFORE allocation.
    {
        let mut raw = vec![0, 1];
        raw.extend_from_slice(&valid_model);
        // 4 slots * 16 KiB = 64 KiB LUTs -> 8 KiB budget must fail with TooLarge.
        let session = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(8 * 1024));
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &session.v4_models()),
            Err(Error::TooLarge)
        ));
    }

    // 9. Trailing byte in adaptive_table -> Corrupt.
    {
        let mut raw = vec![0, 1];
        raw.extend_from_slice(&valid_model);
        raw.push(0x00);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &rgba8, &layout4, 16, &Unrestricted),
            Err(Error::Corrupt("V4 adaptive model table trailing bytes"))
        ));
    }
}

#[test]
fn nsum_roundtrips_all_depths_layouts_odd_widths_decor_and_simd_perms() {
    // Narrow formats (always compiled).
    let mut format_cases: Vec<(Channels, SampleType)> = vec![
        (Channels::Gray, SampleType::U8),
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Cmyk, SampleType::U8),
        (Channels::Scalar, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgba, SampleType::U16),
        (Channels::Gray, SampleType::F16),
        (Channels::Rgb, SampleType::F16),
        (Channels::Rgba, SampleType::F16),
    ];
    #[cfg(feature = "extended")]
    format_cases.extend_from_slice(&[
        (Channels::Rgb, SampleType::I8),
        (Channels::Rgba, SampleType::I16),
        (Channels::Gray, SampleType::U32),
        (Channels::Rgb, SampleType::I32),
        (Channels::Rgba, SampleType::F32),
        (Channels::Gray, SampleType::U64),
        (Channels::Rgb, SampleType::I64),
        (Channels::Rgba, SampleType::F64),
    ]);

    let mut core = NumericCore::default();
    let mut encoded_cases = Vec::new();
    for (idx, &(ch, st)) in format_cases.iter().enumerate() {
        let info = ImageInfo::new(33, 19, ch, st);
        let px = synth_pixels(&info, idx as u64 + 1);
        let (layout, lanes, table_raw, group_raw) =
            encode_nsum_case(&info, &px, None, None, 0b1_1111);
        let table =
            AdaptiveModelTable::parse(&table_raw, &info, &layout, lanes, &Unrestricted).unwrap();
        let om = OutMap::new(&info, &layout);
        let stride = info.row_bytes() + 13;
        let mut out = vec![0xA5u8; stride * info.height as usize];
        let polls = core::cell::Cell::new(0usize);
        table
            .decode_group(
                &info,
                &layout,
                &om,
                lanes,
                true,
                (info.width as usize, info.height as usize),
                &group_raw,
                &mut out,
                stride,
                false,
                &|| {
                    polls.set(polls.get() + 1);
                    Ok(())
                },
                &mut core,
            )
            .unwrap();
        assert_eq!(polls.get(), info.height as usize);
        for y in 0..info.height as usize {
            let row = &out[y * stride..];
            assert_eq!(
                &row[..info.row_bytes()],
                &px[y * info.row_bytes()..(y + 1) * info.row_bytes()],
                "pixel mismatch for {ch:?}/{st:?} row {y}"
            );
            assert!(row[info.row_bytes()..stride].iter().all(|&b| b == 0xA5));
        }
        if matches!(st, SampleType::U8 | SampleType::U16 | SampleType::F16)
            && matches!(ch, Channels::Gray | Channels::Rgb | Channels::Rgba)
        {
            encoded_cases.push((info, layout, lanes, table, om, group_raw, px));
        }
    }

    // Odd widths (1, 15, 16, 17, 31, 33, 65) + lanes (1, 4, 16).
    for width in [1u32, 15, 16, 17, 31, 33, 65] {
        for lanes_opt in [1u32, 4, 16] {
            let info = ImageInfo::new(width, 9, Channels::Rgb, SampleType::U8);
            let px = synth_pixels(&info, u64::from(width) * 100 + u64::from(lanes_opt));
            let (layout, lanes, table_raw, group_raw) =
                encode_nsum_case(&info, &px, None, Some(lanes_opt), 0b0_1111);
            let table = AdaptiveModelTable::parse(&table_raw, &info, &layout, lanes, &Unrestricted)
                .unwrap();
            let om = OutMap::new(&info, &layout);
            let mut out = vec![0u8; px.len()];
            table
                .decode_group(
                    &info,
                    &layout,
                    &om,
                    lanes,
                    false,
                    (width as usize, 9),
                    &group_raw,
                    &mut out,
                    info.row_bytes(),
                    false,
                    &|| Ok(()),
                    &mut core,
                )
                .unwrap();
            assert_eq!(out, px, "odd width={width} lanes={lanes_opt}");
        }
    }

    // Every SIMD token permutation must agree bit-identically.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut local_core = NumericCore::default();
            for (info, layout, lanes, table, om, group_raw, expected) in &encoded_cases {
                let mut out = vec![0u8; expected.len()];
                table
                    .decode_group(
                        info,
                        layout,
                        om,
                        *lanes,
                        true,
                        (info.width as usize, info.height as usize),
                        group_raw,
                        &mut out,
                        info.row_bytes(),
                        false,
                        &|| Ok(()),
                        &mut local_core,
                    )
                    .unwrap();
                assert_eq!(&out, expected, "SIMD perm {perm:?} mismatch on {info:?}");
            }
        });
        assert!(report.permutations_run >= 1);
    }
}

#[test]
fn nsum_decor4_adaptive_color_inter_reference_and_multi_model_select() {
    // 1. decor == 4 (DECOR_ADAPT_PIX) requires Feature::AdaptiveColor.
    let info = ImageInfo::new(160, 64, Channels::Rgb, SampleType::U8);
    let mut px = Vec::with_capacity(info.checked_buffer_len().unwrap());
    for y in 0..info.height {
        for x in 0..info.width {
            let g = (((x * 3 + y * 5 + ((x ^ y) & 15)) & 0xFF) as u8)
                .wrapping_add(((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 7) as u8);
            let gs = i32::from(g) - 128;
            let r = (128 + ((48 * gs) >> 5) + ((x + y) & 3) as i32 - 1).clamp(0, 255) as u8;
            let rs = i32::from(r) - 128;
            let b =
                (128 + ((8 * gs + 24 * rs) >> 5) + ((x ^ y) & 3) as i32 - 1).clamp(0, 255) as u8;
            px.extend_from_slice(&[r, g, b]);
        }
    }
    let (layout, lanes, table_raw, group_raw) =
        encode_nsum_case(&info, &px, None, Some(16), 1 << 4);
    assert_eq!(group_raw[0], crate::adapt_color::DECOR_ADAPT_PIX);
    let table =
        AdaptiveModelTable::parse(&table_raw, &info, &layout, lanes, &Unrestricted).unwrap();
    let om = OutMap::new(&info, &layout);
    let mut core = NumericCore::default();
    let mut out = vec![0u8; px.len()];
    // Refused when adaptive_color_allowed == false!
    assert!(matches!(
        table.decode_group(
            &info,
            &layout,
            &om,
            lanes,
            false,
            (160, 64),
            &group_raw,
            &mut out,
            info.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        ),
        Err(Error::Corrupt(_))
    ));
    // Succeeds when adaptive_color_allowed == true!
    table
        .decode_group(
            &info,
            &layout,
            &om,
            lanes,
            true,
            (160, 64),
            &group_raw,
            &mut out,
            info.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        )
        .unwrap();
    assert_eq!(out, px);

    // 2. Reference group (`inter == true`) with P_REF / P_REF_W / P_REF_N.
    let small = ImageInfo::new(65, 21, Channels::Rgb, SampleType::U8);
    let ref_px = synth_pixels(&small, 888);
    let mut cur_px = ref_px.clone();
    // Small localized diff so encoder chooses inter predictors 7..=9.
    for (i, b) in cur_px.iter_mut().enumerate() {
        if i % 97 == 0 {
            *b = b.wrapping_add(1);
        }
    }
    let (layout_i, lanes_i, table_i_raw, group_i_raw) =
        encode_nsum_case(&small, &cur_px, Some(&ref_px), Some(16), 0b0_1111);
    let table_i =
        AdaptiveModelTable::parse(&table_i_raw, &small, &layout_i, lanes_i, &Unrestricted).unwrap();
    let om_i = OutMap::new(&small, &layout_i);
    let mut canvas = ref_px.clone();
    table_i
        .decode_group(
            &small,
            &layout_i,
            &om_i,
            lanes_i,
            false,
            (65, 21),
            &group_i_raw,
            &mut canvas,
            small.row_bytes(),
            true,
            &|| Ok(()),
            &mut core,
        )
        .unwrap();
    assert_eq!(canvas, cur_px);

    // 3. Multi-model table (model_count = 3) with both per_slot_select = 0 and per_slot_select = 1.
    let (_, _, _, _, models) = {
        let cfg = EncodeConfig {
            palette: false,
            allow_rans_v2: false,
            allow_zstd_groups: false,
            stripe_rows: Some(small.height),
            column_groups: Some(0),
            lanes: Some(16),
            ..Default::default()
        };
        let (head, _, _) = crate::v1::encode_parts_ref(
            &ref_px,
            small.row_bytes(),
            &small,
            &cfg,
            None,
            None,
            false,
        )
        .unwrap();
        parse_legacy_head_models(&small, &head)
    };
    let (layout_s, _, _, base_group) = encode_nsum_case(&small, &ref_px, None, Some(16), 0b0_1111);
    let om_s = OutMap::new(&small, &layout_s);
    for per_slot in [false, true] {
        let tbl_raw = encode_nsum_table(
            &layout_s,
            &[models.as_slice(), models.as_slice(), models.as_slice()],
            per_slot,
        )
        .unwrap();
        let tbl =
            AdaptiveModelTable::parse(&tbl_raw, &small, &layout_s, 16, &Unrestricted).unwrap();
        let ids: [u8; 3] = if per_slot { [2, 0, 1] } else { [2, 2, 2] };
        let mut g = Vec::new();
        write_model_select(3, per_slot, 3, &ids, &mut g).unwrap();
        g.extend_from_slice(&base_group);
        let mut dst = vec![0u8; ref_px.len()];
        tbl.decode_group(
            &small,
            &layout_s,
            &om_s,
            16,
            false,
            (65, 21),
            &g,
            &mut dst,
            small.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        )
        .unwrap();
        assert_eq!(dst, ref_px);

        if per_slot {
            // Nonzero unused high bits (bits 6..7 on 3-slot RGB) must be Corrupt.
            let mut bad = g.clone();
            bad[0] |= 0x40;
            assert!(matches!(
                tbl.decode_group(
                    &small,
                    &layout_s,
                    &om_s,
                    16,
                    false,
                    (65, 21),
                    &bad,
                    &mut dst,
                    small.row_bytes(),
                    false,
                    &|| Ok(()),
                    &mut core,
                ),
                Err(Error::Corrupt(_))
            ));
        }
    }
}

#[test]
fn nsum_terminal_state_and_group_corruption_vectors_fail_closed() {
    let info = ImageInfo::new(49, 17, Channels::Rgb, SampleType::U8);
    let px = synth_pixels(&info, 12345);
    let (layout, lanes, table_raw, group_raw) =
        encode_nsum_case(&info, &px, None, Some(16), 0b0_0001);
    let table =
        AdaptiveModelTable::parse(&table_raw, &info, &layout, lanes, &Unrestricted).unwrap();
    let om = OutMap::new(&info, &layout);
    let mut core = NumericCore::default();
    let mut out = vec![0u8; px.len()];

    let decode_one = |body: &[u8], core: &mut NumericCore, out: &mut [u8]| {
        table.decode_group(
            &info,
            &layout,
            &om,
            lanes,
            false,
            (49, 17),
            body,
            out,
            info.row_bytes(),
            false,
            &|| Ok(()),
            core,
        )
    };
    decode_one(&group_raw, &mut core, &mut out).unwrap();
    assert_eq!(out, px);

    // 1. Nonzero unused high nibble on odd row count (17 rows -> 9 pred bytes, high nibble of byte 8).
    {
        let mut bad = group_raw.clone();
        bad[1 + 8] |= 0x10;
        assert!(matches!(
            decode_one(&bad, &mut core, &mut out),
            Err(Error::Corrupt("nonzero unused predictor nibble"))
        ));
    }

    // 2. Flip 1 bit in a singleton `nb == 0` stream's terminal state (`x[0] = 65537 != 65536`)
    //    -> guaranteed `V4 adaptive rANS terminal state mismatch`, AND test non-singleton high-bit flip.
    {
        let gray = ImageInfo::new(16, 4, Channels::Gray, SampleType::U8);
        let g_layout = identity_layout(&gray);
        let mut raw_tbl = vec![0u8, 1];
        raw_tbl.extend_from_slice(&dummy_nsum_model_def(&g_layout, 5, 2, false, 0));
        let g_tbl =
            AdaptiveModelTable::parse(&raw_tbl, &gray, &g_layout, 16, &Unrestricted).unwrap();
        let g_om = OutMap::new(&gray, &g_layout);
        // Valid all-zero singleton group: decor=0, 2 pred bytes (4 rows P_W), 16 states = 65536, word_count = 0.
        let mut g_valid = vec![0u8, 0, 0];
        for _ in 0..16 {
            g_valid.extend_from_slice(&65536u32.to_le_bytes());
        }
        g_valid.push(0); // word_count = 0
        let mut g_out = vec![0xFFu8; 64];
        g_tbl
            .decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_valid,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            )
            .unwrap();
        assert!(g_out.iter().all(|&b| b == 0));

        // Flip bit 0 of lane 0's state (`65536 -> 65537`): decodes sym 0 with freq=M,
        // leaving terminal x[0] == 65537 != 65536 -> must fail with terminal state mismatch!
        let mut g_bad_term = g_valid.clone();
        g_bad_term[3] ^= 1;
        assert!(matches!(
            g_tbl.decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_bad_term,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Corrupt("V4 adaptive rANS terminal state mismatch"))
        ));

        // Flip high bit in real multi-symbol group stream (bit 24 of lane 0 initial state).
        let state_off = 1 + 17usize.div_ceil(2);
        let mut bad = group_raw.clone();
        bad[state_off + 3] ^= 0x01;
        assert!(matches!(
            decode_one(&bad, &mut core, &mut out),
            Err(Error::Corrupt("V4 adaptive rANS terminal state mismatch"))
                | Err(Error::Corrupt("V4 adaptive rANS stream length mismatch"))
                | Err(Error::Corrupt("run past the end of its lane"))
        ));
    }

    // 3. Initial state < 65536 -> Corrupt!
    {
        let state_off = 1 + 17usize.div_ceil(2);
        let mut bad = group_raw.clone();
        bad[state_off..state_off + 4].copy_from_slice(&65535u32.to_le_bytes());
        assert!(matches!(
            decode_one(&bad, &mut core, &mut out),
            Err(Error::Corrupt("bad initial state"))
        ));
    }

    // 4. Append 1 extra trailing u16 word to slot 0 (`wp < word_count`) -> Corrupt!
    {
        let lw = 49usize.div_ceil(lanes);
        let active = active_lanes(&lane_widths(49, lw));
        let wc_off = 1 + 17usize.div_ceil(2) + active * 4;
        let mut r = ByteReader::new(&group_raw[wc_off..]);
        let wc = r.var_usize().unwrap();
        let words_start = wc_off + r.pos;
        let words_end = words_start + wc * 2;
        let mut bad = Vec::new();
        bad.extend_from_slice(&group_raw[..wc_off]);
        put_varint(&mut bad, (wc + 1) as u64);
        bad.extend_from_slice(&group_raw[words_start..words_end]);
        bad.extend_from_slice(&[0u8, 0u8]);
        bad.extend_from_slice(&group_raw[words_end..]);
        assert!(matches!(
            decode_one(&bad, &mut core, &mut out),
            Err(Error::Corrupt("V4 adaptive rANS stream length mismatch"))
        ));
    }

    // 5. Trailing byte after final slot -> Corrupt!
    {
        let mut bad = group_raw.clone();
        bad.push(0x00);
        assert!(matches!(
            decode_one(&bad, &mut core, &mut out),
            Err(Error::Corrupt("V4 adaptive group trailing bytes"))
        ));
    }

    // 6. Cancellation callback runs once per row and aborts immediately on Cancelled.
    {
        let count = core::cell::Cell::new(0usize);
        let err = table.decode_group(
            &info,
            &layout,
            &om,
            lanes,
            false,
            (49, 17),
            &group_raw,
            &mut out,
            info.row_bytes(),
            false,
            &|| {
                let n = count.get() + 1;
                count.set(n);
                if n == 5 {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            },
            &mut core,
        );
        assert!(matches!(err, Err(Error::Cancelled)));
        assert_eq!(count.get(), 5);
    }
}

#[test]
fn cres_roundtrips_all_profiles_layouts_odd_widths_and_simd_perms() {
    use crate::Metadata;
    use cres::{CresConfig, encode_lossless_rans_v2};
    use how_far::NoPulse;

    let synth_photo = |w: usize, h: usize, nch: usize, opaque_alpha: bool| -> Vec<u8> {
        let mut px = vec![0u8; w * h * nch];
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ ((w as u64) << 16) ^ (h as u64);
        let mut next = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * nch;
                let g = (((x * 3 + y * 5) & 255) as u8).wrapping_add((next() & 7) as u8);
                if nch == 1 {
                    px[p] = g;
                } else {
                    let r = g.wrapping_add(19).wrapping_add((next() & 3) as u8);
                    let b = g.wrapping_sub(13).wrapping_add((next() & 3) as u8);
                    px[p] = r;
                    px[p + 1] = g;
                    px[p + 2] = b;
                    if nch == 4 {
                        px[p + 3] = if opaque_alpha && y < h / 2 {
                            255
                        } else if y < (h * 3) / 4 {
                            0
                        } else {
                            ((x * 5 + y * 3) & 255) as u8
                        };
                    }
                }
            }
        }
        px
    };

    // All admitted P_CRES_L8 / P_CRES_L9 presets + single-bucket (0-byte model_select) + k_low=5.
    let configs = [
        CresConfig::l1_compact(),
        CresConfig::balanced_for(Channels::Rgb),
        CresConfig::max_ratio_for(Channels::Rgb),
        CresConfig {
            log_m: 8,
            nctx: 8,
            k_low: 5,
            buckets: 1,
            stripe_rows: 32,
            rans_gain_permille: 0,
        },
        CresConfig {
            log_m: 9,
            nctx: 16,
            k_low: 3,
            buckets: 2,
            stripe_rows: 32,
            rans_gain_permille: 0,
        },
    ];

    let mut files = Vec::new();
    for (ci, &cfg) in configs.iter().enumerate() {
        for &(ch, opaque) in &[
            (Channels::Gray, false),
            (Channels::Rgb, false),
            (Channels::Rgba, true),
            (Channels::Rgba, false),
        ] {
            let (w, h) = (129usize, 65usize);
            let info = ImageInfo::new(w as u32, h as u32, ch, SampleType::U8);
            let px = synth_photo(w, h, ch.count(), opaque);
            let file = encode_lossless_rans_v2(
                crate::ImageRef::packed(&px, &info),
                &Metadata::default(),
                cfg,
                2,
                &NoPulse,
            )
            .unwrap();
            let hdr = crate::header(&file).unwrap();
            assert!(hdr.features.contains(crate::Feature::AdaptiveModels));
            let (got_info, got_px) = crate::decode(&file).unwrap();
            assert_eq!(got_info, info);
            assert_eq!(got_px, px, "cfg[{ci}] ch={ch:?} opaque={opaque}");
            if ci <= 2 {
                files.push((info, px, file));
            }
        }
    }

    // Odd widths (1, 15, 16, 17, 31, 33, 65) across Gray8, RGB8, RGBA8.
    for width in [1usize, 15, 16, 17, 31, 33, 65] {
        for ch in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
            let info = ImageInfo::new(width as u32, 19, ch, SampleType::U8);
            let px = synth_photo(width, 19, ch.count(), true);
            let file = encode_lossless_rans_v2(
                crate::ImageRef::packed(&px, &info),
                &Metadata::default(),
                CresConfig::balanced_for(ch),
                1,
                &NoPulse,
            )
            .unwrap();
            let (_, got) = crate::decode(&file).unwrap();
            assert_eq!(got, px, "width={width} ch={ch:?}");
        }
    }

    // Verify bit-identical decode across every SIMD token permutation & thread counts 1/2/4/8.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (info, expected, file) in &files {
                let (_, got) = crate::decode(file)
                    .unwrap_or_else(|e| panic!("cres decode failed on {perm}: {e}"));
                assert_eq!(&got, expected, "SIMD perm {perm} mismatch on {info:?}");
            }
        });
        assert!(report.permutations_run >= 1);

        for (info, expected, file) in &files {
            for threads in [1usize, 2, 4, 8] {
                let stride = info.row_bytes() + 11;
                let mut out = vec![0x5Au8; stride * info.height as usize];
                crate::decode_into_threads(file, &mut out, stride, threads).unwrap();
                for y in 0..info.height as usize {
                    assert_eq!(
                        &out[y * stride..y * stride + info.row_bytes()],
                        &expected[y * info.row_bytes()..(y + 1) * info.row_bytes()],
                        "threads={threads} row={y}"
                    );
                }
            }
        }
    }
}

#[test]
fn cres_unified_nsum_cres_zstd_hybrid_and_compacted_tags() {
    use crate::Metadata;
    use cres::CresConfig;
    use how_far::NoPulse;

    let (w, h) = (256usize, 192usize);
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let rgb = synth_pixels(&info, 4242);
    let img = crate::ImageRef::packed(&rgb, &info);

    // 0. Auto hybrid helper roundtrip
    let auto_file = cres::encode_lossless_hybrid_rans_v2_zstd(
        img,
        &Metadata::default(),
        CresConfig::balanced_for(Channels::Rgb),
        2,
        crate::v4::zstd_filter::ZstdFilterProfile::Full,
        6,
        &NoPulse,
    )
    .unwrap();
    assert_eq!(crate::decode(&auto_file).unwrap().1, rgb);

    // Build baseline P_NSUM_STD models + P_CRES_L8 models + Zstd candidate for 3 stripes of 64 rows.
    let lowered = crate::ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .tune_lossless(|t| {
            t.lanes = Some(16);
            t.stripe_rows = Some(64);
            t.palette = false;
            t.allow_rans_v2 = false;
            t.allow_zstd_groups = false;
        })
        .lossless_config();
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(&rgb, w * 3, &info, &lowered, &NoPulse).unwrap();
    let bu8 = extract_baseline_u8_head(&info, &raw_head).expect("identity U8 baseline head");
    let rects = vec![(0, 0, w, 64), (0, 64, w, 64), (0, 128, w, 64)];
    let cres_enc =
        cres::encode_parts_rects(img, CresConfig::l1_compact(), &rects, None, 2, &NoPulse).unwrap();

    // Build ONE unified AdaptiveModelTable: model 0 = P_NSUM_STD, models 1..=nb = P_CRES_L8!
    let nb = cres_enc.bucket_count();
    let model_count = 1 + nb;
    let mut table_body = Vec::new();
    table_body.push(TABLE_FLAG_PER_SLOT_SELECT);
    table_body.push(model_count as u8);
    nsum::write_nsum_model_def(&bu8.layout, &bu8.nsum_models, &mut table_body).unwrap();
    cres_enc
        .write_model_defs(&mut table_body, &NoPulse)
        .unwrap();
    let mut adaptive_blob = Vec::new();
    put_varint(&mut adaptive_blob, table_body.len() as u64);
    adaptive_blob.extend_from_slice(&table_body);

    // 1. Single-coder (0-byte tag) unified file mixing P_NSUM_STD (stripe 0) and P_CRES_L8 (stripes 1, 2)!
    {
        let u0 = nsum::repack_legacy_stripe_to_group(
            &imi_units[0],
            3,
            w,
            64,
            16,
            model_count,
            true,
            &[0, 0, 0],
        )
        .unwrap();
        let u1 = cres_enc.group_unit(1, model_count, true, 1).unwrap();
        let u2 = cres_enc.group_unit(2, model_count, true, 1).unwrap();
        let head = build_adaptive_u8_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS,
            16,
            64,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let mut feats = crate::v1::head_features(&info, &head);
        if imi_units[0][0] == crate::adapt_color::DECOR_ADAPT_PIX
            || cres_enc.used_adapt[1]
            || cres_enc.used_adapt[2]
        {
            feats = feats.with(crate::Feature::AdaptiveColor);
        }
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &[u0, u1, u2],
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        let hdr = crate::header(&file).unwrap();
        assert!(hdr.features.contains(crate::Feature::AdaptiveModels));
        assert!(!hdr.features.contains(crate::Feature::ZstdGroups));
        assert_eq!(crate::decode(&file).unwrap().1, rgb);
    }

    // 2. Hybrid 2-coder file (compacted tags 0 = Adaptive [P_NSUM_STD + P_CRES_L8], 1 = Zstd)!
    {
        let u0 = nsum::repack_legacy_stripe_to_group(
            &imi_units[0],
            3,
            w,
            64,
            16,
            model_count,
            true,
            &[0, 0, 0],
        )
        .unwrap();
        let u1 = cres_enc.group_unit(1, model_count, true, 1).unwrap();
        let (_, z2) = crate::v4::zstd_filter::select_group_candidate_rect(
            &rgb[128 * w * 3..],
            w * 3,
            w,
            64,
            Channels::Rgb,
            SampleType::U8,
            crate::v4::zstd_filter::ZstdFilterProfile::Full,
            6,
            &NoPulse,
        )
        .unwrap();
        let units = vec![
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &u0),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_BASELINE, &u1),
            crate::v4::zstd_filter::prefix_tag(crate::v4::GROUP_TAG_ZSTD, &z2),
        ];
        assert_eq!(crate::v4::GROUP_TAG_ZSTD, 1);
        let head = build_adaptive_u8_head(
            &info,
            crate::v1::H_ADAPTIVE_MODELS | crate::v1::H_ZSTD_GROUPS,
            16,
            64,
            0,
            None,
            None,
            None,
            &adaptive_blob,
            None,
        );
        let mut feats = crate::v1::head_features(&info, &head);
        if imi_units[0][0] == crate::adapt_color::DECOR_ADAPT_PIX || cres_enc.used_adapt[1] {
            feats = feats.with(crate::Feature::AdaptiveColor);
        }
        let file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            feats,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        assert_eq!(crate::decode(&file).unwrap().1, rgb);

        #[cfg(feature = "std")]
        {
            let crop = crate::planes::Rect::new(13, 20, 120, 150);
            let mut region = vec![0u8; 120 * 150 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(&file)).unwrap();
            reader.decode_region(crop, &mut region, 120 * 3).unwrap();
            for y in 0..150 {
                let dst_row = &region[y * 120 * 3..(y + 1) * 120 * 3];
                let src_off = (y + 20) * (w * 3) + 13 * 3;
                assert_eq!(dst_row, &rgb[src_off..src_off + 120 * 3]);
            }
        }
    }
}

#[test]
fn cres_gating_unadmitted_profiles_inter_refusal_mixed_l8_l9_and_terminal_checks() {
    use cres::CresConfig;
    use how_far::NoPulse;

    let rgb8 = ImageInfo::new(128, 32, Channels::Rgb, SampleType::U8);
    let layout3 = identity_layout(&rgb8);

    // 1. Unadmitted ClusteredRes configs/profiles fail closed:
    //    (log_m=8, nctx=16), (log_m=8, nctx=4), (log_m=9, nctx=4), cross_channel=0 on RGB8, U16 depth>8.
    assert!(
        CresConfig {
            log_m: 8,
            nctx: 16,
            ..CresConfig::l1_compact()
        }
        .validate()
        .is_err()
    );
    assert!(
        CresConfig {
            log_m: 9,
            nctx: 4,
            ..CresConfig::balanced_for(Channels::Rgb)
        }
        .validate()
        .is_err()
    );
    for (label, scale_code, nctx_code, cross) in [
        ("L8 nctx=16", 0u8, 2u8, true),
        ("L8 nctx=4", 0u8, 0u8, true),
        ("L9 nctx=4", 1u8, 0u8, true),
        ("L8 nctx=8 cross=0 on RGB", 0u8, 1u8, false),
    ] {
        let mdef = raw_model_def(
            1,
            scale_code,
            1,
            0,
            nctx_code,
            true,
            cross,
            false,
            true,
            &[4, 2, 4, 2],
            &[],
            &layout3,
        );
        let mut raw = vec![0u8, 1];
        raw.extend_from_slice(&mdef);
        assert!(
            matches!(
                AdaptiveModelTable::parse(&raw, &rgb8, &layout3, 16, &Unrestricted),
                Err(Error::Unsupported("V4 adaptive model profile"))
            ),
            "expected Unsupported for {label}"
        );
    }
    // Wide ClusteredRes (> 8b, U16) is unadmitted until measured in Step C.4 -> Unsupported!
    {
        let u16_info = ImageInfo::new(64, 32, Channels::Rgb, SampleType::U16);
        let u16_layout = identity_layout(&u16_info);
        let mdef = raw_model_def(
            1,
            1,
            1,
            0,
            1,
            true,
            true,
            false,
            true,
            &[4, 2, 4, 2],
            &[0],
            &u16_layout,
        );
        let mut raw = vec![0u8, 1];
        raw.extend_from_slice(&mdef);
        assert!(matches!(
            AdaptiveModelTable::parse(&raw, &u16_info, &u16_layout, 16, &Unrestricted),
            Err(Error::Unsupported("V4 adaptive model profile"))
        ));
    }

    // 2. Correlated RGB8 image triggers decor == 4 (DECOR_ADAPT_PIX):
    //    adaptive_color_allowed == false must fail with Corrupt; inter == true must fail with Unsupported.
    let mut corr = Vec::with_capacity(128 * 32 * 3);
    for y in 0..32u32 {
        for x in 0..128u32 {
            let g = (((x * 3 + y * 5) & 255) as u8).wrapping_add(((x ^ y) & 3) as u8);
            let gs = i32::from(g) - 128;
            let r = (128 + ((48 * gs) >> 5) + ((x + y) & 1) as i32).clamp(0, 255) as u8;
            let rs = i32::from(r) - 128;
            let b = (128 + ((8 * gs + 24 * rs) >> 5) + ((x ^ y) & 1) as i32).clamp(0, 255) as u8;
            corr.extend_from_slice(&[r, g, b]);
        }
    }
    let img = crate::ImageRef::packed(&corr, &rgb8);
    let rects = vec![(0, 0, 128, 32)];
    let enc_l8 = cres::encode_parts_rects(
        img,
        CresConfig {
            buckets: 1,
            ..CresConfig::l1_compact()
        },
        &rects,
        None,
        1,
        &NoPulse,
    )
    .unwrap();
    assert!(
        enc_l8.used_adapt[0],
        "expected correlated RGB8 to select decor=4"
    );
    let mut tbl_l8_body = vec![0u8, 1];
    enc_l8.write_model_defs(&mut tbl_l8_body, &NoPulse).unwrap();
    let tbl_l8 =
        AdaptiveModelTable::parse(&tbl_l8_body, &rgb8, &layout3, 16, &Unrestricted).unwrap();
    assert_eq!(tbl_l8.models[0].profile(), AdmittedProfile::ClusteredResL8);
    assert!(!tbl_l8.supports_inter());
    let grp_l8 = enc_l8.group_unit(0, 1, false, 0).unwrap();
    let om3 = OutMap::new(&rgb8, &layout3);
    let mut core = NumericCore::default();
    let mut out = vec![0u8; corr.len()];
    // Missing Feature::AdaptiveColor -> Corrupt!
    assert!(matches!(
        tbl_l8.decode_group(
            &rgb8,
            &layout3,
            &om3,
            16,
            false,
            (128, 32),
            &grp_l8,
            &mut out,
            rgb8.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        ),
        Err(Error::Corrupt(
            "adaptive color stripe without the feature adaptive_color"
        ))
    ));
    // inter == true on P_CRES -> Unsupported!
    assert!(matches!(
        tbl_l8.decode_group(
            &rgb8,
            &layout3,
            &om3,
            16,
            true,
            (128, 32),
            &grp_l8,
            &mut out,
            rgb8.row_bytes(),
            true,
            &|| Ok(()),
            &mut core,
        ),
        Err(Error::Unsupported("V4 alternate reference groups"))
    ));
    // Valid decode with adaptive_color_allowed = true!
    tbl_l8
        .decode_group(
            &rgb8,
            &layout3,
            &om3,
            16,
            true,
            (128, 32),
            &grp_l8,
            &mut out,
            rgb8.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        )
        .unwrap();
    assert_eq!(out, corr);

    // 3. Heterogeneous P_CRES_L8 (model 0) + P_CRES_L9 (model 1) selected in the SAME group
    //    must decode cleanly without panicking (safe per-slot fallback).
    let enc_l9 = cres::encode_parts_rects(
        img,
        CresConfig {
            buckets: 1,
            ..CresConfig::balanced_for(Channels::Rgb)
        },
        &rects,
        None,
        1,
        &NoPulse,
    )
    .unwrap();
    let mut mixed_body = vec![TABLE_FLAG_PER_SLOT_SELECT, 2];
    enc_l8.write_model_defs(&mut mixed_body, &NoPulse).unwrap();
    enc_l9.write_model_defs(&mut mixed_body, &NoPulse).unwrap();
    let mixed_tbl =
        AdaptiveModelTable::parse(&mixed_body, &rgb8, &layout3, 16, &Unrestricted).unwrap();
    assert_eq!(
        mixed_tbl.models[0].profile(),
        AdmittedProfile::ClusteredResL8
    );
    assert_eq!(
        mixed_tbl.models[1].profile(),
        AdmittedProfile::ClusteredResL9
    );
    let mut g_l9 = Vec::new();
    write_model_select(2, true, 3, &[1, 1, 1], &mut g_l9).unwrap();
    g_l9.extend_from_slice(&enc_l9.bodies[0]);
    out.fill(0);
    mixed_tbl
        .decode_group(
            &rgb8,
            &layout3,
            &om3,
            16,
            true,
            (128, 32),
            &g_l9,
            &mut out,
            rgb8.row_bytes(),
            false,
            &|| Ok(()),
            &mut core,
        )
        .unwrap();
    assert_eq!(out, corr);
    // Craft a real heterogeneous [0, 1, 0] group where slots 0 & 2 use L8 streams and slot 1 uses L9!
    {
        let mut r8 = ByteReader::new(&enc_l8.bodies[0]);
        let mut r9 = ByteReader::new(&enc_l9.bodies[0]);
        let d8 = r8.u8().unwrap();
        let d9 = r9.u8().unwrap();
        if d8 == d9 {
            let aw8 = if d8 == crate::adapt_color::DECOR_ADAPT_PIX {
                Some(crate::adapt_color::AdaptWeights::read_from(&mut r8, 16).unwrap())
            } else {
                None
            };
            let _aw9 = if d9 == crate::adapt_color::DECOR_ADAPT_PIX {
                Some(crate::adapt_color::AdaptWeights::read_from(&mut r9, 16).unwrap())
            } else {
                None
            };
            let pred_bytes = 31usize.div_ceil(2);
            let split_slots = |body: &[u8], r: &mut ByteReader<'_>| -> [Vec<u8>; 3] {
                core::array::from_fn(|_| {
                    let start = r.pos;
                    let _ = r.bytes(pred_bytes).unwrap();
                    let _ = r.bytes(16 * 4).unwrap();
                    let nw = r.var_usize().unwrap();
                    let _ = r.bytes(nw * 2).unwrap();
                    body[start..r.pos].to_vec()
                })
            };
            let s8 = split_slots(&enc_l8.bodies[0], &mut r8);
            let s9 = split_slots(&enc_l9.bodies[0], &mut r9);
            let mut hetero = Vec::new();
            write_model_select(2, true, 3, &[0, 1, 0], &mut hetero).unwrap();
            hetero.push(d8);
            if let Some(ref aw) = aw8 {
                aw.write_to(&mut hetero, 16);
            }
            hetero.extend_from_slice(&s8[0]);
            hetero.extend_from_slice(&s9[1]);
            hetero.extend_from_slice(&s8[2]);
            out.fill(0);
            mixed_tbl
                .decode_group(
                    &rgb8,
                    &layout3,
                    &om3,
                    16,
                    true,
                    (128, 32),
                    &hetero,
                    &mut out,
                    rgb8.row_bytes(),
                    false,
                    &|| Ok(()),
                    &mut core,
                )
                .unwrap();
            assert_eq!(out, corr);
        }
    }

    // 4. Mixed-family slots (model 0 = P_NSUM_STD, model 1 = P_CRES_L8, slot_ids = [0, 1, 1]) -> Unsupported!
    {
        let mut fam_body = vec![TABLE_FLAG_PER_SLOT_SELECT, 2];
        fam_body.extend_from_slice(&dummy_nsum_model_def(&layout3, 5, 2, true, 0));
        enc_l8.write_model_defs(&mut fam_body, &NoPulse).unwrap();
        let fam_tbl =
            AdaptiveModelTable::parse(&fam_body, &rgb8, &layout3, 16, &Unrestricted).unwrap();
        let mut bad_g = Vec::new();
        write_model_select(2, true, 3, &[0, 1, 1], &mut bad_g).unwrap();
        bad_g.extend_from_slice(&enc_l8.bodies[0]);
        assert!(matches!(
            fam_tbl.decode_group(
                &rgb8,
                &layout3,
                &om3,
                16,
                true,
                (128, 32),
                &bad_g,
                &mut out,
                rgb8.row_bytes(),
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Unsupported(
                "V4 adaptive mixed-family slots in group"
            ))
        ));
    }

    // 5. P_CRES strict terminal-state validation (singleton 1-bit flip -> x != 65536, trailing byte, bad decor).
    {
        let gray = ImageInfo::new(16, 4, Channels::Gray, SampleType::U8);
        let g_layout = identity_layout(&gray);
        let mdef = raw_model_def(
            1,
            0,
            1,
            0,
            1,
            true,
            false,
            false,
            true,
            &[3, 2, 3, 2],
            &[],
            &g_layout,
        );
        let mut raw_tbl = vec![0u8, 1];
        raw_tbl.extend_from_slice(&mdef);
        let g_tbl =
            AdaptiveModelTable::parse(&raw_tbl, &gray, &g_layout, 16, &Unrestricted).unwrap();
        let g_om = OutMap::new(&gray, &g_layout);
        // Valid all-zero singleton group: decor=0, 2 pred bytes (3 rows dy=1..4 -> 2 bytes, high nibble of byte 1 is 0),
        // 16 LE u32 states = 65536, word_count = 0.
        let mut g_valid = vec![0u8, 0, 0];
        for _ in 0..16 {
            g_valid.extend_from_slice(&65536u32.to_le_bytes());
        }
        g_valid.push(0); // word_count = 0
        let mut g_out = vec![0xFFu8; 64];
        g_tbl
            .decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_valid,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            )
            .unwrap();
        assert!(g_out.iter().all(|&b| b == 0));

        // 1-bit flip in lane 0 terminal state (65536 -> 65537) -> terminal state mismatch!
        let mut g_bad_term = g_valid.clone();
        g_bad_term[3] ^= 1;
        assert!(matches!(
            g_tbl.decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_bad_term,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Corrupt("V4 adaptive rANS terminal state mismatch"))
        ));

        // Nonzero unused high nibble in per-row predictors (rows=4 -> 3 nibbles, high nibble of byte 1 must be 0)!
        let mut g_bad_nib = g_valid.clone();
        g_bad_nib[2] |= 0x10;
        assert!(matches!(
            g_tbl.decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_bad_nib,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Corrupt("nonzero unused predictor nibble"))
        ));

        // Trailing word (word_count = 1, 2 zero bytes) -> word count mismatch!
        let mut g_extra_word = g_valid.clone();
        let last = g_extra_word.len() - 1;
        g_extra_word[last] = 1;
        g_extra_word.extend_from_slice(&[0, 0]);
        assert!(matches!(
            g_tbl.decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_extra_word,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Corrupt("V4 adaptive rANS word count mismatch"))
        ));

        // Trailing byte after slot -> group trailing bytes!
        let mut g_trail = g_valid.clone();
        g_trail.push(0);
        assert!(matches!(
            g_tbl.decode_group(
                &gray,
                &g_layout,
                &g_om,
                16,
                false,
                (16, 4),
                &g_trail,
                &mut g_out,
                16,
                false,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Corrupt("V4 adaptive group trailing bytes"))
        ));
    }

    // 6. H_ADAPTIVE_MODELS + H_QUICK or in V3 header must fail closed;
    //    opaque-alpha MapMode::Const + H_PALETTE/template special stripes under
    //    H_ADAPTIVE_MODELS must roundtrip cleanly and reject non-zero model_id on special stripes.
    {
        for (v4, present) in [
            (false, crate::v1::H_ADAPTIVE_MODELS),
            (true, crate::v1::H_QUICK | crate::v1::H_ADAPTIVE_MODELS),
        ] {
            let mut head = Vec::new();
            put_varint(&mut head, present);
            head.extend_from_slice(&[16, 32, 0]);
            let res = crate::v1::parse_head_root(
                rgb8.clone(),
                &mut ByteReader::new(&head),
                &crate::parse::limits::Structure,
                crate::supported_features(),
                v4,
            );
            assert!(
                res.is_err(),
                "expected error for v4={v4} present={present:#x}"
            );
        }

        // Opaque-alpha RGBA8 with MapMode::Const(255) + mixed template-palette & P_CRES stripes.
        let mix_info = ImageInfo::new(512, 128, Channels::Rgba, SampleType::U8);
        let mut mix_px = vec![0u8; 512 * 128 * 4];
        let mut s = 0x1234_5678_9abc_def0u64;
        for y in 0..128usize {
            for x in 0..512usize {
                let p = (y * 512 + x) * 4;
                if y < 64 {
                    // Top stripe: photographic noise
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let g = (((x * 3 + y * 5) & 255) as u8).wrapping_add((s & 7) as u8);
                    mix_px[p] = g.wrapping_add(11).wrapping_add(((s >> 8) & 3) as u8);
                    mix_px[p + 1] = g;
                    mix_px[p + 2] = g.wrapping_sub(9).wrapping_add(((s >> 12) & 3) as u8);
                    mix_px[p + 3] = 255;
                } else {
                    // Bottom stripe: 4-color UI block (template/palette territory)
                    let idx = ((x / 16) ^ (y / 8)) & 3;
                    let c = match idx {
                        0 => [240, 240, 240],
                        1 => [30, 60, 120],
                        2 => [200, 50, 40],
                        _ => [20, 20, 20],
                    };
                    mix_px[p..p + 3].copy_from_slice(&c);
                    mix_px[p + 3] = 255;
                }
            }
        }
        let mix_file = crate::ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.stripe_rows = Some(64);
                t.allow_zstd_groups = false;
            })
            .encode_samples(
                crate::ImageRef::packed(&mix_px, &mix_info),
                &crate::Metadata::default(),
            )
            .unwrap();
        let mhdr = crate::header(&mix_file).unwrap();
        assert!(mhdr.features.contains(crate::Feature::AdaptiveModels));
        assert_eq!(crate::decode(&mix_file).unwrap().1, mix_px);

        // Special stripe with nonzero model_id must be rejected as Corrupt.
        let mut bad_special = Vec::new();
        write_model_select(2, true, 3, &[1, 0, 0], &mut bad_special).unwrap();
        bad_special.push(crate::v1::PAL_STRIPE);
        assert!(matches!(
            mixed_tbl.split_special_stripe(3, &bad_special),
            Err(Error::Corrupt(
                "V4 adaptive special stripe requires model_id 0"
            ))
        ));
    }
}

#[test]
fn nctx_profile_admission_inter_refusal_and_16k_inline_cap() {
    // 1. P_NCTX_U8 admitted on U8 Gray/RGB/RGBA; P_NCTX_U16 admitted on U16/F16 Gray/RGB/RGBA.
    for ch in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
        let info8 = ImageInfo::new(32, 16, ch, SampleType::U8);
        let lay8 = Layout::new(ch, vec![ChannelMap::identity(8); ch.count()]);
        for flags in [0u8, TABLE_FLAG_ALLOW_CONST_SLOT] {
            let mut raw8 = vec![flags, 1];
            nctx::write_nctx_model_def(true, &mut raw8);
            let tbl8 = AdaptiveModelTable::parse(&raw8, &info8, &lay8, 16, &Unrestricted).unwrap();
            assert_eq!(tbl8.models.len(), 1);
            assert_eq!(tbl8.models[0].profile(), AdmittedProfile::NorthOnlyU8);
            assert_eq!(tbl8.allow_const_slot, flags != 0);
            assert!(tbl8.has_nctx());
            assert!(!tbl8.supports_inter());
            assert_eq!(tbl8.expanded_lut_bytes, 0);
        }
        let mut raw8 = vec![TABLE_FLAG_ALLOW_CONST_SLOT, 1];
        nctx::write_nctx_model_def(true, &mut raw8);
        let tbl8 = AdaptiveModelTable::parse(&raw8, &info8, &lay8, 16, &Unrestricted).unwrap();

        // Inter reference group on NorthOnly must be refused with Unsupported.
        let om8 = OutMap::new(&info8, &lay8);
        let mut out8 = vec![0u8; 32 * 16 * ch.count()];
        let mut core = NumericCore::default();
        assert!(matches!(
            tbl8.decode_group(
                &info8,
                &lay8,
                &om8,
                16,
                false,
                (32, 16),
                &[0u8],
                &mut out8,
                32 * ch.count(),
                true,
                &|| Ok(()),
                &mut core,
            ),
            Err(Error::Unsupported("V4 alternate reference groups"))
        ));

        for st in [SampleType::U16, SampleType::F16] {
            let info16 = ImageInfo::new(32, 16, ch, st);
            let lay16 = Layout::new(ch, vec![ChannelMap::identity(16); ch.count()]);
            let mut raw16 = vec![0u8, 1];
            nctx::write_nctx_model_def(false, &mut raw16);
            let tbl16 =
                AdaptiveModelTable::parse(&raw16, &info16, &lay16, 16, &Unrestricted).unwrap();
            assert_eq!(tbl16.models[0].profile(), AdmittedProfile::NorthOnlyU16);
            assert!(tbl16.has_nctx());
            assert!(!tbl16.supports_inter());
        }
    }

    // 2. Unadmitted wide/mismatched NorthOnly profiles return Unsupported.
    let info32 = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U32);
    let lay32 = Layout::new(Channels::Rgb, vec![ChannelMap::identity(32); 3]);
    let mut raw32 = vec![0u8, 1];
    nctx::write_nctx_model_def(false, &mut raw32);
    assert!(matches!(
        AdaptiveModelTable::parse(&raw32, &info32, &lay32, 16, &Unrestricted),
        Err(Error::Unsupported("V4 adaptive model profile"))
    ));
    // P_NCTX_U16 with wrong token params (k=2, m=1 instead of k=4, m=2) -> Unsupported.
    let info16 = ImageInfo::new(16, 16, Channels::Gray, SampleType::U16);
    let lay16 = Layout::new(Channels::Gray, vec![ChannelMap::identity(16)]);
    let h0_nctx = 2 | (1 << 3) | (2 << 5) | (1 << 7);
    let bad_tok = vec![0u8, 1, h0_nctx, 1 << 5, 2, 1, 0];
    assert!(matches!(
        AdaptiveModelTable::parse(&bad_tok, &info16, &lay16, 16, &Unrestricted),
        Err(Error::Unsupported("V4 adaptive model profile"))
    ));
    // Custom thresh_mode = 1 -> Unsupported.
    let custom_th = vec![0u8, 1, h0_nctx, (1 << 4) | (1 << 5), 1, 1, 8, 32];
    let info8 = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let lay8 = Layout::new(Channels::Gray, vec![ChannelMap::identity(8)]);
    assert!(matches!(
        AdaptiveModelTable::parse(&custom_th, &info8, &lay8, 16, &Unrestricted),
        Err(Error::Unsupported("V4 adaptive model profile"))
    ));
    // Retired feature 37 (1 << 37) is no longer recognized by Features::from_bits.
    assert!(crate::parse::header::Features::from_bits(1u64 << 37).is_none());
}
