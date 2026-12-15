//! Tier-1 V4 lossless fixtures: rANS V2, Zstd filter groups, shared Zstd
//! dictionaries, RGBA8 alpha zero-runs, Gray8, U16/F16 wide-split, 512x512
//! RGBA F16 byte-cap splitting, and multi-coder hybrid group-tag framing.

use super::*;
use imij::{DecodeSpeed, Feature};

fn photo_u8(w: usize, h: usize, nch: usize, with_alpha_bands: bool) -> Vec<u8> {
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u32 = || -> u32 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    };
    let mut field = vec![0i32; w * h];
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let base =
                128.0 + 55.0 * (fx * 5.3 + fy * 3.7).sin() + 35.0 * (fx * 11.1 - fy * 8.9).cos();
            let env = (0.5 + 0.5 * ((fx * 4.0).sin() * (fy * 3.0).cos())).powi(2);
            let u1 = (next_u32() & 255) as f32 / 256.0;
            let u2 = (next_u32() & 255) as f32 / 256.0;
            let lap = (u1 * u1 - u2 * u2) * (1.5 + 36.0 * env);
            field[y * w + x] = (base + lap).round().clamp(16.0, 240.0) as i32;
        }
    }
    let mut px = Vec::with_capacity(w * h * nch);
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let g = field[y * w + x];
            if nch == 1 {
                px.push(g as u8);
            } else {
                let fx = x as f32 / w as f32;
                let u1 = ((next_u32() & 63) as i32) - ((next_u32() & 63) as i32);
                let u2 = ((next_u32() & 63) as i32) - ((next_u32() & 63) as i32);
                let env = if (x / 64 + y / 64) % 2 == 0 { 1 } else { 8 };
                let r = (g + (28.0 * (fx * 3.1 + fy * 2.3).cos()) as i32 + (u1 * env) / 32)
                    .clamp(0, 255) as u8;
                let b = (g - (24.0 * (fx * 2.7 - fy * 4.1).sin()) as i32 + (u2 * env) / 32)
                    .clamp(0, 255) as u8;
                if nch == 3 {
                    px.extend_from_slice(&[r, g as u8, b]);
                } else if with_alpha_bands && (x < 64 || x + 64 >= w) && (64..192).contains(&y) {
                    px.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let a = if !with_alpha_bands || y < 32 {
                        255
                    } else {
                        ((g + ((x * 3 + y * 5) & 31) as i32) & 255) as u8
                    };
                    px.extend_from_slice(&[r, g as u8, b, a]);
                }
            }
        }
    }
    px
}

fn ui_u8(w: usize, h: usize, nch: usize, opaque: bool) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * nch);
    for y in 0..h {
        for x in 0..w {
            let panel = ((x / 32) + (y / 24)) % 4;
            let border = x % 32 == 0 || y % 24 == 0;
            let glyph = (x % 32 >= 6 && x % 32 <= 22)
                && (y % 24 >= 6 && y % 24 <= 16)
                && (((x ^ y) & 3) == 0);
            let rgba = if border {
                [30, 34, 42, 255]
            } else if glyph {
                [245, 245, 250, 255]
            } else {
                match panel {
                    0 => [24, 28, 36, 255],
                    1 => [36, 44, 58, if opaque { 255 } else { 220 }],
                    2 => [18, 92, 168, if opaque { 255 } else { 240 }],
                    _ => [240, 242, 246, 255],
                }
            };
            match nch {
                1 => px.push(rgba[1]),
                3 => px.extend_from_slice(&rgba[..3]),
                _ => px.extend_from_slice(&rgba),
            }
        }
    }
    px
}

fn repeating_stripes_rgb8(w: usize, h: usize) -> Vec<u8> {
    let tile_h = 16usize;
    let mut tile = vec![0u8; w * tile_h * 3];
    let mut s = 0x517c_c1b7_2722_0a95_u64;
    for p in tile.as_chunks_mut::<3>().0 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        p[0] = (v >> 48) as u8;
        p[1] = (v >> 40) as u8;
        p[2] = (v >> 32) as u8;
    }
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let stripe = y / tile_h;
        let ly = y % tile_h;
        let shift = (stripe * 7) % w;
        for x in 0..w {
            let sx = (x + shift) % w;
            let off = (ly * w + sx) * 3;
            px.extend_from_slice(&tile[off..off + 3]);
        }
    }
    px
}

fn structured_wide16(w: usize, h: usize, nch: usize, f16_like: bool) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * nch * 2);
    for y in 0..h {
        for x in 0..w {
            let tile = ((x / 16) + (y / 16)) & 7;
            let base: u16 = if f16_like {
                0x3800 + (tile as u16) * 0x0120 + ((x & 15) as u16) * 4
            } else {
                (tile as u16) * 7000 + ((x & 15) as u16) * 19 + ((y & 15) as u16) * 11
            };
            for c in 0..nch {
                let v = base.wrapping_add((c as u16) * 0x0081);
                px.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    px
}

fn hud_glow_rgba_f16_512() -> Vec<u8> {
    let (w, h) = (512usize, 512usize);
    let mut px = Vec::with_capacity(w * h * 8);
    let to_f16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = (bits & 0x007f_ffff) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (frac as u16)
        }
    };
    for y in 0..h {
        let fy = y as f32 / h as f32 - 0.5;
        for x in 0..w {
            let fx = x as f32 / w as f32 - 0.5;
            let ring = (-(((fx * fx + fy * fy).sqrt() - 0.32) * 18.0).powi(2)).exp();
            let glow = ring * 8.5;
            for v in [
                glow * 0.35,
                glow * 0.85,
                glow * 1.25,
                (ring * 0.95).clamp(0.0, 1.0),
            ] {
                px.extend_from_slice(&to_f16(v).to_le_bytes());
            }
        }
    }
    px
}

fn save_tier1(
    f: &mut Fixtures<'_>,
    name: &str,
    info: &ImageInfo,
    px: &[u8],
    cfg: &ImiEncoderConfig,
    require: Option<Feature>,
) {
    let enc = cfg
        .encode_samples(
            imij::ImageRef::new(px, info.row_bytes(), info),
            &Metadata::default(),
        )
        .unwrap_or_else(|e| panic!("{name}: encode failed: {e:?}"));
    if let Some(feat) = require {
        let feats = imij::header(&enc).unwrap().features;
        assert!(
            feats.contains(feat),
            "{name}: expected feature {feat:?}, got {feats:?}"
        );
    }
    f.save(name, info, px, enc, true);
}

pub(super) fn append(f: &mut Fixtures<'_>) {
    let def = ImiEncoderConfig::lossless();
    let fast = ImiEncoderConfig::lossless().with_decode_speed(DecodeSpeed::Fast);
    let compact = ImiEncoderConfig::lossless().with_effort(10.0);

    // 1. rANS V2 across RGB8, RGBA8 (with zero-run & semi-transparent alpha), Gray8, Fast & Compact
    let p_rgb_info = ImageInfo::new(513, 257, Channels::Rgb, SampleType::U8);
    let p_rgb = photo_u8(513, 257, 3, false);
    save_tier1(
        f,
        "tier1-rans-rgb8-bal",
        &p_rgb_info,
        &p_rgb,
        &def,
        Some(Feature::AdaptiveModels),
    );
    save_tier1(
        f,
        "tier1-rans-rgb8-fast",
        &p_rgb_info,
        &p_rgb,
        &fast,
        Some(Feature::AdaptiveModels),
    );

    let p_rgba_info = ImageInfo::new(513, 257, Channels::Rgba, SampleType::U8);
    let p_rgba = photo_u8(513, 257, 4, true);
    save_tier1(
        f,
        "tier1-rans-rgba8-bal",
        &p_rgba_info,
        &p_rgba,
        &def,
        Some(Feature::AdaptiveModels),
    );
    save_tier1(
        f,
        "tier1-rans-rgba8-compact",
        &p_rgba_info,
        &p_rgba,
        &compact,
        Some(Feature::AdaptiveModels),
    );

    let p_gray_info = ImageInfo::new(513, 513, Channels::Gray, SampleType::U8);
    let p_gray = photo_u8(513, 513, 1, false);
    save_tier1(
        f,
        "tier1-rans-gray8-bal",
        &p_gray_info,
        &p_gray,
        &def,
        Some(Feature::AdaptiveModels),
    );

    // 2. Zstd filter groups across RGB8, RGBA8 (opaque expand & alpha), Gray8, U16, F16
    let u_rgb_info = ImageInfo::new(257, 193, Channels::Rgb, SampleType::U8);
    save_tier1(
        f,
        "tier1-zstd-rgb8-ui",
        &u_rgb_info,
        &ui_u8(257, 193, 3, true),
        &def,
        Some(Feature::ZstdGroups),
    );

    let u_rgba_info = ImageInfo::new(257, 193, Channels::Rgba, SampleType::U8);
    save_tier1(
        f,
        "tier1-zstd-rgba8-ui-alpha",
        &u_rgba_info,
        &ui_u8(257, 193, 4, false),
        &def,
        Some(Feature::ZstdGroups),
    );
    save_tier1(
        f,
        "tier1-zstd-rgba8-ui-opaque",
        &u_rgba_info,
        &ui_u8(257, 193, 4, true),
        &def,
        Some(Feature::ZstdGroups),
    );

    let u_gray_info = ImageInfo::new(257, 193, Channels::Gray, SampleType::U8);
    save_tier1(
        f,
        "tier1-zstd-gray8-ui",
        &u_gray_info,
        &ui_u8(257, 193, 1, true),
        &def,
        Some(Feature::ZstdGroups),
    );

    // 3. Shared Zstd dictionary (`Feature::ZstdDict`)
    let d_info = ImageInfo::new(256, 256, Channels::Rgb, SampleType::U8);
    let d_cfg = ImiEncoderConfig::lossless().tune_lossless(|t| t.set_stripe_rows(Some(16)));
    save_tier1(
        f,
        "tier1-zstd-dict-rgb8",
        &d_info,
        &repeating_stripes_rgb8(256, 256),
        &d_cfg,
        Some(Feature::ZstdDict),
    );

    // 4. U16 / F16 wide-split Zstd + 512x512 RGBA F16 byte-cap split
    let u16_rgb_info = ImageInfo::new(129, 97, Channels::Rgb, SampleType::U16);
    save_tier1(
        f,
        "tier1-zstd-u16-rgb",
        &u16_rgb_info,
        &structured_wide16(129, 97, 3, false),
        &def,
        Some(Feature::ZstdGroups),
    );
    let u16_gray_info = ImageInfo::new(129, 97, Channels::Gray, SampleType::U16);
    save_tier1(
        f,
        "tier1-zstd-u16-gray",
        &u16_gray_info,
        &structured_wide16(129, 97, 1, false),
        &def,
        Some(Feature::ZstdGroups),
    );
    let f16_rgb_info = ImageInfo::new(129, 97, Channels::Rgb, SampleType::F16);
    save_tier1(
        f,
        "tier1-zstd-f16-rgb",
        &f16_rgb_info,
        &structured_wide16(129, 97, 3, true),
        &def,
        Some(Feature::ZstdGroups),
    );
    let f16_512_info = ImageInfo::new(512, 512, Channels::Rgba, SampleType::F16);
    save_tier1(
        f,
        "tier1-f16-rgba-512",
        &f16_512_info,
        &hud_glow_rgba_f16_512(),
        &def,
        None,
    );

    // 5. Multi-coder hybrid stream (1-byte group tag mixing AdaptiveModels + ZstdGroups)
    let hyb_info = ImageInfo::new(513, 384, Channels::Rgb, SampleType::U8);
    let mut hyb_px = photo_u8(513, 256, 3, false);
    hyb_px.extend_from_slice(&ui_u8(513, 128, 3, true));
    let hyb_cfg = ImiEncoderConfig::lossless().tune_lossless(|t| t.set_stripe_rows(Some(64)));
    let hyb_enc = hyb_cfg
        .encode_samples(
            imij::ImageRef::new(&hyb_px, hyb_info.row_bytes(), &hyb_info),
            &Metadata::default(),
        )
        .unwrap();
    let hyb_feats = imij::header(&hyb_enc).unwrap().features;
    assert!(
        hyb_feats.contains(Feature::AdaptiveModels) && hyb_feats.contains(Feature::ZstdGroups),
        "tier1-hybrid-mixed-rgb8: expected AdaptiveModels+ZstdGroups, got {hyb_feats:?}"
    );
    f.save("tier1-hybrid-mixed-rgb8", &hyb_info, &hyb_px, hyb_enc, true);
}

pub(super) fn generate(dir: &Path) {
    let mut f = Fixtures::new(dir);
    append(&mut f);
    f.finish();
}
