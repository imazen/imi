//! Independent clean-room V4 Tag 1 (Zstd filter groups) and Tag 2 (Fast-LZ
//! groups) decoder written strictly from `SPEC_V4.md` Section 12 (and `SPEC.md`
//! §1.0, RFC 8878 via `zenzstd`, `misa77`, and MinLZ v1.1 `SPEC.md`).
//!
//! Shares ZERO container, setup, framing, admission, or byte-filter code with
//! `imij`. Decodes every positive conformance vector from raw `.imi` bytes and
//! checks exact pixel XXH3-128, and verifies every negative vector rejects with
//! the spec-defined error class (`Corrupt`, `Unsupported`, `TooLarge`).
#![forbid(unsafe_code)]

mod common;
#[path = "../common/v4_byte_filter_manifest.rs"]
mod manifest;
mod tag1;
mod tag2;

use common::*;
#[cfg(not(feature = "extended"))]
use manifest::NegError;
use manifest::{INTER_NEG_VECTORS, INTER_POS_VECTORS, NEG_VECTORS, POS_VECTORS};
use tag1::{decode_t1_group, parse_shared_zstd_context};
use tag2::decode_t2_group;
use xxhash_rust::xxh3::xxh3_128;

// =========================================================================
// Complete V4 standalone numeric file decoder (SPEC.md §1.0 + SPEC_V4.md §12)
// =========================================================================

pub fn decode_v4_filter_image(file: &[u8]) -> Result<DecodedImage, OracleErr> {
    decode_v4_filter_image_with_ref(file, None)
}

pub fn decode_v4_filter_image_with_ref(
    file: &[u8],
    reference: Option<&[u8]>,
) -> Result<DecodedImage, OracleErr> {
    let mut r = Cursor::new(file);
    if r.bytes(8)? != SIGNATURE {
        return Err(corrupt("bad IMIJ signature"));
    }
    let hlen = r.uvar_usize()?;
    let hbytes = r.bytes(hlen)?;
    let mut hr = Cursor::new(hbytes);
    let version = hr.u8()?;
    if version != 4 {
        return Err(unsupported("only V4 supported by Section 12 oracle"));
    }
    let hp = hr.uvarint()?;
    if (hp & !0x1ff) != 0 {
        return Err(unsupported("unknown header present bit"));
    }
    let features = if (hp & (1 << 2)) != 0 {
        hr.uvarint()?
    } else {
        0
    };
    if (features >> 39) != 0 {
        return Err(unsupported("unknown outer feature bit >= 39"));
    }
    let coding = if (hp & (1 << 0)) != 0 { hr.u8()? } else { 0 };
    if coding != 0 {
        return Err(unsupported("non-lossless coding"));
    }
    let sample_code = if (hp & (1 << 1)) != 0 { hr.u8()? } else { 0 };
    let channels_code = if (hp & (1 << 3)) != 0 { hr.u8()? } else { 3 };
    if (hp & (1 << 4)) != 0 {
        let _orient = hr.u8()?;
    }
    if (hp & (1 << 5)) != 0 {
        let _speed = hr.u8()?;
    }
    if (hp & (1 << 6)) != 0 {
        let _cicp = hr.bytes(4)?;
    }
    let ch = channel_count(channels_code)?;
    let sb = sample_bytes(sample_code)?;
    if (hp & (1 << 7)) != 0 {
        let _bits = hr.bytes(ch)?;
    }
    if (hp & (1 << 8)) != 0 {
        let _alpha = hr.u8()?;
    }
    let width = u32::try_from(hr.uvarint()?).map_err(|_| too_large("width overflow"))?;
    let height = u32::try_from(hr.uvarint()?).map_err(|_| too_large("height overflow"))?;
    if width == 0 || height == 0 {
        return Err(corrupt("zero dimension"));
    }
    if !cfg!(feature = "extended") && is_extended_sample(sample_code) {
        return Err(unsupported("extended sample in baseline build"));
    }
    if matches!(sample_code, 6 | 7) && (features & FEAT_SIGNED_SAMPLES) == 0 {
        return Err(corrupt("signed sample without signed_samples feature"));
    }
    if matches!(sample_code, 8..=10) && (features & FEAT_WIDE_SAMPLES) == 0 {
        return Err(corrupt("64-bit sample without wide_samples feature"));
    }
    if matches!(channels_code, 5..=8) && (features & FEAT_PIXEL_MODELS) == 0 {
        return Err(corrupt("native pixel model without pixel_models feature"));
    }

    // Locate DATA chunk.
    let mut data_payload: Option<&[u8]> = None;
    while r.remaining() > 0 {
        let tag = r.bytes(4)?;
        let len_p1 = r.uvar_usize()?;
        if len_p1 == 0 {
            return Err(unsupported("open chunk not used in conformance vectors"));
        }
        let body = r.bytes(len_p1 - 1)?;
        if tag == b"DATA" {
            data_payload = Some(body);
        }
    }
    let data = data_payload.ok_or(corrupt("missing DATA chunk"))?;

    // Parse V4 DATA setup (SPEC_V4.md §2.1 & §12.1).
    let mut dr = Cursor::new(data);
    let setup_len = dr.uvar_usize()?;
    let setup_bytes = dr.bytes(setup_len)?;
    let mut sr = Cursor::new(setup_bytes);
    let tile_cols = u32::try_from(sr.uvarint()?).map_err(|_| too_large("tile_cols"))?;
    let tile_rows = u32::try_from(sr.uvarint()?).map_err(|_| too_large("tile_rows"))?;
    let tile_order = sr.uvarint()?;
    let obj_integrity = sr.uvarint()?;
    if tile_cols == 0 || tile_rows == 0 || tile_order > 1 || obj_integrity > 2 {
        return Err(corrupt("invalid V4 spatial/integrity header"));
    }
    if obj_integrity != 0 {
        return Err(unsupported(
            "object integrity modes > 0 outside minimal oracle",
        ));
    }

    let present = sr.uvarint()?;
    let known = H_PALETTE
        | H_RECORDS
        | H_QUICK
        | H_QUICK_BITS
        | H_ZSTD_GROUPS
        | H_ZSTD_DICT
        | H_ADAPTIVE_MODELS
        | H_FAST_LZ;
    if (present & !known) != 0 {
        return Err(unsupported("unknown lossless head presence bit"));
    }
    let quick = (present & H_QUICK) != 0;
    let quick_bits = (present & H_QUICK_BITS) != 0;
    let zstd_groups = (present & H_ZSTD_GROUPS) != 0;
    let zstd_dict = (present & H_ZSTD_DICT) != 0;
    let fast_lz = (present & H_FAST_LZ) != 0;

    if zstd_dict && (features & FEAT_ZSTD_DICT) == 0 {
        return Err(corrupt("H_ZSTD_DICT without feature 35"));
    }
    if zstd_groups && (features & FEAT_ZSTD_GROUPS) == 0 {
        return Err(corrupt("H_ZSTD_GROUPS without feature 34"));
    }
    if (zstd_dict && !zstd_groups)
        || (zstd_groups && (quick_bits || !t1_supports_format(channels_code, sample_code)))
    {
        return Err(corrupt("H_ZSTD_GROUPS invalid setup"));
    }
    if fast_lz && (features & FEAT_FAST_LZ) == 0 {
        return Err(corrupt("H_FAST_LZ without feature 36"));
    }
    if fast_lz && (quick_bits || !t2_supports_format(channels_code, sample_code)) {
        return Err(corrupt("H_FAST_LZ invalid setup"));
    }
    if quick_bits && (!quick || (features & FEAT_QUICK_BIT_SMARTS) == 0) {
        return Err(corrupt("H_QUICK_BITS invalid setup"));
    }
    if quick && !zstd_groups && !fast_lz && (features & FEAT_QUICK_PIXELS) == 0 {
        return Err(corrupt("H_QUICK without quick_pixels"));
    }
    if quick && (present & H_PALETTE) != 0 {
        return Err(corrupt("H_QUICK with H_PALETTE"));
    }
    if !quick {
        return Err(unsupported(
            "non-quick Tag 0 baseline setup outside Section 12 oracle",
        ));
    }

    let lanes = sr.u8()?;
    if lanes != 1 {
        return Err(corrupt("H_QUICK requires lanes == 1"));
    }
    let stripe_rows = u32::try_from(sr.uvarint()?).map_err(|_| too_large("stripe_rows"))?;
    let group_cols = u32::try_from(sr.uvarint()?).map_err(|_| too_large("group_cols"))?;
    if stripe_rows == 0 || group_cols >= width {
        return Err(corrupt("invalid stripe_rows or group_cols"));
    }
    let shared = if zstd_dict {
        let ctx_len = sr.uvar_usize()?;
        if !(1..=MAX_SHARED_BLOB).contains(&ctx_len) {
            return Err(corrupt("SharedZstdContext len out of range"));
        }
        let ctx_bytes = sr.bytes(ctx_len)?;
        Some(parse_shared_zstd_context(ctx_bytes)?)
    } else {
        None
    };
    if sr.remaining() != 0 {
        return Err(corrupt("unexpected trailing setup bytes"));
    }

    let dir_placement = dr.uvarint()?;
    if dir_placement == 2 {
        let cap = dr.uvar_usize()?;
        let _slot = dr.bytes(cap)?;
    } else if dir_placement > 2 {
        return Err(corrupt("invalid directory placement"));
    }

    let gw = if group_cols == 0 { width } else { group_cols };
    let g_cols = width.div_ceil(gw);
    let g_rows = height.div_ceil(stripe_rows);
    let t_cols = g_cols.div_ceil(tile_cols);
    let t_rows = g_rows.div_ceil(tile_rows);
    let total_tiles = u64::from(t_cols) * u64::from(t_rows);

    let bpp = ch * sb;
    let out_row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or(too_large("row overflow"))?;
    let total_out = out_row_bytes
        .checked_mul(height as usize)
        .ok_or(too_large("image overflow"))?;
    // Check group geometry admission before allocating output for oversized-group tests.
    // Per SPEC_V4.md §12.4, a group rectangle is admitted if at least one enabled
    // coder accepts its geometry; each group then enforces its own selected coder's
    // bound (`t1_group_fits` or `t2_group_fits`).
    for gr in 0..g_rows {
        for gc in 0..g_cols {
            let gx = gc * gw;
            let gy = gr * stripe_rows;
            let rw = gw.min(width - gx) as usize;
            let rh = stripe_rows.min(height - gy) as usize;
            let fits = (zstd_groups && t1_group_fits(rw, rh, bpp))
                || (fast_lz && t2_group_fits(rw, rh, bpp));
            if !fits {
                return Err(too_large("group geometry violates §12 bounds"));
            }
        }
    }
    let mut image = if let Some(refr) = reference {
        if refr.len() != total_out {
            return Err(corrupt("reference extent mismatch"));
        }
        refr.to_vec()
    } else {
        vec![0u8; total_out]
    };

    let coder_count = usize::from(!quick) + usize::from(zstd_groups) + usize::from(fast_lz);
    let mut tiles_seen = 0u64;
    let mut in_tile = false;
    let mut cur_tile_id = 0u64;
    let mut tile_start = 0usize;
    let mut tile_children = 0u64;
    let obj_base = dr.p;

    while dr.remaining() > 0 {
        let obj_off = dr.p - obj_base;
        let kind = dr.uvarint()?;
        let len = dr.uvar_usize()?;
        let body = dr.bytes(len)?;
        match kind {
            65 => {
                if in_tile {
                    return Err(corrupt("nested TILE_BEGIN"));
                }
                let mut tr = Cursor::new(body);
                let tid = tr.uvarint()?;
                if tid != tiles_seen || tr.remaining() != 0 {
                    return Err(corrupt("bad TILE_BEGIN"));
                }
                in_tile = true;
                cur_tile_id = tid;
                tile_start = obj_off;
                tile_children = 0;
            }
            67 => {
                if !in_tile {
                    return Err(corrupt("TILE_END without TILE_BEGIN"));
                }
                let mut tr = Cursor::new(body);
                let tid = tr.uvarint()?;
                let before = tr.uvarint()?;
                let children = tr.uvarint()?;
                if tid != cur_tile_id
                    || before != (obj_off - tile_start) as u64
                    || children != tile_children
                    || tr.remaining() != 0
                {
                    return Err(corrupt("bad TILE_END"));
                }
                in_tile = false;
                tiles_seen += 1;
            }
            59 => {
                if !in_tile {
                    return Err(corrupt("MAIN_UNIT outside tile"));
                }
                tile_children += 1;
                let mut ur = Cursor::new(body);
                let uid = ur.uvarint()?;
                let gr = (uid / u64::from(g_cols)) as u32;
                let gc = (uid % u64::from(g_cols)) as u32;
                if gr >= g_rows || gc >= g_cols {
                    return Err(corrupt("unit_id out of bounds"));
                }
                let gx = (gc * gw) as usize;
                let gy = (gr * stripe_rows) as usize;
                let rw = gw.min(width - gc * gw) as usize;
                let rh = stripe_rows.min(height - gr * stripe_rows) as usize;
                let payload = ur.rest();
                let (tag, coder_body) = if coder_count == 1 {
                    let t = if fast_lz { 2u8 } else { 1u8 };
                    (t, payload)
                } else {
                    let (&t, rest) = payload
                        .split_first()
                        .ok_or(corrupt("missing explicit group tag"))?;
                    (t, rest)
                };
                let prev_group = reference.map(|_| {
                    let mut p = Vec::with_capacity(rh * rw * bpp);
                    for y in 0..rh {
                        let src = (gy + y) * out_row_bytes + gx * bpp;
                        p.extend_from_slice(&image[src..src + rw * bpp]);
                    }
                    p
                });
                let group_px = match tag {
                    1 if zstd_groups => decode_t1_group(
                        rw,
                        rh,
                        channels_code,
                        sample_code,
                        coder_body,
                        shared.as_ref(),
                        prev_group.as_deref(),
                    )?,
                    2 if fast_lz => decode_t2_group(
                        rw,
                        rh,
                        channels_code,
                        sample_code,
                        coder_body,
                        prev_group.as_deref(),
                    )?,
                    _ => return Err(corrupt("disabled or unknown group tag")),
                };
                for y in 0..rh {
                    let dst = (gy + y) * out_row_bytes + gx * bpp;
                    image[dst..dst + rw * bpp]
                        .copy_from_slice(&group_px[y * rw * bpp..(y + 1) * rw * bpp]);
                }
            }
            _ => return Err(corrupt("unexpected V4 object kind")),
        }
    }
    if in_tile || tiles_seen != total_tiles {
        return Err(corrupt("incomplete V4 tile schedule"));
    }

    Ok(DecodedImage {
        width,
        height,
        channels_code,
        sample_code,
        pixels: image,
    })
}

/// Clean-room 2+-frame animation decoder (`aNIM` + `fRAM`, SPEC §1.3 & SPEC_V4 §12).
pub fn decode_v4_filter_animation(file: &[u8]) -> Result<Vec<DecodedImage>, OracleErr> {
    let f0 = decode_v4_filter_image_with_ref(file, None)?;
    let ch = channel_count(f0.channels_code)?;
    let sb = sample_bytes(f0.sample_code)?;
    let bpp = ch * sb;
    let cw = f0.width as usize;
    let ch_h = f0.height as usize;
    let crb = cw * bpp;

    let mut r = Cursor::new(file);
    let _sig = r.bytes(8)?;
    let hlen = r.uvar_usize()?;
    let _hbytes = r.bytes(hlen)?;

    let mut canvas = f0.pixels.clone();
    let mut frames = vec![f0];

    while r.remaining() > 0 {
        let tag = r.bytes(4)?;
        let len_p1 = r.uvar_usize()?;
        if len_p1 == 0 {
            return Err(unsupported("open chunk not used in conformance vectors"));
        }
        let body = r.bytes(len_p1 - 1)?;
        if tag != b"fRAM" {
            continue;
        }
        let mut fr = Cursor::new(body);
        let x0 = u32::try_from(fr.uvarint()?).map_err(|_| too_large("frame x0"))? as usize;
        let y0 = u32::try_from(fr.uvarint()?).map_err(|_| too_large("frame y0"))? as usize;
        let _dnum = fr.uvarint()?;
        let _dden = fr.uvarint()?;
        let present = fr.uvarint()?;
        if (present & !1) != 0 {
            return Err(unsupported("frame present bits outside F_PREVIOUS"));
        }
        let uses_prev = (present & 1) != 0;
        let nested = fr.rest();

        // Peek nested width/height from its header to slice the reference rect.
        let mut nr = Cursor::new(nested);
        if nr.bytes(8)? != SIGNATURE {
            return Err(corrupt("nested frame bad signature"));
        }
        let nhlen = nr.uvar_usize()?;
        let nhbytes = nr.bytes(nhlen)?;
        let mut nhr = Cursor::new(nhbytes);
        let nver = nhr.u8()?;
        if nver != 4 {
            return Err(unsupported("nested frame non-V4"));
        }
        let nhp = nhr.uvarint()?;
        if (nhp & (1 << 2)) != 0 {
            let _ = nhr.uvarint()?;
        }
        if (nhp & (1 << 0)) != 0 {
            let _ = nhr.u8()?;
        }
        let nst = if (nhp & (1 << 1)) != 0 { nhr.u8()? } else { 0 };
        let nch = if (nhp & (1 << 3)) != 0 { nhr.u8()? } else { 3 };
        if (nhp & (1 << 4)) != 0 {
            let _ = nhr.u8()?;
        }
        if (nhp & (1 << 5)) != 0 {
            let _ = nhr.u8()?;
        }
        if (nhp & (1 << 6)) != 0 {
            let _ = nhr.bytes(4)?;
        }
        if (nhp & (1 << 7)) != 0 {
            let _ = nhr.bytes(channel_count(nch)?)?;
        }
        if (nhp & (1 << 8)) != 0 {
            let _ = nhr.u8()?;
        }
        let rw = usize::try_from(nhr.uvarint()?).map_err(|_| too_large("nested w"))?;
        let rh = usize::try_from(nhr.uvarint()?).map_err(|_| too_large("nested h"))?;
        if nst != frames[0].sample_code || nch != frames[0].channels_code {
            return Err(corrupt("nested frame format mismatch"));
        }
        if x0.checked_add(rw).is_none_or(|e| e > cw) || y0.checked_add(rh).is_none_or(|e| e > ch_h)
        {
            return Err(corrupt("nested frame rect out of canvas"));
        }

        let refr = uses_prev.then(|| {
            let mut rect = Vec::with_capacity(rw * rh * bpp);
            for y in 0..rh {
                let src = (y0 + y) * crb + x0 * bpp;
                rect.extend_from_slice(&canvas[src..src + rw * bpp]);
            }
            rect
        });
        let dec = decode_v4_filter_image_with_ref(nested, refr.as_deref())?;
        if !uses_prev {
            canvas.fill(0);
        }
        for y in 0..rh {
            let dst = (y0 + y) * crb + x0 * bpp;
            canvas[dst..dst + rw * bpp]
                .copy_from_slice(&dec.pixels[y * rw * bpp..(y + 1) * rw * bpp]);
        }
        frames.push(DecodedImage {
            width: frames[0].width,
            height: frames[0].height,
            channels_code: frames[0].channels_code,
            sample_code: frames[0].sample_code,
            pixels: canvas.clone(),
        });
    }
    Ok(frames)
}

#[test]
fn independent_spec_oracle_decodes_every_positive_vector_bit_exact() {
    assert!(!POS_VECTORS.is_empty());
    for v in POS_VECTORS {
        #[cfg(not(feature = "extended"))]
        if v.extended {
            let err = decode_v4_filter_image(v.bytes)
                .expect_err(&format!("oracle must refuse {} without extended", v.name));
            assert_eq!(
                err.0,
                NegError::Unsupported,
                "{} oracle error: {err:?}",
                v.name
            );
            continue;
        }
        let img = decode_v4_filter_image(v.bytes)
            .unwrap_or_else(|e| panic!("spec oracle failed on {}: {e:?}", v.name));
        assert_eq!(img.width, v.width, "{} oracle width", v.name);
        assert_eq!(img.height, v.height, "{} oracle height", v.name);
        assert_eq!(
            img.channels_code, v.channels_code,
            "{} oracle channels",
            v.name
        );
        assert_eq!(img.sample_code, v.sample_code, "{} oracle sample", v.name);
        let got = xxh3_128(&img.pixels);
        assert_eq!(
            got, v.xxh3_128,
            "{} spec oracle XXH3-128 disagreement (SPEC FINDING): got {got:032x}, want {:032x}",
            v.name, v.xxh3_128
        );
    }
}

#[test]
fn independent_spec_oracle_rejects_every_negative_vector_with_matching_error_class() {
    assert!(!NEG_VECTORS.is_empty());
    for v in NEG_VECTORS {
        let expect = {
            #[cfg(not(feature = "extended"))]
            if v.name == "neg_t1_setup_u32" {
                NegError::Unsupported
            } else {
                v.expect
            }
            #[cfg(feature = "extended")]
            {
                v.expect
            }
        };
        // Bit 37 (`ParametricCicp`) and bit 38 (`Planar`) are now assigned;
        // lift `neg_setup_unknown_feat37` in-memory to bit 39 (`0x06` -> `0x12`).
        let owned_bytes;
        let bytes: &[u8] = if v.name == "neg_setup_unknown_feat37" {
            let mut patched = v.bytes.to_vec();
            assert_eq!(patched[16], 0x06);
            patched[16] = 0x12;
            owned_bytes = patched;
            &owned_bytes
        } else {
            v.bytes
        };
        let err = decode_v4_filter_image(bytes).expect_err(&format!(
            "spec oracle unexpectedly accepted negative vector {}",
            v.name
        ));
        assert_eq!(
            err.0, expect,
            "negative vector {} spec oracle error class mismatch: got {:?} ({}), expected {:?}",
            v.name, err.0, err.1, expect
        );
    }
}

#[test]
fn independent_spec_oracle_decodes_every_inter_positive_vector_bit_exact() {
    assert!(!INTER_POS_VECTORS.is_empty());
    for v in INTER_POS_VECTORS {
        #[cfg(not(feature = "extended"))]
        if v.extended {
            let err = decode_v4_filter_animation(v.bytes)
                .expect_err(&format!("oracle must refuse {} without extended", v.name));
            assert_eq!(
                err.0,
                NegError::Unsupported,
                "{} oracle error: {err:?}",
                v.name
            );
            continue;
        }
        let frames = decode_v4_filter_animation(v.bytes)
            .unwrap_or_else(|e| panic!("spec oracle failed on inter {}: {e:?}", v.name));
        assert_eq!(frames.len(), 2, "{} expected 2 frames", v.name);
        assert_eq!(frames[0].width, v.width, "{} f0 width", v.name);
        assert_eq!(frames[0].height, v.height, "{} f0 height", v.name);
        assert_eq!(
            xxh3_128(&frames[0].pixels),
            v.frame0_xxh3_128,
            "{} frame 0 XXH3-128 mismatch",
            v.name
        );
        assert_eq!(
            xxh3_128(&frames[1].pixels),
            v.frame1_xxh3_128,
            "{} frame 1 XXH3-128 mismatch",
            v.name
        );
    }
}

#[test]
fn independent_spec_oracle_rejects_every_inter_negative_vector_with_matching_error_class() {
    assert!(!INTER_NEG_VECTORS.is_empty());
    for v in INTER_NEG_VECTORS {
        let err = decode_v4_filter_animation(v.bytes).expect_err(&format!(
            "spec oracle unexpectedly accepted negative inter vector {}",
            v.name
        ));
        assert_eq!(
            err.0, v.expect,
            "negative inter vector {} spec oracle error class mismatch: got {:?} ({}), expected {:?}",
            v.name, err.0, err.1, v.expect
        );
    }
}
