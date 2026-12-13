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
use manifest::{NEG_VECTORS, POS_VECTORS};
use tag1::{decode_t1_group, parse_shared_zstd_context};
use tag2::decode_t2_group;
use xxhash_rust::xxh3::xxh3_128;

// =========================================================================
// Complete V4 standalone numeric file decoder (SPEC.md §1.0 + SPEC_V4.md §12)
// =========================================================================

pub fn decode_v4_filter_image(file: &[u8]) -> Result<DecodedImage, OracleErr> {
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
    if (features >> 37) != 0 {
        return Err(unsupported("unknown outer feature bit >= 37"));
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
    let mut image = vec![0u8; total_out];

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
                let group_px = match tag {
                    1 if zstd_groups => decode_t1_group(
                        rw,
                        rh,
                        channels_code,
                        sample_code,
                        coder_body,
                        shared.as_ref(),
                    )?,
                    2 if fast_lz => {
                        decode_t2_group(rw, rh, channels_code, sample_code, coder_body)?
                    }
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
        let err = decode_v4_filter_image(v.bytes).expect_err(&format!(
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
