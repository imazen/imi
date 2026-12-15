//! Integration tests for Tier-1 V4 lossless coding (`Feature::AdaptiveModels`,
//! `Feature::ZstdGroups`, `Feature::ZstdDict`) through `ImiEncoderConfig`.

use how_far::{Stop, StopOnly, StopReason};
use how_far_along::{Phase, PulseTree, Total};
use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;
use imij::v4::CodingProfile;
use imij::{
    Channels, DecodeSpeed, DecoderMemoryLimit, Error, FastLzBackend, Feature, ImageInfo, ImageRef,
    ImiEncoderConfig, Limits, Metadata, SampleType, StreamDecoder, decode, decode_into_threads,
    decode_reader, header, previews,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn photo_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * 3);
    // Spatially varying 2D continuous-tone scene with localized fine texture
    // (real-photo-like Laplacian residuals clustered by local activity):
    // rANS V2's Grid3Res activity contexts beat both Baseline V4 and Zstd.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || -> u32 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    };
    let mut field = vec![0i32; w * h];
    for y in 0..h {
        let fy = (y as f32) / (h as f32);
        for x in 0..w {
            let fx = (x as f32) / (w as f32);
            let base =
                128.0 + 55.0 * (fx * 5.3 + fy * 3.7).sin() + 35.0 * (fx * 11.1 - fy * 8.9).cos();
            // Smoothly varying local texture envelope (quiet bokeh vs crisp foliage).
            let env = (0.5 + 0.5 * ((fx * 4.0).sin() * (fy * 3.0).cos())).powi(2);
            // Approximate Laplacian noise via difference of exponentials/squares.
            let u1 = (next_u32() & 255) as f32 / 256.0;
            let u2 = (next_u32() & 255) as f32 / 256.0;
            let lap = (u1 * u1 - u2 * u2) * (1.5 + 36.0 * env);
            field[y * w + x] = (base + lap).round().clamp(16.0, 240.0) as i32;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let g = field[y * w + x];
            let fx = (x as f32) / (w as f32);
            let fy = (y as f32) / (h as f32);
            let u1 = ((next_u32() & 63) as i32) - ((next_u32() & 63) as i32);
            let u2 = ((next_u32() & 63) as i32) - ((next_u32() & 63) as i32);
            let env = if (x / 64 + y / 64) % 2 == 0 { 1 } else { 8 };
            let r = (g + (28.0 * (fx * 3.1 + fy * 2.3).cos()) as i32 + (u1 * env) / 32)
                .clamp(0, 255) as u8;
            let b = (g - (24.0 * (fx * 2.7 - fy * 4.1).sin()) as i32 + (u2 * env) / 32)
                .clamp(0, 255) as u8;
            px.extend_from_slice(&[r, g as u8, b]);
        }
    }
    px
}

fn ui_rgba(w: usize, h: usize) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * 4);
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
                    1 => [36, 44, 58, 220],
                    2 => [18, 92, 168, 240],
                    _ => [240, 242, 246, 255],
                }
            };
            px.extend_from_slice(&rgba);
        }
    }
    px
}

fn repeating_stripes_rgb(w: usize, h: usize) -> Vec<u8> {
    // 16-row banner with non-repeating pseudorandom high-detail texture inside
    // one stripe, repeated across many stripes with small per-stripe shifts:
    // incompressible within a single stripe, hugely compressed by H_ZSTD_DICT.
    let tile_h = 16usize;
    let mut tile = vec![0u8; w * tile_h * 3];
    let mut s = 0x517c_c1b7_2722_0a95u64;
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

fn verify_all_routes(file: &[u8], info: &ImageInfo, packed: &[u8]) {
    let (dec_info, dec_px) = decode(file).unwrap();
    assert_eq!(&dec_info, info);
    assert_eq!(dec_px, packed);

    let rb = info.row_bytes();
    let pad_stride = rb + 19;
    for threads in [1usize, 4] {
        let mut out = vec![0x5au8; pad_stride * info.height() as usize];
        let got = decode_into_threads(file, &mut out, pad_stride, threads).unwrap();
        assert_eq!(&got, info);
        for y in 0..info.height() as usize {
            assert_eq!(
                &out[y * pad_stride..y * pad_stride + rb],
                &packed[y * rb..(y + 1) * rb],
                "threads={threads} row={y}"
            );
            assert!(
                out[y * pad_stride + rb..(y + 1) * pad_stride]
                    .iter()
                    .all(|&b| b == 0x5a)
            );
        }
    }

    let mut stream = StreamDecoder::new(file).unwrap();
    let mut stream_out = Vec::with_capacity(packed.len());
    let mut row_buf = vec![0u8; rb];
    while stream.next_row(&mut row_buf).unwrap() {
        stream_out.extend_from_slice(&row_buf);
    }
    assert_eq!(stream_out, packed);

    let mut reader_out = Vec::with_capacity(packed.len());
    decode_reader(file, &Limits::DEFAULT, |_, _, row| {
        reader_out.extend_from_slice(row);
        Ok(())
    })
    .unwrap();
    assert_eq!(reader_out, packed);

    let mut region = RegionReader::open(SliceReader::new(file)).unwrap();
    let rx = (info.width() / 5).min(info.width().saturating_sub(1));
    let ry = (info.height() / 5).min(info.height().saturating_sub(1));
    let rw = (info.width() / 2).max(1).min(info.width() - rx);
    let rh = (info.height() / 2).max(1).min(info.height() - ry);
    let bpp = info.bytes_per_pixel();
    let rstride = rw as usize * bpp + 13;
    let mut rout = vec![0xa5u8; rstride * rh as usize];
    region
        .decode_region(Rect::new(rx, ry, rw, rh), &mut rout, rstride)
        .unwrap();
    for dy in 0..rh as usize {
        let src_off = (ry as usize + dy) * rb + rx as usize * bpp;
        let dst_off = dy * rstride;
        assert_eq!(
            &rout[dst_off..dst_off + rw as usize * bpp],
            &packed[src_off..src_off + rw as usize * bpp],
            "region row={dy}"
        );
    }
}

fn decode_with_profile(file: &[u8], profile: CodingProfile) -> Result<(ImageInfo, Vec<u8>), Error> {
    let mut session = DecodeSession::new(DecodePolicy::default().with_v4_profile(profile));
    session.decode(file).map_err(|err| err.decompose().0)
}

#[test]
fn default_lossless_selects_and_roundtrips_rans_v2_zstd_and_dict() {
    let default_cfg = ImiEncoderConfig::lossless();
    let baseline_cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
        t.set_allow_rans_v2(false);
        t.set_allow_zstd_groups(false);
    });

    // 1. Photographic RGB8: default effort 7.5 activates Feature::AdaptiveModels and beats Baseline V4.
    let p_info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
    let p_px = photo_rgb(512, 256);
    let p_pad_stride = p_info.row_bytes() + 17;
    let mut p_padded = vec![0xeeu8; p_pad_stride * 256];
    for y in 0..256 {
        p_padded[y * p_pad_stride..y * p_pad_stride + p_info.row_bytes()]
            .copy_from_slice(&p_px[y * p_info.row_bytes()..(y + 1) * p_info.row_bytes()]);
    }
    let p_default = default_cfg
        .encode_samples(
            ImageRef::new(&p_padded, p_pad_stride, &p_info),
            &Metadata::default(),
        )
        .unwrap();
    let p_base = baseline_cfg
        .encode_samples(ImageRef::packed(&p_px, &p_info), &Metadata::default())
        .unwrap();
    assert!(p_default.len() < p_base.len());
    let p_hdr = header(&p_default).unwrap();
    assert!(
        p_hdr.features.contains(Feature::AdaptiveModels),
        "expected AdaptiveModels on photo_rgb, got {:?}",
        p_hdr.features
    );
    assert!(
        !header(&p_base)
            .unwrap()
            .features
            .contains(Feature::AdaptiveModels)
            && !header(&p_base)
                .unwrap()
                .features
                .contains(Feature::ZstdGroups)
    );
    verify_all_routes(&p_default, &p_info, &p_px);

    // 2. UI RGBA8: default effort 7.5 activates Feature::ZstdGroups and beats Baseline V4.
    let u_info = ImageInfo::new(256, 192, Channels::Rgba, SampleType::U8);
    let u_px = ui_rgba(256, 192);
    let u_default = default_cfg
        .encode_samples(ImageRef::packed(&u_px, &u_info), &Metadata::default())
        .unwrap();
    let u_base = baseline_cfg
        .encode_samples(ImageRef::packed(&u_px, &u_info), &Metadata::default())
        .unwrap();
    assert!(u_default.len() < u_base.len());
    let u_hdr = header(&u_default).unwrap();
    assert!(
        u_hdr.features.contains(Feature::ZstdGroups),
        "expected ZstdGroups on ui_rgba, got {:?}",
        u_hdr.features
    );
    verify_all_routes(&u_default, &u_info, &u_px);

    // 3. Repeating multi-stripe RGB8: default effort 7.5 with 16-row stripes activates ZstdDict.
    let d_info = ImageInfo::new(256, 256, Channels::Rgb, SampleType::U8);
    let d_px = repeating_stripes_rgb(256, 256);
    let d_cfg = ImiEncoderConfig::lossless().tune_lossless(|t| t.set_stripe_rows(Some(16)));
    let d_file = d_cfg
        .encode_samples(ImageRef::packed(&d_px, &d_info), &Metadata::default())
        .unwrap();
    let d_hdr = header(&d_file).unwrap();
    assert!(
        d_hdr.features.contains(Feature::ZstdGroups),
        "expected ZstdGroups, got {:?}",
        d_hdr.features
    );
    assert!(
        d_hdr.features.contains(Feature::ZstdDict),
        "expected ZstdDict on multi-stripe repeating image, got {:?}",
        d_hdr.features
    );
    verify_all_routes(&d_file, &d_info, &d_px);

    // 4. Profiles accept Tier-1 files on NarrowStill, ExactNumeric, Complete and refuse Fixed8x8Photo.
    for (file, expected) in [(&p_default, &p_px), (&u_default, &u_px), (&d_file, &d_px)] {
        assert_eq!(
            &decode_with_profile(file, CodingProfile::NarrowStill)
                .unwrap()
                .1,
            expected
        );
        assert_eq!(
            &decode_with_profile(file, CodingProfile::ExactNumeric)
                .unwrap()
                .1,
            expected
        );
        assert_eq!(
            &decode_with_profile(file, CodingProfile::Complete)
                .unwrap()
                .1,
            expected
        );
        assert!(matches!(
            decode_with_profile(file, CodingProfile::Fixed8x8Photo),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn tier1_formats_decode_speeds_toggles_metadata_previews_and_memory_limits() {
    // Gray8, Rgba8, U16, F16 roundtrip through default Tier-1 lossless.
    for (channels, sample) in [
        (Channels::Gray, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgba, SampleType::F16),
    ] {
        let info = ImageInfo::new(73, 67, channels, sample);
        let bpp = info.bytes_per_pixel();
        let px: Vec<u8> = (0..73 * 67 * bpp)
            .map(|i| ((i / bpp) * 3 + (i % bpp) * 19) as u8)
            .collect();
        let file = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        verify_all_routes(&file, &info, &px);
    }

    // Balanced/Compact stay <= Baseline V4; Fast/Fastest select Tag 2 Fast-LZ
    // for high-speed decode while remaining bit-exact.
    let info = ImageInfo::new(128, 128, Channels::Rgb, SampleType::U8);
    let px = photo_rgb(128, 128);
    let baseline = ImiEncoderConfig::lossless()
        .tune_lossless(|t| {
            t.set_allow_rans_v2(false);
            t.set_allow_zstd_groups(false);
        })
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    for speed in [DecodeSpeed::Balanced, DecodeSpeed::Compact] {
        let file = ImiEncoderConfig::lossless()
            .with_decode_speed(speed)
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        assert!(
            file.len() <= baseline.len(),
            "{speed:?}: {} > baseline {}",
            file.len(),
            baseline.len()
        );
        assert_eq!(decode(&file).unwrap().1, px);
    }
    for speed in [DecodeSpeed::Fast, DecodeSpeed::Fastest] {
        let file = ImiEncoderConfig::lossless()
            .with_decode_speed(speed)
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        assert!(
            header(&file).unwrap().features.contains(Feature::FastLz),
            "{speed:?}: expected Feature::FastLz"
        );
        assert_eq!(decode(&file).unwrap().1, px);
    }
    for effort in [0.0f32, 3.0, 7.5, 10.0] {
        let file = ImiEncoderConfig::lossless()
            .with_effort(effort)
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        let base_e = ImiEncoderConfig::lossless()
            .with_effort(effort)
            .tune_lossless(|t| {
                t.set_allow_rans_v2(false);
                t.set_allow_zstd_groups(false);
            })
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        assert!(file.len() <= base_e.len());
        assert_eq!(decode(&file).unwrap().1, px);
    }

    // Disabling individual coders respects feature toggles strictly.
    let no_rans = ImiEncoderConfig::lossless()
        .tune_lossless(|t| t.set_allow_rans_v2(false))
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    assert!(
        !header(&no_rans)
            .unwrap()
            .features
            .contains(Feature::AdaptiveModels)
    );
    assert_eq!(decode(&no_rans).unwrap().1, px);

    let ui_info = ImageInfo::new(128, 128, Channels::Rgba, SampleType::U8);
    let ui_px = ui_rgba(128, 128);
    let no_zstd = ImiEncoderConfig::lossless()
        .tune_lossless(|t| t.set_allow_zstd_groups(false))
        .encode_samples(ImageRef::packed(&ui_px, &ui_info), &Metadata::default())
        .unwrap();
    assert!(
        !header(&no_zstd)
            .unwrap()
            .features
            .contains(Feature::ZstdGroups)
    );
    assert!(
        !header(&no_zstd)
            .unwrap()
            .features
            .contains(Feature::ZstdDict)
    );
    assert_eq!(decode(&no_zstd).unwrap().1, ui_px);

    // Metadata + previews + cSUM checksum compose seamlessly with Tier-1 default.
    let p_info = ImageInfo::new(64, 64, Channels::Rgb, SampleType::U8);
    let p_px = photo_rgb(64, 64);
    let meta = {
        let mut _m = Metadata::default();
        _m.set_exif(Some(b"Exif\0\0tier1-test".to_vec()));
        _m.set_icc(Some(vec![0x11, 0x22, 0x33, 0x44]));
        _m
    };
    let with_p = ImiEncoderConfig::lossless()
        .with_checksum(true)
        .encode_samples_with_previews(
            ImageRef::packed(&px, &info),
            &meta,
            &[ImageRef::packed(&p_px, &p_info)],
        )
        .unwrap();
    assert_eq!(decode(&with_p).unwrap().1, px);
    let pr = previews(&with_p).unwrap();
    assert_eq!(pr.len(), 1);
    assert_eq!(decode(pr[0]).unwrap().1, p_px);

    // Roomy DecoderMemoryLimit preserves byte-identical output; tight limit still encodes validly.
    let uncapped = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    let roomy = ImiEncoderConfig::lossless()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(16 << 20).with_threads(4))
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    assert_eq!(roomy, uncapped);
    let tight = ImiEncoderConfig::lossless()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(256 << 10).with_threads(1))
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    assert_eq!(decode(&tight).unwrap().1, px);
}

#[derive(Clone)]
struct FlagStop {
    cancelled: Arc<AtomicBool>,
    checks: Arc<AtomicUsize>,
}

impl Stop for FlagStop {
    fn check(&self) -> Result<(), StopReason> {
        self.checks.fetch_add(1, Ordering::Relaxed);
        if self.cancelled.load(Ordering::Acquire) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn tier1_lossless_encode_cancels_within_20ms() {
    let info = ImageInfo::new(512, 512, Channels::Rgb, SampleType::U8);
    let px = photo_rgb(512, 512);
    let cancelled = Arc::new(AtomicBool::new(false));
    let checks = Arc::new(AtomicUsize::new(0));
    let stop = FlagStop {
        cancelled: Arc::clone(&cancelled),
        checks: Arc::clone(&checks),
    };

    // Wait until encoding is actively polling inside Tier-1 work, then trigger cancel.
    let cancel_flag = Arc::clone(&cancelled);
    let poll_count = Arc::clone(&checks);
    let stopper = std::thread::spawn(move || {
        while poll_count.load(Ordering::Relaxed) < 8 {
            std::thread::yield_now();
        }
        let fired = std::time::Instant::now();
        cancel_flag.store(true, Ordering::Release);
        fired
    });

    let pulse = StopOnly::new(stop);
    let cfg = ImiEncoderConfig::lossless()
        .with_effort(10.0)
        .with_threads(1);
    let res = cfg.encode_samples_with_progress(
        ImageRef::packed(&px, &info),
        &Metadata::default(),
        &pulse,
    );
    let done = std::time::Instant::now();
    let fired = stopper.join().unwrap();
    assert_eq!(res, Err(Error::Cancelled.into()));
    let latency = done.saturating_duration_since(fired);
    assert!(
        latency <= std::time::Duration::from_millis(20),
        "Tier-1 cancel took {:?} (> 20 ms)",
        latency
    );

    // Also verify how-far-along PulseTree accepts cancellation cleanly.
    let pre_stop = FlagStop {
        cancelled: Arc::new(AtomicBool::new(true)),
        checks: Arc::new(AtomicUsize::new(0)),
    };
    let tree = PulseTree::new(Phase::new("tier1-cancel", Total::Unknown), pre_stop);
    let pre =
        cfg.encode_samples_with_progress(ImageRef::packed(&px, &info), &Metadata::default(), &tree);
    assert_eq!(pre, Err(Error::Cancelled.into()));
}

#[test]
fn fast_lz_v4_tiers_roundtrip_profiles_limits_previews_and_cancel() {
    use imij::FastLzPreset;

    let info = ImageInfo::new(256, 192, Channels::Rgb, SampleType::U8);
    let px = photo_rgb(256, 192);
    let meta = {
        let mut _m = Metadata::default();
        _m.set_exif(Some(b"Exif\0\0fastlz-test".to_vec()));
        _m.set_icc(Some(vec![1, 2, 3, 4]));
        _m
    };
    let p_info = ImageInfo::new(64, 48, Channels::Rgb, SampleType::U8);
    let p_px = photo_rgb(64, 48);

    for (preset, backend) in [
        (FastLzPreset::UltraFast, FastLzBackend::Misa77),
        (FastLzPreset::Light, FastLzBackend::Misa77),
        (FastLzPreset::Heavy, FastLzBackend::Misa77),
        (FastLzPreset::CompactFast, FastLzBackend::Misa77),
        (FastLzPreset::Compact, FastLzBackend::Auto),
        (FastLzPreset::UltraFast, FastLzBackend::Minlz),
        (FastLzPreset::Heavy, FastLzBackend::Minlz),
        (FastLzPreset::CompactFast, FastLzBackend::Minlz),
    ] {
        let cfg = ImiEncoderConfig::lossless()
            .with_checksum(true)
            .with_threads(4)
            .tune_lossless(|t| {
                t.set_fast_lz(Some(preset));
                t.set_fast_lz_backend(backend);
            });
        let file = cfg
            .encode_samples_with_previews(
                ImageRef::packed(&px, &info),
                &meta,
                &[ImageRef::packed(&p_px, &p_info)],
            )
            .unwrap();
        let hdr = header(&file).unwrap();
        assert!(
            hdr.features.contains(Feature::FastLz),
            "{preset:?} missing Feature::FastLz"
        );
        verify_all_routes(&file, &info, &px);
        let pr = previews(&file).unwrap();
        assert_eq!(pr.len(), 1);
        assert_eq!(decode(pr[0]).unwrap().1, p_px);

        assert_eq!(
            decode_with_profile(&file, CodingProfile::NarrowStill)
                .unwrap()
                .1,
            px
        );
        assert_eq!(
            decode_with_profile(&file, CodingProfile::ExactNumeric)
                .unwrap()
                .1,
            px
        );
        assert_eq!(
            decode_with_profile(&file, CodingProfile::Complete)
                .unwrap()
                .1,
            px
        );
        assert!(matches!(
            decode_with_profile(&file, CodingProfile::Fixed8x8Photo),
            Err(Error::Unsupported(_))
        ));
    }

    // Tight DecoderMemoryLimit auto-shrinks stripe height cleanly and decodes exact.
    let bounded = ImiEncoderConfig::lossless()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(2 << 20).with_threads(1))
        .tune_lossless(|t| t.set_fast_lz(Some(FastLzPreset::CompactFast)))
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    verify_all_routes(&bounded, &info, &px);

    // Cross-ISA SIMD token permutation parity across RGB8, RGBA8, Gray8,
    // MinLZ presets, Compact multi-filter search, and extended wide formats.
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let mut perm_cases = vec![(px.clone(), bounded.clone())];
        for (preset, backend) in [
            (FastLzPreset::Compact, FastLzBackend::Auto),
            (FastLzPreset::UltraFast, FastLzBackend::Minlz),
            (FastLzPreset::Heavy, FastLzBackend::Minlz),
            (FastLzPreset::CompactFast, FastLzBackend::Minlz),
        ] {
            let pfile = ImiEncoderConfig::lossless()
                .tune_lossless(|t| {
                    t.set_fast_lz(Some(preset));
                    t.set_fast_lz_backend(backend);
                })
                .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
                .unwrap();
            perm_cases.push((px.clone(), pfile));
        }
        // Indexed RGB8 witness exercises palette/rowmix selection on Compact.
        {
            let iinfo = ImageInfo::new(64, 64, Channels::Rgb, SampleType::U8);
            let colors = [
                [17u8, 31, 47],
                [201, 19, 73],
                [29, 181, 101],
                [230, 220, 40],
            ];
            let mut ipx = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64usize {
                for x in 0..64usize {
                    ipx.extend_from_slice(&colors[((x / 8) + (y / 8) * 2) % colors.len()]);
                }
            }
            let ifile = ImiEncoderConfig::lossless()
                .tune_lossless(|t| t.set_fast_lz(Some(FastLzPreset::Compact)))
                .encode_samples(ImageRef::packed(&ipx, &iinfo), &Metadata::default())
                .unwrap();
            perm_cases.push((ipx, ifile));
        }
        for (ch, st) in [
            (Channels::Gray, SampleType::U8),
            (Channels::Rgba, SampleType::U8),
        ] {
            let pinfo = ImageInfo::new(73, 59, ch, st);
            let bpp = pinfo.bytes_per_pixel();
            let ppx: Vec<u8> = (0..73 * 59 * bpp)
                .map(|i| ((i / bpp) * 7 + (i % bpp) * 19) as u8)
                .collect();
            let pfile = ImiEncoderConfig::lossless()
                .tune_lossless(|t| t.set_fast_lz(Some(FastLzPreset::CompactFast)))
                .encode_samples(ImageRef::packed(&ppx, &pinfo), &Metadata::default())
                .unwrap();
            perm_cases.push((ppx, pfile));
        }
        #[cfg(feature = "extended")]
        for (ch, st, preset, backend) in [
            (
                Channels::Rgb,
                SampleType::U32,
                FastLzPreset::UltraFast,
                FastLzBackend::Minlz,
            ),
            (
                Channels::Rgba,
                SampleType::I32,
                FastLzPreset::CompactFast,
                FastLzBackend::Auto,
            ),
            (
                Channels::Gray,
                SampleType::F32,
                FastLzPreset::CompactFast,
                FastLzBackend::Auto,
            ),
            (
                Channels::Rgb,
                SampleType::U64,
                FastLzPreset::UltraFast,
                FastLzBackend::Minlz,
            ),
            (
                Channels::Rgba,
                SampleType::I64,
                FastLzPreset::CompactFast,
                FastLzBackend::Auto,
            ),
            (
                Channels::Gray,
                SampleType::F64,
                FastLzPreset::CompactFast,
                FastLzBackend::Auto,
            ),
        ] {
            let pinfo = ImageInfo::new(41, 19, ch, st);
            let bpp = pinfo.bytes_per_pixel();
            let ppx: Vec<u8> = (0..41 * 19 * bpp)
                .map(|i| ((i / bpp) * 13 + (i % bpp) * 29 + (i / (41 * bpp)) * 7) as u8)
                .collect();
            let pfile = ImiEncoderConfig::lossless()
                .tune_lossless(|t| {
                    t.set_fast_lz(Some(preset));
                    t.set_fast_lz_backend(backend);
                })
                .encode_samples(ImageRef::packed(&ppx, &pinfo), &Metadata::default())
                .unwrap();
            perm_cases.push((ppx, pfile));
        }
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (expected, file) in &perm_cases {
                assert_eq!(
                    &decode(file).unwrap().1,
                    expected,
                    "FastLz mismatch on {perm}"
                );
            }
        });
        assert!(report.permutations_run >= 1);
    }

    // Cooperative cancellation honors <= 20 ms during FastLz Compact encode.
    let big_info = ImageInfo::new(512, 512, Channels::Rgb, SampleType::U8);
    let big_px = photo_rgb(512, 512);
    let cancelled = Arc::new(AtomicBool::new(false));
    let checks = Arc::new(AtomicUsize::new(0));
    let stop = FlagStop {
        cancelled: Arc::clone(&cancelled),
        checks: Arc::clone(&checks),
    };
    let cancel_flag = Arc::clone(&cancelled);
    let poll_count = Arc::clone(&checks);
    let stopper = std::thread::spawn(move || {
        while poll_count.load(Ordering::Relaxed) < 4 {
            std::thread::yield_now();
        }
        let fired = std::time::Instant::now();
        cancel_flag.store(true, Ordering::Release);
        fired
    });
    let pulse = StopOnly::new(stop);
    let cfg = ImiEncoderConfig::lossless()
        .with_threads(1)
        .tune_lossless(|t| t.set_fast_lz(Some(FastLzPreset::Compact)));
    let res = cfg.encode_samples_with_progress(
        ImageRef::packed(&big_px, &big_info),
        &Metadata::default(),
        &pulse,
    );
    let done = std::time::Instant::now();
    let fired = stopper.join().unwrap();
    assert_eq!(res, Err(Error::Cancelled.into()));
    let latency = done.saturating_duration_since(fired);
    assert!(
        latency <= std::time::Duration::from_millis(20),
        "FastLz cancel took {:?} (> 20 ms)",
        latency
    );
}
