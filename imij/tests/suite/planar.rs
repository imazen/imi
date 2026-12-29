//! Exhaustive tests for `Feature::Planar = 38` (`HEADER_PLANAR = 33`, Option A `DATA`
//! framing, and §3.6 planar inter-frame encoding, `aNIM`/`fRAM`/`FRAME_REFERENCE`/`pSUM`).
use crate::common;

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::v4::{DirectoryPlacement, FastLzPreset};
use imij::{
    AlphaMode, ChromaSiting, Cicp, Coding, Error, Feature, FrameConfig, FrameDuration,
    HashAlgorithm, ImiEncoderConfig, Limits, Metadata, PixelChecksumStatus, PlanarFrameDecoder,
    PlanarFrameEncoder, PlanarImage, PlanarInfo, PlanarRole, PlanarSequenceEncoder, PlaneSlice,
    PlaneSpec, SampleType, SequenceKind, add_planar_pixel_checksum_with, decode_planar,
    decode_planar_threads, decode_planar_with_limits, decode_planar_with_session, decode_plane,
    digest_planar, encode_planar, encode_planar_with_configs, validate_planar_subrect,
};

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn fill_plane(w: u32, h: u32, sample: SampleType, sig_bits: u8, seed: u64) -> Vec<u8> {
    let n = (w as usize) * (h as usize);
    let sb = sample.bytes();
    let mut out = Vec::with_capacity(n * sb);
    let mask_u16 = if sig_bits > 0 && sig_bits < 16 {
        (1u16 << sig_bits) - 1
    } else {
        u16::MAX
    };
    for idx in 0..n {
        let x = idx % w as usize;
        let y = idx / w as usize;
        let v = (x as u64)
            .wrapping_mul(37)
            .wrapping_add((y as u64).wrapping_mul(73))
            .wrapping_add(seed.wrapping_mul(131));
        match sample {
            SampleType::U8 => out.push((v & 0xFF) as u8),
            SampleType::I8 => out.push(((v as i8).wrapping_sub(64)) as u8),
            SampleType::U16 => {
                out.extend_from_slice(&(((v * 257) as u16) & mask_u16).to_ne_bytes())
            }
            SampleType::I16 => out.extend_from_slice(&((v as i16).wrapping_mul(19)).to_ne_bytes()),
            SampleType::F16 => {
                // Valid finite half-floats in [0.0, 1.0].
                let bits = 0x3800u16 | ((v as u16) & 0x03FF);
                out.extend_from_slice(&bits.to_ne_bytes());
            }
            SampleType::U32 => {
                out.extend_from_slice(&((v as u32).wrapping_mul(65537)).to_ne_bytes())
            }
            SampleType::I32 => {
                out.extend_from_slice(&((v as i32).wrapping_mul(1009)).to_ne_bytes())
            }
            SampleType::F32 => {
                let f = ((v % 1000) as f32) / 1000.0;
                out.extend_from_slice(&f.to_ne_bytes());
            }
            SampleType::U64 => {
                out.extend_from_slice(&v.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_ne_bytes())
            }
            SampleType::I64 => {
                out.extend_from_slice(&(v.wrapping_mul(0x517C_C1B7_2722_0A95) as i64).to_ne_bytes())
            }
            SampleType::F64 => {
                let f = ((v % 10000) as f64) / 10000.0;
                out.extend_from_slice(&f.to_ne_bytes());
            }
            _ => unreachable!(),
        }
    }
    out
}

fn make_planes(info: &PlanarInfo, seed: u64) -> Vec<Vec<u8>> {
    (0..info.plane_count())
        .map(|k| {
            let (pw, ph) = info.plane_dimensions(k).unwrap();
            let p = info.planes()[k];
            fill_plane(
                pw,
                ph,
                p.sample(),
                p.significant_bits(),
                seed + k as u64 * 17,
            )
        })
        .collect()
}

fn as_slices<'a>(info: &PlanarInfo, bufs: &'a [Vec<u8>]) -> Vec<PlaneSlice<'a>> {
    bufs.iter()
        .enumerate()
        .map(|(k, b)| PlaneSlice::packed(b, info.plane_row_bytes(k).unwrap()))
        .collect()
}

#[test]
fn planar_subsampling_samples_coders_siting_cmyka_generic_and_open_data() {
    let bt709_ycbcr = Cicp {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        full_range: false,
    };

    // 1. All subsampling patterns: 4:2:0, 4:2:2, 4:4:4, 4:4:0, 4:1:1, 4:1:0, PerPlane (3,2) + Alpha.
    for (hx, vy) in [(2, 2), (2, 1), (1, 1), (1, 2), (4, 1), (4, 2), (3, 2)] {
        let info = PlanarInfo::new(
            23,
            19,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(hx, vy),
                PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(hx, vy),
                PlaneSpec::new(PlanarRole::Alpha, SampleType::U8),
            ],
        )
        .with_cicp(bt709_ycbcr)
        .with_chroma_siting(ChromaSiting::Left)
        .with_alpha_mode(AlphaMode::Straight);
        let bufs = make_planes(&info, 1);
        let slices = as_slices(&info, &bufs);
        let file = encode_planar(
            &info,
            &slices,
            &Metadata::default(),
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();
        let hdr = imij::header(&file).unwrap();
        assert!(hdr.features.contains(Feature::Planar));
        assert_eq!(hdr.planar.as_ref().unwrap(), &info);
        // Packed decode refuses planar cleanly.
        assert!(matches!(
            imij::decode(&file).map_err(|err| err.decompose().0),
            Err(Error::Unsupported(_))
        ));
        let decoded = decode_planar(&file).unwrap();
        assert_eq!(decoded.info(), &info);
        for (got, want) in decoded.planes().iter().zip(&bufs) {
            assert_eq!(got.data(), want.as_slice());
        }
        // Single-plane decode matches without decoding sibling planes.
        let alpha_only = decode_plane(&file, 3).unwrap();
        assert_eq!(alpha_only.data(), bufs[3].as_slice());
        // Parallel multi-plane decode matches bit-exact.
        let par = decode_planar_threads(&file, 4, &Limits::DEFAULT).unwrap();
        assert_eq!(par, decoded);
    }

    // 2. Sample types: U8, U10 LSB, U12 LSB, U16, F16, F32, I16, U64.
    for (sample, sig_bits) in [
        (SampleType::U8, 0),
        (SampleType::U16, 10),
        (SampleType::U16, 12),
        (SampleType::U16, 0),
        (SampleType::F16, 0),
        (SampleType::F32, 0),
        (SampleType::I16, 0),
        (SampleType::U64, 0),
    ] {
        let info = PlanarInfo::new(
            17,
            13,
            vec![
                PlaneSpec::new(PlanarRole::Y, sample).with_significant_bits(sig_bits),
                PlaneSpec::new(PlanarRole::Cb, sample)
                    .with_subsampling(2, 2)
                    .with_significant_bits(sig_bits),
                PlaneSpec::new(PlanarRole::Cr, sample)
                    .with_subsampling(2, 2)
                    .with_significant_bits(sig_bits),
            ],
        )
        .with_cicp(bt709_ycbcr);
        let bufs = make_planes(&info, 11);
        let slices = as_slices(&info, &bufs);
        let file = encode_planar(
            &info,
            &slices,
            &Metadata::default(),
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();
        let dec = decode_planar(&file).unwrap();
        for (got, want) in dec.planes().iter().zip(&bufs) {
            assert_eq!(got.data(), want.as_slice());
        }
    }

    // 3. All V4 lossless coders: adaptive rANS, Zstd (plain + dict), fast LZ (MinLZ & misa77),
    //    plus DirectoryPlacement::Front and open-length DATA.
    let yuv_info = PlanarInfo::new(
        33,
        19,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
    )
    .with_cicp(bt709_ycbcr);
    let yuv_bufs = make_planes(&yuv_info, 5);
    let yuv_slices = as_slices(&yuv_info, &yuv_bufs);
    for (cfg, placement, open_data) in [
        (
            ImiEncoderConfig::lossless(),
            DirectoryPlacement::None,
            false,
        ),
        (
            ImiEncoderConfig::lossless().with_effort(9.0),
            DirectoryPlacement::Front,
            false,
        ),
        (
            ImiEncoderConfig::lossless().with_lossless_tuning(
                imij::LosslessTuning::default()
                    .with_fast_lz(Some(FastLzPreset::UltraFast))
                    .with_fast_lz_backend(imij::FastLzBackend::Minlz),
            ),
            DirectoryPlacement::None,
            true,
        ),
        (
            ImiEncoderConfig::lossless().with_lossless_tuning(
                imij::LosslessTuning::default().with_fast_lz(Some(FastLzPreset::CompactFast)),
            ),
            DirectoryPlacement::None,
            false,
        ),
    ] {
        let cfgs = vec![cfg; 3];
        let file = encode_planar_with_configs(
            &yuv_info,
            &yuv_slices,
            &Metadata::default(),
            &cfgs,
            placement,
            open_data,
        )
        .unwrap();
        let dec = decode_planar(&file).unwrap();
        for (got, want) in dec.planes().iter().zip(&yuv_bufs) {
            assert_eq!(got.data(), want.as_slice());
        }
    }

    // 4. Mixed lossy Y/Cb/Cr + lossless Alpha.
    let mixed_info = PlanarInfo::new(
        32,
        24,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8).with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8)
                .with_subsampling(2, 2)
                .with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8)
                .with_subsampling(2, 2)
                .with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Alpha, SampleType::U8).with_coding(Coding::Lossless),
        ],
    )
    .with_cicp(Cicp {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 1,
        full_range: true,
    });
    let mixed_bufs = make_planes(&mixed_info, 9);
    let mixed_slices = as_slices(&mixed_info, &mixed_bufs);
    let mixed_cfgs = vec![
        ImiEncoderConfig::lossy(85.0),
        ImiEncoderConfig::lossy(85.0),
        ImiEncoderConfig::lossy(85.0),
        ImiEncoderConfig::lossless(),
    ];
    let mixed_file = encode_planar_with_configs(
        &mixed_info,
        &mixed_slices,
        &Metadata::default(),
        &mixed_cfgs,
        DirectoryPlacement::None,
        false,
    )
    .unwrap();
    let mixed_hdr = imij::header(&mixed_file).unwrap();
    assert_eq!(mixed_hdr.coding, Coding::Lossy);
    let mixed_dec = decode_planar(&mixed_file).unwrap();
    // Alpha plane MUST be 100% bit-exact lossless!
    assert_eq!(mixed_dec.planes()[3].data(), mixed_bufs[3].as_slice());

    // 5. Odd dimensions (17x13, 1x1, 33x19) and odd crop_origin ((1,1), (3,2)) exact zenpixels dims.
    for ((w, h), (ox, oy), (ew, eh)) in [
        ((17, 13), (1, 1), (9, 7)), // x0=0, x1=ceil(18/2)=9 -> 9; y0=0, y1=ceil(14/2)=7 -> 7
        ((17, 13), (3, 2), (9, 7)), // x0=1, x1=ceil(20/2)=10 -> 9; y0=1, y1=ceil(15/2)=8 -> 7
        ((1, 1), (0, 0), (1, 1)),
        ((33, 19), (1, 1), (17, 10)),
    ] {
        let info = PlanarInfo::new(
            w,
            h,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
                PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
            ],
        )
        .with_crop_origin(ox, oy)
        .with_cicp(bt709_ycbcr);
        assert_eq!(info.plane_dimensions(0).unwrap(), (w, h));
        assert_eq!(info.plane_dimensions(1).unwrap(), (ew, eh));
        assert_eq!(info.plane_dimensions(2).unwrap(), (ew, eh));
        let bufs = make_planes(&info, 21);
        let slices = as_slices(&info, &bufs);
        let file = encode_planar(
            &info,
            &slices,
            &Metadata::default(),
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();
        let dec = decode_planar(&file).unwrap();
        assert_eq!(dec.info().crop_origin(), (ox, oy));
        for (got, want) in dec.planes().iter().zip(&bufs) {
            assert_eq!(got.data(), want.as_slice());
        }
    }

    // 6. All 7 ChromaSiting values.
    for siting in [
        ChromaSiting::Unknown,
        ChromaSiting::Center,
        ChromaSiting::Left,
        ChromaSiting::TopLeft,
        ChromaSiting::Top,
        ChromaSiting::BottomLeft,
        ChromaSiting::Bottom,
    ] {
        let info = PlanarInfo::new(
            8,
            8,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
                PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
            ],
        )
        .with_cicp(bt709_ycbcr)
        .with_chroma_siting(siting);
        let bufs = make_planes(&info, siting as u64);
        let file = encode_planar(
            &info,
            &as_slices(&info, &bufs),
            &Metadata::default(),
            &ImiEncoderConfig::lossless(),
        )
        .unwrap();
        assert_eq!(decode_planar(&file).unwrap().info().chroma_siting(), siting);
    }

    // 7. CMYKA 5-plane + Generic(0..N) multi-plane (mixed types).
    let cmyka = PlanarInfo::new(
        9,
        7,
        vec![
            PlaneSpec::new(PlanarRole::Cyan, SampleType::U8),
            PlaneSpec::new(PlanarRole::Magenta, SampleType::U8),
            PlaneSpec::new(PlanarRole::Yellow, SampleType::U8),
            PlaneSpec::new(PlanarRole::Key, SampleType::U8),
            PlaneSpec::new(PlanarRole::Alpha, SampleType::U8),
        ],
    )
    .with_alpha_mode(AlphaMode::Opaque);
    let cmyka_bufs = make_planes(&cmyka, 31);
    let cmyka_file = encode_planar(
        &cmyka,
        &as_slices(&cmyka, &cmyka_bufs),
        &Metadata::default(),
        &ImiEncoderConfig::lossless(),
    )
    .unwrap();
    let cmyka_dec = decode_planar(&cmyka_file).unwrap();
    assert_eq!(cmyka_dec.info().alpha_mode(), AlphaMode::Opaque);
    for (got, want) in cmyka_dec.planes().iter().zip(&cmyka_bufs) {
        assert_eq!(got.data(), want.as_slice());
    }

    let generic = PlanarInfo::new(
        11,
        5,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::U32),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8),
            PlaneSpec::new(PlanarRole::Generic(42), SampleType::U64),
        ],
    );
    let gen_bufs = make_planes(&generic, 41);
    let gen_file = encode_planar(
        &generic,
        &as_slices(&generic, &gen_bufs),
        &Metadata::default(),
        &ImiEncoderConfig::lossless(),
    )
    .unwrap();
    let gen_dec = decode_planar(&gen_file).unwrap();
    for (got, want) in gen_dec.planes().iter().zip(&gen_bufs) {
        assert_eq!(got.data(), want.as_slice());
    }

    // 8. DecodeSession memory/output/work cap enforcement BEFORE allocating.
    let tight_limits = Limits::DEFAULT;
    let mut too_small_bytes = tight_limits;
    too_small_bytes.max_bytes = 100;
    assert_eq!(
        decode_planar_with_limits(&gen_file, &too_small_bytes),
        Err(Error::TooLarge.into())
    );
    let mut tight_work = DecodeSession::new(DecodePolicy::default().with_max_work_units(10));
    assert_eq!(
        decode_planar_with_session(&gen_file, &mut tight_work),
        Err(Error::TooLarge.into())
    );
}

#[test]
fn planar_inter_static_alpha_skip_luma_only_empty_odd_crop_and_mixed_modes() {
    let bt709_ycbcr = Cicp {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        full_range: true,
    };

    // 1. Odd canvas 17x13 with odd crop_origin (1, 1) YCbCrA 4:2:0 animation:
    //    - Frame 0: initial canvas
    //    - Frame 1: static Alpha & unchanged Cb/Cr, luma-only interior edit -> Skip Cb/Cr/Alpha
    //    - Frame 2: identical to Frame 1 -> F_PREVIOUS | F_EMPTY (0 nested bytes)
    //    - Frame 3: left-edge edit (x0 == 0) changing Y & Cb while Alpha stays static (Skip!)
    //    - Frame 4: right/bottom-edge edit (x0 + rw == W, y0 + rh == H) changing Cr only
    let info = PlanarInfo::new(
        17,
        13,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
            PlaneSpec::new(PlanarRole::Alpha, SampleType::U8),
        ],
    )
    .with_crop_origin(1, 1)
    .with_cicp(bt709_ycbcr);

    let f0 = make_planes(&info, 100);
    // Frame 1: edit only Y inside interior [3..7, 3..7] (Cb, Cr, Alpha completely unchanged!).
    let mut f1 = f0.clone();
    for y in 3..7 {
        for x in 3..7 {
            f1[0][y * 17 + x] = f1[0][y * 17 + x].wrapping_add(45);
        }
    }
    // Frame 2: identical to f1 -> must emit F_PREVIOUS | F_EMPTY.
    let f2 = f1.clone();
    // Frame 3: edit Y at left edge x=0..2, y=0..2 and Cb at (0, 0) while Alpha stays static.
    let mut f3 = f2.clone();
    f3[0][0] ^= 0x55;
    f3[0][1] ^= 0x33;
    f3[1][0] ^= 0x77;
    // Frame 4: edit Cr at right/bottom corner (plane dims = 9x7 -> sample (8, 6)).
    let mut f4 = f3.clone();
    f4[2][6 * 9 + 8] ^= 0xAA;

    let frames = [&f0, &f1, &f2, &f3, &f4];
    let mut enc = PlanarFrameEncoder::new(
        info.clone(),
        Metadata::default(),
        FrameConfig::new(ImiEncoderConfig::lossless()),
    )
    .unwrap();
    for (i, f) in frames.iter().enumerate() {
        enc.push_frame(
            &as_slices(&info, f),
            FrameDuration::from_millis(33 + i as u32),
        )
        .unwrap();
    }
    let anim =
        add_planar_pixel_checksum_with(enc.finish().unwrap(), HashAlgorithm::Xxh3_128).unwrap();

    // Inspect wire fRAM chunks directly to prove:
    // - Frame 1 has data_flags == 0x01 and Skip (plane_lens == 0) for Cb, Cr, Alpha!
    // - Frame 2 is F_PREVIOUS | F_EMPTY!
    let (_, chunks) = common::parts(&anim);
    let frams: Vec<&[u8]> = chunks
        .iter()
        .filter(|(t, _)| t == b"fRAM")
        .map(|(_, d)| d.as_slice())
        .collect();
    assert_eq!(frams.len(), 4);
    // Frame 1 (frams[0]): inspect nested DATA chunk directly to verify data_flags == 0x01,
    // Cb/Cr/Alpha modes == Skip (2), and plane_lens[1..=3] == 0!
    {
        let sig_pos = frams[0]
            .windows(8)
            .position(|w| w == b"\x89IMI\r\n\x1a\n")
            .unwrap();
        let (_, nchunks) = common::parts(&frams[0][sig_pos..]);
        let ndata = &nchunks.iter().find(|(t, _)| t == b"DATA").unwrap().1;
        assert_eq!(
            ndata[0], 0x01,
            "expected per-plane mode map data_flags=0x01"
        );
        let mode_byte = ndata[1];
        // Plane 1 (Cb), Plane 2 (Cr), Plane 3 (Alpha) MUST be Skip (2 = 0b10).
        assert_eq!((mode_byte >> 2) & 0x03, 2, "Cb should be Skip");
        assert_eq!((mode_byte >> 4) & 0x03, 2, "Cr should be Skip");
        assert_eq!((mode_byte >> 6) & 0x03, 2, "Alpha should be Skip");
        // Verify plane_lens[1..=3] are all 0 (1 byte varint 0x00 each).
        let mut pos = 2usize;
        // Skip plane_lens[0] varint:
        while ndata[pos] >= 0x80 {
            pos += 1;
        }
        pos += 1;
        assert_eq!(
            &ndata[pos..pos + 3],
            &[0, 0, 0],
            "Cb/Cr/Alpha plane_lens must be 0"
        );
    }
    // Decode and verify EVERY single frame bit-exact + pSUM verified!
    let mut dec = PlanarFrameDecoder::new(&anim).unwrap();
    assert_eq!(dec.frame_count(), 5);
    let mut canvas = PlanarImage::zeroed(info.clone()).unwrap();
    for (idx, want) in frames.iter().enumerate() {
        let fh = dec.next_frame().unwrap().unwrap();
        assert_eq!(fh.index, idx);
        if idx == 2 {
            assert!(
                fh.uses_previous && fh.coding.is_none(),
                "frame 2 should be F_PREVIOUS|F_EMPTY"
            );
        }
        dec.decode_into(&mut canvas).unwrap();
        assert_eq!(dec.pixel_checksum_status(), PixelChecksumStatus::Verified);
        for k in 0..4 {
            assert_eq!(
                canvas.planes()[k].data(),
                want[k].as_slice(),
                "frame {idx} plane {k}"
            );
        }
    }
    assert!(dec.next_frame().unwrap().is_none());

    // 2. Mixed 64-bit Generic (Intra inside dependent frame) + U16 sibling (Inter) + static U8 (Skip).
    let mixed64 = PlanarInfo::new(
        16,
        12,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::U16),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U64),
            PlaneSpec::new(PlanarRole::Generic(2), SampleType::U8),
        ],
    );
    let m0 = make_planes(&mixed64, 200);
    let mut m1 = m0.clone();
    // Slight delta on U16 plane (inter-friendly) + change on U64 plane (must use Intra); U8 untouched (Skip).
    for i in 0..8 {
        m1[0][i * 2] = m1[0][i * 2].wrapping_add(1);
        m1[1][i * 8] ^= 0x0F;
    }
    let mut enc64 = PlanarFrameEncoder::new(
        mixed64.clone(),
        Metadata::default(),
        FrameConfig::new(ImiEncoderConfig::lossless()),
    )
    .unwrap();
    enc64
        .push_frame(&as_slices(&mixed64, &m0), FrameDuration::from_millis(20))
        .unwrap();
    enc64
        .push_frame(&as_slices(&mixed64, &m1), FrameDuration::from_millis(20))
        .unwrap();
    let anim64 = enc64.finish().unwrap();
    let mut dec64 = PlanarFrameDecoder::new(&anim64).unwrap();
    let mut c64 = PlanarImage::zeroed(mixed64.clone()).unwrap();
    for want in [&m0, &m1] {
        dec64.next_frame().unwrap().unwrap();
        dec64.decode_into(&mut c64).unwrap();
        for (got, want_p) in c64.planes().iter().zip(want) {
            assert_eq!(got.data(), want_p.as_slice());
        }
    }

    // 3. Fast LZ (TempSpan8/TempSub) LZ inter on planar YCbCr 4:2:0!
    let lz_info = PlanarInfo::new(
        64,
        48,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
    )
    .with_cicp(bt709_ycbcr);
    let lz0 = make_planes(&lz_info, 300);
    let mut lz1 = lz0.clone();
    for y in 8..24 {
        for x in 8..24 {
            lz1[0][y * 64 + x] = lz1[0][y * 64 + x].wrapping_add(2);
        }
    }
    let mut lz_enc = PlanarFrameEncoder::new(
        lz_info.clone(),
        Metadata::default(),
        FrameConfig::new(ImiEncoderConfig::lossless().with_lossless_tuning(
            imij::LosslessTuning::default().with_fast_lz(Some(FastLzPreset::CompactFast)),
        )),
    )
    .unwrap();
    lz_enc
        .push_frame(&as_slices(&lz_info, &lz0), FrameDuration::from_millis(16))
        .unwrap();
    lz_enc
        .push_frame(&as_slices(&lz_info, &lz1), FrameDuration::from_millis(16))
        .unwrap();
    let lz_anim = lz_enc.finish().unwrap();
    let mut lz_dec = PlanarFrameDecoder::new(&lz_anim).unwrap();
    let mut lz_canvas = PlanarImage::zeroed(lz_info.clone()).unwrap();
    for want in [&lz0, &lz1] {
        lz_dec.next_frame().unwrap().unwrap();
        lz_dec.decode_into(&mut lz_canvas).unwrap();
        for (got, want_p) in lz_canvas.planes().iter().zip(want) {
            assert_eq!(got.data(), want_p.as_slice());
        }
    }

    // 4. Mixed lossy planar inter Y/Cb/Cr + lossless Skip/Inter Alpha!
    let lossy_info = PlanarInfo::new(
        32,
        24,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8).with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8)
                .with_subsampling(2, 2)
                .with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8)
                .with_subsampling(2, 2)
                .with_coding(Coding::Lossy),
            PlaneSpec::new(PlanarRole::Alpha, SampleType::U8).with_coding(Coding::Lossless),
        ],
    )
    .with_cicp(Cicp {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 1,
        full_range: true,
    });
    let lf0 = make_planes(&lossy_info, 400);
    let mut lf1 = lf0.clone();
    // Change Y slightly, leave Alpha untouched (Skip!).
    for px in &mut lf1[0][..16] {
        *px = px.wrapping_add(15);
    }
    let mut lf2 = lf1.clone();
    // Change Alpha slightly (Inter/Intra lossless!).
    for px in &mut lf2[3][..8] {
        *px = px.wrapping_add(7);
    }
    let mut l_enc = PlanarFrameEncoder::with_plane_configs(
        lossy_info.clone(),
        Metadata::default(),
        FrameConfig::new(ImiEncoderConfig::lossy(85.0)),
        vec![
            ImiEncoderConfig::lossy(85.0),
            ImiEncoderConfig::lossy(85.0),
            ImiEncoderConfig::lossy(85.0),
            ImiEncoderConfig::lossless(),
        ],
    )
    .unwrap();
    for f in [&lf0, &lf1, &lf2] {
        l_enc
            .push_frame(&as_slices(&lossy_info, f), FrameDuration::from_millis(33))
            .unwrap();
    }
    let l_anim =
        add_planar_pixel_checksum_with(l_enc.finish().unwrap(), HashAlgorithm::Xxh3_128).unwrap();
    let mut l_dec = PlanarFrameDecoder::new(&l_anim).unwrap();
    let mut l_canvas = PlanarImage::zeroed(lossy_info.clone()).unwrap();
    for (idx, want) in [&lf0, &lf1, &lf2].into_iter().enumerate() {
        l_dec.next_frame().unwrap().unwrap();
        l_dec.decode_into(&mut l_canvas).unwrap();
        assert_eq!(l_dec.pixel_checksum_status(), PixelChecksumStatus::Verified);
        // Lossless Alpha MUST match bit-for-bit across all frames!
        assert_eq!(
            l_canvas.planes()[3].data(),
            want[3].as_slice(),
            "frame {idx} alpha"
        );
    }
}

#[test]
fn planar_unified_sequence_frame_reference_and_psum_preserves_signaling_nans() {
    // Generic F32 + U8 planar sequence with signaling NaN payloads (0x7F80_0001, 0x7FC0_1234, -0.0).
    let info = PlanarInfo::new(
        8,
        4,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::F32),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8),
        ],
    );
    let mut f32_0 = Vec::with_capacity(8 * 4 * 4);
    let special_bits = [
        0x7F80_0001u32, // signaling NaN payload 1
        0x7FC0_1234u32, // quiet NaN payload
        0x8000_0000u32, // -0.0
        0x3F80_0000u32, // 1.0
    ];
    for i in 0..(8 * 4) {
        let bits = special_bits[i % special_bits.len()];
        f32_0.extend_from_slice(&bits.to_ne_bytes());
    }
    let u8_0: Vec<u8> = (0..32).map(|i| (i * 5) as u8).collect();
    let item0_bufs = vec![f32_0.clone(), u8_0.clone()];

    // Item 1: F32 plane identical (Skip!), U8 plane modified -> predicts from item 0 via FRAME_REFERENCE.
    let mut u8_1 = u8_0.clone();
    u8_1[0] ^= 0xFF;
    u8_1[15] ^= 0x55;
    let item1_bufs = vec![f32_0.clone(), u8_1.clone()];

    // Item 2: F32 plane gets another signaling NaN payload, U8 identical to item 0 -> predicts from item 0!
    let mut f32_2 = f32_0.clone();
    f32_2[0..4].copy_from_slice(&0x7F80_0042u32.to_ne_bytes());
    let item2_bufs = vec![f32_2.clone(), u8_0.clone()];

    let mut seq = PlanarSequenceEncoder::new(
        SequenceKind::Animation,
        FrameConfig::new(ImiEncoderConfig::lossless()),
    );
    let r0 = seq
        .push(
            &info,
            &as_slices(&info, &item0_bufs),
            None,
            FrameDuration::from_millis(50),
            None,
            None,
        )
        .unwrap();
    let _r1 = seq
        .push(
            &info,
            &as_slices(&info, &item1_bufs),
            None,
            FrameDuration::from_millis(50),
            Some((0, &r0)),
            None,
        )
        .unwrap();
    let _r2 = seq
        .push(
            &info,
            &as_slices(&info, &item2_bufs),
            None,
            FrameDuration::from_millis(50),
            Some((0, &r0)),
            None,
        )
        .unwrap();
    let file = seq.finish_with_psum(HashAlgorithm::Xxh3_128).unwrap();

    // Decode all 3 items using explicit FRAME_REFERENCE and verify bit-exact NaN payloads + pSUM.
    let mut dec = PlanarFrameDecoder::new(&file).unwrap();
    assert_eq!(dec.frame_count(), 3);
    let mut decoded_items: Vec<PlanarImage> = Vec::new();
    for (idx, want) in [&item0_bufs, &item1_bufs, &item2_bufs]
        .into_iter()
        .enumerate()
    {
        let fh = dec.next_frame().unwrap().unwrap();
        let mut canvas = PlanarImage::zeroed(info.clone()).unwrap();
        let ref_img = fh.reference_index.map(|ri| &decoded_items[ri]);
        if idx > 0 {
            assert_eq!(fh.reference_index, Some(0));
            assert_eq!(
                fh.reference_hash,
                Some(
                    digest_planar(
                        fh.reference_hash.unwrap().algorithm(),
                        &info,
                        0,
                        &decoded_items[0].plane_slices(),
                    )
                    .unwrap()
                )
            );
        }
        dec.decode_into_with_reference(&mut canvas, ref_img)
            .unwrap();
        assert_eq!(dec.pixel_checksum_status(), PixelChecksumStatus::Verified);
        assert_eq!(canvas.planes()[0].data(), want[0].as_slice());
        assert_eq!(canvas.planes()[1].data(), want[1].as_slice());
        decoded_items.push(canvas);
    }
}

/// Helper to build a raw V4 planar file with caller-controlled header fields, `HEADER_PLANAR`
/// record bytes, `DATA` payload bytes, and optional trailing `uIDX`.
#[allow(clippy::too_many_arguments)]
fn craft_raw_planar_file(
    present: u64,
    features: u64,
    coding: Option<u8>,
    sample: Option<u8>,
    channels: Option<u8>,
    cicp: Option<[u8; 4]>,
    bits: Option<&[u8]>,
    alpha: Option<u8>,
    width: u64,
    height: u64,
    planar_rec: &[u8],
    data_payload: &[u8],
    append_uidx: bool,
) -> Vec<u8> {
    let mut h = Vec::new();
    h.push(1); // frozen v1
    put_varint(&mut h, present);
    if present & (1 << 2) != 0 {
        put_varint(&mut h, features);
    }
    if present & (1 << 0) != 0 {
        h.push(coding.unwrap());
    }
    if present & (1 << 1) != 0 {
        h.push(sample.unwrap());
    }
    if present & (1 << 3) != 0 {
        h.push(channels.unwrap());
    }
    if present & (1 << 6) != 0 {
        h.extend_from_slice(&cicp.unwrap());
    }
    if present & (1 << 7) != 0 {
        h.extend_from_slice(bits.unwrap());
    }
    if present & (1 << 8) != 0 {
        h.push(alpha.unwrap());
    }
    put_varint(&mut h, width);
    put_varint(&mut h, height);
    put_varint(&mut h, 33); // HEADER_PLANAR
    put_varint(&mut h, planar_rec.len() as u64);
    h.extend_from_slice(planar_rec);

    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'I', b'M', b'I', 0x0D, 0x0A, 0x1A, 0x0A]);
    put_varint(&mut out, h.len() as u64);
    out.extend_from_slice(&h);
    out.extend_from_slice(b"DATA");
    put_varint(&mut out, data_payload.len() as u64 + 1);
    out.extend_from_slice(data_payload);
    if append_uidx {
        out.extend_from_slice(b"uIDX");
        put_varint(&mut out, 5);
        out.extend_from_slice(&[0, 0, 0, 0]);
    }
    out
}

#[test]
fn planar_exhaustive_negative_header_data_and_inter_tests() {
    let feat_planar = 1u64 << imij::Feature::Planar.id();
    // Minimal valid 1-plane Y U8 HEADER_PLANAR record: flags=0, count=1, role=0(Y), sample=0(U8), sig=0, hx=1, vy=1.
    let valid_rec = [0u8, 1, 0, 0, 0, 1, 1];

    // 1. F_SAMPLE, F_CHANNELS, F_BITS nonzero on planar -> Corrupt.
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            (1 << 2) | (1 << 1),
            feat_planar,
            None,
            Some(0),
            None,
            None,
            None,
            None,
            4,
            4,
            &valid_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            (1 << 2) | (1 << 3),
            feat_planar,
            None,
            None,
            Some(1),
            None,
            None,
            None,
            4,
            4,
            &valid_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            (1 << 2) | (1 << 7),
            feat_planar,
            None,
            None,
            None,
            None,
            Some(&[8, 8, 8]),
            None,
            4,
            4,
            &valid_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 2. coding_byte == 2 (QYbr) accepted on U8 planar, forbidden on F16 planar -> Corrupt.
    let qybr_hdr = imij::header(&craft_raw_planar_file(
        (1 << 2) | (1 << 0),
        feat_planar,
        Some(2),
        None,
        None,
        None,
        None,
        None,
        4,
        4,
        &valid_rec,
        &[0],
        false,
    ))
    .unwrap();
    assert_eq!(qybr_hdr.lossy_color, Some(imij::LossyColor::QYbr));
    let mut f16_rec = valid_rec;
    f16_rec[3] = SampleType::F16 as u8;
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            (1 << 2) | (1 << 0),
            feat_planar,
            Some(2),
            None,
            None,
            None,
            None,
            None,
            4,
            4,
            &f16_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 3. F_ALPHA without Alpha plane -> Corrupt.
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            (1 << 2) | (1 << 8),
            feat_planar,
            None,
            None,
            None,
            None,
            None,
            Some(1),
            4,
            4,
            &valid_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 4. HEADER_PLANAR without Feature::Planar -> Corrupt.
    assert!(matches!(
        imij::header(&craft_raw_planar_file(
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            4,
            4,
            &valid_rec,
            &[0],
            false
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 5. plane_count == 0 -> Corrupt; duplicate roles -> Corrupt; mixed RGB+YCbCr -> Corrupt;
    //    MC == 0 with Cb/Cr -> Corrupt; missing (1,1) anchor -> Corrupt; unknown flags/role -> Unsupported.
    let bad_corrupt_recs: &[&[u8]] = &[
        &[0, 0],                                       // plane_count == 0
        &[0, 2, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],         // duplicate Y
        &[0, 2, 11, 5, 0, 0, 1, 1, 11, 5, 0, 0, 1, 1], // duplicate Generic(5)
        &[0, 2, 0, 0, 0, 1, 1, 3, 0, 0, 1, 1],         // mixed Y + R
        &[0, 2, 0, 0, 0, 1, 1, 1, 0, 0, 2, 2],         // Cb with default MC == 0
        &[0, 1, 0, 0, 0, 2, 2],                        // missing (1, 1) anchor
        &[1, 1, 0, 0, 0, 0, 0, 1, 1],                  // non-canonical crop_origin (0, 0)
        &[2, 1, 0, 0, 0, 0, 1, 1],                     // chroma_siting == 0
        &[2, 1, 7, 0, 0, 0, 1, 1],                     // chroma_siting == 7
        &[0, 1, 0, 0, 8, 1, 1],                        // sig_bits == sample.depth()
    ];
    for rec in bad_corrupt_recs {
        assert!(
            matches!(
                imij::header(&craft_raw_planar_file(
                    1 << 2,
                    feat_planar,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    4,
                    4,
                    rec,
                    &[0],
                    false
                ))
                .map_err(|err| err.decompose().0),
                Err(Error::Corrupt(_))
            ),
            "expected Corrupt for rec {rec:?}"
        );
    }
    let bad_unsupported_recs: &[&[u8]] = &[
        &[0x08, 1, 0, 0, 0, 1, 1], // unknown header flags bit 3
        &[0, 1, 12, 0, 0, 1, 1],   // unknown role_kind 12
        &[4, 1, 0, 0, 0, 1, 1, 3], // unknown per-plane coding 3
    ];
    for rec in bad_unsupported_recs {
        assert!(
            matches!(
                imij::header(&craft_raw_planar_file(
                    1 << 2,
                    feat_planar,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    4,
                    4,
                    rec,
                    &[0],
                    false
                ))
                .map_err(|err| err.decompose().0),
                Err(Error::Unsupported(_))
            ),
            "expected Unsupported for rec {rec:?}"
        );
    }

    // 6. Outer uIDX chunk on planar file -> Corrupt.
    let valid_info = PlanarInfo::new(4, 4, vec![PlaneSpec::new(PlanarRole::Y, SampleType::U8)]);
    let valid_bufs = make_planes(&valid_info, 1);
    let valid_file = encode_planar(
        &valid_info,
        &as_slices(&valid_info, &valid_bufs),
        &Metadata::default(),
        &ImiEncoderConfig::lossless(),
    )
    .unwrap();
    let (vh, mut vchunks) = common::parts(&valid_file);
    vchunks.push((*b"uIDX", vec![0; 16]));
    let with_uidx = common::join(&vh, &vchunks, false);
    assert!(matches!(
        decode_planar(&with_uidx).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 7. Tail directory inside a planar sub-plane -> Corrupt.
    let tail_sub = imij::v4::encode_numeric(
        imij::ImageInfo::new(4, 4, imij::Channels::Gray, SampleType::U8),
        &valid_bufs[0],
        4,
        &Metadata::default(),
        &ImiEncoderConfig::lossless().with_row_groups(Some(imij::RowGroups::new(4, 4, 16 << 20))),
        imij::v4::SpatialConfig {
            tile_columns: 1,
            tile_rows: 1,
            order: imij::v4::TileOrder::Raster,
            integrity: imij::v4::ObjectIntegrity::None,
            limits: imij::v4::TileLimits {
                max_object_bytes: 1 << 20,
                max_tile_bytes: 1 << 20,
            },
        },
    )
    .unwrap();
    let (_, tchunks) = common::parts(&tail_sub);
    let tail_data = &tchunks.iter().find(|(t, _)| t == b"DATA").unwrap().1;
    let mut bad_tail_planar_data = vec![0u8]; // data_flags = 0
    put_varint(&mut bad_tail_planar_data, tail_data.len() as u64);
    bad_tail_planar_data.extend_from_slice(tail_data);
    let (_, mut vchunks2) = common::parts(&valid_file);
    vchunks2.iter_mut().find(|(t, _)| t == b"DATA").unwrap().1 = bad_tail_planar_data;
    assert!(matches!(
        decode_planar(&common::join(&vh, &vchunks2, false)).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 8. Planar DATA framing negatives on standalone still image:
    //    - data_flags == 0x01 on still (inter == false) -> Corrupt
    //    - data_flags == 0x02 -> Unsupported
    //    - truncated / overlong plane_lens -> Corrupt
    //    - plane_lens[0] == 0 for Intra -> Corrupt
    for (bad_data, expect_unsupported) in [
        (vec![0x01, 0x00, 1, 0], false), // data_flags=0x01 on still
        (vec![0x02, 1, 0], true),        // unknown data_flags=0x02
        (vec![0x00, 10, 1, 2], false),   // truncated plane_lens
        (vec![0x00, 1, 1, 2], false),    // overlong trailing byte
        (vec![0x00, 0], false),          // zero plane_lens on Intra
    ] {
        let mut vc = common::parts(&valid_file).1;
        vc.iter_mut().find(|(t, _)| t == b"DATA").unwrap().1 = bad_data;
        let f = common::join(&vh, &vc, false);
        if expect_unsupported {
            assert!(matches!(
                decode_planar(&f).map_err(|err| err.decompose().0),
                Err(Error::Unsupported(_))
            ));
        } else {
            assert!(matches!(
                decode_planar(&f).map_err(|err| err.decompose().0),
                Err(Error::Corrupt(_))
            ));
        }
    }

    // 9. Planar inter negative tests (§3.6.1 & §3.5):
    let bt709 = Cicp {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        full_range: true,
    };
    let canvas = PlanarInfo::new(
        17,
        13,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
    )
    .with_crop_origin(1, 1)
    .with_cicp(bt709);

    // Unaligned x0: canvas_ox=1, x0=2 -> (1+2)%2 = 1 != 0 -> Corrupt!
    let nested_bad_x0 = PlanarInfo::new(4, 4, canvas.planes().to_vec()).with_cicp(bt709);
    assert!(matches!(
        validate_planar_subrect(&canvas, &nested_bad_x0, 2, 1),
        Err(Error::Corrupt("unaligned planar frame rectangle"))
    ));
    // Unaligned interior right edge: canvas_ox=1, x0=1 (aligned: 2%2=0), rw=3 -> (1+1+3)=5%2=1 != 0 -> Corrupt!
    let nested_bad_rw = PlanarInfo::new(3, 4, canvas.planes().to_vec()).with_cicp(bt709);
    assert!(matches!(
        validate_planar_subrect(&canvas, &nested_bad_rw, 1, 1),
        Err(Error::Corrupt("unaligned planar frame rectangle"))
    ));
    // Wrong nested crop_origin: x0 == 0 requires nested_ox == canvas_ox (1), passing 0 -> Corrupt!
    let nested_bad_ox = PlanarInfo::new(5, 5, canvas.planes().to_vec())
        .with_crop_origin(0, 1)
        .with_cicp(bt709);
    assert!(matches!(
        validate_planar_subrect(&canvas, &nested_bad_ox, 0, 0),
        Err(Error::Corrupt("planar frame crop_origin mismatch"))
    ));
    // Mismatched nested layout (different siting / subsampling / sample / role) -> Corrupt!
    let nested_bad_siting = PlanarInfo::new(17, 13, canvas.planes().to_vec())
        .with_crop_origin(1, 1)
        .with_chroma_siting(ChromaSiting::Center)
        .with_cicp(bt709);
    assert!(matches!(
        validate_planar_subrect(&canvas, &nested_bad_siting, 0, 0),
        Err(Error::Corrupt("planar frame layout differs from canvas"))
    ));

    // Dependent fRAM plane_modes negatives: Skip with nonzero len, reserved mode 3 (Unsupported),
    // nonzero unused high bits in plane_modes -> Corrupt.
    let f0 = make_planes(&canvas, 1);
    let mut f1 = f0.clone();
    f1[0][0] ^= 1;
    let mut enc = PlanarFrameEncoder::new(
        canvas.clone(),
        Metadata::default(),
        FrameConfig::new(ImiEncoderConfig::lossless()),
    )
    .unwrap();
    enc.push_frame(&as_slices(&canvas, &f0), FrameDuration::from_millis(16))
        .unwrap();
    enc.push_frame(&as_slices(&canvas, &f1), FrameDuration::from_millis(16))
        .unwrap();
    let anim = enc.finish().unwrap();
    let (ah, achunks) = common::parts(&anim);

    // Helper to patch the nested DATA payload inside the fRAM chunk.
    let patch_fram_nested_data = |new_data: &[u8]| -> Vec<u8> {
        let mut chunks = achunks.clone();
        let fram = &mut chunks.iter_mut().find(|(t, _)| t == b"fRAM").unwrap().1;
        // Locate nested IMIJ signature inside fRAM payload.
        let sig_pos = fram
            .windows(8)
            .position(|w| w == b"\x89IMI\r\n\x1a\n")
            .unwrap();
        let (nh, mut nchunks) = common::parts(&fram[sig_pos..]);
        nchunks.iter_mut().find(|(t, _)| t == b"DATA").unwrap().1 = new_data.to_vec();
        let new_nested = common::join(&nh, &nchunks, false);
        fram.truncate(sig_pos);
        fram.extend_from_slice(&new_nested);
        common::join(&ah, &chunks, false)
    };

    // 3 planes -> 6 used bits in 1 mode byte, top 2 bits (0xC0) MUST be 0!
    // (a) Nonzero unused high bits in plane_modes (0xC0 | all-skip 0b10_10_10 = 0xEA):
    let bad_unused = patch_fram_nested_data(&[0x01, 0xEA, 0, 0, 0]);
    let mut d1 = PlanarFrameDecoder::new(&bad_unused).unwrap();
    let mut c = PlanarImage::zeroed(canvas.clone()).unwrap();
    d1.next_frame().unwrap().unwrap();
    d1.decode_into(&mut c).unwrap();
    d1.next_frame().unwrap().unwrap();
    assert!(matches!(d1.decode_into(&mut c), Err(Error::Corrupt(_))));

    // (b) Reserved plane mode 3 (0b00_11_10_10 = 0x3A) -> Unsupported!
    let bad_mode3 = patch_fram_nested_data(&[0x01, 0x3A, 0, 0, 1, 0]);
    let mut d2 = PlanarFrameDecoder::new(&bad_mode3).unwrap();
    d2.next_frame().unwrap().unwrap();
    d2.decode_into(&mut c).unwrap();
    d2.next_frame().unwrap().unwrap();
    assert!(matches!(d2.decode_into(&mut c), Err(Error::Unsupported(_))));

    // (c) Skip with nonzero plane_lens[0] (all-skip 0b00_10_10_10 = 0x2A, len[0] = 1) -> Corrupt!
    let bad_skip_nz = patch_fram_nested_data(&[0x01, 0x2A, 1, 0, 0, 0xFF]);
    let mut d3 = PlanarFrameDecoder::new(&bad_skip_nz).unwrap();
    d3.next_frame().unwrap().unwrap();
    d3.decode_into(&mut c).unwrap();
    d3.next_frame().unwrap().unwrap();
    assert!(matches!(d3.decode_into(&mut c), Err(Error::Corrupt(_))));

    // (d) Inter with zero plane_lens[0] (mode0=Inter(1), mode1=Skip(2), mode2=Skip(2) -> 0b00_10_10_01 = 0x29) -> Corrupt!
    let bad_inter_zero = patch_fram_nested_data(&[0x01, 0x29, 0, 0, 0]);
    let mut d4 = PlanarFrameDecoder::new(&bad_inter_zero).unwrap();
    d4.next_frame().unwrap().unwrap();
    d4.decode_into(&mut c).unwrap();
    d4.next_frame().unwrap().unwrap();
    assert!(matches!(d4.decode_into(&mut c), Err(Error::Corrupt(_))));
}

#[test]
fn planar_lossy_supports_qybr_and_rejects_invalid_color_combinations() {
    use imij::{DecodeSpeed, LossyColor};

    let meta = Metadata::default();
    let lossy_auto = ImiEncoderConfig::lossy(85.0);
    let lossy_fastest = ImiEncoderConfig::lossy(85.0).with_decode_speed(DecodeSpeed::Fastest);
    let lossy_qybr = ImiEncoderConfig::lossy(85.0).tune_lossy(|t| t.set_color(LossyColor::QYbr));
    let lossy_xyb = ImiEncoderConfig::lossy(85.0).tune_lossy(|t| t.set_color(LossyColor::Xyb));

    let y_unk = PlanarInfo::new(16, 16, vec![PlaneSpec::new(PlanarRole::Y, SampleType::U8)])
        .with_cicp(Cicp::UNSPECIFIED);
    let rgb_unk = PlanarInfo::new(
        16,
        16,
        vec![
            PlaneSpec::new(PlanarRole::R, SampleType::U8),
            PlaneSpec::new(PlanarRole::G, SampleType::U8),
            PlaneSpec::new(PlanarRole::B, SampleType::U8),
        ],
    )
    .with_cicp(Cicp::UNSPECIFIED);
    let cmyk_default = PlanarInfo::new(
        16,
        16,
        vec![
            PlaneSpec::new(PlanarRole::Cyan, SampleType::U8),
            PlaneSpec::new(PlanarRole::Magenta, SampleType::U8),
            PlaneSpec::new(PlanarRole::Yellow, SampleType::U8),
            PlaneSpec::new(PlanarRole::Key, SampleType::U8),
        ],
    );
    let generic_u16 = PlanarInfo::new(
        16,
        16,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), SampleType::U16).with_significant_bits(12),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U16).with_significant_bits(12),
        ],
    );

    // 1. Unspecified-transfer integer planar (Y_unk, RGB_unk, CMYK, Generic):
    // Auto resolves to code-value QYbr (`coding = 2`) across still, with_configs,
    // PlanarFrameEncoder, and PlanarSequenceEncoder; explicit XYB fails closed.
    for (label, info) in [
        ("Y_unk", &y_unk),
        ("RGB_unk", &rgb_unk),
        ("CMYK_default", &cmyk_default),
        ("Generic_u12", &generic_u16),
    ] {
        let f0 = make_planes(info, 42);
        let mut f1 = f0.clone();
        f1[0][0] ^= 0x0F;
        let slices0 = as_slices(info, &f0);
        let slices1 = as_slices(info, &f1);

        let err = encode_planar(info, &slices0, &meta, &lossy_xyb)
            .unwrap_err()
            .decompose()
            .0;
        assert!(
            matches!(err, Error::Unsupported(_)),
            "{label} explicit XYB expected Unsupported, got {err:?}"
        );

        let still = encode_planar(info, &slices0, &meta, &lossy_auto).unwrap();
        assert_eq!(
            imij::header(&still).unwrap().lossy_color,
            Some(LossyColor::QYbr),
            "{label} still Auto should encode as QYbr"
        );
        let dec = decode_planar(&still).unwrap();
        assert_eq!(dec.info(), info, "{label} still info");

        let cfgs = vec![lossy_auto.clone(); info.plane_count()];
        let wc = encode_planar_with_configs(
            info,
            &slices0,
            &meta,
            &cfgs,
            DirectoryPlacement::Front,
            false,
        )
        .unwrap();
        assert_eq!(
            imij::header(&wc).unwrap().lossy_color,
            Some(LossyColor::QYbr),
            "{label} with_configs QYbr"
        );
        decode_planar(&wc).unwrap();

        let mut fenc = PlanarFrameEncoder::new(
            info.clone(),
            meta.clone(),
            FrameConfig::new(lossy_auto.clone()),
        )
        .unwrap();
        fenc.push_frame(&slices0, FrameDuration::from_millis(16))
            .unwrap();
        fenc.push_frame(&slices1, FrameDuration::from_millis(16))
            .unwrap();
        let anim = fenc.finish().unwrap();
        assert_eq!(
            imij::header(&anim).unwrap().lossy_color,
            Some(LossyColor::QYbr),
            "{label} anim QYbr"
        );
        let mut fdec = PlanarFrameDecoder::new(&anim).unwrap();
        let mut canvas = PlanarImage::zeroed(info.clone()).unwrap();
        assert!(fdec.next_frame().unwrap().is_some());
        fdec.decode_into(&mut canvas).unwrap();
        assert!(fdec.next_frame().unwrap().is_some());
        fdec.decode_into(&mut canvas).unwrap();

        let mut senc = PlanarSequenceEncoder::new(
            SequenceKind::Animation,
            FrameConfig::new(lossy_auto.clone()),
        );
        let r0 = senc
            .push(
                info,
                &slices0,
                None,
                FrameDuration::from_millis(16),
                None,
                None,
            )
            .unwrap();
        let _r1 = senc
            .push(
                info,
                &slices1,
                None,
                FrameDuration::from_millis(16),
                Some((0, &r0)),
                None,
            )
            .unwrap();
        let seq = senc.finish().unwrap();
        assert_eq!(
            imij::header(&seq).unwrap().lossy_color,
            Some(LossyColor::QYbr),
            "{label} seq QYbr"
        );
        let mut sdec = PlanarFrameDecoder::new(&seq).unwrap();
        let mut prev_img = PlanarImage::zeroed(info.clone()).unwrap();
        let mut cur_img = PlanarImage::zeroed(info.clone()).unwrap();
        assert!(sdec.next_frame().unwrap().is_some());
        sdec.decode_into(&mut prev_img).unwrap();
        let fh1 = sdec.next_frame().unwrap().unwrap();
        let refr = fh1.reference_index.map(|_| &prev_img);
        sdec.decode_into_with_reference(&mut cur_img, refr).unwrap();
    }

    // 2. Known sRGB planar: Auto picks XYB (`coding = 1`), Fastest and explicit QYbr pick QYbr (`coding = 2`).
    let y_srgb = PlanarInfo::new(16, 16, vec![PlaneSpec::new(PlanarRole::Y, SampleType::U8)])
        .with_cicp(Cicp::SRGB);
    let rgb_srgb = PlanarInfo::new(
        16,
        16,
        vec![
            PlaneSpec::new(PlanarRole::R, SampleType::U8),
            PlaneSpec::new(PlanarRole::G, SampleType::U8),
            PlaneSpec::new(PlanarRole::B, SampleType::U8),
        ],
    )
    .with_cicp(Cicp::SRGB);

    for (label, info) in [("Y_srgb", &y_srgb), ("RGB_srgb", &rgb_srgb)] {
        let bufs = make_planes(info, 77);
        let slices = as_slices(info, &bufs);

        for (cname, cfg, want) in [
            ("auto", &lossy_auto, LossyColor::QYbr),
            ("fastest", &lossy_fastest, LossyColor::QYbr),
            ("explicit_qybr", &lossy_qybr, LossyColor::QYbr),
        ] {
            let file = encode_planar(info, &slices, &meta, cfg).unwrap();
            assert_eq!(
                imij::header(&file).unwrap().lossy_color,
                Some(want),
                "{label} {cname}"
            );
            decode_planar(&file).unwrap();
        }
    }

    // 3. Per-plane coding byte (`0 = Lossless, 1 = LossyXyb, 2 = LossyQYbr`) on YCbCr + Alpha:
    // Y uses XYB (1), Cb/Cr use QYbr (2, zero EOTF), Alpha uses Lossless (0).
    let ycbcr_mixed = PlanarInfo::new(
        16,
        16,
        vec![
            PlaneSpec::new(PlanarRole::Y, SampleType::U8).with_lossy_color(LossyColor::Xyb),
            PlaneSpec::new(PlanarRole::Cb, SampleType::U8)
                .with_subsampling(2, 2)
                .with_lossy_color(LossyColor::QYbr),
            PlaneSpec::new(PlanarRole::Cr, SampleType::U8)
                .with_subsampling(2, 2)
                .with_lossy_color(LossyColor::QYbr),
            PlaneSpec::new(PlanarRole::Alpha, SampleType::U8).with_coding(Coding::Lossless),
        ],
    )
    .with_cicp(Cicp {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 1,
        full_range: true,
    });
    let ycbcr_bufs = make_planes(&ycbcr_mixed, 99);
    let ycbcr_file = encode_planar(
        &ycbcr_mixed,
        &as_slices(&ycbcr_mixed, &ycbcr_bufs),
        &meta,
        &lossy_auto,
    )
    .unwrap();
    let ycbcr_hdr = imij::header(&ycbcr_file).unwrap();
    assert_eq!(ycbcr_hdr.coding, Coding::Lossy);
    assert_eq!(ycbcr_hdr.lossy_color, Some(LossyColor::Xyb));
    let ycbcr_dec = decode_planar(&ycbcr_file).unwrap();
    assert_eq!(
        ycbcr_dec.info().planes()[0].lossy_color(),
        Some(LossyColor::Xyb)
    );
    assert_eq!(
        ycbcr_dec.info().planes()[1].lossy_color(),
        Some(LossyColor::QYbr)
    );
    assert_eq!(
        ycbcr_dec.info().planes()[2].lossy_color(),
        Some(LossyColor::QYbr)
    );
    assert_eq!(
        ycbcr_dec.info().planes()[3].coding(),
        Some(Coding::Lossless)
    );
    assert_eq!(ycbcr_dec.planes()[3].data(), ycbcr_bufs[3].as_slice());

    // 4. Float planar rejects explicit QYbr, while Auto/Fastest fall back to XYB.
    let y_f16 = PlanarInfo::new(16, 16, vec![PlaneSpec::new(PlanarRole::Y, SampleType::F16)])
        .with_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        });
    let f16_bufs = make_planes(&y_f16, 12);
    let err = encode_planar(&y_f16, &as_slices(&y_f16, &f16_bufs), &meta, &lossy_qybr)
        .unwrap_err()
        .decompose()
        .0;
    assert!(matches!(err, Error::Unsupported(_)));
    let f16_fast =
        encode_planar(&y_f16, &as_slices(&y_f16, &f16_bufs), &meta, &lossy_fastest).unwrap();
    assert_eq!(
        imij::header(&f16_fast).unwrap().lossy_color,
        Some(LossyColor::Xyb)
    );
    decode_planar(&f16_fast).unwrap();

    // 5. Inter planar frame encoder + sequence encoder controls on sRGB Y (XYB).
    let f0 = make_planes(&y_srgb, 11);
    let mut f1 = f0.clone();
    f1[0][0] ^= 0x3F;
    let mut fenc = PlanarFrameEncoder::new(
        y_srgb.clone(),
        meta.clone(),
        FrameConfig::new(lossy_auto.clone()),
    )
    .unwrap();
    fenc.push_frame(&as_slices(&y_srgb, &f0), FrameDuration::from_millis(16))
        .unwrap();
    fenc.push_frame(&as_slices(&y_srgb, &f1), FrameDuration::from_millis(16))
        .unwrap();
    let anim = fenc.finish().unwrap();
    let mut fdec = PlanarFrameDecoder::new(&anim).unwrap();
    let mut canvas = PlanarImage::zeroed(y_srgb.clone()).unwrap();
    assert!(fdec.next_frame().unwrap().is_some());
    fdec.decode_into(&mut canvas).unwrap();
    assert!(fdec.next_frame().unwrap().is_some());
    fdec.decode_into(&mut canvas).unwrap();

    let mut senc =
        PlanarSequenceEncoder::new(SequenceKind::Animation, FrameConfig::new(lossy_auto));
    let r0 = senc
        .push(
            &y_srgb,
            &as_slices(&y_srgb, &f0),
            None,
            FrameDuration::from_millis(16),
            None,
            None,
        )
        .unwrap();
    let _r1 = senc
        .push(
            &y_srgb,
            &as_slices(&y_srgb, &f1),
            None,
            FrameDuration::from_millis(16),
            Some((0, &r0)),
            None,
        )
        .unwrap();
    let seq = senc.finish().unwrap();
    let mut sdec = PlanarFrameDecoder::new(&seq).unwrap();
    assert_eq!(sdec.frame_count(), 2);
    let mut prev_img = PlanarImage::zeroed(y_srgb.clone()).unwrap();
    let mut cur_img = PlanarImage::zeroed(y_srgb.clone()).unwrap();
    assert!(sdec.next_frame().unwrap().is_some());
    sdec.decode_into(&mut prev_img).unwrap();
    let fh1 = sdec.next_frame().unwrap().unwrap();
    let refr = fh1.reference_index.map(|_| &prev_img);
    sdec.decode_into_with_reference(&mut cur_img, refr).unwrap();
}
