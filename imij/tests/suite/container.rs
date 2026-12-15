//! Container: metadata round trips, chunk semantics (critical / ancillary),
//! open `DATA` with trailing chunks, header extension, decode tiers.
// Literal V2/V3 wire mutation controls select the retained grammar explicitly.

use crate::common;
use common::{join, parts, put_varint, read_varint};
use imij::{
    Channels, Chunk, Cicp, Coding, DecodeSpeed, Error, GainMap, GainMapChannels, GainMapColorSpace,
    GainMapComponent, GainMapMetadata, ImageInfo, ImiEncoderConfig, Metadata, SampleType, decode,
    header, probe,
};

/// HDR gain map parameters: base SDR, alternate 2 stops brighter.
fn params() -> GainMapMetadata {
    GainMapMetadata::new(
        GainMapChannels::Shared(
            GainMapComponent::new(
                zenpixels::SignedFraction::ZERO,
                zenpixels::SignedFraction::try_new(2, 1).unwrap(),
                zenpixels::UnsignedFraction::ONE,
                zenpixels::SignedFraction::ONE_64TH,
                zenpixels::SignedFraction::ONE_64TH,
            )
            .unwrap(),
        ),
        zenpixels::UnsignedFraction::ZERO,
        zenpixels::UnsignedFraction::try_new(2, 1).unwrap(),
        GainMapColorSpace::Base,
    )
    .unwrap()
}

fn image(w: u32, h: u32) -> (ImageInfo, Vec<u8>) {
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let px = (0..w * h * 3)
        .map(|i| ((i * 7 + (i / 3) * 13) % 251) as u8)
        .collect();
    (info, px)
}

fn lossless(meta: &Metadata) -> Vec<u8> {
    let (info, px) = image(37, 21);
    imij::ImiEncoderConfig::default()
        .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), meta)
        .unwrap()
}

fn lossy(meta: &Metadata, cfg: &ImiEncoderConfig) -> Vec<u8> {
    let (info, px) = image(64, 40);
    cfg.encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), meta)
        .unwrap()
}

fn full_meta() -> Metadata {
    let gm_img = lossless(&Metadata::default());
    {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![1, 2, 3]));
        _m.set_exif(Some(b"MM\0*exif".to_vec()));
        _m.set_xmp(Some(b"<x:xmpmeta/>".to_vec()));
        _m.set_mastering_display(Some([7; 24]));
        _m.set_diffuse_white(Some(zenpixels::hdr::DiffuseWhite::BT2408));
        _m.set_content_light_level(Some([0, 15, 66, 64, 0, 7, 161, 32]));
        _m.set_orientation(6);
        _m.set_gain_map(Some(GainMap {
            params: params(),
            alt_cicp: Some(Cicp::BT2100_PQ),
            alt_parametric_cicp: None,
            alt_icc: Some(vec![9; 40]),
            image: gm_img,
        }));
        _m.set_resource_hint(None);
        _m.set_chunks(vec![
            Chunk {
                tag: *b"vnDr",
                data: b"vendor".to_vec(),
            },
            Chunk {
                tag: *b"abcd",
                data: vec![],
            },
        ]);
        _m
    }
}

#[test]
fn metadata_round_trips() {
    let meta = full_meta();
    for f in [
        lossless(&meta),
        lossy(&meta, &imij::ImiEncoderConfig::lossy(80.0)),
    ] {
        let (_, m) = probe(&f).unwrap();
        assert_eq!(m, meta);
        // The gain map image is an IMI file of its own.
        let g = m.gain_map().unwrap();
        assert_eq!(decode(&g.image).unwrap().0.width(), 37);
    }
}

#[test]
fn orientation_defaults_to_one_and_is_checked() {
    let f = lossless(&Metadata::default());
    assert_eq!(header(&f).unwrap().orientation, 1);
    assert_eq!(probe(&f).unwrap().1.orientation(), 1);
    let (info, px) = image(4, 4);
    let bad = {
        let mut _m = Metadata::default();
        _m.set_orientation(9);
        _m
    };
    assert!(matches!(
        imij::ImiEncoderConfig::default()
            .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &bad)
            .map_err(|err| err.decompose().0),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn extra_chunk_tags_must_be_ancillary_and_unused() {
    let (info, px) = image(4, 4);
    for tag in [*b"Abcd", *b"eXIf", *b"ab1d"] {
        let m = {
            let mut _m = Metadata::default();
            _m.set_chunks(vec![Chunk { tag, data: vec![] }]);
            _m
        };
        assert!(
            matches!(
                imij::ImiEncoderConfig::default()
                    .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &m)
                    .map_err(|err| err.decompose().0),
                Err(Error::InvalidInput(_))
            ),
            "{tag:?}"
        );
    }
}

#[test]
fn unknown_chunks_skipped_or_rejected_by_case() {
    for f in [
        lossless(&Metadata::default()),
        lossy(&Metadata::default(), &imij::ImiEncoderConfig::lossy(70.0)),
    ] {
        let want = decode(&f).unwrap();
        let (head, mut chunks) = parts(&f);
        // Ancillary chunks before and after DATA: skipped, kept as chunks.
        chunks.insert(0, (*b"frOB", vec![1, 2, 3]));
        chunks.push((*b"tAIl", vec![4]));
        let g = join(&head, &chunks, false);
        assert_eq!(decode(&g).unwrap(), want);
        let tags: Vec<[u8; 4]> = probe(&g)
            .unwrap()
            .1
            .chunks()
            .iter()
            .map(|c| c.tag)
            .collect();
        assert_eq!(tags, vec![*b"frOB", *b"tAIl"]);
        // A critical chunk this decoder does not know.
        chunks.insert(0, (*b"NEWS", vec![0]));
        let g = join(&head, &chunks, false);
        assert!(matches!(
            decode(&g).map_err(|err| err.decompose().0),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn open_data_with_trailing_chunks() {
    let meta = {
        let mut _m = Metadata::default();
        _m.set_exif(Some(b"exif-after-pixels".to_vec()));
        _m
    };
    for f in [
        lossless(&Metadata::default()),
        lossy(&Metadata::default(), &imij::ImiEncoderConfig::lossy(70.0)),
        lossy(
            &Metadata::default(),
            &imij::ImiEncoderConfig::lossy(70.0).with_decode_speed(DecodeSpeed::Fast),
        ),
    ] {
        let want = decode(&f).unwrap();
        let (head, mut chunks) = parts(&f);
        // A streaming writer: DATA without a length, Exif after it.
        chunks.push((*b"eXIf", meta.exif().unwrap().to_vec()));
        let g = join(&head, &chunks, true);
        assert_eq!(decode(&g).unwrap(), want);
        assert_eq!(probe(&g).unwrap().1.exif(), meta.exif());
        let mut sd = imij::StreamDecoder::new(&g).unwrap();
        let mut row = vec![0u8; want.0.row_bytes()];
        let mut y = 0;
        while sd.next_row(&mut row).unwrap() {
            assert_eq!(row[..], want.1[y * row.len()..(y + 1) * row.len()]);
            y += 1;
        }
        // Truncated inside the open DATA chunk.
        let cut = &g[..g.len() - 30];
        assert!(decode(cut).is_err());
    }
}

#[test]
fn header_fields_can_be_appended() {
    let f = lossless(&Metadata::default());
    let want = decode(&f).unwrap();
    let mut at = 8;
    let n = read_varint(&f, &mut at) as usize;
    // A future ignorable field: id 14 is unassigned in the global registry.
    // Header ids 2 and 4 already mean checksum and locator.
    let with_extension = |ext: &[u8]| {
        let mut g = f[..8].to_vec();
        put_varint(&mut g, (n + ext.len()) as u64);
        g.extend_from_slice(&f[at..at + n]);
        g.extend_from_slice(ext);
        g.extend_from_slice(&f[at + n..]);
        g
    };
    assert_eq!(decode(&with_extension(&[14, 1, 9])).unwrap(), want);
    // An odd id must be understood: decoding stops instead of guessing.
    assert!(matches!(
        decode(&with_extension(&[5, 1, 9])).map_err(|err| err.decompose().0),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn decode_speed_tiers_are_recorded() {
    let f = lossless(&Metadata::default());
    let h = header(&f).unwrap();
    assert_eq!(h.coding, Coding::Lossless);
    for speed in [
        DecodeSpeed::Compact,
        DecodeSpeed::Balanced,
        DecodeSpeed::Fast,
        DecodeSpeed::Fastest,
    ] {
        let cfg = imij::ImiEncoderConfig::lossy(75.0).with_decode_speed(speed);
        assert_eq!(cfg.decode_speed(), Some(speed));
        let f = lossy(&Metadata::default(), &cfg);
        let h = header(&f).unwrap();
        assert_eq!((h.coding, h.decode_speed), (Coding::Lossy, speed));
        decode(&f).unwrap();
    }
}

#[test]
fn signature_detects_text_mode_damage() {
    let f = lossless(&Metadata::default());
    // CR LF -> LF, and a stripped high bit.
    let mut a = f.clone();
    a.remove(4);
    assert!(matches!(
        decode(&a).map_err(|err| err.decompose().0),
        Err(Error::NotImij)
    ));
    let mut b = f.clone();
    b[6] &= 0x7F;
    assert!(matches!(
        decode(&b).map_err(|err| err.decompose().0),
        Err(Error::NotImij)
    ));
}

#[test]
fn tiers_keep_run_level_where_it_decodes_as_fast() {
    // A smooth image codes few tokens: Fast keeps run-level (same bytes as
    // Compact but for the header's tier byte); a busy one switches. Above
    // the small-image size, where the cost model alone decides.
    // 16-bit input: Compact merges blocks of 8-bit images from 128 px
    // (superblocks), which changes its pixels, and never those of 16-bit
    // input (`tests/superblocks.rs` asserts it), so the two tiers differ
    // here in the entropy mode alone. Any 16-bit values would do; these are
    // v x 256 + 128. 8-bit merging: `tests/exact_blocks.rs` (the feature
    // mask matches the merges) and `tests/superblocks.rs`.
    let (w, h) = (320u32, 256u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U16);
    let wide = |v: u8| (v as u16 * 256 + 128).to_ne_bytes();
    let smooth: Vec<u8> = (0..w * h * 3)
        .flat_map(|i| wide((i % (w * 3) / 3 / 2) as u8))
        .collect();
    let mut s = 1u32;
    let busy: Vec<u8> = (0..w * h * 3)
        .flat_map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            wide(s as u8)
        })
        .collect();
    let enc = |px: &[u8], speed| {
        // Fixed stripes: tiers also pick automatic stripe heights; this
        // test is about the entropy mode alone.
        imij::ImiEncoderConfig::lossy(60.0)
            .with_decode_speed(speed)
            .tune_lossy(|t| t.set_stripe_block_rows(1))
            .encode_samples(
                imij::ImageRef::new(px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap()
    };
    let (c, f) = (
        enc(&smooth, DecodeSpeed::Compact),
        enc(&smooth, DecodeSpeed::Fast),
    );
    assert_eq!(c.len(), f.len());
    assert_eq!(c.iter().zip(&f).filter(|(a, b)| a != b).count(), 1);
    assert_eq!(decode(&c).unwrap(), decode(&f).unwrap());
    let (c, f) = (
        enc(&busy, DecodeSpeed::Compact),
        enc(&busy, DecodeSpeed::Fast),
    );
    assert_ne!(c.len(), f.len());
    assert_eq!(decode(&c).unwrap(), decode(&f).unwrap());
}

#[test]
fn compact_is_never_larger_than_run_level() {
    // Small images code both ways; Compact keeps the smaller.
    for (w, h) in [(16u32, 16u32), (64, 48), (200, 120)] {
        let (info, px) = image(w, h);
        let enc = |cfg: &ImiEncoderConfig| {
            cfg.encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap()
        };
        let rl = enc(&imij::ImiEncoderConfig::lossy(70.0));
        let c = enc(&imij::ImiEncoderConfig::lossy(70.0).with_decode_speed(DecodeSpeed::Compact));
        assert!(c.len() <= rl.len(), "{w}x{h}: {} > {}", c.len(), rl.len());
        assert_eq!(decode(&c).unwrap().1.len(), decode(&rl).unwrap().1.len());
    }
}

#[test]
fn gain_map_params_are_checked_and_bad_chunks_tolerated() {
    let (info, px) = image(8, 8);
    let gm = |p: GainMapMetadata, image: Vec<u8>| {
        let mut _m = Metadata::default();
        _m.set_gain_map(Some(GainMap {
            params: p,
            alt_cicp: None,
            alt_parametric_cicp: None,
            alt_icc: None,
            image,
        }));
        _m
    };
    // Invalid parameters (max below min) are rejected at construction by GainMapComponent::new;
    // a non-imij gain map image is refused at encode.
    assert!(
        GainMapComponent::new(
            zenpixels::SignedFraction::ZERO,
            zenpixels::SignedFraction::try_new(-3, 1).unwrap(),
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ONE_64TH,
            zenpixels::SignedFraction::ONE_64TH,
        )
        .is_none()
    );
    let m = gm(params(), vec![1, 2, 3]);
    assert!(matches!(
        imij::ImiEncoderConfig::default()
            .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &m)
            .map_err(|err| err.decompose().0),
        Err(Error::InvalidInput(_))
    ));
    // A gMAP chunk this decoder cannot parse: the image still decodes and
    // the chunk comes back raw.
    let f = lossless(&Metadata::default());
    let want = decode(&f).unwrap();
    let (head, mut chunks) = parts(&f);
    chunks.insert(0, (*b"gMAP", vec![0, 3, 9, 9, 9]));
    let g = join(&head, &chunks, false);
    assert_eq!(decode(&g).unwrap(), want);
    let m = probe(&g).unwrap().1;
    assert!(m.gain_map().is_none());
    assert_eq!(m.chunks().len(), 1);
}

/// A damaged chunk before `DATA` is rejected by `header` (a prefix read,
/// which keeps no metadata) as the decoder rejects it, except an `mCMP`
/// record's syntax: `header` checks what a chunk header and its first
/// payload bytes show and does not parse the record (SPEC 1.1), so where
/// the decoder fails at the record, `header` accepts the file or fails at
/// a later chunk.
#[test]
fn header_rejects_damaged_metadata_like_the_decoder() {
    let info = ImageInfo::new(8, 4, Channels::Rgb, SampleType::U8);
    let px = vec![7u8; info.row_bytes() * 4];
    let meta = {
        let mut _m = Metadata::default();
        _m.set_icc(Some((0..4096u32).map(|i| (i * 7 % 251) as u8).collect()));
        _m.set_xmp(Some(b"<x:xmpmeta/>".repeat(400)));
        _m
    };
    let plain = imij::ImiEncoderConfig::default()
        .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &meta)
        .unwrap();
    let packed = imij::compress_metadata(&plain, 1 << 20).unwrap();
    let at = packed.windows(4).position(|w| w == b"mCMP").unwrap();
    let data = packed.windows(4).position(|w| w == b"DATA").unwrap();
    assert!(at < data);
    let mut rejected = 0;
    for off in at + 4..data {
        for x in [0x01u8, 0x80, 0xFF] {
            let mut bad = packed.clone();
            bad[off] ^= x;
            let h = header(&bad).err();
            let d = decode(&bad).err();
            // header reads only the prefix: what it rejects, the decoder
            // rejects, the same way unless the decoder failed at the
            // record's syntax or exceeds the session's metadata budget.
            let at_record = matches!(
                &d.as_ref().map(|e| e.error()),
                Some(Error::Corrupt(m) | Error::Unsupported(m)) if m.contains("metadata")
            ) || matches!(d.as_ref().map(|e| e.error()), Some(Error::TooLarge));
            if h.is_some() {
                assert!(d.is_some(), "byte {off} ^ {x:#x}");
                if !at_record {
                    assert_eq!(h, d, "byte {off} ^ {x:#x}");
                }
                rejected += 1;
            } else if d.is_some() {
                assert!(at_record, "byte {off} ^ {x:#x}: {d:?}");
            }
        }
    }
    assert!(rejected > 0);
}

/// Writers parse a V4 file's chunk framing without rewriting `DATA`:
/// a remux preserves every V4 lossy extension (AQ, exact blocks, layouts,
/// dc32, color transforms, superblocks) byte-for-byte.
#[test]
fn remux_reads_every_lossy_head_record() {
    let (w, h) = (64u32, 48u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let mut px = vec![255u8; (w * h * 3) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let o = (y * w as usize + x) * 3;
            if x < 32 {
                if (x % 9 < 2 && y % 13 > 2) || (y % 13 == 7 && x % 17 < 11) {
                    px[o..o + 3].copy_from_slice(&[20, 30, 90]);
                }
            } else {
                for c in 0..3 {
                    px[o + c] = ((x * 31 + y * 17 + c * 50) % 200) as u8 + 20;
                }
            }
        }
    }
    let meta = {
        let mut _m = Metadata::default();
        _m.set_xmp(Some(b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>".repeat(40)));
        _m
    };
    let lossy = |cfg: ImiEncoderConfig| {
        cfg.encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &meta)
            .unwrap()
    };
    let aq = imij::ImiEncoderConfig::lossy(60.0).tune_lossy(|t| {
        t.set_aq_gamma(0.5);
    });
    let exact = imij::ImiEncoderConfig::lossy(80.0)
        .with_decode_speed(DecodeSpeed::Compact)
        .tune_lossy(|t| {
            t.set_exact_blocks(Some(3.0));
        });
    let layouts = {
        use imij::{ChannelSampling as S, LossyChannelLayout as L, LossyTransform as T};
        imij::ImiEncoderConfig::lossy(60.0).tune_lossy(|t| {
            t.set_channel_layouts([
                L::new(T::Adaptive4, S::Full),
                L::new(T::Dct8, S::HalfBoth),
                L::new(T::Dct8, S::HalfBoth),
            ])
        })
    };
    let dc32 = imij::ImiEncoderConfig::lossy(116.0)
        .with_effort(0.0)
        .tune_lossy(|t| t.set_color(imij::LossyColor::YCoCg));
    let identity = imij::ImiEncoderConfig::lossy(60.0).tune_lossy(|t| {
        t.set_color(imij::LossyColor::YCoCg);
        t.set_color_transform(Some(imij::ColorTransform::Identity));
    });
    let remuxed = |f: &[u8]| {
        let r = imij::compress_metadata(f, 1 << 20).unwrap();
        assert!(r.len() < f.len(), "the XMP packet compresses");
        assert_eq!(r[common::data_payload(&r)], f[common::data_payload(f)]);
        r
    };
    for (name, cfg) in [
        ("aq", aq),
        ("exact", exact),
        ("layouts", layouts),
        ("dc32", dc32),
        ("identity", identity),
    ] {
        let f = lossy(cfg);
        let r = remuxed(&f);
        assert_eq!(decode(&r).unwrap().1, decode(&f).unwrap().1, "{name}");
    }
}

#[test]
fn alternate_gain_map_color_preserves_carriers_and_resolves_authority() {
    use imij::{GainMapColor, Gamma, ParametricCicp};

    let (info, px) = image(2, 2);
    let base = info.with_cicp(Cicp::UNSPECIFIED);
    let base_meta = Metadata::default().with_icc(vec![1, 2, 3]);
    let alternate_icc = vec![8, 9];
    let mut gain = GainMap {
        params: params(),
        alt_cicp: None,
        alt_parametric_cicp: None,
        alt_icc: Some(alternate_icc.clone()),
        image: lossless(&Metadata::default()),
    };
    assert_eq!(
        gain.alternate_color(&base, &base_meta),
        GainMapColor::Icc(&[1, 2, 3])
    );
    gain.alt_cicp = Some(Cicp::UNSPECIFIED);
    assert_eq!(
        gain.alternate_color(&base, &base_meta),
        GainMapColor::Icc(&alternate_icc)
    );
    gain.alt_cicp = Some(Cicp::BT2100_PQ);
    assert_eq!(
        gain.alternate_color(&base, &base_meta),
        GainMapColor::Cicp(Cicp::BT2100_PQ, None)
    );
    gain.alt_cicp = Some(Cicp::UNSPECIFIED);
    let parametric = ParametricCicp::from_gamma(Gamma::GAMMA_2_2);
    gain.alt_parametric_cicp = Some(parametric);
    let file = ImiEncoderConfig::lossless()
        .encode_samples(
            imij::ImageRef::packed(&px, &base),
            &base_meta.with_gain_map(gain.clone()),
        )
        .unwrap();
    let (decoded_base, decoded_metadata) = probe(&file).unwrap();
    let decoded_gain = decoded_metadata.gain_map().unwrap();
    assert_eq!(decoded_gain, &gain);
    assert_eq!(
        decoded_gain.alternate_color(&decoded_base, &decoded_metadata),
        GainMapColor::Cicp(Cicp::UNSPECIFIED, Some(&parametric))
    );

    let (_, chunks) = parts(&file);
    let payload = &chunks.iter().find(|(tag, _)| tag == b"gMAP").unwrap().1;
    let mut at = 1;
    assert_eq!(payload[0], 0);
    let iso_len = read_varint(payload, &mut at) as usize;
    at += iso_len;
    let [a, b, c, d] = Gamma::GAMMA_2_2.to_be_bytes();
    assert_eq!(
        &payload[at..at + 14],
        &[7, 2, 2, 0, 1, 5, 2, a, b, c, d, 2, 8, 9]
    );
    assert_eq!(&payload[at + 14..], gain.image);
}

#[test]
fn repeated_checksum_is_corrupt_with_verification_off() {
    let (head, mut chunks) = parts(&lossless(&Metadata::default()));
    chunks.insert(0, (*b"cSUM", Vec::new()));
    chunks.insert(0, (*b"cSUM", Vec::new()));
    let file = join(&head, &chunks, false);
    let mut limits = imij::Limits::DEFAULT;
    limits.verify_checksum = false;
    assert_eq!(
        imij::decode_with_limits(&file, &limits)
            .unwrap_err()
            .error(),
        &Error::Corrupt("repeated chunk")
    );
    #[cfg(feature = "std")]
    assert_eq!(
        imij::decode_reader(file.as_slice(), &limits, |_, _, _| panic!("unexpected row"))
            .unwrap_err()
            .error(),
        &Error::Corrupt("repeated chunk")
    );
}
