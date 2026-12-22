use super::*;
use crate::{EncodeConfig, ImageInfo, LossyColor, Metadata};
use alloc::vec;

const DIR_VERSION: u8 = crate::parse::header::HEADER_VERSION;

fn lossless() -> crate::ImiEncoderConfig {
    crate::ImiEncoderConfig::default().with_effort(0.0)
}
fn primary() -> Vec<u8> {
    crate::encode(
        &[42],
        1,
        &ImageInfo::new(1, 1, Channels::Gray, SampleType::U8),
        &Metadata::default(),
        &EncodeConfig::default().with_effort(0.0),
    )
    .unwrap()
}
fn native(bits: u8) -> (Vec<u8>, Vec<u8>) {
    let pixels: Vec<u8> = [0u16, 1, 511, 1023]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let info = ImageInfo::new(2, 2, Channels::Gray, SampleType::U16)
        .with_significant_bits(&[bits])
        .unwrap();
    let encoded = crate::encode(
        &pixels,
        4,
        &info,
        &Metadata::default(),
        &EncodeConfig::default().with_effort(0.0),
    )
    .unwrap();
    (encoded, pixels)
}

/// The directory `raw` in the layout before grammar v2: `PSET`, version 2,
/// the primary length as a u64, then the record payloads back to back.
fn pre_v2_layout(raw: &[u8]) -> Vec<u8> {
    let mut old = b"PSET".to_vec();
    old.extend_from_slice(&2u32.to_le_bytes());
    let mut attachments = false;
    crate::parse::records::head_records(raw, |id, rec| {
        match id {
            1 => {
                let mut r = crate::ByteReader::new(rec);
                old.extend_from_slice(&r.varint().unwrap().to_le_bytes());
            }
            7 => {
                attachments = true;
                old.extend_from_slice(rec);
            }
            _ => old.extend_from_slice(rec),
        }
        Ok(())
    })
    .unwrap();
    if !attachments {
        old.extend_from_slice(&0u32.to_le_bytes());
    }
    old
}

/// Construct an index independently of builder policy, to forge
/// descriptor/header disagreements and (with `edit`) other directories.
fn indexed(tile: &[u8], precision: u8, edit: fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let mut file = primary();
    let primary_len = file.len() as u64;
    let mut level = LevelDescriptor::new(2, 2, 2, 2);
    level.record_start = 0;
    let mut plane = PlaneDescriptor::new("sample", SampleType::U16).with_precision(precision);
    plane.levels.push(level);
    let mut body = Vec::new();
    crate::put_varint(&mut body, 0);
    body.extend_from_slice(tile);
    let dir = Directory {
        images: None,
        pages: None,
        primary_len,
        records: vec![Record {
            offset: primary_len,
            len: body.len() as u64,
        }],
        planes: vec![plane],
        attachments: Vec::new(),
    };
    wire::chunk(&mut file, &record_pages::RECORD_TAG, &body).unwrap();
    let data_end = file.len() as u64;
    let (root, pages) =
        record_pages::RecordPages::build(&dir, 256, data_end, PlaneSetLimits::default()).unwrap();
    file.extend_from_slice(&pages);
    let index = file.len() as u64;
    let raw = edit(
        &wire::encode_with_pages(&dir, PlaneSetLimits::default(), DIR_VERSION, &root).unwrap(),
    );
    let packed = crate::metadata_pack::pack(&raw).unwrap();
    let index_len = wire::chunk_len(packed.len() as u64).unwrap();
    wire::chunk(&mut file, &wire::INDEX, &packed).unwrap();
    let size = file.len() as u64 + wire::FOOTER_LEN;
    file.extend_from_slice(&wire::footer(index, index_len, size));
    file
}

/// The directory as the encoder wrote it.
const SAME: fn(&[u8]) -> Vec<u8> = <[u8]>::to_vec;

fn open_indexed(file: &[u8]) -> Result<(), Error> {
    PlaneSetReader::open(SliceReader::new(file), PlaneSetLimits::default()).map(|_| ())
}

#[test]
fn directories_before_grammar_v2_are_rejected() {
    // The directory is a record list (docs/PLANES_AND_ROI.md). The old layout began with
    // `PSET` and a version; version 1 declared precision as advisory.
    let (tile, _) = native(16);
    assert!(open_indexed(&indexed(&tile, 16, pre_v2_layout)).is_err());
    assert_eq!(open_indexed(&indexed(&tile, 16, SAME)), Ok(()));
}

#[test]
fn directory_records_follow_the_record_rules() {
    let (tile, _) = native(16);
    // An unknown even record is skipped, an unknown odd one is Unsupported,
    // a missing one or one out of order is Corrupt.
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| [raw, &[100, 2, 0xaa, 0xbb]].concat())),
        Ok(())
    );
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| [raw, &[105, 0]].concat())),
        Err(Error::Unsupported("unknown plane directory record"))
    );
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| {
            let mut out = Vec::new();
            crate::parse::records::head_records(raw, |id, rec| {
                if id != crate::registry::DIRECTORY_RECORD_PAGES {
                    crate::parse::records::put_record(&mut out, id, rec);
                }
                Ok(())
            })
            .unwrap();
            out
        })),
        Err(Error::Corrupt("plane directory record missing"))
    );
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| [&[92, 0][..], raw, &[2, 0]].concat())),
        Err(Error::Corrupt("head records out of order"))
    );
    // Every record's fields fill it exactly.
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| {
            let mut out = Vec::new();
            crate::parse::records::head_records(raw, |id, rec| {
                let mut rec = rec.to_vec();
                if id == crate::registry::DIRECTORY_PRIMARY {
                    rec.push(0);
                }
                crate::parse::records::put_record(&mut out, id, &rec);
                Ok(())
            })
            .unwrap();
            out
        })),
        Err(Error::Corrupt("plane index trailing bytes"))
    );
}

#[test]
fn index_precision_must_match_native_before_output_changes() {
    for (native_bits, index_bits, accepted) in [
        (10, 10, true),
        (10, 12, false),
        (16, 10, false),
        (16, 16, true),
    ] {
        let (tile, pixels) = native(native_bits);
        let file = indexed(&tile, index_bits, SAME);
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        let mut out = vec![0xcc; 8];
        let result = reader.decode_region(PlaneId(0), 0, Rect::new(0, 0, 2, 2), &mut out, 4);
        assert_eq!(
            result.is_ok(),
            accepted,
            "{native_bits}/{index_bits}: {result:?}"
        );
        if accepted {
            assert_eq!(out, pixels)
        } else {
            assert_eq!(out, [0xcc; 8])
        }
    }
}

#[test]
fn mixed_rgba_precision_uses_one_backing_and_preserves_lossless_samples() {
    let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
    let bits = [10, 12, 16, 1];
    let ids: Vec<_> = bits
        .into_iter()
        .enumerate()
        .map(|(c, b)| {
            builder
                .add_plane(
                    PlaneDescriptor::new(alloc::format!("c{c}"), SampleType::U16).with_precision(b),
                )
                .unwrap()
        })
        .collect();
    let pixels: Vec<u8> = (0..17 * 9)
        .flat_map(|i| {
            [
                (i as u16 * 7) & 1023,
                (i as u16 * 29) & 4095,
                (i as u16).wrapping_mul(433),
                (i & 1) as u16,
            ]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
        })
        .collect();
    builder
        .add_color_level(
            &ids,
            LevelDescriptor::new(17, 9, 8, 8),
            &pixels,
            17 * 8,
            Channels::Rgba,
            lossless(),
        )
        .unwrap();
    let file = builder.finish().unwrap();
    let mut reader =
        PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
    assert_eq!(
        reader
            .planes()
            .iter()
            .map(PlaneDescriptor::precision_bits)
            .collect::<Vec<_>>(),
        bits
    );
    let mut out = vec![0; pixels.len()];
    reader
        .decode_color_region(&ids, 0, Rect::new(0, 0, 17, 9), &mut out, 17 * 8)
        .unwrap();
    assert_eq!(out, pixels);
    let mut crop = [0xcc; 3 * 11];
    reader
        .decode_region(ids[0], 0, Rect::new(5, 4, 5, 3), &mut crop, 11)
        .unwrap();
    for y in 0..3 {
        for x in 0..5 {
            assert_eq!(
                &crop[y * 11 + x * 2..][..2],
                &pixels[((y + 4) * 17 + x + 5) * 8..][..2]
            );
        }
        assert_eq!(crop[y * 11 + 10], 0xcc);
    }
    // Forging an unrequested alpha component must also reject a scalar red
    // read: the whole shared native backing has one declared interpretation.
    let footer = file[file.len() - wire::FOOTER_LEN as usize..]
        .try_into()
        .unwrap();
    let (offset, size) = wire::locator(footer, file.len() as u64).unwrap();
    let packed = wire::payload(&file[offset as usize..][..size as usize], &wire::INDEX).unwrap();
    let limits = PlaneSetLimits::default();
    let raw = crate::metadata_pack::unpack(packed, limits.max_index_bytes).unwrap();
    let mut dir = wire::decode(&raw, limits, offset, DIR_VERSION).unwrap();
    dir.planes[3].precision = 2;
    let packed = crate::metadata_pack::pack(
        &wire::encode_with_pages(&dir, limits, DIR_VERSION, dir.pages.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    let mut forged = file[..offset as usize].to_vec();
    let index_len = wire::chunk_len(packed.len() as u64).unwrap();
    wire::chunk(&mut forged, &wire::INDEX, &packed).unwrap();
    let length = forged.len() as u64 + wire::FOOTER_LEN;
    forged.extend_from_slice(&wire::footer(offset, index_len, length));
    let mut reader = PlaneSetReader::open(SliceReader::new(&forged), limits).unwrap();
    let mut out = [0xcc; 8];
    assert!(
        reader
            .decode_region(ids[0], 0, Rect::new(0, 0, 2, 2), &mut out, 4)
            .is_err()
    );
    assert_eq!(out, [0xcc; 8]);
}

#[test]
fn lossy_low_bit_hdr_uses_declared_range_and_rejects_out_of_range_input() {
    for cicp in [Cicp::SRGB, Cicp::BT2100_PQ, Cicp::BT2100_HLG] {
        let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
        let id = builder
            .add_plane(
                PlaneDescriptor::new("gray", SampleType::U16)
                    .with_precision(10)
                    .with_cicp(cicp),
            )
            .unwrap();
        let pixels: Vec<u8> = [1023u16; 17 * 9]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        let cfg = crate::ImiEncoderConfig::lossy(116.0)
            .with_effort(0.0)
            .tune_lossy(|t| t.color = LossyColor::Xyb);
        let bad: Vec<u8> = [1024u16; 17 * 9]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        assert!(
            builder
                .add_level(id, LevelDescriptor::new(17, 9, 8, 8), &bad, 34, cfg.clone())
                .is_err()
        );
        let encoded = builder.add_level(id, LevelDescriptor::new(17, 9, 8, 8), &pixels, 34, cfg);
        encoded.unwrap();
        let file = builder.finish().unwrap();
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        let mut decoded = vec![0; pixels.len()];
        reader
            .decode_region(id, 0, Rect::new(0, 0, 17, 9), &mut decoded, 34)
            .unwrap();
        for sample in decoded.as_chunks::<2>().0 {
            let value = u16::from_ne_bytes(*sample);
            assert!((1022..=1023).contains(&value), "{cicp:?}: {value}");
        }
    }
}

#[test]
fn full_storage_precision_writes_the_bound_index() {
    let (tile, pixels) = native(16);
    let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
    let id = builder
        .add_plane(PlaneDescriptor::new("sample", SampleType::U16))
        .unwrap();
    builder
        .add_level(id, LevelDescriptor::new(2, 2, 2, 2), &pixels, 4, lossless())
        .unwrap();
    let file = builder.finish().unwrap();
    assert_eq!(file, indexed(&tile, 16, SAME));
    assert!(PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).is_ok());
}

/// The directory's enumerated fields follow SPEC 0.3: an unknown value of
/// a field a later version may extend (sample type, role) is `Unsupported`.
#[test]
fn unknown_registry_values_are_unsupported() {
    let (tile, _) = native(16);
    // Record 5: plane count (u32), then the plane's name ("sample": u16
    // length and 6 bytes), sample type, precision and role bytes.
    fn set(raw: &[u8], at: usize, v: u8) -> Vec<u8> {
        let mut out = Vec::new();
        crate::parse::records::head_records(raw, |id, rec| {
            let mut rec = rec.to_vec();
            if id == crate::registry::DIRECTORY_PLANES {
                rec[at] = v;
            }
            crate::parse::records::put_record(&mut out, id, &rec);
            Ok(())
        })
        .unwrap();
        out
    }
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| set(raw, 14, 17))),
        Err(Error::Unsupported("unknown plane role"))
    );
    assert_eq!(
        open_indexed(&indexed(&tile, 16, |raw| set(raw, 12, 200))),
        Err(Error::Unsupported("unknown plane sample type"))
    );
}

#[test]
fn planeset_qybr_and_p3_srgb_power_roundtrip_and_preflight() {
    use crate::Cicp;

    let p3 = Cicp {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };
    let bt709 = Cicp {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 0,
        full_range: true,
    };

    // 1. Multi-plane RGB QYbr across U8 sRGB, U8 Display P3, U16 PQ, and U16 12-bit.
    let (w, h) = (21u32, 17u32);
    for (label, sample, precision, cicp) in [
        ("qybr_u8_srgb", SampleType::U8, None, Cicp::SRGB),
        ("qybr_u8_p3", SampleType::U8, None, p3),
        ("qybr_u16_pq", SampleType::U16, None, Cicp::BT2100_PQ),
        (
            "qybr_u16_12b",
            SampleType::U16,
            Some(12u8),
            Cicp::BT2100_HLG,
        ),
    ] {
        let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
        let ids: Vec<_> = ["R", "G", "B"]
            .into_iter()
            .map(|name| {
                let mut desc = PlaneDescriptor::new(name, sample).with_cicp(cicp);
                if let Some(bits) = precision {
                    desc = desc.with_precision(bits);
                }
                builder.add_plane(desc).unwrap()
            })
            .collect();
        let max_code = match (sample, precision) {
            (SampleType::U8, _) => 255u32,
            (SampleType::U16, Some(b)) => (1u32 << b) - 1,
            (SampleType::U16, None) => 65535u32,
            _ => unreachable!(),
        };
        let pixels: Vec<u8> = (0..(w * h) as usize)
            .flat_map(|i| {
                let r = ((i * 37) as u32) % (max_code + 1);
                let g = ((i * 73 + 11) as u32) % (max_code + 1);
                let b = ((i * 113 + 29) as u32) % (max_code + 1);
                let mut out = Vec::new();
                for c in [r, g, b] {
                    if sample == SampleType::U8 {
                        out.push(c as u8);
                    } else {
                        out.extend_from_slice(&(c as u16).to_ne_bytes());
                    }
                }
                out
            })
            .collect();
        let stride = w as usize * 3 * sample.bytes();
        let cfg = crate::ImiEncoderConfig::lossy(92.0)
            .with_effort(0.0)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr));
        builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(w, h, 16, 16),
                &pixels,
                stride,
                Channels::Rgb,
                cfg,
            )
            .unwrap_or_else(|e| panic!("{label} encode failed: {e:?}"));
        let file = builder.finish().unwrap();
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        let mut decoded = vec![0u8; pixels.len()];
        reader
            .decode_color_region(&ids, 0, Rect::new(0, 0, w, h), &mut decoded, stride)
            .unwrap_or_else(|e| panic!("{label} decode failed: {e:?}"));
        if sample == SampleType::U16 {
            for s in decoded.as_chunks::<2>().0 {
                assert!(u16::from_ne_bytes(*s) as u32 <= max_code, "{label} range");
            }
        }
        // Single-plane crop read on green channel must match color region decode.
        let g_stride = 7 * sample.bytes();
        let mut crop = vec![0u8; 5 * g_stride];
        reader
            .decode_region(ids[1], 0, Rect::new(4, 3, 7, 5), &mut crop, g_stride)
            .unwrap();
        for y in 0..5 {
            for x in 0..7 {
                let bps = sample.bytes();
                let dst_off = y * g_stride + x * bps;
                let src_off = ((y + 3) * w as usize + (x + 4)) * 3 * bps + bps;
                assert_eq!(
                    &crop[dst_off..dst_off + bps],
                    &decoded[src_off..src_off + bps]
                );
            }
        }
    }

    // 2. Generalized SrgbPower works on Display P3 U8 & U16 XYB planes,
    //    and QYbr works on non-sRGB / UNSPECIFIED U8 & U16 planes.
    for (sample, cicp, color) in [
        (SampleType::U8, bt709, LossyColor::Xyb),
        (SampleType::U8, Cicp::UNSPECIFIED, LossyColor::QYbr),
        (SampleType::U16, Cicp::UNSPECIFIED, LossyColor::QYbr),
        (SampleType::U8, p3, LossyColor::Xyb),
        (SampleType::U16, p3, LossyColor::Xyb),
    ] {
        let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
        let ids: Vec<_> = ["R", "G", "B"]
            .into_iter()
            .map(|name| {
                builder
                    .add_plane(PlaneDescriptor::new(name, sample).with_cicp(cicp))
                    .unwrap()
            })
            .collect();
        let stride = w as usize * 3 * sample.bytes();
        let pixels = vec![128u8; h as usize * stride];
        let cfg = crate::ImiEncoderConfig::lossy(90.0)
            .with_effort(0.0)
            .tune_lossy(|t| t.set_color(color));
        builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(w, h, 16, 16),
                &pixels,
                stride,
                Channels::Rgb,
                cfg,
            )
            .unwrap();
        let file = builder.finish().unwrap();
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        let mut decoded = vec![0u8; pixels.len()];
        reader
            .decode_color_region(&ids, 0, Rect::new(0, 0, w, h), &mut decoded, stride)
            .unwrap();
    }

    // 3. Preflight rejects explicit XYB on unknown transfers, defaults Auto to QYbr
    //    on unknown transfers, rejects QYbr on float planes before allocation, and
    //    accepts known non-sRGB transfers (BT.709, Linear) on U8 XYB.
    {
        let mut builder = PlaneSetBuilder::new(&primary()).unwrap();
        let u8_unspec = builder
            .add_plane(PlaneDescriptor::new("g", SampleType::U8).with_cicp(Cicp::UNSPECIFIED))
            .unwrap();
        let u8_bt709 = builder
            .add_plane(PlaneDescriptor::new("b709", SampleType::U8).with_cicp(bt709))
            .unwrap();
        let f32_lin = builder
            .add_plane(PlaneDescriptor::new("f", SampleType::F32).with_cicp(Cicp {
                color_primaries: 1,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            }))
            .unwrap();
        let px8 = vec![64u8; 8 * 8];
        let pxf = vec![0u8; 8 * 8 * 4];
        assert!(matches!(
            builder.add_level(
                u8_unspec,
                LevelDescriptor::new(8, 8, 8, 8),
                &px8,
                8,
                crate::ImiEncoderConfig::lossy(90.0)
                    .with_effort(0.0)
                    .tune_lossy(|t| t.set_color(LossyColor::Xyb)),
            ),
            Err(Error::Unsupported(_))
        ));
        builder
            .add_level(
                u8_unspec,
                LevelDescriptor::new(8, 8, 8, 8),
                &px8,
                8,
                crate::ImiEncoderConfig::lossy(90.0).with_effort(0.0),
            )
            .unwrap();
        builder
            .add_level(
                u8_bt709,
                LevelDescriptor::new(8, 8, 8, 8),
                &px8,
                8,
                crate::ImiEncoderConfig::lossy(90.0).with_effort(0.0),
            )
            .unwrap();
        assert!(matches!(
            builder.add_level(
                f32_lin,
                LevelDescriptor::new(8, 8, 8, 8),
                &pxf,
                32,
                crate::ImiEncoderConfig::lossy(90.0)
                    .with_effort(0.0)
                    .tune_lossy(|t| t.set_color(LossyColor::QYbr)),
            ),
            Err(Error::Unsupported(_))
        ));
    }
}
