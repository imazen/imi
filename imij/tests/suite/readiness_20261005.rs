//! Reader admission: group records and stripe state grow only as input
//! actually arrives, never on head-declared geometry alone.
use crate::common;

use std::io::Cursor;

use imij::{Channels, Error, ImageInfo, Limits, Metadata, SampleType, decode, decode_reader};

/// `DATA` chunk payload bounds `[payload_start, file_end)` in file bytes.
fn data_range(file: &[u8]) -> (usize, usize) {
    let mut at = common::header_end(file);
    assert_eq!(&file[at..at + 4], b"DATA");
    at += 4;
    common::read_varint(file, &mut at); // declared length; payload follows the varint
    (at, file.len())
}

/// Byte offset inside a V4 `DATA` payload where framed objects begin
/// (after setup length+body, directory placement, and optional front directory).
fn v4_objects_start(d: &[u8]) -> usize {
    let mut at = 0;
    let setup_len = common::read_varint(d, &mut at) as usize;
    at += setup_len;
    let placement = common::read_varint(d, &mut at);
    if placement == 2 {
        let dir_len = common::read_varint(d, &mut at) as usize;
        at += dir_len;
    }
    at
}

fn put_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(tag);
    if data.is_empty() {
        out.push(0);
    } else {
        out.extend_from_slice(&common::varint_bytes(data.len() + 1));
        out.extend_from_slice(data);
    }
}

/// Offset of the width varint inside the file: after the fields the
/// header's `present` mask marks (SPEC 1.0).
fn width_at(file: &[u8]) -> usize {
    let r = common::header_record(file);
    r.start + common::header_layout(&file[r]).dims
}

/// `enc` re-spliced to width `new_w`, with the header-record length
/// recomputed.
fn splice_width(enc: &[u8], new_w: usize) -> Vec<u8> {
    let (rs, re) = {
        let r = common::header_record(enc);
        (r.start, r.end)
    };
    let mut at = width_at(enc);
    let mut hdr = enc[rs..at].to_vec();
    hdr.extend_from_slice(&common::varint_bytes(new_w));
    common::read_varint(enc, &mut at); // original width
    hdr.extend_from_slice(&enc[at..re]);
    let mut out = enc[..8].to_vec();
    out.extend_from_slice(&common::varint_bytes(hdr.len()));
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&enc[re..]);
    out
}

/// `enc` (no metadata) with its V4 `DATA` payload rewritten with
/// `DirectoryPlacement::None` (dropping any front or trailing directory).
fn without_directory(enc: &[u8]) -> Vec<u8> {
    let data = common::data_payload(enc);
    let d = &enc[data];
    let mut at = 0;
    let setup_len = common::read_varint(d, &mut at) as usize;
    let setup_end = at + setup_len;
    let objs_start = v4_objects_start(d);
    let mut payload = Vec::with_capacity(setup_end + 1 + (d.len() - objs_start));
    payload.extend_from_slice(&d[..setup_end]);
    payload.push(0); // DirectoryPlacement::None
    payload.extend_from_slice(&d[objs_start..]);
    let mut out = enc[..common::header_end(enc)].to_vec();
    put_chunk(&mut out, b"DATA", &payload);
    out
}

fn open_data_wrap(file: &[u8]) -> Vec<u8> {
    let (ds, de) = data_range(file);
    let at = common::header_end(file);
    let mut open = file[..at].to_vec();
    open.extend_from_slice(b"DATA");
    open.push(0);
    open.extend_from_slice(&file[ds..de]);
    open
}

/// Encoded grayscale V4 image re-spliced to `new_w`, with `DirectoryPlacement::None`
/// and `DATA` emitted bounded or open (len=0).
fn grouped_file(new_w: usize, open_data: bool) -> Vec<u8> {
    let px: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let enc = imij::ImiEncoderConfig::default()
        .with_column_groups(Some(1))
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let enc = without_directory(&enc);
    let out = if new_w == 16 {
        enc
    } else {
        splice_width(&enc, new_w)
    };
    if open_data { open_data_wrap(&out) } else { out }
}

/// Encoded lossy V4 image re-spliced to `new_w`, with `DirectoryPlacement::None`
/// and `DATA` emitted bounded or open.
fn grouped_lossy_file(new_w: usize, open_data: bool) -> Vec<u8> {
    let px: Vec<u8> = (0..64 * 8 * 3).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(64, 8, Channels::Rgb, SampleType::U8);
    let enc = imij::ImiEncoderConfig::lossy(70.0)
        .with_column_groups(Some(8))
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let enc = without_directory(&enc);
    let out = if new_w == 64 {
        enc
    } else {
        splice_width(&enc, new_w)
    };
    if open_data { open_data_wrap(&out) } else { out }
}

fn rows(file: &[u8]) -> Result<Vec<u8>, Error> {
    rows_limited(file, &Limits::DEFAULT)
}

fn rows_limited(file: &[u8], limits: &Limits) -> Result<Vec<u8>, Error> {
    let mut got = Vec::new();
    let mut rd = Cursor::new(file);
    decode_reader(&mut rd, limits, |_, _, row| {
        got.extend_from_slice(row);
        Ok(())
    })
    .map_err(|err| err.decompose().0)?;
    Ok(got)
}

/// Feeds one byte per `read` — every internal read can see a short buffer.
struct Trickle<'a> {
    data: &'a [u8],
}

impl<'a> std::io::Read for Trickle<'a> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() || self.data.is_empty() {
            return Ok(0);
        }
        buf[0] = self.data[0];
        self.data = &self.data[1..];
        Ok(1)
    }
}

#[test]
fn reader_rejects_record_count_beyond_bounded_data() {
    // A spliced header claiming millions of groups fails closed under
    // DecodePolicy right after setup (before reading a single object byte),
    // and fails immediately on object 0 under Limits::DEFAULT without
    // reserving 2M groups.
    let file = grouped_file(2 << 20, false);
    let (ds, _) = data_range(&file);
    let expect_pos = ds + v4_objects_start(&file[ds..]);
    let mut rd = Cursor::new(file.clone());
    let mut session =
        imij::decode_resources::DecodeSession::new(imij::decode_resources::DecodePolicy::default());
    let err = session
        .decode_reader(&mut rd, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::TooLarge.into());
    assert_eq!(rd.position(), expect_pos as u64);
    let mut rd2 = Cursor::new(file);
    let err2 = decode_reader(&mut rd2, &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert!(matches!(
        err2.decompose().0,
        Error::Corrupt(_) | Error::TooLarge
    ));
}

#[test]
fn reader_open_data_records_fail_on_truncation() {
    // Open DATA has no declared bound, so growth tracks delivered input: a
    // truncated object stream fails cleanly on EOF.
    let mut file = grouped_file(16, true);
    file.truncate(file.len() - 5);
    let len = file.len() as u64;
    let mut rd = Cursor::new(file);
    let err = decode_reader(&mut rd, &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::Corrupt("truncated file").into());
    assert_eq!(rd.position(), len);
}

/// Yields bytes until `fail`, then reports an I/O error — a mid-DATA
/// transport failure, not a truncated file.
struct FailAt<'a> {
    data: &'a [u8],
    at: usize,
    fail: usize,
}

impl<'a> std::io::Read for FailAt<'a> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.at >= self.fail {
            return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "boom"));
        }
        if buf.is_empty() || self.at >= self.data.len() {
            return Ok(0);
        }
        buf[0] = self.data[self.at];
        self.at += 1;
        Ok(1)
    }
}

#[test]
fn reader_mid_data_io_error_stays_read_error() {
    // A transport failure inside DATA must surface as `Error::Read`, not be
    // flattened into `Corrupt` — callers distinguish a bad file from a bad
    // source. This covers the open-DATA delivered-input read path.
    let file = grouped_file(16, true);
    let (ds, _) = data_range(&file);
    let fail = ds + v4_objects_start(&file[ds..]) + 2; // two bytes into the objects
    let err = decode_reader(
        FailAt {
            data: &file,
            at: 0,
            fail,
        },
        &Limits::DEFAULT,
        |_, _, _| Ok(()),
    )
    .err()
    .unwrap();
    assert_eq!(err, Error::Read.into());
}

#[test]
fn reader_bounded_data_trailing_garbage_rejected() {
    // Objects consumed != declared DATA length must fail closed:
    // `src.pos - start != n - 1` is `Corrupt`, not silently skipped.
    let px: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let enc = without_directory(
        &imij::ImiEncoderConfig::default()
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap(),
    );
    let (ds, de) = data_range(&enc);
    let at = common::header_end(&enc);
    let mut out = enc[..at].to_vec();
    out.extend_from_slice(b"DATA");
    out.extend_from_slice(&common::varint_bytes(de - ds + 1 + 7)); // declared n = payload + 1
    out.extend_from_slice(&enc[ds..de]);
    out.extend_from_slice(&[0u8; 7]);
    let err = decode_reader(&mut Cursor::new(&out), &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert!(matches!(err.error(), Error::Corrupt(_)), "got {err:?}");
}

#[test]
fn reader_huge_declared_data_len_fails_closed() {
    // The DATA length varint has no `max_bytes` gate; a u64-adjacent
    // declared length must fail `TooLarge` via checked arithmetic, not wrap
    // `src.end`.
    let px: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let enc = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let (ds, de) = data_range(&enc);
    let at = common::header_end(&enc);
    let mut out = enc[..at].to_vec();
    out.extend_from_slice(b"DATA");
    out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]); // u64::MAX
    out.extend_from_slice(&enc[ds..de]);
    let err = decode_reader(&mut Cursor::new(&out), &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::TooLarge.into());
}

#[test]
fn reader_zero_length_records_fail_cleanly() {
    // Zero-length V4 object payloads are structurally valid at the framing
    // layer; the reader must reject cleanly without committing group state.
    let px: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(64, 64, Channels::Gray, SampleType::U8);
    let enc = without_directory(
        &imij::ImiEncoderConfig::default()
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap(),
    );
    let re = common::header_record(&enc).end;
    let (ds, _) = data_range(&enc);
    let mut payload = enc[ds..ds + v4_objects_start(&enc[ds..])].to_vec();
    for _ in 0..64 {
        payload.extend_from_slice(&[1, 0]); // empty TILE_BEGIN object
    }
    let mut out = enc[..re].to_vec();
    put_chunk(&mut out, b"DATA", &payload);
    assert!(matches!(rows(&out), Err(Error::Corrupt(_))));
}

#[test]
fn reader_extended_header_decodes() {
    // Headers may carry ignorable extension records (even ids). The reader
    // contract is the caller's `Limits`, not the session's 64 KiB
    // `DecodePolicy::header` default: a >64 KiB header must still decode,
    // identically to `decode` — including under `Limits::NONE`.
    let px: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let enc = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let (rs, re) = {
        let r = common::header_record(&enc);
        (r.start, r.end)
    };
    let mut hdr = enc[rs..re].to_vec();
    hdr.push(6); // ignorable extension id (unassigned)
    hdr.extend_from_slice(&common::varint_bytes(80_000));
    hdr.resize(hdr.len() + 80_000, 0);
    let mut out = enc[..8].to_vec();
    out.extend_from_slice(&common::varint_bytes(hdr.len()));
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&enc[re..]);
    let (_, want) = imij::decode_resources::DecodeSession::new(
        imij::decode_resources::DecodePolicy::default().with_max_header_bytes(128 << 10),
    )
    .decode(&out)
    .unwrap();
    assert_eq!(want, px);
    assert_eq!(rows(&out).unwrap(), want);
    assert_eq!(rows_limited(&out, &Limits::NONE).unwrap(), want);
}

#[test]
fn reader_grouped_multi_stripe_decodes_identically() {
    // Valid grouped multi-stripe streams keep their exact row order; group
    // state and record buffers are reused across stripes.
    let (w, h) = (20_000u32, 16u32);
    let px: Vec<u8> = (0..w * h).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(w, h, Channels::Gray, SampleType::U8);
    let enc = imij::ImiEncoderConfig::default()
        .tune_lossless(|t| {
            t.set_stripe_rows(Some(2));
        })
        .with_column_groups(Some(4))
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let (_, want) = decode(&enc).unwrap();
    assert_eq!(rows(&enc).unwrap(), want);
}

#[test]
fn reader_lossy_open_data_records_fail_on_truncation() {
    // Open-DATA lossy: growth tracks delivered input; a truncated object
    // stream stops on EOF rather than reserving unbounded state.
    let mut file = grouped_lossy_file(64, true);
    file.truncate(file.len() - 5);
    let len = file.len() as u64;
    let mut rd = Cursor::new(file);
    let err = decode_reader(&mut rd, &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::Corrupt("truncated file").into());
    assert_eq!(rd.position(), len);
}

#[test]
fn reader_record_crossing_data_boundary_rejected() {
    // An object's declared length that crosses the bounded-DATA end fails
    // before the payload is touched, right after the length varint.
    let file = grouped_file(16, false);
    let (ds, de) = data_range(&file);
    // The first object's length varint (after its kind varint).
    let mut at0 = ds + v4_objects_start(&file[ds..]);
    common::read_varint(&file, &mut at0); // kind
    let mut at = at0;
    common::read_varint(&file, &mut at); // original object length
    let nv = common::varint_bytes(de - at0); // one byte more than fits, wherever it lands
    let mut out = file[..at0].to_vec();
    out.extend_from_slice(&nv);
    out.extend_from_slice(&file[at..]);
    let mut rd = Cursor::new(out);
    let err = decode_reader(&mut rd, &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::Corrupt("read past DATA boundary").into());
    assert_eq!(rd.position(), (at0 + nv.len()) as u64);
}

#[test]
fn reader_bounded_data_huge_record_early_eof_reserves_nothing() {
    // A bounded DATA length is as attacker-declared as a record length: a
    // 1 TiB DATA holding a 512 GiB first object, followed by end of input,
    // must fail as a truncated file. Reserving the declared object before
    // its bytes arrive would instead surface as `TooLarge` (or exhaust
    // memory under overcommit).
    let file = grouped_file(16, false);
    let (ds, _) = data_range(&file);
    let tag = common::header_end(&file);
    // The first object's length varint (after its kind varint).
    let mut at0 = ds + v4_objects_start(&file[ds..]);
    common::read_varint(&file, &mut at0);
    let mut at = at0;
    common::read_varint(&file, &mut at);
    let mut out = file[..tag + 4].to_vec();
    out.extend_from_slice(&common::varint_bytes(1u64 << 40));
    out.extend_from_slice(&file[ds..at0]);
    out.extend_from_slice(&common::varint_bytes(1u64 << 39));
    out.extend_from_slice(&file[at..]);
    let len = out.len() as u64;
    let mut rd = Cursor::new(out);
    let err = decode_reader(&mut rd, &Limits::NONE, |_, _, _| Ok(()))
        .err()
        .unwrap();
    if usize::BITS >= 64 {
        assert_eq!(err, Error::Corrupt("truncated file").into());
        assert_eq!(rd.position(), len);
    } else {
        // These lengths can't be addressed: refused before reading the body.
        assert_eq!(err, Error::TooLarge.into());
        assert!(rd.position() < len);
    }
}

#[test]
fn reader_lossy_rejects_record_count_beyond_bounded_data() {
    // Same contract as the lossless reader: millions of groups cannot fit
    // the request budget, so DecodeSession rejects right after setup before
    // reading any object byte, and Limits::DEFAULT fails immediately without
    // reserving millions of groups.
    let file = grouped_lossy_file(9 << 20, false); // ng = 9M/8 > 1M groups
    let (ds, _) = data_range(&file);
    let expect_pos = ds + v4_objects_start(&file[ds..]);
    let mut rd = Cursor::new(file.clone());
    let mut session =
        imij::decode_resources::DecodeSession::new(imij::decode_resources::DecodePolicy::default());
    let err = session
        .decode_reader(&mut rd, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(err, Error::TooLarge.into());
    assert_eq!(rd.position(), expect_pos as u64);
    let mut rd2 = Cursor::new(file);
    let err2 = decode_reader(&mut rd2, &Limits::DEFAULT, |_, _, _| Ok(()))
        .err()
        .unwrap();
    assert!(matches!(
        err2.decompose().0,
        Error::Corrupt(_) | Error::TooLarge
    ));
}

#[test]
fn reader_lossy_grouped_multi_stripe_decodes_identically() {
    // Valid grouped multi-stripe lossy streams keep exact row order and
    // reuse group state, stripe buffers and record buffers across stripes.
    let (w, h) = (256u32, 48u32);
    let px: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let enc = imij::ImiEncoderConfig::lossy(70.0)
        .with_column_groups(Some(64))
        .tune_lossy(|t| {
            t.set_stripe_block_rows(1);
        })
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let (_, want) = decode(&enc).unwrap();
    assert_eq!(rows(&enc).unwrap(), want);
    // One byte at a time: identical output through a trickling reader.
    let mut got = Vec::new();
    decode_reader(Trickle { data: &enc }, &Limits::DEFAULT, |_, _, row| {
        got.extend_from_slice(row);
        Ok(())
    })
    .unwrap();
    assert_eq!(got, want);
}

#[test]
fn reader_lossy_alpha_decodes_identically() {
    // Alpha lossy streams exercise the `a_row`/`alpha_px`/`out_row` lazy
    // allocations and `pack_rows`; both alpha channel kinds agree with the
    // in-memory decoder.
    for ch in [Channels::Rgba, Channels::GrayAlpha] {
        let (w, h) = (128u32, 32u32);
        let bpp = ch.count();
        let px: Vec<u8> = (0..w as usize * h as usize * bpp)
            .map(|i| (i * 17 % 251) as u8)
            .collect();
        let info = ImageInfo::new(w, h, ch, SampleType::U8);
        let enc = imij::ImiEncoderConfig::lossy(80.0)
            .with_column_groups(Some(32))
            .tune_lossy(|t| {
                t.set_stripe_block_rows(1);
            })
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        let (_, want) = decode(&enc).unwrap();
        assert_eq!(rows(&enc).unwrap(), want, "{ch:?}");
    }
}

#[test]
fn reader_parity_matrix_sample_types_and_groups() {
    // Slice == reader across sample types and group layouts for lossless;
    // `stripe_rows: 2` forces multi-stripe reuse of records/state.
    for (ch, st) in [
        (Channels::Gray, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::GrayAlpha, SampleType::U16),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgb, SampleType::F16),
    ] {
        for groups in [None, Some(8)] {
            let info = ImageInfo::new(96, 24, ch, st);
            let rb = info.row_bytes();
            let px: Vec<u8> = (0..info.height() as usize * rb)
                .map(|i| (i * 31 + 7) as u8)
                .collect();
            let enc = imij::ImiEncoderConfig::default()
                .tune_lossless(|t| {
                    t.set_stripe_rows(Some(2));
                })
                .with_column_groups(groups)
                .encode_samples(imij::ImageRef::new(&px, rb, &info), &Metadata::default())
                .unwrap();
            let (_, want) = decode(&enc).unwrap();
            assert_eq!(rows(&enc).unwrap(), want, "{ch:?}/{st:?} groups={groups:?}");
        }
    }
}

#[test]
fn reader_padded_stride_parity() {
    // `stride > row_bytes`: padding must never appear in reader output.
    let info = ImageInfo::new(48, 16, Channels::Rgb, SampleType::U8);
    let rb = info.row_bytes();
    let stride = rb + 13;
    let mut px = vec![0xEEu8; stride * info.height() as usize];
    for y in 0..info.height() as usize {
        for x in 0..rb {
            px[y * stride + x] = (x + y * 7) as u8;
        }
    }
    let enc = imij::ImiEncoderConfig::default()
        .tune_lossless(|t| {
            t.set_stripe_rows(Some(3));
        })
        .with_column_groups(Some(8))
        .encode_samples(
            imij::ImageRef::new(&px, stride, &info),
            &Metadata::default(),
        )
        .unwrap();
    let (_, want) = decode(&enc).unwrap();
    let tight: Vec<u8> = (0..info.height() as usize)
        .flat_map(|y| px[y * stride..y * stride + rb].to_vec())
        .collect();
    assert_eq!(want, tight);
    assert_eq!(rows(&enc).unwrap(), want);
}

#[test]
fn reader_open_data_trailing_chunks_metadata() {
    // Open DATA followed by ancillary chunks: the reader keeps parsing
    // chunk records after the pixel payload and retains the metadata — the
    // same contract `decode`/`probe` uphold (container.rs covers those).
    let px: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(16, 16, Channels::Gray, SampleType::U8);
    let enc = without_directory(
        &imij::ImiEncoderConfig::default()
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap(),
    );
    let mut out = open_data_wrap(&enc);
    put_chunk(&mut out, b"eXIf", b"exif");
    let mut got = Vec::new();
    let (ri, meta) = decode_reader(&mut Cursor::new(&out), &Limits::DEFAULT, |_, _, row| {
        got.extend_from_slice(row);
        Ok(())
    })
    .unwrap();
    assert_eq!(ri, info);
    assert_eq!(meta.exif(), Some(&b"exif"[..]));
    let (_, want) = decode(&enc).unwrap();
    assert_eq!(got, want);
}

#[test]
fn reader_callback_error_aborts_decode() {
    // A row-callback error propagates unchanged and stops decoding — no
    // further rows are delivered after it.
    let px: Vec<u8> = (0..64 * 16).map(|i| (i % 251) as u8).collect();
    let info = ImageInfo::new(64, 16, Channels::Gray, SampleType::U8);
    let enc = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let mut n = 0u32;
    let err = decode_reader(&mut Cursor::new(&enc), &Limits::DEFAULT, |_, _, _| {
        n += 1;
        if n == 2 {
            Err(Error::InvalidInput("stop"))
        } else {
            Ok(())
        }
    })
    .err()
    .unwrap();
    assert_eq!(err, Error::InvalidInput("stop").into());
    assert_eq!(n, 2);
}
