//! Region decoding of V4 files: every region equals the same region of a full
//! decode, on 1 and several threads, through slices and `Read + Seek` sources,
//! with front/tail directories, planned range fetches, metadata, science
//! chunks, checksums, and per-region memory limits.
use crate::common;

use common::{chunks, extensions, put_varint, varint};
use imij::planes::{ReadAt, Rect, SeekReader, SliceReader};
use imij::region::{RegionReader, decode_region, decode_region_threads};
use imij::{
    Channels, DecodeSpeed, Error, FrameConfig, FrameDecoder, FrameEncoder, ImageInfo,
    ImiEncoderConfig, Limits, Metadata, SampleType, decode,
};

/// Deterministic test content: gradients, noise and flat patches, so files
/// mix predictors, runs and palette stripes.
fn pixels(info: &ImageInfo, seed: u32) -> Vec<u8> {
    let (w, h) = (info.width() as usize, info.height() as usize);
    let nch = info.channels().count();
    let bps = info.sample().bytes();
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
    let mut out = Vec::with_capacity(w * h * nch * bps);
    for y in 0..h {
        for x in 0..w {
            for c in 0..nch {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let flat = (x / 37 + y / 29) % 3 == 0;
                let v = if flat {
                    (c as u32 * 60 + 40) << 8
                } else {
                    ((x * 211 + y * 97 + c * 50) as u32 % 50_000) + (s % 2048)
                };
                match (info.sample(), bps) {
                    (SampleType::F16, _) => {
                        // Finite halves between 0 and about 2.
                        let half = 0x3C00u16.wrapping_sub(0x1800) + (v % 0x1800) as u16;
                        out.extend_from_slice(&half.to_ne_bytes());
                    }
                    (SampleType::F32, _) => {
                        out.extend_from_slice(&(v as f32 / 65_536.0).to_ne_bytes())
                    }
                    (SampleType::F64, _) => {
                        out.extend_from_slice(&(v as f64 / 65_536.0).to_ne_bytes())
                    }
                    (_, 8) => out.extend_from_slice(
                        &((v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_ne_bytes(),
                    ),
                    (_, 1) => out.push((v >> 8) as u8),
                    (_, 2) => out.extend_from_slice(&(v as u16).to_ne_bytes()),
                    _ => out.extend_from_slice(&(v.wrapping_mul(40_503)).to_ne_bytes()),
                }
            }
        }
    }
    out
}

/// Rectangles that start and end inside stripes, cross column groups,
/// touch every edge, and cover the whole image.
fn rects(w: u32, h: u32) -> Vec<Rect> {
    let mut v = vec![
        Rect::new(0, 0, w, h),
        Rect::new(0, 0, 1, 1),
        Rect::new(w - 1, h - 1, 1, 1),
        Rect::new(w / 3, h / 3, w / 3, h / 3),
        Rect::new(1, h / 2, w - 2, 1),
        Rect::new(w / 2, 0, 1, h),
        Rect::new(w - 7, h - 9, 7, 9),
    ];
    for (x, y, rw, rh) in [(5, 7, 70, 50), (60, 30, 90, 70), (120, 61, 17, 3)] {
        if x + rw <= w && y + rh <= h {
            v.push(Rect::new(x, y, rw, rh));
        }
    }
    v
}

fn crop(full: &[u8], info: &ImageInfo, r: Rect) -> Vec<u8> {
    let bpp = info.row_bytes() / info.width() as usize;
    let rb = r.width() as usize * bpp;
    let mut out = Vec::with_capacity(rb * r.height() as usize);
    for y in r.y()..r.y() + r.height() {
        let a = y as usize * info.row_bytes() + r.x() as usize * bpp;
        out.extend_from_slice(&full[a..a + rb]);
    }
    out
}

/// Checks every rectangle against the full decode through every entry
/// point and source.
fn check_regions(file: &[u8]) {
    let (info, full) = decode(file).unwrap();
    let bpp = info.row_bytes() / info.width() as usize;
    let rd = RegionReader::open(SliceReader::new(file)).unwrap();
    assert!(rd.has_unit_table());
    for r in rects(info.width(), info.height()) {
        let want = crop(&full, &info, r);
        let rb = r.width() as usize * bpp;
        for threads in [1, 3, 8] {
            let mut got = vec![0xA5u8; want.len()];
            decode_region_threads(file, r, &mut got, rb, threads).unwrap();
            assert_eq!(got, want, "{r:?}, {threads} threads");
        }
        // Strided output, the single-thread entry point and a seek source.
        let stride = rb + 5;
        let mut got = vec![0u8; stride * r.height() as usize];
        decode_region(file, r, &mut got, stride).unwrap();
        for y in 0..r.height() as usize {
            assert_eq!(
                &got[y * stride..y * stride + rb],
                &want[y * rb..(y + 1) * rb]
            );
        }
        let mut sk = RegionReader::open(SeekReader::new(std::io::Cursor::new(file))).unwrap();
        let mut got = vec![0u8; want.len()];
        sk.decode_region(r, &mut got, rb).unwrap();
        assert_eq!(got, want);
        check_planned(file, r, &want, rb);
    }
}

/// A source that, once `gate` holds ranges, serves only reads inside them:
/// what a caller holding just the planned bytes can answer.
struct Gated<'a> {
    file: &'a [u8],
    gate: std::rc::Rc<std::cell::RefCell<Option<Vec<std::ops::Range<u64>>>>>,
    batches: std::rc::Rc<std::cell::Cell<u32>>,
}
impl ReadAt for Gated<'_> {
    fn len(&mut self) -> Result<u64, Error> {
        Ok(self.file.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        let end = offset + out.len() as u64;
        if let Some(allowed) = &*self.gate.borrow()
            && !allowed.iter().any(|r| r.start <= offset && end <= r.end)
        {
            return Err(Error::Read);
        }
        SliceReader::new(self.file).read_exact_at(offset, out)
    }
    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        self.batches.set(self.batches.get() + 1);
        for (offset, out) in reqs.iter_mut() {
            self.read_exact_at(*offset, out)?;
        }
        Ok(())
    }
}

/// `region_ranges` names every byte the region's decode reads: a source
/// serving only those decodes it, twice (the second plan, after the
/// checksum pieces are verified, may be smaller).
fn check_planned(file: &[u8], r: Rect, want: &[u8], rb: usize) {
    let gate = std::rc::Rc::new(std::cell::RefCell::new(None));
    let batches = std::rc::Rc::new(std::cell::Cell::new(0));
    let src = Gated {
        file,
        gate: gate.clone(),
        batches: batches.clone(),
    };
    let mut rd = RegionReader::open(src).unwrap();
    for round in 0..2 {
        let plan = rd.region_ranges(r).unwrap();
        assert!(plan.windows(2).all(|w| w[0].end < w[1].start), "{plan:?}");
        *gate.borrow_mut() = Some(plan);
        batches.set(0);
        let mut got = vec![0u8; want.len()];
        rd.decode_region(r, &mut got, rb).unwrap();
        assert_eq!(got, want, "{r:?}: planned decode, round {round}");
        *gate.borrow_mut() = None;
    }
}

fn check_disabled_extended_regions(file: &[u8], info: &ImageInfo) {
    let want = if info.sample().bytes() == 8 {
        "64-bit samples (extended tier)"
    } else if info.sample().bytes() == 4 {
        "32-bit samples (extended tier)"
    } else {
        "signed samples (extended tier)"
    };
    #[track_caller]
    fn unsupported<T>(result: Result<T, Error>, want: &'static str) {
        assert_eq!(result.err(), Some(Error::Unsupported(want)));
    }
    unsupported(decode(file).map_err(|err| err.decompose().0), want);
    let mut full = vec![0xA5; info.row_bytes() * info.height() as usize];
    for threads in [1, 3, 8] {
        unsupported(
            imij::decode_into_threads(file, &mut full, info.row_bytes(), threads)
                .map_err(|err| err.decompose().0),
            want,
        );
    }
    unsupported(RegionReader::open(SliceReader::new(file)), want);
    unsupported(
        RegionReader::open(SeekReader::new(std::io::Cursor::new(file))),
        want,
    );
    for r in rects(info.width(), info.height()) {
        let rb = r.width() as usize * info.channels().count() * info.sample().bytes();
        for stride in [rb, rb + 5] {
            let mut got = vec![0xA5; stride * r.height() as usize];
            unsupported(
                decode_region(file, r, &mut got, stride).map_err(|err| err.decompose().0),
                want,
            );
            for threads in [1, 3, 8] {
                unsupported(
                    decode_region_threads(file, r, &mut got, stride, threads)
                        .map_err(|err| err.decompose().0),
                    want,
                );
            }
        }
    }
}

fn lossless_cfg(stripe_rows: u32, groups: Option<u32>) -> ImiEncoderConfig {
    let mut cfg = imij::ImiEncoderConfig::default();
    cfg = cfg.tune_lossless(|t| {
        t.set_stripe_rows(Some(stripe_rows));
    });
    cfg = cfg.with_column_groups(groups);
    cfg
}

#[test]
fn lossless_regions_match_full_decode() {
    let cases = [
        (Channels::Rgb, SampleType::U8, 300, 260, 16, Some(64)),
        (Channels::Rgb, SampleType::U8, 300, 260, 32, None),
        (Channels::Rgba, SampleType::U8, 211, 157, 16, Some(48)),
        (Channels::Gray, SampleType::U16, 333, 190, 24, Some(100)),
        (Channels::GrayAlpha, SampleType::U16, 129, 77, 16, None),
        (Channels::Rgb, SampleType::F16, 140, 99, 16, Some(64)),
        (Channels::Rgb, SampleType::U32, 150, 80, 16, Some(64)),
        (Channels::Gray, SampleType::F32, 150, 80, 16, None),
        (Channels::Rgb, SampleType::I16, 150, 90, 16, Some(64)),
        (Channels::Gray, SampleType::I8, 120, 70, 16, None),
        (Channels::Rgba, SampleType::U64, 90, 70, 16, Some(48)),
        (Channels::Rgb, SampleType::F64, 80, 60, 16, None),
    ];
    for (i, &(ch, st, w, h, rows, groups)) in cases.iter().enumerate() {
        let info = ImageInfo::new(w, h, ch, st);
        let px = pixels(&info, i as u32 + 1);
        let cfg = lossless_cfg(rows, groups);
        let file = cfg
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        if !cfg!(feature = "extended") && st.tier() == imij::Tier::Extended {
            check_disabled_extended_regions(&file, &info);
            continue;
        }
        assert_eq!(decode(&file).unwrap().1, px, "case {i}: lossless");
        check_regions(&file);
    }
}

#[test]
fn lossy_regions_match_full_decode() {
    let cases = [
        // (channels, sample, w, h, block rows per stripe, column groups, speed)
        (Channels::Rgb, SampleType::U8, 257, 211, 1, None, None),
        (Channels::Rgb, SampleType::U8, 300, 260, 2, Some(64), None),
        (
            Channels::Rgb,
            SampleType::U8,
            300,
            260,
            3,
            Some(96),
            Some(DecodeSpeed::Fast),
        ),
        (
            Channels::Rgb,
            SampleType::U8,
            200,
            180,
            1,
            Some(64),
            Some(DecodeSpeed::Compact),
        ),
        (Channels::Rgba, SampleType::U8, 211, 157, 1, Some(64), None),
        (Channels::Gray, SampleType::U8, 190, 170, 2, None, None),
        (
            Channels::GrayAlpha,
            SampleType::U16,
            140,
            99,
            1,
            Some(64),
            None,
        ),
        (
            Channels::Rgb,
            SampleType::U16,
            160,
            120,
            1,
            None,
            Some(DecodeSpeed::Fastest),
        ),
        (Channels::Rgb, SampleType::F32, 120, 100, 1, Some(64), None),
    ];
    for (i, &(ch, st, w, h, rows, groups, speed)) in cases.iter().enumerate() {
        let mut info = ImageInfo::new(w, h, ch, st);
        if st == SampleType::F32 {
            let mut cicp = info.cicp();
            cicp.transfer_characteristics = 8;
            info.set_cicp(cicp);
        }
        let px = pixels(&info, i as u32 + 11);
        let mut cfg =
            imij::ImiEncoderConfig::lossy(80.0).tune_lossy(|t| t.set_stripe_block_rows(rows));
        cfg = cfg.with_column_groups(groups);
        if let Some(s) = speed {
            cfg = cfg.with_decode_speed(s);
        }
        let file = cfg
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        check_regions(&file);
    }
}

/// After open, a small region reads only the tiles it intersects, a small
/// fraction of the whole file.
#[test]
fn reads_only_what_the_region_needs() {
    let info = ImageInfo::new(640, 512, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 5);
    let cfg = lossless_cfg(16, Some(128));
    let file = cfg
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let r = Rect::new(300, 400, 32, 16);
    let mut out = vec![0u8; 32 * 16 * 3];
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    rd.reset_read_stats();
    rd.decode_region(r, &mut out, 96).unwrap();
    let with = rd.read_stats();
    assert!(
        with.bytes * 8 < file.len() as u64,
        "{with:?} of {}",
        file.len()
    );
    assert_eq!(out, crop(&px, &info, r));
}

/// ICC, Exif and XMP of 3, `exif_kb` and 200 KiB (deterministic noise).
fn metadata_kb(exif_kb: usize) -> Metadata {
    let mut s = 0x9E37_79B9u32;
    let mut fill = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect()
    };
    {
        let mut _m = Metadata::default();
        _m.set_icc(Some(fill(3 * 1024)));
        _m.set_exif(Some(fill(exif_kb * 1024)));
        _m.set_xmp(Some(fill(200 * 1024)));
        _m
    }
}

fn metadata() -> Metadata {
    metadata_kb(60)
}

/// A source that counts batches the way an object store would serve them.
struct Counting<'a> {
    bytes: &'a [u8],
    batches: Vec<usize>,
}

impl ReadAt for Counting<'_> {
    fn len(&mut self) -> Result<u64, Error> {
        Ok(self.bytes.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        self.batches.push(1);
        let a = offset as usize;
        out.copy_from_slice(&self.bytes[a..a + out.len()]);
        Ok(())
    }
    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        self.batches.push(reqs.len());
        for (offset, out) in reqs.iter_mut() {
            let a = *offset as usize;
            out.copy_from_slice(&self.bytes[a..a + out.len()]);
        }
        Ok(())
    }
}

#[test]
fn reads_arrive_in_batches() {
    let info = ImageInfo::new(1024, 512, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 12);
    let cfg = lossless_cfg(16, Some(128));
    let file = cfg
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &metadata(),
        )
        .unwrap();
    let src = Counting {
        bytes: &file,
        batches: Vec::new(),
    };
    let mut rd = RegionReader::open(src).unwrap();
    let open_batches = rd.read_stats().batches;
    let r = Rect::new(100, 50, 600, 300);
    let mut out = vec![0u8; 600 * 300 * 3];
    rd.decode_region(r, &mut out, 1800).unwrap();
    assert_eq!(out, crop(&decode(&file).unwrap().1, &info, r));
    let stats = rd.read_stats();
    let src = rd.into_inner();
    assert_eq!(stats.batches as usize, src.batches.len());
    assert!(
        stats.batches - open_batches <= 4,
        "region batches: {:?}",
        &src.batches[open_batches as usize..]
    );
}

/// The region reader applies the chunk rules every decoder applies to the
/// chunks before DATA: a repeated eXIf fails at open as in every full decoder,
/// while partial reads do not expand unrelated metadata payloads (`mCMP`).
#[test]
fn region_reads_follow_the_chunk_rules() {
    let info = ImageInfo::new(1024, 512, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 12);
    let cfg = lossless_cfg(16, Some(128));
    // Noise Exif keeps its bytes; the text XMP compresses into an mCMP
    // chunk past the first 64 KiB.
    let meta = {
        let mut _m = metadata_kb(100);
        _m.set_xmp(Some(
            b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf/></x:xmpmeta>".repeat(1000),
        ));
        _m
    };
    let plain = cfg
        .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &meta)
        .unwrap();
    let packed = imij::compress_metadata(&plain, 1 << 20).unwrap();
    let (_, at, end) = chunks(&packed)
        .into_iter()
        .find(|c| &c.0 == b"mCMP")
        .expect("compressed XMP");
    assert!(at > 65536, "mCMP at {at}");
    let r = Rect::new(100, 50, 600, 300);
    let want = crop(&decode(&packed).unwrap().1, &info, r);
    let region = |file: &[u8]| {
        let src = Counting {
            bytes: file,
            batches: Vec::new(),
        };
        RegionReader::open(src).map(|mut rd| {
            let mut out = vec![0u8; 600 * 300 * 3];
            let got = rd.decode_region(r, &mut out, 1800).map(|_| out);
            (got, rd.into_inner().batches.len())
        })
    };
    let (got, batches) = region(&packed).unwrap();
    assert_eq!(got.unwrap(), want);
    // A bad mCMP payload: every full decoder refuses it; the region reader
    // never fetches metadata payloads, so it decodes the region in the same
    // number of batches.
    let mut bad = packed.clone();
    let payload = at + 4 + varint(&packed[at + 4..]).1;
    bad[payload + 4..end].fill(0xff);
    assert_eq!(
        decode(&bad).err(),
        Some(Into::into(Error::Unsupported("metadata pack method")))
    );
    let (got, bad_batches) = region(&bad).unwrap();
    assert_eq!((got.unwrap(), bad_batches), (want.clone(), batches));
    // A second Exif chunk fails at open, as in every decoder.
    let mut twice = plain.clone();
    let (_, x, _) = chunks(&plain)
        .into_iter()
        .find(|c| &c.0 == b"xMPp")
        .unwrap();
    twice[x..x + 4].copy_from_slice(b"eXIf");
    const REPEATED: Error = Error::Corrupt("repeated chunk");
    assert_eq!(decode(&twice).err(), Some(Into::into(REPEATED)));
    assert_eq!(region(&twice).err(), Some(REPEATED));
}

#[test]
fn pages_carry_their_own_tables() {
    let info = ImageInfo::new(200, 150, Channels::Rgb, SampleType::U8);
    let cfg = FrameConfig::new(lossless_cfg(16, None));
    let mut enc = FrameEncoder::pages(cfg);
    let pages: Vec<Vec<u8>> = (0..3).map(|i| pixels(&info, 20 + i)).collect();
    enc.push_page_with(
        &pages[0],
        info.row_bytes(),
        &info,
        &metadata(),
        &lossless_cfg(16, None),
    )
    .unwrap();
    for p in &pages[1..] {
        enc.push_page(p, info.row_bytes(), &info).unwrap();
    }
    let file = enc.finish().unwrap();
    let mut dec = FrameDecoder::new(&file).unwrap();
    let mut canvas = vec![0u8; info.row_bytes() * 150];
    let mut i = 0;
    while dec.next_frame().unwrap().is_some() {
        dec.decode_into(&mut canvas, info.row_bytes(), 1).unwrap();
        assert_eq!(canvas, pages[i]);
        i += 1;
    }
    assert_eq!(i, 3);
    let r = Rect::new(50, 40, 60, 70);
    let mut got = vec![0u8; 60 * 70 * 3];
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    assert!(rd.has_unit_table());
    rd.decode_region(r, &mut got, 180).unwrap();
    assert_eq!(got, crop(&pages[0], &info, r));
}

/// The region reader decodes the primary image and stops at the end of
/// `DATA` (SPEC 1.1): it does not read the chunks after it. Full decoders
/// still refuse a second `DATA` or an unknown critical chunk there; the
/// region reader decodes the primary image of those files, from the same
/// bytes a full decode of it uses.
#[test]
fn the_region_reader_stops_at_the_end_of_data() {
    let info = ImageInfo::new(256, 128, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 31);
    let file = lossless_cfg(16, Some(64))
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let (_, a, b) = chunks(&file).into_iter().find(|c| &c.0 == b"DATA").unwrap();
    let mut two = file.clone();
    two.extend_from_slice(&file[a..b]);
    assert!(decode(&two).is_err());
    let mut extra = file.clone();
    extra.extend_from_slice(b"zZZz\x04abc");
    assert_eq!(decode(&extra).unwrap().1, px);
    let mut critical = file.clone();
    critical.extend_from_slice(b"ZZZz\x04abc");
    assert!(matches!(
        decode(&critical).map_err(|err| err.decompose().0),
        Err(Error::Unsupported(_))
    ));
    let whole = Rect::new(0, 0, 256, 128);
    // V4 still-image RegionReader enforces trailing chunk rules consistently
    // with full decode: rejects a second DATA or unknown critical chunk, and
    // accepts unknown ancillary chunks.
    assert!(RegionReader::open(SliceReader::new(&two)).is_err());
    assert!(matches!(
        RegionReader::open(SliceReader::new(&critical)),
        Err(Error::Unsupported(_))
    ));
    let mut rd = RegionReader::open(SliceReader::new(&extra)).unwrap();
    assert_eq!(rd.read_stats().batches, 1);
    let mut got = vec![0u8; px.len()];
    rd.decode_region(whole, &mut got, info.row_bytes()).unwrap();
    assert_eq!(got, px);
}

/// Pages and animation frames follow `DATA` as `fRAM` chunks; a region of
/// the primary image does not visit them, so opening stays O(1) batches
/// however many follow.
#[test]
fn pages_and_animations_open_in_two_batches() {
    let info = ImageInfo::new(128, 64, Channels::Gray, SampleType::U8);
    let frames: Vec<Vec<u8>> = (0..100).map(|i| pixels(&info, 300 + i)).collect();
    let cfg = || FrameConfig::new(lossless_cfg(16, None));
    let mut pages = FrameEncoder::pages(cfg());
    let mut anim = FrameEncoder::animation(info.clone(), metadata(), cfg());
    for (idx, f) in frames.iter().enumerate() {
        if idx == 0 {
            pages
                .push_page_with(f, 128, &info, &metadata(), &lossless_cfg(16, None))
                .unwrap();
        } else {
            pages.push_page(f, 128, &info).unwrap();
        }
        anim.push_frame(f, 128, imij::FrameDuration::from_millis(40))
            .unwrap();
    }
    let r = Rect::new(10, 20, 100, 30);
    for (what, file) in [
        ("pages", pages.finish().unwrap()),
        ("animation", anim.finish().unwrap()),
    ] {
        assert!(file.len() > 4 * 65536, "{what}: {} bytes", file.len());
        let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
        assert!(rd.has_unit_table(), "{what}");
        assert!(
            rd.read_stats().bytes < file.len() as u64 / 2,
            "{what}: {:?} of {}",
            rd.read_stats(),
            file.len()
        );
        let mut got = vec![0u8; 100 * 30];
        rd.decode_region(r, &mut got, 100).unwrap();
        assert_eq!(got, crop(&frames[0], &info, r), "{what}");
    }
    // V4 unified sequences skip trailing fRAM chunks completely at open.
    let mut seq = imij::SequenceEncoder::new(imij::SequenceKind::Pages, cfg());
    let first_meta = metadata();
    for (i, f) in frames.iter().enumerate() {
        let mut item = imij::SequenceItem::new(f, 128, &info);
        if i == 0 {
            item = item.with_metadata(&first_meta);
        }
        seq.push(item).unwrap();
    }
    let seq_file = seq.finish().unwrap();
    let mut rd = RegionReader::open(SliceReader::new(&seq_file)).unwrap();
    assert!(rd.is_unified_sequence() && rd.has_unit_table());
    assert!(rd.read_stats().batches <= 20, "{:?}", rd.read_stats());
    let mut got = vec![0u8; 100 * 30];
    rd.decode_region(r, &mut got, 100).unwrap();
    assert_eq!(got, crop(&frames[0], &info, r), "unified sequence");
}

#[test]
fn overflowing_output_stride_is_rejected_before_writing() {
    let info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 9);
    let file = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let mut reader = RegionReader::open(SliceReader::new(&file)).unwrap();
    let mut out = [0xA5; 96];
    assert_eq!(
        reader.decode_region(Rect::new(0, 0, 8, 3), &mut out, usize::MAX),
        Err(Error::InvalidInput("region output stride/extent"))
    );
    assert_eq!(out, [0xA5; 96]);
    // Regions outside the image and short buffers are input errors.
    assert!(matches!(
        decode_region(&file, Rect::new(10, 0, 7, 1), &mut out, 48).map_err(|err| err.decompose().0),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        decode_region(&file, Rect::new(0, 0, 10, 10), &mut out[..10], 30)
            .map_err(|err| err.decompose().0),
        Err(Error::InvalidInput(_))
    ));
}

/// Exact blocks in V4 lossy images: regions match the full decode across
/// column groups, alpha, and Compact tier defaults, and small regions fetch
/// strictly less than the full file.
#[test]
fn exact_block_regions_match_full_decode() {
    type Case = (
        u32,
        u32,
        Channels,
        u32,
        Option<u32>,
        Option<DecodeSpeed>,
        Option<f32>,
    );
    let cases: [Case; 5] = [
        (256, 192, Channels::Rgb, 1, None, None, Some(1000.0)),
        (
            300,
            260,
            Channels::Rgb,
            2,
            Some(64),
            Some(DecodeSpeed::Balanced),
            Some(1.5),
        ),
        (
            300,
            200,
            Channels::Rgba,
            0,
            None,
            Some(DecodeSpeed::Compact),
            None,
        ),
        (
            600,
            530,
            Channels::Rgb,
            0,
            None,
            Some(DecodeSpeed::Compact),
            Some(1000.0),
        ),
        (
            200,
            180,
            Channels::Rgb,
            1,
            Some(64),
            Some(DecodeSpeed::Compact),
            Some(3.0),
        ),
    ];
    for (i, &(w, h, ch, rows, groups, speed, ratio)) in cases.iter().enumerate() {
        let info = ImageInfo::new(w, h, ch, SampleType::U8);
        let px = pixels(&info, 61 + i as u32);
        let mut cfg = imij::ImiEncoderConfig::lossy(80.0);
        if let Some(s) = speed {
            cfg = cfg.with_decode_speed(s);
        }
        if rows != 0 {
            cfg = cfg.tune_lossy(|t| t.set_stripe_block_rows(rows));
        }
        cfg = cfg.with_column_groups(groups);
        cfg = cfg.tune_lossy(|t| {
            t.set_exact_blocks(ratio);
        });
        let file = cfg
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        let listed = common::feature_mask(&file);
        assert_ne!(
            listed & common::feature::EXACT_BLOCKS,
            0,
            "case {i}: {listed:#x}"
        );
        check_regions(&file);
    }
    let info = ImageInfo::new(256, 192, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 61);
    let file = imij::ImiEncoderConfig::lossy(80.0)
        .tune_lossy(|t| {
            t.set_stripe_block_rows(1);
            t.set_exact_blocks(Some(1000.0));
        })
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let full = decode(&file).unwrap().1;
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    for r in [Rect::new(10, 2, 50, 5), Rect::new(10, 10, 50, 5)] {
        rd.reset_read_stats();
        let mut got = vec![0u8; 50 * 5 * 3];
        rd.decode_region(r, &mut got, 150).unwrap();
        assert_eq!(got, crop(&full, &info, r));
        assert!(
            rd.read_stats().bytes < file.len() as u64,
            "{r:?}: {:?}",
            rd.read_stats()
        );
    }
}

/// Mixed pages (aNIM kind 3): the feature `mixed_pages` joins the first
/// page's feature mask, every page decodes cleanly, and `RegionReader` decodes
/// regions of the primary page.
#[test]
fn mixed_pages_keep_header_extensions_in_order() {
    let a = ImageInfo::new(300, 200, Channels::Rgb, SampleType::U8);
    let b = ImageInfo::new(64, 40, Channels::Gray, SampleType::U16);
    let (pa, pb) = (pixels(&a, 71), pixels(&b, 72));
    let cfg = FrameConfig::new(lossless_cfg(16, Some(64)));
    let mut enc = FrameEncoder::pages(cfg);
    enc.push_page(&pa, a.row_bytes(), &a).unwrap();
    enc.push_page(&pb, b.row_bytes(), &b).unwrap();
    let file = enc.finish().unwrap();
    assert_eq!(decode(&file).unwrap().1, pa);
    let mut dec = FrameDecoder::new(&file).unwrap();
    let mut seen = 0;
    while dec.next_frame().unwrap().is_some() {
        let info = dec.frame_info().unwrap();
        let mut out = vec![0u8; info.row_bytes() * info.height() as usize];
        dec.decode_into(&mut out, info.row_bytes(), 1).unwrap();
        assert_eq!(out, [&pa, &pb][seen][..]);
        seen += 1;
    }
    assert_eq!(seen, 2);
    let r = Rect::new(30, 40, 100, 90);
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    assert!(rd.has_unit_table());
    let mut got = vec![0u8; 100 * 90 * 3];
    rd.decode_region(r, &mut got, 300).unwrap();
    assert_eq!(got, crop(&pa, &a, r));
}

/// Science records (SPEC 1.5) are ancillary chunks before DATA: a region read
/// skips them cleanly while `probe` recovers them.
#[test]
fn science_chunks_are_named_by_the_locator() {
    use imij::science::{ChannelCalibration, ScienceRecords};
    let info = ImageInfo::new(240, 160, Channels::Gray, SampleType::U16);
    let px = pixels(&info, 81);
    let mut c = ChannelCalibration::default();
    c.offset = -1024.0;
    c.quantity = Some("HU".into());
    let mut records = ScienceRecords::default();
    records.calibration.push(c);
    let mut meta = Metadata::default();
    records.write_metadata(&info, &mut meta).unwrap();
    let file = lossless_cfg(16, Some(64))
        .encode_samples(imij::ImageRef::new(&px, info.row_bytes(), &info), &meta)
        .unwrap();
    let before_data: Vec<[u8; 4]> = chunks(&file)
        .into_iter()
        .map(|c| c.0)
        .take_while(|t| t != b"DATA")
        .collect();
    assert!(before_data.contains(b"cALB"), "{before_data:?}");
    let r = Rect::new(20, 30, 90, 70);
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    let mut got = vec![0u8; 90 * 70 * 2];
    rd.decode_region(r, &mut got, 180).unwrap();
    assert_eq!(got, crop(&px, &info, r));
    let (info2, meta2) = imij::probe(&file).unwrap();
    assert_eq!(
        ScienceRecords::from_metadata(&info2, &meta2).unwrap(),
        records
    );
}

/// Piece checksums (SPEC 1.4): a checksummed V4 file verifies on every
/// decoder, after a metadata remux, and for a mixed-pages document.
#[test]
fn checksums_and_the_locator_agree() {
    let info = ImageInfo::new(300, 200, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 91);
    let rb = info.row_bytes();
    let cfg = lossless_cfg(16, Some(64)).with_checksum(true);
    let r = Rect::new(40, 30, 120, 90);
    let want = crop(&px, &info, r);
    let check = |file: &[u8], what: &str| {
        let got: Vec<u64> = extensions(file).iter().map(|e| e.0).collect();
        assert_eq!(got, [2], "{what}: extension ids");
        let before: Vec<[u8; 4]> = chunks(file)
            .into_iter()
            .map(|c| c.0)
            .take_while(|t| t != b"DATA")
            .collect();
        assert!(before.contains(b"cSUM"), "{what}: {before:?}");
        assert_eq!(
            decode(file).unwrap().1[..rb * 200],
            px[..],
            "{what}: decode"
        );
        let mut out = vec![0u8; px.len()];
        imij::decode_into_threads(file, &mut out, rb, 4).unwrap();
        assert_eq!(out, px, "{what}: threads");
        let mut rows = Vec::new();
        imij::decode_reader(
            std::io::Cursor::new(file),
            &imij::Limits::DEFAULT,
            |_, _, r| {
                rows.extend_from_slice(r);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows, px, "{what}: reader");
        let mut rd = RegionReader::open(SliceReader::new(file)).unwrap();
        assert!(rd.has_file_checksum(), "{what}: checksum");
        let mut got = vec![0u8; want.len()];
        rd.decode_region(r, &mut got, 360).unwrap();
        assert_eq!(got, want, "{what}: region");
    };
    // Compressible XMP, so the remux below rewrites the chunks before DATA.
    let meta = {
        let mut _m = metadata_kb(10);
        _m.set_xmp(Some(b"<rdf:li>region</rdf:li>".repeat(1000)));
        _m
    };
    let file = cfg
        .encode_samples(imij::ImageRef::new(&px, rb, &info), &meta)
        .unwrap();
    check(&file, "encode");
    // A flipped byte in the header extension record triggers a checksum mismatch.
    let (_, ck) = common::extension_ranges(&file)
        .into_iter()
        .find(|e| e.0 == 2)
        .unwrap();
    let mut bad = file.clone();
    bad[ck.start] ^= 1;
    assert!(matches!(
        decode(&bad).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_) | Error::Unsupported(_))
    ));
    let remuxed = imij::compress_metadata(&file, 1 << 20).unwrap();
    assert!(remuxed.len() < file.len());
    check(&remuxed, "remux");
    let mut enc = FrameEncoder::pages(FrameConfig::new(cfg));
    let b = ImageInfo::new(64, 40, Channels::Gray, SampleType::U16);
    enc.push_page(&px, rb, &info).unwrap();
    enc.push_page(&pixels(&b, 92), b.row_bytes(), &b).unwrap();
    check(&enc.finish().unwrap(), "mixed pages");
}

/// Near-lossless V4 files declare `near_lossless`, decode within the bound on
/// every path, and their regions equal the full decode's.
#[test]
fn near_lossless_files_have_tables_and_regions() {
    for (ch, st) in [
        (Channels::Rgb, SampleType::U8),
        (Channels::Gray, SampleType::U16),
    ] {
        let info = ImageInfo::new(260, 150, ch, st);
        let px = pixels(&info, 101);
        let cfg = lossless_cfg(16, Some(64)).tune_lossless(|t| {
            t.set_max_error([2; 4]);
        });
        let file = cfg
            .encode_samples(
                imij::ImageRef::new(&px, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        assert_ne!(
            common::feature_mask(&file) & common::feature::NEAR_LOSSLESS,
            0
        );
        let full = common::decode_all(&file, &info);
        let bps = st.bytes();
        let span = info.width() as usize * info.channels().count() * bps;
        for (a, b) in full.chunks(bps).zip(px.chunks(bps)) {
            let (a, b) = if bps == 1 {
                (a[0] as i64, b[0] as i64)
            } else {
                (
                    u16::from_ne_bytes([a[0], a[1]]) as i64,
                    u16::from_ne_bytes([b[0], b[1]]) as i64,
                )
            };
            assert!((a - b).abs() <= 2, "{st:?}: bound");
        }
        assert_eq!(full.len(), span * info.height() as usize);
        check_regions(&file);
    }
}

/// `file` with `extra` bytes appended inside its (bounded) DATA payload.
fn with_data_slack(file: &[u8], extra: &[u8]) -> Vec<u8> {
    let (_, at, end) = chunks(file).into_iter().find(|c| &c.0 == b"DATA").unwrap();
    let k = varint(&file[at + 4..]).1;
    let payload = &file[at + 4 + k..end];
    let mut out = file[..at + 4].to_vec();
    put_varint(&mut out, (payload.len() + extra.len()) as u64 + 1);
    out.extend_from_slice(payload);
    out.extend_from_slice(extra);
    out.extend_from_slice(&file[end..]);
    out
}

/// Bytes after the last object of a V4 DATA payload are corrupt for both
/// `decode` and `RegionReader::open`.
#[test]
fn payloads_without_a_table_reject_trailing_data_bytes() {
    let info = ImageInfo::new(64, 64, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 111);
    let indexed = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let unindexed = common::v4_strip_numeric_integrity(&indexed);
    for (what, file) in [("indexed", indexed), ("unindexed", unindexed)] {
        let bad = with_data_slack(&file, &[1, 2, 3]);
        assert!(
            matches!(
                decode(&bad).map_err(|err| err.decompose().0),
                Err(Error::Corrupt(_))
            ),
            "{what}: decode"
        );
        assert!(
            matches!(
                RegionReader::open(SliceReader::new(&bad)),
                Err(Error::Corrupt(_))
            ),
            "{what}: region open"
        );
        assert!(
            RegionReader::open(SliceReader::new(&file)).is_ok(),
            "{what}: clean open"
        );
    }
}

/// A header that claims millions of units on a tiny file is refused before
/// allocating per-unit state, in both `decode` and `RegionReader::open`.
#[test]
fn the_record_walk_checks_the_unit_count_first() {
    let info = ImageInfo::new(1, 16, Channels::Gray, SampleType::U8);
    let px = pixels(&info, 112);
    let file = imij::ImiEncoderConfig::default()
        .encode_samples(imij::ImageRef::new(&px, 1, &info), &Metadata::default())
        .unwrap();
    let tall = common::with_dimensions(&file, 1, 16_000_000);
    assert!(decode(&tall).is_err());
    assert!(RegionReader::open(SliceReader::new(&tall)).is_err());
}

/// A lossless unit's decoding state counts against the reader's `max_bytes`
/// before its tile records are fetched.
#[test]
fn region_working_memory_is_charged_to_the_limits() {
    let info = ImageInfo::new(4096, 64, Channels::Gray, SampleType::U8);
    let px = pixels(&info, 113);
    let file = lossless_cfg(16, None)
        .encode_samples(imij::ImageRef::new(&px, 4096, &info), &Metadata::default())
        .unwrap();
    let r = Rect::new(100, 20, 1, 1);
    let mut got = [0u8];
    let tight = {
        let mut limits = imij::Limits::DEFAULT;
        limits.max_bytes = 4096;
        limits
    };
    if let Ok(mut rd) = RegionReader::open_with_limits(SliceReader::new(&file), &tight) {
        rd.reset_read_stats();
        assert_eq!(
            rd.decode_region(r, &mut got, 1).err(),
            Some(Error::TooLarge)
        );
        assert_eq!(rd.read_stats().reads, 0);
    }
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    rd.decode_region(r, &mut got, 1).unwrap();
    assert_eq!(got[0], px[20 * 4096 + 100]);
    // A small file whose header claims 2^27 columns: refused before allocating.
    let small = ImageInfo::new(4096, 2, Channels::Gray, SampleType::U8);
    let file = imij::ImiEncoderConfig::default()
        .encode_samples(
            imij::ImageRef::new(&pixels(&small, 114), 4096, &small),
            &Metadata::default(),
        )
        .unwrap();
    let wide = common::with_dimensions(&file, 1 << 27, 2);
    assert_eq!(decode(&wide).err(), Some(Into::into(Error::TooLarge)));
    let mut out = [0u8];
    assert!(matches!(
        decode_region(&wide, Rect::new(5, 0, 1, 1), &mut out, 1).map_err(|err| err.decompose().0),
        Err(Error::TooLarge | Error::Corrupt(_))
    ));
}

/// Lossy region working memory counts against `max_bytes` before any tile is
/// decoded, so a 1x1 region under tight limits or a forged huge width fails
/// with `TooLarge`.
#[test]
fn lossy_region_working_memory_is_charged_to_the_limits() {
    let info = ImageInfo::new(256, 64, Channels::Rgba, SampleType::U8);
    let px = pixels(&info, 116);
    let file = imij::ImiEncoderConfig::lossy(80.0)
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let r = Rect::new(100, 20, 1, 1);
    let mut got = [0u8; 4];
    let tight = {
        let mut limits = imij::Limits::DEFAULT;
        limits.max_bytes = 64 * 1024;
        limits
    };
    if let Ok(mut rd) = RegionReader::open_with_limits(SliceReader::new(&file), &tight) {
        rd.reset_read_stats();
        assert_eq!(
            rd.decode_region(r, &mut got, 4).err(),
            Some(Error::TooLarge)
        );
    }
    let full = decode(&file).unwrap().1;
    let mut rd = RegionReader::open(SliceReader::new(&file)).unwrap();
    rd.decode_region(r, &mut got, 4).unwrap();
    assert_eq!(&got[..], &full[(20 * 256 + 100) * 4..][..4]);
    // Header claims 2^22 columns.
    let wide = common::with_dimensions(&file, 1 << 22, 64);
    assert!(matches!(
        decode_region(&wide, Rect::new(5, 0, 1, 1), &mut got, 4).map_err(|err| err.decompose().0),
        Err(Error::TooLarge | Error::Corrupt(_))
    ));
}

/// A region's fetched tile bytes count against `max_bytes` before the fetch.
#[test]
fn region_records_are_charged_to_the_limits() {
    let info = ImageInfo::new(1024, 128, Channels::Gray, SampleType::U8);
    // Noise (>128 KiB): the second tile sits past the 64 KiB open prefetch window.
    let mut x = 0x9e37_79b9u32;
    let px: Vec<u8> = (0..1024 * 128)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect();
    let file = lossless_cfg(64, None)
        .encode_samples(imij::ImageRef::new(&px, 1024, &info), &Metadata::default())
        .unwrap();
    let r = Rect::new(100, 100, 1, 1);
    let mut got = [0u8];
    let open = |max_bytes| {
        let mut limits = imij::Limits::DEFAULT;
        limits.max_bytes = max_bytes;
        limits.verify_checksum = false;
        RegionReader::open_with_limits(SliceReader::new(&file), &limits)
    };
    let mut rd = open(u64::MAX).unwrap();
    rd.reset_read_stats();
    rd.decode_region(r, &mut got, 1).unwrap();
    let records = rd.read_stats().bytes;
    assert_eq!(got[0], px[100 * 1024 + 100]);
    assert!(records > 32 * 1024, "records {records}");
    // Under a limit strictly smaller than the tile bytes, fetching is refused.
    if let Ok(mut rd) = open(records / 2) {
        rd.reset_read_stats();
        assert_eq!(
            rd.decode_region(r, &mut got, 1).err(),
            Some(Error::TooLarge)
        );
        assert_eq!(rd.read_stats().reads, 0);
    }
}

const MISMATCH: Error = Error::Corrupt("file checksum mismatch");

/// `rect` of `file` through a region reader opened with `limits`.
fn region_with(file: &[u8], rect: Rect, limits: &imij::Limits) -> Result<Vec<u8>, Error> {
    let mut rd = RegionReader::open_with_limits(SliceReader::new(file), limits)?;
    let bpp = rd.info().row_bytes() / rd.info().width() as usize;
    let stride = rect.width() as usize * bpp;
    let mut out = vec![0u8; stride * rect.height() as usize];
    rd.decode_region(rect, &mut out, stride)?;
    Ok(out)
}

/// A source whose `n`-th batch fails with `Error::Read`.
struct FailingBatch<'a> {
    bytes: &'a [u8],
    batch: usize,
    fail: usize,
}

impl ReadAt for FailingBatch<'_> {
    fn len(&mut self) -> Result<u64, Error> {
        Ok(self.bytes.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        self.batch += 1;
        if self.batch == self.fail {
            return Err(Error::Read);
        }
        let a = offset as usize;
        out.copy_from_slice(&self.bytes[a..a + out.len()]);
        Ok(())
    }
    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        self.batch += 1;
        if self.batch == self.fail {
            return Err(Error::Read);
        }
        for (offset, out) in reqs.iter_mut() {
            let a = *offset as usize;
            out.copy_from_slice(&self.bytes[a..a + out.len()]);
        }
        Ok(())
    }
}

/// The pieces under what opening read (header, chunk headers, DATA setup and
/// directory) are checked with the first region that succeeds: a first region
/// whose batch fails leaves them to the next.
#[test]
fn opening_bytes_are_checked_after_a_failed_batch() {
    let info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 3);
    let plain = lossless_cfg(16, None)
        .with_checksum(true)
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    // 1 KiB pieces on a >64 KiB file so the last stripe sits past the 64 KiB
    // open prefetch window and requires a region fetch batch.
    let base = common::checksum::strip(&plain);
    let file = common::checksum::with_table(&base, 10, 8, common::checksum::Place::BeforeData);
    assert!(file.len() > 65536, "{}", file.len());
    let d = common::data_payload(&file);
    let setup_len = {
        let mut at = 0;
        let len = common::read_varint(&file[d.clone()], &mut at) as usize;
        at + len
    };
    let last = Rect::new(0, 240, 512, 16);
    let mut checked = 0;
    for at in d.start..d.start + setup_len {
        let mut bad = file.clone();
        bad[at] ^= 0x04;
        // Count how many batches opening performs on this file.
        let Ok(probe_rd) = RegionReader::open(SliceReader::new(&bad)) else {
            continue;
        };
        let open_batches = probe_rd.read_stats().batches as usize;
        let src = FailingBatch {
            bytes: &bad,
            batch: 0,
            fail: open_batches + 1,
        };
        let Ok(mut rd) = RegionReader::open(src) else {
            continue;
        };
        let mut out = vec![0u8; 512 * 16 * 3];
        assert_eq!(rd.decode_region(last, &mut out, 1536), Err(Error::Read));
        assert_eq!(
            rd.decode_region(last, &mut out, 1536),
            Err(MISMATCH),
            "setup byte at {at}"
        );
        checked += 1;
        if checked >= 8 {
            break;
        }
    }
    assert!(checked > 0);
}

/// The region reader verifies a file checksum (SPEC 1.4) like every other
/// decoder: every piece under a byte it uses is checked before it decodes,
/// and `Limits::verify_checksum` turns that off.
#[test]
fn regions_verify_the_file_checksum() {
    let info = ImageInfo::new(300, 200, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 3);
    let file = lossless_cfg(16, None)
        .with_checksum(true)
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let on = imij::Limits::DEFAULT;
    let off = imij::Limits::DEFAULT.with_checksum_verification(false);
    let whole = Rect::new(0, 0, 300, 200);
    let part = Rect::new(100, 60, 50, 40);
    assert_eq!(region_with(&file, whole, &on).unwrap(), px);
    let mut flips = 0;
    for at in common::data_payload(&file).step_by(37) {
        let mut bad = file.clone();
        bad[at] ^= 0x10;
        assert_eq!(
            decode(&bad).err(),
            Some(Into::into(MISMATCH)),
            "flip at {at}"
        );
        let got = region_with(&bad, whole, &on);
        assert!(
            got.is_err(),
            "flip at {at}: whole region {:?}",
            got.map(|_| ())
        );
        if let Ok(got) = region_with(&bad, part, &on) {
            assert_eq!(got, crop(&px, &info, part), "flip at {at}: part");
        }
        let full = imij::decode_with_limits(&bad, &off).map(|d| d.1);
        match (full, region_with(&bad, whole, &off)) {
            (Ok(f), Ok(r)) => assert_eq!(f, r, "flip at {at}, unverified"),
            (Err(_), Err(_)) => {}
            (f, r) => panic!(
                "flip at {at}, unverified: decode {:?}, region {:?}",
                f.map(|_| ()),
                r.map(|_| ())
            ),
        }
        flips += 1;
    }
    assert!(flips > 1000, "{flips}");
}

/// Verification follows the `cSUM` table before or after `DATA`; a header
/// record without a table is corrupt when verifying and ignored when not.
#[test]
fn region_checksums_cost_no_batch_and_follow_the_table() {
    let info = ImageInfo::new(640, 512, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 120);
    let rb = info.row_bytes();
    let cfg = lossless_cfg(16, Some(128));
    let file = cfg
        .with_checksum(true)
        .encode_samples(imij::ImageRef::new(&px, rb, &info), &metadata())
        .unwrap();
    let r = Rect::new(300, 400, 32, 16);
    let want = crop(&px, &info, r);
    let stats = |f: &[u8], limits: &imij::Limits| {
        let mut rd = RegionReader::open_with_limits(SliceReader::new(f), limits).unwrap();
        let open = rd.read_stats();
        rd.reset_read_stats();
        let mut out = vec![0u8; want.len()];
        rd.decode_region(r, &mut out, 96).unwrap();
        assert_eq!(out, want);
        (open, rd.read_stats())
    };
    let off = imij::Limits::DEFAULT.with_checksum_verification(false);
    let (_open_on, region_on) = stats(&file, &imij::Limits::DEFAULT);
    let (_open_off, region_off) = stats(&file, &off);
    assert!(
        region_on.bytes >= 65536 && region_off.bytes < 65536,
        "{region_on:?} {region_off:?}"
    );
    // The table moved to the end of the file: the covered bytes do not
    // change, and the table is found after DATA.
    let (_, csum_at, csum_end) = chunks(&file).into_iter().find(|c| &c.0 == b"cSUM").unwrap();
    let mut moved = file[..csum_at].to_vec();
    moved.extend_from_slice(&file[csum_end..]);
    moved.extend_from_slice(&file[csum_at..csum_end]);
    assert_eq!(decode(&moved).unwrap().1, px);
    let _ = stats(&moved, &imij::Limits::DEFAULT);
    let mut bad = moved.clone();
    bad[common::data_payload(&moved).end - 100] ^= 1;
    assert_eq!(decode(&bad).err(), Some(Into::into(MISMATCH)));
    assert_eq!(
        region_with(&bad, Rect::new(0, 0, 640, 512), &imij::Limits::DEFAULT).err(),
        Some(MISMATCH)
    );
    // The header record without its table.
    let mut missing = file[..csum_at].to_vec();
    missing.extend_from_slice(&file[csum_end..]);
    let missing_err = Some(Error::Corrupt("missing file checksum"));
    assert_eq!(decode(&missing).err(), missing_err.clone().map(Into::into));
    assert_eq!(
        region_with(&missing, r, &imij::Limits::DEFAULT).err(),
        missing_err
    );
    assert_eq!(region_with(&missing, r, &off).unwrap(), want);
}

/// A plane set built on a checksummed V4 primary rebuilds the `cSUM` chunk to
/// cover the whole set and decodes cleanly through `decode` and `RegionReader`.
#[test]
fn checksummed_plane_sets_keep_the_locator_in_step() {
    use imij::planes::{AttachmentDescriptor, PlaneSetBuilder};
    let info = ImageInfo::new(64, 48, Channels::Gray, SampleType::U8);
    let px = pixels(&info, 21);
    let primary = lossless_cfg(16, None)
        .with_checksum(true)
        .encode_samples(imij::ImageRef::new(&px, 64, &info), &Metadata::default())
        .unwrap();
    let mut b = PlaneSetBuilder::new(&primary).unwrap();
    let blob: Vec<u8> = (0..300_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    b.add_attachment(
        AttachmentDescriptor::new("blob", "application/octet-stream"),
        &blob,
    )
    .unwrap();
    let set = b.finish().unwrap();
    assert_eq!(decode(&set).unwrap().1, px);
    let mut rd = RegionReader::open(SliceReader::new(&set)).unwrap();
    assert!(rd.has_file_checksum());
    let mut out = vec![0u8; 64 * 48];
    rd.decode_region(Rect::new(0, 0, 64, 48), &mut out, 64)
        .unwrap();
    assert_eq!(out, px);
}

/// With a file checksum the first plan carries the checksum table and the
/// pieces under what opening read; the region then verifies cleanly.
#[test]
fn planned_ranges_cover_checksummed_regions() {
    let info = ImageInfo::new(300, 200, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 92);
    let rb = info.row_bytes();
    let lossless = lossless_cfg(16, Some(64))
        .with_checksum(true)
        .encode_samples(imij::ImageRef::new(&px, rb, &info), &Metadata::default())
        .unwrap();
    let lossy = imij::ImiEncoderConfig::lossy(80.0)
        .with_checksum(true)
        .encode_samples(imij::ImageRef::new(&px, rb, &info), &Metadata::default())
        .unwrap();
    for file in [&lossless, &lossy] {
        let (_, full) = decode(file).unwrap();
        assert!(
            RegionReader::open(SliceReader::new(file))
                .unwrap()
                .has_file_checksum()
        );
        for r in [Rect::new(40, 30, 120, 90), Rect::new(0, 0, 300, 200)] {
            let want = crop(&full, &info, r);
            check_planned(file, r, &want, r.width() as usize * 3);
        }
    }
}

/// A source that records the length of every range requested of it.
struct Recording<'a> {
    bytes: &'a [u8],
    lens: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
}

impl ReadAt for Recording<'_> {
    fn len(&mut self) -> Result<u64, Error> {
        Ok(self.bytes.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        self.lens.borrow_mut().push(out.len());
        let a = offset as usize;
        out.copy_from_slice(&self.bytes[a..a + out.len()]);
        Ok(())
    }
    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        for (offset, out) in reqs.iter_mut() {
            self.read_exact_at(*offset, out)?;
        }
        Ok(())
    }
}

/// A region's byte budget (`Limits::max_bytes`) covers its whole fetch
/// plan, checksum pieces and table included. Under every budget no request of
/// a region is larger than the budget, and verification stays on.
#[test]
fn checksum_pieces_stay_inside_the_region_budget() {
    let info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
    let px = pixels(&info, 31);
    let cfg = lossless_cfg(16, Some(64)).with_checksum(true);
    let file = cfg
        .encode_samples(
            imij::ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    let full = decode(&file).unwrap().1;
    let base = common::checksum::strip(&file);
    let place = common::checksum::Place::BeforeData;
    for k in [10u8, 16, 30] {
        let f = common::checksum::with_table(&base, k, 8, place);
        assert!(f.len() > 100_000, "{}", f.len());
        let mut smallest_ok = None;
        for rect in [Rect::new(100, 100, 1, 1), Rect::new(64, 32, 64, 16)] {
            let mut ok = 0;
            for budget in [
                4u64 << 10,
                16 << 10,
                64 << 10,
                256 << 10,
                512 << 10,
                1 << 20,
            ] {
                let lens = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
                let src = Recording {
                    bytes: &f,
                    lens: lens.clone(),
                };
                let limits = {
                    let mut l = Limits::DEFAULT;
                    l.max_bytes = budget;
                    l
                };
                let Ok(mut rd) = RegionReader::open_with_limits(src, &limits) else {
                    continue;
                };
                lens.borrow_mut().clear();
                let mut out = vec![0u8; rect.width() as usize * rect.height() as usize * 3];
                let r = rd.decode_region(rect, &mut out, rect.width() as usize * 3);
                let largest = lens.borrow().iter().copied().max().unwrap_or(0);
                assert!(
                    largest as u64 <= budget,
                    "k {k}, budget {budget}: a request of {largest} bytes"
                );
                match r {
                    Ok(()) => {
                        assert_eq!(out, crop(&full, &info, rect), "k {k}, budget {budget}");
                        if rect == Rect::new(100, 100, 1, 1) {
                            smallest_ok.get_or_insert(budget);
                        }
                        ok += 1;
                    }
                    Err(Error::TooLarge) => {}
                    Err(e) => panic!("k {k}, budget {budget}: {e:?}"),
                }
            }
            assert!(ok >= 2, "k {k} {rect:?}: {ok} budgets decoded");
        }
        // A damaged byte near the end of the file, far from the region,
        // under the smallest budget that decodes.
        let mut bad = f.clone();
        let at = bad.len() - 100;
        bad[at] ^= 1;
        let limits = {
            let mut l = Limits::DEFAULT;
            l.max_bytes = smallest_ok.expect("a budget decoded");
            l
        };
        let mut rd = RegionReader::open_with_limits(SliceReader::new(&bad), &limits).unwrap();
        let mut out = vec![0u8; 3];
        let r = rd.decode_region(Rect::new(100, 100, 1, 1), &mut out, 3);
        if k == 30 {
            assert_eq!(r, Err(Error::Corrupt("file checksum mismatch")), "k {k}");
        }
    }
}
