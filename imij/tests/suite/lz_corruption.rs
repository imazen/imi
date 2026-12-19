//! Deterministic corruption suite for V4 fast-LZ (`Feature::FastLz`) files.
//!
//! A matrix of small encoded files (every fast-LZ preset, every format the
//! tier accepts, odd widths and heights, plus a large-group case) is
//! truncated at every byte, bit-flipped (every bit for small files, a seeded
//! sample for larger ones), padded with trailing garbage, has its groups
//! swapped and its framed lengths overwritten with extreme values.
//!
//! Contracts (zero tolerance):
//! - no panic, on every public route (serial, 1 and 4 caller threads,
//!   session, stream rows);
//! - every route agrees on success and pixels;
//! - checksummed files: each mutation is `Err` or decodes to exactly the
//!   original pixels (a semantically neutral edit). Which one happened is
//!   counted and the neutral cases are reported.
//! - unchecksummed files: an `Ok` decode has the declared geometry.
//!
//! Default run stays well under a minute in debug. `IMIJ_LZ_SWEEP=full`
//! (or the ignored `fast_lz_corruption_full_sweep`) widens the matrix and
//! flips every bit of every file.

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::{
    Channels, Error, FastLzBackend, FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Limits,
    Metadata, SampleType, StreamDecoder, decode_into_threads_with_limits, decode_with_limits,
};

const PRESETS: [(FastLzPreset, FastLzBackend); 8] = [
    (FastLzPreset::UltraFast, FastLzBackend::Misa77),
    (FastLzPreset::Light, FastLzBackend::Misa77),
    (FastLzPreset::Heavy, FastLzBackend::Misa77),
    (FastLzPreset::CompactFast, FastLzBackend::Misa77),
    (FastLzPreset::Compact, FastLzBackend::Auto),
    (FastLzPreset::UltraFast, FastLzBackend::Minlz),
    (FastLzPreset::Heavy, FastLzBackend::Minlz),
    (FastLzPreset::CompactFast, FastLzBackend::Minlz),
];

const FORMATS: [(Channels, SampleType); 7] = [
    (Channels::Gray, SampleType::U8),
    (Channels::Rgb, SampleType::U8),
    (Channels::Rgba, SampleType::U8),
    (Channels::Gray, SampleType::U16),
    (Channels::Rgb, SampleType::U16),
    (Channels::Rgba, SampleType::U16),
    (Channels::Rgb, SampleType::F16),
];

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Image-like samples: a smooth field with noise and flat runs, so every
/// LZ mode emits both matches and literals.
fn pixels(info: &ImageInfo, seed: u64) -> Vec<u8> {
    let (w, h) = (info.width() as usize, info.height() as usize);
    let nch = info.channels().count();
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(info.checked_buffer_len().unwrap());
    for y in 0..h {
        for x in 0..w {
            let flat = (x / 8 + y / 4).is_multiple_of(3);
            for c in 0..nch {
                let base = (x * 3 + y * 5 + c * 40) as u32;
                let noise = if flat { 0 } else { (rng.next() & 7) as u32 };
                let v = base.wrapping_add(noise);
                match info.sample() {
                    SampleType::U8 => out.push(v as u8),
                    SampleType::U16 => out.extend_from_slice(&((v * 97) as u16).to_le_bytes()),
                    // Finite positive halves in [0.5, 2).
                    SampleType::F16 => {
                        out.extend_from_slice(&(0x3800u16 + (v as u16 & 0x07ff)).to_le_bytes())
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    out
}

struct Case {
    label: String,
    info: ImageInfo,
    px: Vec<u8>,
    file: Vec<u8>,
    checksum: bool,
}

fn encode(
    info: &ImageInfo,
    px: &[u8],
    preset: (FastLzPreset, FastLzBackend),
    stripe: u32,
    checksum: bool,
) -> Vec<u8> {
    let file = ImiEncoderConfig::lossless()
        .with_checksum(checksum)
        .tune_lossless(|t| {
            t.set_fast_lz(Some(preset.0));
            t.set_fast_lz_backend(preset.1);
            t.set_stripe_rows(Some(stripe));
        })
        .encode_samples(ImageRef::packed(px, info), &Metadata::default())
        .unwrap();
    assert!(
        imij::header(&file)
            .unwrap()
            .features
            .contains(imij::Feature::FastLz),
        "{info:?} {preset:?}: not a fast-LZ file"
    );
    file
}

/// The default matrix: every preset × format once, rotating through odd
/// geometries (widths 1–67, heights 1–9) and stripe heights so groups split.
fn matrix(full: bool) -> Vec<Case> {
    let widths = [1u32, 2, 3, 7, 16, 31, 33, 64, 67];
    let heights = [1u32, 2, 3, 5, 9];
    let mut cases = Vec::new();
    let mut k = 0usize;
    for (fi, &(ch, st)) in FORMATS.iter().enumerate() {
        for (pi, &preset) in PRESETS.iter().enumerate() {
            let geoms: Vec<(u32, u32)> = if full {
                widths
                    .iter()
                    .flat_map(|&w| heights.iter().map(move |&h| (w, h)))
                    .collect()
            } else {
                vec![(widths[k % widths.len()], heights[(k / 2) % heights.len()])]
            };
            for (w, h) in geoms {
                k += 1;
                let info = ImageInfo::new(w, h, ch, st);
                let px = pixels(&info, (fi * 31 + pi * 7) as u64 + u64::from(w * h));
                let stripe = 1 + (k as u32 % 4);
                for checksum in [true, false] {
                    let file = encode(&info, &px, preset, stripe, checksum);
                    cases.push(Case {
                        label: format!(
                            "{ch:?}/{st:?} {w}x{h} {preset:?} stripe{stripe} cs={checksum}"
                        ),
                        info: info.clone(),
                        px: px.clone(),
                        file,
                        checksum,
                    });
                }
            }
        }
    }
    cases
}

// ---------------------------------------------------------------------------
// Route checks
// ---------------------------------------------------------------------------

fn limits() -> Limits {
    let mut l = Limits::DEFAULT;
    l.max_pixels = 4_000_000;
    l.max_bytes = 64 << 20;
    l
}

fn policy() -> DecodePolicy {
    DecodePolicy::default()
        .with_output_limits(limits())
        .with_max_input_bytes(16 << 20)
        .with_max_working_bytes(256 << 20)
}

/// Decodes `file` on every route; all must agree. Returns the serial result.
fn routes(file: &[u8]) -> Result<(ImageInfo, Vec<u8>), Error> {
    let serial = decode_with_limits(file, &limits());
    let Ok((info, px)) = &serial else {
        // Refusals must refuse on the caller-buffer and session routes too
        // whenever the header is readable.
        if let Ok(h) = imij::header(file)
            && let Some(len) = h.info.checked_buffer_len()
            && len <= 4 << 20
        {
            let rb = h.info.row_bytes();
            let mut out = vec![0u8; len];
            for t in [1, 4] {
                assert!(
                    decode_into_threads_with_limits(file, &mut out, rb, t, &limits()).is_err(),
                    "{t}-thread route accepted a file the serial route refuses"
                );
            }
            let mut s = DecodeSession::new(policy());
            assert!(s.decode(file).is_err(), "session accepted a refused file");
        }
        return serial.map_err(|err| err.decompose().0);
    };
    let rb = info.row_bytes();
    let h = info.height() as usize;
    for t in [1usize, 4] {
        let stride = rb + 5;
        let mut out = vec![0x77u8; stride * h];
        decode_into_threads_with_limits(file, &mut out, stride, t, &limits())
            .unwrap_or_else(|e| panic!("{t}-thread route refused a file serial accepts: {e:?}"));
        for y in 0..h {
            assert_eq!(
                &out[y * stride..y * stride + rb],
                &px[y * rb..(y + 1) * rb],
                "{t}t row {y}"
            );
            assert!(
                out[y * stride + rb..(y + 1) * stride]
                    .iter()
                    .all(|&b| b == 0x77),
                "{t}t padding"
            );
        }
    }
    let mut s = DecodeSession::new(policy());
    let (_, spx) = s
        .decode(file)
        .expect("session refused a file serial accepts");
    assert_eq!(&spx, px, "session pixels differ");
    let mut stream = StreamDecoder::with_limits(file, &limits()).expect("stream open");
    let mut row = vec![0u8; rb];
    let mut y = 0usize;
    while stream.next_row(&mut row).expect("stream row") {
        assert_eq!(row, px[y * rb..(y + 1) * rb], "stream row {y}");
        y += 1;
    }
    assert_eq!(y, h, "stream ended early");
    serial.map_err(|err| err.decompose().0)
}

#[derive(Default, Debug)]
struct Tally {
    err: usize,
    neutral: usize,
    changed: usize,
}

/// Applies the corruption contract to one mutated file.
fn judge(case: &Case, what: &str, mutated: &[u8], tally: &mut Tally) {
    match routes(mutated) {
        Err(_) => tally.err += 1,
        Ok((info, px)) => {
            if info == case.info && px == case.px {
                tally.neutral += 1;
            } else {
                assert!(
                    !case.checksum,
                    "{}: {what} decoded to different pixels despite the file checksum",
                    case.label
                );
                assert_eq!(px.len(), info.checked_buffer_len().unwrap(), "{what}");
                tally.changed += 1;
            }
        }
    }
}

fn full() -> bool {
    std::env::var("IMIJ_LZ_SWEEP").is_ok_and(|v| v == "full")
}

// ---------------------------------------------------------------------------
// V4 DATA surgery (same walker as `fuzz_regression.rs`)
// ---------------------------------------------------------------------------

fn read_varint(b: &[u8], p: &mut usize) -> Option<u64> {
    let mut out = 0u64;
    let mut shift = 0;
    loop {
        let c = *b.get(*p)?;
        *p += 1;
        out |= u64::from(c & 0x7f) << shift;
        if c & 0x80 == 0 {
            return Some(out);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// `(chunk_start, payload_start, payload_end)` of the `DATA` chunk.
fn data_chunk(file: &[u8]) -> (usize, usize, usize) {
    let mut i = 10;
    while i + 5 <= file.len() {
        if &file[i..i + 4] == b"DATA" {
            let mut p = i + 4;
            if let Some(n) = read_varint(file, &mut p)
                && n > 0
                && p + (n - 1) as usize <= file.len()
            {
                return (i, p, p + (n - 1) as usize);
            }
        }
        i += 1;
    }
    panic!("no DATA chunk");
}

/// An object in the V4 DATA payload: kind, and its framed body range.
#[derive(Clone, Debug)]
struct Obj {
    kind: u64,
    /// Offset of the kind varint within the payload.
    at: usize,
    body: std::ops::Range<usize>,
}

/// Objects after the setup and directory prefix of a V4 DATA payload.
fn objects(payload: &[u8]) -> Vec<Obj> {
    let mut p = 0usize;
    let setup = read_varint(payload, &mut p).unwrap() as usize;
    p += setup;
    match read_varint(payload, &mut p).unwrap() {
        0 | 1 => {}
        2 => {
            let n = read_varint(payload, &mut p).unwrap() as usize;
            p += n;
        }
        t => panic!("directory prefix {t}"),
    }
    let mut out = Vec::new();
    while p < payload.len() {
        let at = p;
        let kind = read_varint(payload, &mut p).unwrap();
        let len = read_varint(payload, &mut p).unwrap() as usize;
        out.push(Obj {
            kind,
            at,
            body: p..p + len,
        });
        p += len;
    }
    out
}

/// `file` with its DATA payload replaced (chunks after DATA dropped).
fn with_payload(file: &[u8], payload: &[u8]) -> Vec<u8> {
    let (start, _, end) = data_chunk(file);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(payload);
    out.extend_from_slice(&file[end..]);
    out
}

const UNIT_STRIPE: u64 = 59;
const TILE_BEGIN: u64 = 65;
const TILE_END: u64 = 67;
const TRAILER: usize = 16;

/// `(setup, objects as (kind, body))` of a V4 DATA payload.
fn split(payload: &[u8]) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
    let mut p = 0usize;
    let n = read_varint(payload, &mut p).unwrap() as usize;
    let setup = payload[p..p + n].to_vec();
    let objs = objects(payload)
        .into_iter()
        .map(|o| (o.kind, payload[o.body].to_vec()))
        .collect();
    (setup, objs)
}

/// Reassembles a V4 DATA payload with no directory and recomputed
/// `TILE_END` extents and child counts.
fn assemble(setup: &[u8], objs: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_varint(&mut out, setup.len() as u64);
    out.extend_from_slice(setup);
    push_varint(&mut out, 0);
    let base = out.len();
    let (mut tile_start, mut children) = (0usize, 0u64);
    for (kind, body) in objs {
        let off = out.len() - base;
        let body = if *kind == TILE_END {
            let mut q = 0usize;
            let id = read_varint(body, &mut q).unwrap();
            let mut b = Vec::new();
            push_varint(&mut b, id);
            push_varint(&mut b, (off - tile_start) as u64);
            push_varint(&mut b, children);
            b
        } else {
            if *kind == TILE_BEGIN {
                tile_start = off;
                children = 0;
            } else {
                children += 1;
            }
            body.clone()
        };
        push_varint(&mut out, *kind);
        push_varint(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    out
}

/// `file` with `payload` as its DATA and every later chunk (index, checksum) dropped.
fn with_bare_payload(file: &[u8], payload: &[u8]) -> Vec<u8> {
    let (start, _, _) = data_chunk(file);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(payload);
    out
}

/// The setup varint position of the object-integrity mode.
fn integrity_pos(setup: &[u8]) -> usize {
    let mut p = 0usize;
    for _ in 0..3 {
        read_varint(setup, &mut p).unwrap();
    }
    p
}

/// A bare copy of an unchecksummed file: object integrity None (trailers
/// stripped) and no index, so mutated group bytes reach the LZ decoders
/// instead of failing their digest.
struct Bare {
    file: Vec<u8>,
    setup: Vec<u8>,
    objs: Vec<(u64, Vec<u8>)>,
}

impl Bare {
    fn new(file: &[u8]) -> Self {
        let (_, ps, pe) = data_chunk(file);
        let (mut setup, mut objs) = split(&file[ps..pe]);
        let at = integrity_pos(&setup);
        assert_eq!(setup[at], 1, "expected per-object integrity");
        setup[at] = 0;
        for (_, b) in &mut objs {
            b.truncate(b.len() - TRAILER);
        }
        let file = with_bare_payload(file, &assemble(&setup, &objs));
        Self { file, setup, objs }
    }

    /// The file with object `i`'s body replaced.
    fn with_body(&self, i: usize, body: &[u8]) -> Vec<u8> {
        let mut objs = self.objs.clone();
        objs[i].1 = body.to_vec();
        with_bare_payload(&self.file, &assemble(&self.setup, &objs))
    }

    /// Indices of stripe units and the offset of their group bytes (after the group id).
    fn units(&self) -> Vec<(usize, usize)> {
        self.objs
            .iter()
            .enumerate()
            .filter(|(_, (k, _))| *k == UNIT_STRIPE)
            .map(|(i, (_, b))| {
                let mut q = 0;
                read_varint(b, &mut q).unwrap();
                (i, q)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn fast_lz_matrix_files_decode_exactly_on_every_route() {
    for case in matrix(false) {
        let (info, px) = routes(&case.file).unwrap_or_else(|e| panic!("{}: {e:?}", case.label));
        assert_eq!(info, case.info, "{}", case.label);
        assert_eq!(px, case.px, "{}", case.label);
        let (_, ps, pe) = data_chunk(&case.file);
        let units = objects(&case.file[ps..pe])
            .iter()
            .filter(|o| o.kind == UNIT_STRIPE)
            .count();
        assert!(units >= 1, "{}: no stripe objects", case.label);
    }
}

fn sweep(cases: &[Case], flip_all: bool) -> Tally {
    let mut tally = Tally::default();
    for case in cases {
        let f = &case.file;
        // Truncation at every byte offset.
        for cut in 0..f.len() {
            judge(case, &format!("truncate {cut}"), &f[..cut], &mut tally);
        }
        // Bit flips: every bit of small files (or with `flip_all`), else a
        // seeded sample that always includes the DATA payload's last bytes.
        let bits = f.len() * 8;
        let picks: Vec<usize> = if flip_all || bits <= 8 * 600 {
            (0..bits).collect()
        } else {
            let mut rng = Rng(0x5eed ^ bits as u64);
            let (_, _, pe) = data_chunk(f);
            (0..4096)
                .map(|_| rng.next() as usize % bits)
                .chain((pe.saturating_sub(16) * 8..pe * 8).filter(|&b| b < bits))
                .collect()
        };
        let mut m = f.clone();
        for bit in picks {
            m[bit / 8] ^= 1 << (bit % 8);
            judge(case, &format!("flip bit {bit}"), &m, &mut tally);
            m[bit / 8] ^= 1 << (bit % 8);
        }
        // Trailing garbage after the file and inside DATA.
        for tail in [&[0u8][..], &[0xff; 7], b"DATA\x01", &[0x80; 12]] {
            let mut m = f.clone();
            m.extend_from_slice(tail);
            judge(case, "trailing garbage", &m, &mut tally);
            let (_, ps, pe) = data_chunk(f);
            let mut p = f[ps..pe].to_vec();
            p.extend_from_slice(tail);
            judge(
                case,
                "garbage inside DATA",
                &with_payload(f, &p),
                &mut tally,
            );
        }
    }
    tally
}

#[test]
fn fast_lz_truncation_bitflip_and_trailing_garbage_fail_closed() {
    let cases = matrix(false);
    let tally = sweep(&cases, full());
    eprintln!(
        "fast-LZ corruption sweep over {} files: {tally:?}",
        cases.len()
    );
    assert!(tally.err > 0);
}

#[test]
#[ignore = "full matrix (minutes in release); run with --ignored"]
fn fast_lz_corruption_full_sweep() {
    let cases = matrix(true);
    let tally = sweep(&cases, true);
    eprintln!(
        "full fast-LZ corruption sweep over {} files: {tally:?}",
        cases.len()
    );
}

#[test]
fn fast_lz_group_swaps_and_extreme_lengths_fail_closed() {
    let mut tally = Tally::default();
    for case in matrix(false) {
        let f = &case.file;
        let (_, ps, pe) = data_chunk(f);
        let payload = &f[ps..pe];
        let objs = objects(payload);
        let units: Vec<&Obj> = objs.iter().filter(|o| o.kind == UNIT_STRIPE).collect();

        // Swap the bodies of two stripe objects (and of the first with
        // itself shifted by one byte when there is only one).
        if units.len() >= 2 {
            for (a, b) in [(0, units.len() - 1), (0, 1)] {
                let (x, y) = (units[a], units[b]);
                let mut out = payload[..x.at].to_vec();
                for o in &objs {
                    if o.at < x.at {
                        continue;
                    }
                    let src = if o.at == x.at {
                        y
                    } else if o.at == y.at {
                        x
                    } else {
                        o
                    };
                    push_varint(&mut out, o.kind);
                    push_varint(&mut out, src.body.len() as u64);
                    out.extend_from_slice(&payload[src.body.clone()]);
                }
                judge(
                    &case,
                    &format!("swap units {a}/{b}"),
                    &with_payload(f, &out),
                    &mut tally,
                );
            }
        }

        // Overwrite every object's framed length with extreme values.
        for o in &objs {
            let mut p = o.at;
            read_varint(payload, &mut p).unwrap();
            let len_at = p;
            read_varint(payload, &mut p).unwrap();
            let len_end = p;
            for v in [
                0u64,
                1,
                o.body.len() as u64 + 1,
                o.body.len().saturating_sub(1) as u64,
                u32::MAX as u64,
                u64::MAX >> 1,
                u64::MAX,
            ] {
                let mut out = payload[..len_at].to_vec();
                push_varint(&mut out, v);
                out.extend_from_slice(&payload[len_end..]);
                judge(
                    &case,
                    &format!("object kind {} length {v}", o.kind),
                    &with_payload(f, &out),
                    &mut tally,
                );
            }
        }

        // The DATA chunk's own length varint.
        let (start, _, _) = data_chunk(f);
        for v in [0u64, 1, (pe - ps) as u64, (pe - ps + 2) as u64, u64::MAX] {
            let mut out = f[..start + 4].to_vec();
            push_varint(&mut out, v);
            out.extend_from_slice(&f[ps..]);
            judge(&case, &format!("DATA length {v}"), &out, &mut tally);
        }
    }
    eprintln!("fast-LZ structural mutations: {tally:?}");
    assert!(tally.err > 0);
}

/// Per-group sweeps on integrity-free copies: every truncation of each
/// group's bytes, every bit flip of each group's bytes (sampled for large
/// groups), every selector and first payload byte. Mutations reach misa77
/// directly; changed pixels are legal (no digest), panics and route
/// disagreements are not.
fn group_sweep(cases: &[Case], flip_all: bool) -> Tally {
    let mut tally = Tally::default();
    for case in cases.iter().filter(|c| !c.checksum) {
        let bare = Bare::new(&case.file);
        let (info, px) =
            routes(&bare.file).unwrap_or_else(|e| panic!("{}: bare copy: {e:?}", case.label));
        assert_eq!(
            (info, px),
            (case.info.clone(), case.px.clone()),
            "{}: bare copy",
            case.label
        );
        let bare_case = Case {
            label: format!("{} bare", case.label),
            info: case.info.clone(),
            px: case.px.clone(),
            file: bare.file.clone(),
            checksum: false,
        };
        for (i, g) in bare.units() {
            let body = &bare.objs[i].1;
            for cut in g..body.len() {
                judge(
                    &bare_case,
                    &format!("unit {i} cut {cut}"),
                    &bare.with_body(i, &body[..cut]),
                    &mut tally,
                );
            }
            let bits = (body.len() - g) * 8;
            let picks: Vec<usize> = if flip_all || bits <= 8 * 400 {
                (0..bits).collect()
            } else {
                let mut rng = Rng(0xf11b ^ bits as u64);
                (0..2048).map(|_| rng.next() as usize % bits).collect()
            };
            let mut m = body.clone();
            for bit in picks {
                let at = g + bit / 8;
                m[at] ^= 1 << (bit % 8);
                judge(
                    &bare_case,
                    &format!("unit {i} flip {bit}"),
                    &bare.with_body(i, &m),
                    &mut tally,
                );
                m[at] ^= 1 << (bit % 8);
            }
            for v in 0..=255u8 {
                for slot in [g, g + 1] {
                    let mut m = body.clone();
                    m[slot] = v;
                    judge(
                        &bare_case,
                        &format!("unit {i} byte {slot}={v}"),
                        &bare.with_body(i, &m),
                        &mut tally,
                    );
                }
            }
            for tail in [&[0u8][..], &[0xff; 9]] {
                let mut m = body.clone();
                m.extend_from_slice(tail);
                judge(
                    &bare_case,
                    &format!("unit {i} trailing"),
                    &bare.with_body(i, &m),
                    &mut tally,
                );
            }
        }
    }
    tally
}

#[test]
fn fast_lz_group_bytes_corruption_without_digests() {
    let cases = matrix(false);
    let tally = group_sweep(&cases, full());
    eprintln!("fast-LZ group-byte sweep: {tally:?}");
    assert!(
        tally.err > 0 && tally.changed > 0,
        "sweep did not reach the LZ decoder: {tally:?}"
    );
}

#[test]
#[ignore = "full matrix group sweep; run with --ignored"]
fn fast_lz_group_bytes_full_sweep() {
    let cases = matrix(true);
    let tally = group_sweep(&cases, true);
    eprintln!("full fast-LZ group-byte sweep: {tally:?}");
}

/// MinLZ-codec files: the committed `fuzz/seeds/61-seed-v4-fastlz-minlz-*`
/// images (groups re-encoded as MinLZ classic and SIMD blocks by the upstream
/// encoder; object integrity None, so mutations reach the MinLZ decoder).
/// Every truncation, every group-byte bit flip (sampled for large groups),
/// all 256 selector and first payload bytes: no panic, all routes agree, `Ok` has the
/// declared geometry. A missing seed directory fails (no graceful skip).
#[test]
fn fast_lz_minlz_seed_files_corruption() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fuzz/seeds");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("61-seed-v4-fastlz-minlz-"))
        })
        .collect();
    files.sort();
    assert!(
        files.len() >= 20,
        "too few MinLZ seed files: {}",
        files.len()
    );
    let full = full();
    let mut tally = Tally::default();
    for path in files {
        let file = std::fs::read(&path).unwrap();
        let label = path.file_name().unwrap().to_string_lossy().into_owned();
        let (info, px) = routes(&file).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        let case = Case {
            label: label.clone(),
            info,
            px,
            file: file.clone(),
            checksum: false,
        };
        // Every cut of small files (or full sweep); 192 seeded cuts otherwise.
        let cuts: Vec<usize> = if full || file.len() <= 1536 {
            (0..file.len()).collect()
        } else {
            let mut rng = Rng(0xc07 ^ file.len() as u64);
            (0..192).map(|_| rng.next() as usize % file.len()).collect()
        };
        for cut in cuts {
            judge(&case, &format!("truncate {cut}"), &file[..cut], &mut tally);
        }
        // Group bytes, edited through the bare reassembly (setup already
        // integrity None).
        let (_, ps, pe) = data_chunk(&file);
        let (setup, objs) = split(&file[ps..pe]);
        for (i, (kind, body)) in objs.iter().enumerate() {
            if *kind != UNIT_STRIPE {
                continue;
            }
            let mut q = 0;
            read_varint(body, &mut q).unwrap();
            let rebuild = |b: &[u8]| {
                let mut o = objs.clone();
                o[i].1 = b.to_vec();
                with_bare_payload(&file, &assemble(&setup, &o))
            };
            assert_eq!(body[q] & 7, 3, "{label}: expected MinLZ");
            let bits = (body.len() - q) * 8;
            let picks: Vec<usize> = if full || bits <= 8 * 96 {
                (0..bits).collect()
            } else {
                let mut rng = Rng(0x1717 ^ bits as u64);
                (0..384).map(|_| rng.next() as usize % bits).collect()
            };
            let mut m = body.clone();
            for bit in picks {
                let at = q + bit / 8;
                m[at] ^= 1 << (bit % 8);
                judge(
                    &case,
                    &format!("unit {i} flip {bit}"),
                    &rebuild(&m),
                    &mut tally,
                );
                m[at] ^= 1 << (bit % 8);
            }
            let values: Vec<u8> = if full {
                (0..=255).collect()
            } else {
                vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 0x7f, 0x80, 0xfe, 0xff]
            };
            for &v in &values {
                for slot in [q, q + 1] {
                    let mut m = body.clone();
                    m[slot] = v;
                    judge(
                        &case,
                        &format!("unit {i} byte {slot}={v}"),
                        &rebuild(&m),
                        &mut tally,
                    );
                }
            }
        }
    }
    eprintln!("MinLZ-codec file sweep: {tally:?}");
    assert!(tally.err > 0 && tally.changed > 0, "{tally:?}");
}

// ---------------------------------------------------------------------------
// North-context rANS (feature 37, group tag 4) and mixed fast-LZ / North-context files
// ---------------------------------------------------------------------------

const ALL_FORMATS: [(Channels, SampleType); 9] = [
    (Channels::Gray, SampleType::U8),
    (Channels::Rgb, SampleType::U8),
    (Channels::Rgba, SampleType::U8),
    (Channels::Gray, SampleType::U16),
    (Channels::Rgb, SampleType::U16),
    (Channels::Rgba, SampleType::U16),
    (Channels::Gray, SampleType::F16),
    (Channels::Rgb, SampleType::F16),
    (Channels::Rgba, SampleType::F16),
];

/// North-context files: every format × {North-context only, mixed with a
/// fast-LZ preset, mixed with adaptive color}, odd geometries around the 16
/// lanes (1–67 columns), stripes splitting the image, checksum on and off.
/// Mixed files must carry the North-context feature (the writer may still
/// keep fast-LZ for some groups).
fn nctx_matrix(full: bool) -> Vec<Case> {
    let geoms = [(1u32, 1u32), (15, 3), (17, 5), (33, 2), (67, 9), (16, 7)];
    let mut cases = Vec::new();
    for (fi, &(ch, st)) in ALL_FORMATS.iter().enumerate() {
        for coder in 0..3usize {
            let picks: Vec<(u32, u32)> = if full {
                geoms.to_vec()
            } else {
                vec![geoms[(fi + coder) % geoms.len()]]
            };
            for (w, h) in picks {
                let info = ImageInfo::new(w, h, ch, st);
                let mut px = pixels(&info, (fi * 13 + coder) as u64 + u64::from(w * h));
                if coder == 2 {
                    // Smooth content so adaptive lifting and N/MED/gradient
                    // predictors win somewhere.
                    let mut acc = 0u8;
                    for b in &mut px {
                        acc = acc.wrapping_add(*b & 3);
                        *b = acc;
                    }
                }
                let (preset, backend) = PRESETS[(fi + coder) % PRESETS.len()];
                let stripe = 1 + ((fi + coder) as u32 % 4);
                for checksum in [true, false] {
                    let file = ImiEncoderConfig::lossless()
                        .with_checksum(checksum)
                        .tune_lossless(|t| {
                            t.set_fast_lz((coder != 0).then_some(preset));
                            t.set_fast_lz_backend(backend);
                            t.set_rans_nctx(true);
                            t.set_rans_nctx_adaptive_color(coder == 2);
                            t.set_stripe_rows(Some(stripe));
                        })
                        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
                        .unwrap_or_else(|e| panic!("{ch:?}/{st:?} {w}x{h} coder {coder}: {e:?}"));
                    assert!(
                        imij::header(&file)
                            .unwrap()
                            .features
                            .contains(imij::Feature::AdaptiveModels),
                        "{ch:?}/{st:?} {w}x{h} coder {coder}: no AdaptiveModels feature"
                    );
                    cases.push(Case {
                        label: format!(
                            "nctx {ch:?}/{st:?} {w}x{h} coder{coder} stripe{stripe} cs={checksum}"
                        ),
                        info: info.clone(),
                        px: px.clone(),
                        file,
                        checksum,
                    });
                }
            }
        }
    }
    cases
}

#[test]
fn rans_nctx_files_decode_exactly_and_fail_closed() {
    let full = full();
    let cases = nctx_matrix(full);
    for case in &cases {
        let (info, px) = routes(&case.file).unwrap_or_else(|e| panic!("{}: {e:?}", case.label));
        assert_eq!((&info, &px), (&case.info, &case.px), "{}", case.label);
    }
    let tally = sweep(&cases, full);
    eprintln!(
        "North-context corruption sweep over {} files: {tally:?}",
        cases.len()
    );
    assert!(tally.err > 0);
    // Group bytes without digests: every cut, bit flips, both leading body
    // bytes (mixed: selector and first payload byte) at all 256
    // values, trailing bytes. All routes agree; checksummed copies are
    // excluded (their digests reject everything).
    let tally = group_sweep(&cases, full);
    eprintln!("North-context group-byte sweep: {tally:?}");
    assert!(
        tally.err > 0 && tally.changed > 0,
        "sweep did not reach the North-context decoder: {tally:?}"
    );
}
