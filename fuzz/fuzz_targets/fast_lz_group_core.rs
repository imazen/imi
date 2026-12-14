// `fast_lz_group` target: one `Feature::FastLz` group payload
// (`filter u8 · codec u8 · stream`) through `imij::__fuzz::FastLzGroup`,
// structure-aware.
//
// Input: `w0 w1 · rows · format · filter · codec · flags · nmut · nmut × (pos u24le · op u8) · body`
// - geometry: width 1..=600, rows 1..=64, format one of all 8 channel layouts ×
//   11 sample types, a filter id 0..=22 (0 raw, 1..=6 ordered 8/16-bit,
//   7..=12 planar 8/16-bit, 13..=14 polymorphic wide ordered/planar,
//   15..=17 polymorphic Zstd survivors, 18 per-plane planar predictor,
//   19..=20 study candidates raw-planes/opaque-RGBA-RGB, 21 palette-rowmix,
//   22 span8-skip, 23.. unassigned; biased toward the format's own) and a codec byte
//   (mostly 0 misa77 / 1 MinLZ, sometimes another);
// - `flags` bit 0 clear: `body` is the compressed stream itself;
// - `flags` bit 0 set: `body` is cycled into the exact raw (filtered) group
//   size (planar filters: a valid packed predictor prefix built from the
//   same bytes, then the residual planes) and compressed by the caller's `compress` (misa77 modes and, in
//   fuzz builds, every upstream MinLZ level), then the mutations are
//   applied. With no mutations, a valid filter and a known codec the group
//   must decode, and filter 0 must reproduce the raw rows exactly.
//
// Contracts on every decode (zero tolerance): no panic; no byte written
// outside the logical rows (row padding and a tail sentinel stay intact);
// one row poll per row on success; every archmage token permutation and a
// reused (dirty) scratch give identical results.

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use imij::__fuzz::FastLzGroup;
use imij::{Channels, SampleType};

/// Supported group formats: all 8 channel layouts × all 11 sample types.
pub const FORMATS: [(Channels, SampleType); 88] = [
    (Channels::Gray, SampleType::U8),
    (Channels::GrayAlpha, SampleType::U8),
    (Channels::Rgb, SampleType::U8),
    (Channels::Rgba, SampleType::U8),
    (Channels::Cmyk, SampleType::U8),
    (Channels::Oklab, SampleType::U8),
    (Channels::OklabAlpha, SampleType::U8),
    (Channels::Scalar, SampleType::U8),
    (Channels::Gray, SampleType::I8),
    (Channels::GrayAlpha, SampleType::I8),
    (Channels::Rgb, SampleType::I8),
    (Channels::Rgba, SampleType::I8),
    (Channels::Cmyk, SampleType::I8),
    (Channels::Oklab, SampleType::I8),
    (Channels::OklabAlpha, SampleType::I8),
    (Channels::Scalar, SampleType::I8),
    (Channels::Gray, SampleType::U16),
    (Channels::GrayAlpha, SampleType::U16),
    (Channels::Rgb, SampleType::U16),
    (Channels::Rgba, SampleType::U16),
    (Channels::Cmyk, SampleType::U16),
    (Channels::Oklab, SampleType::U16),
    (Channels::OklabAlpha, SampleType::U16),
    (Channels::Scalar, SampleType::U16),
    (Channels::Gray, SampleType::I16),
    (Channels::GrayAlpha, SampleType::I16),
    (Channels::Rgb, SampleType::I16),
    (Channels::Rgba, SampleType::I16),
    (Channels::Cmyk, SampleType::I16),
    (Channels::Oklab, SampleType::I16),
    (Channels::OklabAlpha, SampleType::I16),
    (Channels::Scalar, SampleType::I16),
    (Channels::Gray, SampleType::F16),
    (Channels::GrayAlpha, SampleType::F16),
    (Channels::Rgb, SampleType::F16),
    (Channels::Rgba, SampleType::F16),
    (Channels::Cmyk, SampleType::F16),
    (Channels::Oklab, SampleType::F16),
    (Channels::OklabAlpha, SampleType::F16),
    (Channels::Scalar, SampleType::F16),
    (Channels::Gray, SampleType::U32),
    (Channels::GrayAlpha, SampleType::U32),
    (Channels::Rgb, SampleType::U32),
    (Channels::Rgba, SampleType::U32),
    (Channels::Cmyk, SampleType::U32),
    (Channels::Oklab, SampleType::U32),
    (Channels::OklabAlpha, SampleType::U32),
    (Channels::Scalar, SampleType::U32),
    (Channels::Gray, SampleType::I32),
    (Channels::GrayAlpha, SampleType::I32),
    (Channels::Rgb, SampleType::I32),
    (Channels::Rgba, SampleType::I32),
    (Channels::Cmyk, SampleType::I32),
    (Channels::Oklab, SampleType::I32),
    (Channels::OklabAlpha, SampleType::I32),
    (Channels::Scalar, SampleType::I32),
    (Channels::Gray, SampleType::F32),
    (Channels::GrayAlpha, SampleType::F32),
    (Channels::Rgb, SampleType::F32),
    (Channels::Rgba, SampleType::F32),
    (Channels::Cmyk, SampleType::F32),
    (Channels::Oklab, SampleType::F32),
    (Channels::OklabAlpha, SampleType::F32),
    (Channels::Scalar, SampleType::F32),
    (Channels::Gray, SampleType::U64),
    (Channels::GrayAlpha, SampleType::U64),
    (Channels::Rgb, SampleType::U64),
    (Channels::Rgba, SampleType::U64),
    (Channels::Cmyk, SampleType::U64),
    (Channels::Oklab, SampleType::U64),
    (Channels::OklabAlpha, SampleType::U64),
    (Channels::Scalar, SampleType::U64),
    (Channels::Gray, SampleType::I64),
    (Channels::GrayAlpha, SampleType::I64),
    (Channels::Rgb, SampleType::I64),
    (Channels::Rgba, SampleType::I64),
    (Channels::Cmyk, SampleType::I64),
    (Channels::Oklab, SampleType::I64),
    (Channels::OklabAlpha, SampleType::I64),
    (Channels::Scalar, SampleType::I64),
    (Channels::Gray, SampleType::F64),
    (Channels::GrayAlpha, SampleType::F64),
    (Channels::Rgb, SampleType::F64),
    (Channels::Rgba, SampleType::F64),
    (Channels::Cmyk, SampleType::F64),
    (Channels::Oklab, SampleType::F64),
    (Channels::OklabAlpha, SampleType::F64),
    (Channels::Scalar, SampleType::F64),
];

/// The ordered/natural filter id the encoder uses for a format.
pub fn natural_filter(ch: Channels, st: SampleType) -> u8 {
    match (ch, st) {
        (Channels::Rgb, SampleType::U8) => 1,
        (Channels::Rgba, SampleType::U8) => 2,
        (Channels::Gray, SampleType::U8) => 3,
        (Channels::Rgb, SampleType::U16 | SampleType::F16) => 4,
        (Channels::Rgba, SampleType::U16 | SampleType::F16) => 5,
        (Channels::Gray, SampleType::U16 | SampleType::F16) => 6,
        (
            _,
            SampleType::U8 | SampleType::U16 | SampleType::F16 | SampleType::I8 | SampleType::I16,
        ) => 18,
        (
            _,
            SampleType::U32
            | SampleType::I32
            | SampleType::F32
            | SampleType::U64
            | SampleType::I64
            | SampleType::F64,
        ) => 13,
        _ => 0,
    }
}

/// The planar per-row predictor filter id for a format.
pub fn planar_filter(ch: Channels, st: SampleType) -> u8 {
    match (ch, st) {
        (Channels::Rgb, SampleType::U8) => 7,
        (Channels::Rgba, SampleType::U8) => 8,
        (Channels::Gray, SampleType::U8) => 9,
        (Channels::Rgb, SampleType::U16 | SampleType::F16) => 10,
        (Channels::Rgba, SampleType::U16 | SampleType::F16) => 11,
        (Channels::Gray, SampleType::U16 | SampleType::F16) => 12,
        (
            _,
            SampleType::U8 | SampleType::U16 | SampleType::F16 | SampleType::I8 | SampleType::I16,
        ) => 18,
        (
            _,
            SampleType::U32
            | SampleType::I32
            | SampleType::F32
            | SampleType::U64
            | SampleType::I64
            | SampleType::F64,
        ) => 14,
        _ => 0,
    }
}

pub fn is_planar_filter(filter: u8) -> bool {
    (7..=12).contains(&filter) || filter == 14 || filter == 18
}

/// Predictor-id streams in one planar filter group: one per channel for
/// 8/16-bit planar filters (`7..=12`, `18`), one shared stream for wide-word.
pub fn predictor_planes(filter: u8, ch: Channels) -> usize {
    if (7..=12).contains(&filter) || filter == 18 {
        ch.count()
    } else {
        1
    }
}

/// Whether the decoder admits `filter` for this format.
pub fn filter_valid(filter: u8, ch: Channels, st: SampleType) -> bool {
    let is_1b = matches!(st, SampleType::U8 | SampleType::I8);
    let is_2b = matches!(st, SampleType::U16 | SampleType::F16 | SampleType::I16);
    let is_wide = matches!(
        st,
        SampleType::U32
            | SampleType::I32
            | SampleType::F32
            | SampleType::U64
            | SampleType::I64
            | SampleType::F64
    );
    match filter {
        0 => true,
        1 | 7 | 17 => ch.count() == 3 && is_1b,
        2 | 8 => ch.count() == 4 && is_1b,
        3 | 9 => ch.count() == 1 && is_1b,
        4 | 10 => ch.count() == 3 && is_2b,
        5 | 11 => ch.count() == 4 && is_2b,
        6 | 12 => ch.count() == 1 && is_2b,
        13 | 14 => is_wide,
        15 | 16 | 21 => matches!(ch.count(), 3 | 4) && is_1b,
        18 => is_1b || is_2b,
        19 => ch.count() >= 2 && is_1b,
        20 => ch.count() == 4 && ch.has_alpha() && st == SampleType::U8,
        22 => (1..=4).contains(&(ch.count() * st.bytes())),
        _ => false,
    }
}

/// Format admission for the filter inverse (all remaining filters admit every
/// group geometry allowed by `group_fits`).
pub fn filter_valid_for(g: &Geom, filter: u8) -> bool {
    filter_valid(filter, g.ch, g.st)
}

/// Worst-case raw (filtered, uncompressed) group bytes for `filter`. Fixed
/// filters return their exact length; variable-size palette/opaque filters
/// return the allocation/admission bound.
pub fn raw_group_len(g: &Geom, filter: u8) -> usize {
    let px = g.row_bytes() * g.rows;
    if is_planar_filter(filter) {
        px + (predictor_planes(filter, g.ch) * g.rows).div_ceil(4)
    } else if matches!(filter, 15 | 16) {
        px + g.rows.div_ceil(4)
    } else if filter == 17 {
        g.width * g.rows + 1 + 256 * 3
    } else if filter == 20 {
        let px_rgb = g.width * g.rows * 3;
        let planar = px_rgb + (3 * g.rows).div_ceil(4);
        let pal = 1 + 256 * 3 + g.rows.div_ceil(4) + g.width * g.rows;
        let span8 = px_rgb + g.rows.div_ceil(8) + (g.rows * g.width.div_ceil(8)).div_ceil(4);
        1 + planar.max(pal).max(span8)
    } else if filter == 21 {
        1 + 256 * g.ch.count() + g.rows.div_ceil(4) + g.width * g.rows
    } else if filter == 22 {
        px + g.rows.div_ceil(8) + (g.rows * g.width.div_ceil(8)).div_ceil(4)
    } else {
        px
    }
}

/// A valid planar predictor prefix from `seed` bytes: ids 0..=3 per row
/// plane (plane-major, LSB first), no north-reading id (2, 3) on a plane's
/// first row, zero padding bits.
pub fn planar_prefix(planes: usize, rows: usize, seed: &[u8]) -> Vec<u8> {
    let n = planes * rows;
    let mut out = vec![0u8; n.div_ceil(4)];
    for i in 0..n {
        let mut id = seed.get(i % seed.len().max(1)).copied().unwrap_or(0) >> (i % 3) & 3;
        if i.is_multiple_of(rows) {
            id &= 1;
        }
        out[i >> 2] |= id << ((i & 3) * 2);
    }
    out
}

/// Compression callback: `(codec, mode, raw) -> stream`. `None` when the
/// caller has no compressor for that codec.
pub type Compress<'a> = &'a dyn Fn(u8, u8, &[u8]) -> Option<Vec<u8>>;

/// One decoded group: tight logical rows, or the error's debug text.
pub type Outcome = Result<Vec<u8>, String>;

const PAD: u8 = 0x6b;
const TAIL: usize = 64;

/// A decoded group's geometry.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub width: usize,
    pub rows: usize,
    pub ch: Channels,
    pub st: SampleType,
    pub pad: usize,
}

impl Geom {
    pub fn row_bytes(&self) -> usize {
        self.width * self.ch.count() * self.st.bytes()
    }
}

/// Decodes `group` with `dec` into a padded buffer and checks the
/// write-bounds and row-poll contracts.
pub fn decode_checked(dec: &mut FastLzGroup, g: Geom, group: &[u8]) -> Outcome {
    let rb = g.row_bytes();
    let stride = rb + g.pad;
    // Exact extent: the last row has no padding; a sentinel tail follows.
    let extent = (g.rows - 1) * stride + rb;
    let mut out = vec![PAD; extent + TAIL];
    let got = dec.decode(
        g.width,
        g.rows,
        g.ch,
        g.st,
        group,
        &mut out[..extent],
        stride,
    );
    assert!(
        out[extent..].iter().all(|&b| b == PAD),
        "fast-LZ group wrote past its extent"
    );
    let mut tight = Vec::with_capacity(rb * g.rows);
    for y in 0..g.rows {
        let row = &out[y * stride..];
        if y + 1 < g.rows {
            assert!(
                row[rb..stride].iter().all(|&b| b == PAD),
                "fast-LZ group wrote into row padding"
            );
        }
        tight.extend_from_slice(&row[..rb]);
    }
    match got {
        Ok(polled) => {
            assert_eq!(polled, g.rows, "row polls differ from rows");
            Ok(tight)
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

/// Decodes `group` on every token permutation and with a dirty scratch;
/// all must agree. Returns the outcome.
pub fn decode_all(g: Geom, group: &[u8]) -> Outcome {
    decode_tiers(g, group, true)
}

/// [`decode_all`], with the token permutations only when `tiers` (the
/// throughput variant `fast_lz_group_fast` skips them; the default target
/// and the stable replay always run them).
pub fn decode_tiers(g: Geom, group: &[u8], tiers: bool) -> Outcome {
    let first = decode_checked(&mut FastLzGroup::new(), g, group);
    if tiers {
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let got = decode_checked(&mut FastLzGroup::new(), g, group);
            assert!(
                got == first,
                "fast-LZ group differs on {perm}: {got:?} vs {first:?}"
            );
        });
        assert!(report.permutations_run >= 1);
    }

    // Dirty scratch: a different-geometry group first, then this one.
    let mut dec = FastLzGroup::new();
    let other = Geom {
        width: g.width + 3,
        rows: g.rows.max(2),
        ch: Channels::Rgba,
        st: SampleType::U16,
        pad: 0,
    };
    let _ = decode_checked(&mut dec, other, &[0, 1, 0, 0]);
    let _ = decode_checked(&mut dec, g, group);
    let again = decode_checked(&mut dec, g, group);
    assert!(again == first, "reused fast-LZ scratch differs");
    first
}

/// Applies one mutation `(pos, op)` (flip, set, truncate, insert).
pub fn mutate(buf: &mut Vec<u8>, pos: u32, op: u8) {
    if buf.is_empty() {
        buf.push(op);
        return;
    }
    let at = pos as usize % buf.len();
    match op & 3 {
        0 => buf[at] ^= 1 << ((op >> 2) & 7),
        1 => buf[at] = op,
        2 => buf.truncate(at),
        _ => buf.insert(at, op),
    }
}

pub fn run(data: &[u8], compress: Compress<'_>) {
    run_with(data, compress, true);
}

/// [`run`], with token permutations only when `tiers`.
pub fn run_with(data: &[u8], compress: Compress<'_>, tiers: bool) {
    if data.len() < 8 {
        return;
    }
    let width = 1 + (u16::from_le_bytes([data[0], data[1]]) as usize % 600);
    let rows = 1 + data[2] as usize % 64;
    let (ch, st) = FORMATS[data[3] as usize % FORMATS.len()];
    // Bias toward the format's own filters, Zstd candidates, and raw.
    let filter = match data[4] % 8 {
        0 | 1 => planar_filter(ch, st),
        2 => natural_filter(ch, st),
        3 | 4 => 0,
        5 => 15 + ((data[4] >> 3) % 8), // 15..=22 polymorphic
        _ => (data[4] >> 3) % 27,       // 0..=22 assigned, 23..=26 unassigned
    };
    let codec = match data[5] % 8 {
        0..=2 => 0,
        3..=5 => 1,
        _ => data[5] >> 3,
    };
    let flags = data[6];
    let nmut = (data[7] % 5) as usize;
    let rest = &data[8..];
    if rest.len() < nmut * 4 {
        return;
    }
    let (muts, body) = rest.split_at(nmut * 4);
    let g = Geom {
        width,
        rows,
        ch,
        st,
        pad: (flags >> 4) as usize,
    };
    let raw_len = raw_group_len(&g, filter);
    if raw_len > FastLzGroup::MAX_RAW_BYTES || width * rows > 524_288 {
        return;
    }

    let mut group = vec![filter, codec];
    let mut raw = Vec::new();
    let mut forward_ok = false;
    let encoded = flags & 1 == 1;
    if encoded {
        let px_len = g.row_bytes() * rows;
        let mut pixels = Vec::new();
        if body.is_empty() {
            pixels.resize(px_len, 0);
        } else {
            pixels.extend(body.iter().copied().cycle().take(px_len));
        }
        if matches!(filter, 17 | 21) && ch == Channels::Rgb && st == SampleType::U8 {
            // Keep palette witnesses inside the 256-color admission while
            // retaining structure in all three channels.
            for px in pixels.as_chunks_mut::<3>().0.iter_mut() {
                let idx =
                    (usize::from(px[0]) + usize::from(px[1]) * 3 + usize::from(px[2]) * 7) % 41;
                *px = [(idx * 5) as u8, (idx * 11) as u8, (idx * 17) as u8];
            }
        } else if filter == 21 && ch == Channels::Rgba && st == SampleType::U8 {
            for px in pixels.as_chunks_mut::<4>().0.iter_mut() {
                let idx = (usize::from(px[0])
                    + usize::from(px[1]) * 3
                    + usize::from(px[2]) * 7
                    + usize::from(px[3]) * 11)
                    % 41;
                *px = [
                    (idx * 5) as u8,
                    (idx * 11) as u8,
                    (idx * 17) as u8,
                    if idx % 3 == 0 { 255 } else { (idx * 23) as u8 },
                ];
            }
        } else if filter == 20 && ch == Channels::Rgba && st == SampleType::U8 {
            // Opaque RGBA witness (alpha == 255).
            for px in pixels.as_chunks_mut::<4>().0.iter_mut() {
                px[3] = 255;
            }
        }
        if filter_valid(filter, ch, st)
            && let Ok(body) =
                FastLzGroup::forward_filter(filter, width, rows, ch, st, &pixels, g.row_bytes())
        {
            raw = body;
            forward_ok = true;
        }
        if !forward_ok {
            // Unassigned ids, wrong formats and dimensionally inapplicable
            // filters still receive a length-shaped byte stream as a negative
            // or corruption witness.
            raw = if is_planar_filter(filter) {
                planar_prefix(predictor_planes(filter, ch), rows, body)
            } else {
                Vec::new()
            };
            let residual_len = raw_len.saturating_sub(raw.len()).min(px_len);
            if body.is_empty() {
                raw.resize(raw.len() + residual_len, 0);
            } else {
                raw.extend(body.iter().copied().cycle().take(residual_len));
            }
        }
        let Some(stream) = compress(codec, flags >> 1 & 7, &raw) else {
            return;
        };
        group.extend_from_slice(&stream);
    } else {
        group.extend_from_slice(body);
    }
    for m in muts.as_chunks::<4>().0 {
        mutate(&mut group, u32::from_le_bytes([m[0], m[1], m[2], 0]), m[3]);
    }

    let got = decode_tiers(g, &group, tiers);
    if encoded && nmut == 0 && forward_ok && filter_valid_for(&g, filter) && codec <= 1 {
        let px = got.unwrap_or_else(|e| panic!("valid fast-LZ group refused: {e}"));
        if filter == 0 {
            let px_len = g.row_bytes() * rows;
            let mut pixels = Vec::new();
            if body.is_empty() {
                pixels.resize(px_len, 0);
            } else {
                pixels.extend(body.iter().copied().cycle().take(px_len));
            }
            assert!(px == pixels, "raw-filter group did not reproduce its rows");
        }
    }
}

/// misa77 compression in one of its five modes (`mode % 5`); `None` for
/// other codecs. Shared by the fuzz target and the stable replay.
#[allow(dead_code)]
pub fn compress_misa77(codec: u8, mode: u8, raw: &[u8]) -> Option<Vec<u8>> {
    if codec != 0 {
        return None;
    }
    let mode = [
        misa77::CompressionMode::LightFast,
        misa77::CompressionMode::LightBalanced,
        misa77::CompressionMode::HeavyOptimal,
        misa77::CompressionMode::EntropyFast,
        misa77::CompressionMode::EntropyOptimal,
    ][mode as usize % 5];
    let mut comp = misa77::Compressor::new().with_mode(mode);
    let mut out = vec![0u8; comp.bound(raw.len())];
    let n = comp.compress(raw, &mut out, misa77::Unstoppable).ok()?;
    out.truncate(n);
    Some(out)
}
