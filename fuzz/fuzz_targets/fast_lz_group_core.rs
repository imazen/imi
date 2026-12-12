// `fast_lz_group` target: one `Feature::FastLz` group payload
// (`filter u8 · codec u8 · stream`) through `imij::__fuzz::FastLzGroup`,
// structure-aware.
//
// Input: `w0 w1 · rows · format · filter · codec · flags · nmut · nmut × (pos u24le · op u8) · body`
// - geometry: width 1..=600, rows 1..=64, format one of Gray/RGB/RGBA ×
//   U8/U16/F16/U32/I32/F32/U64/I64/F64, a filter id 0..=24 (0 raw, 1..=6
//   ordered 8/16-bit, 7..=12 planar 8/16-bit, 13..=24 wide ordered/planar,
//   25.. unassigned; biased toward the format's own) and a codec byte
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

/// Supported group formats.
pub const FORMATS: [(Channels, SampleType); 27] = [
    (Channels::Gray, SampleType::U8),
    (Channels::Rgb, SampleType::U8),
    (Channels::Rgba, SampleType::U8),
    (Channels::Gray, SampleType::U16),
    (Channels::Rgb, SampleType::U16),
    (Channels::Rgba, SampleType::U16),
    (Channels::Gray, SampleType::F16),
    (Channels::Rgb, SampleType::F16),
    (Channels::Rgba, SampleType::F16),
    (Channels::Gray, SampleType::U32),
    (Channels::Rgb, SampleType::U32),
    (Channels::Rgba, SampleType::U32),
    (Channels::Gray, SampleType::I32),
    (Channels::Rgb, SampleType::I32),
    (Channels::Rgba, SampleType::I32),
    (Channels::Gray, SampleType::F32),
    (Channels::Rgb, SampleType::F32),
    (Channels::Rgba, SampleType::F32),
    (Channels::Gray, SampleType::U64),
    (Channels::Rgb, SampleType::U64),
    (Channels::Rgba, SampleType::U64),
    (Channels::Gray, SampleType::I64),
    (Channels::Rgb, SampleType::I64),
    (Channels::Rgba, SampleType::I64),
    (Channels::Gray, SampleType::F64),
    (Channels::Rgb, SampleType::F64),
    (Channels::Rgba, SampleType::F64),
];

/// The ordered filter id the encoder uses for a format.
pub fn natural_filter(ch: Channels, st: SampleType) -> u8 {
    match (ch, st) {
        (Channels::Rgb, SampleType::U8) => 1,
        (Channels::Rgba, SampleType::U8) => 2,
        (Channels::Gray, SampleType::U8) => 3,
        (Channels::Rgb, SampleType::U16 | SampleType::F16) => 4,
        (Channels::Rgba, SampleType::U16 | SampleType::F16) => 5,
        (Channels::Gray, SampleType::U16 | SampleType::F16) => 6,
        (Channels::Rgb, SampleType::U32 | SampleType::I32 | SampleType::F32) => 13,
        (Channels::Rgba, SampleType::U32 | SampleType::I32 | SampleType::F32) => 14,
        (Channels::Gray, SampleType::U32 | SampleType::I32 | SampleType::F32) => 15,
        (Channels::Rgb, SampleType::U64 | SampleType::I64 | SampleType::F64) => 19,
        (Channels::Rgba, SampleType::U64 | SampleType::I64 | SampleType::F64) => 20,
        (Channels::Gray, SampleType::U64 | SampleType::I64 | SampleType::F64) => 21,
        _ => 0,
    }
}

/// The planar per-row predictor filter id for a format.
pub fn planar_filter(ch: Channels, st: SampleType) -> u8 {
    let n = natural_filter(ch, st);
    match st.bytes() {
        1 | 2 => n + 6,
        4 | 8 => n + 3,
        _ => 0,
    }
}

pub fn is_planar_filter(filter: u8) -> bool {
    (7..=12).contains(&filter) || (16..=18).contains(&filter) || (22..=24).contains(&filter)
}

/// Predictor-id streams in one planar filter group: one per channel for the
/// frozen 8/16-bit filters, one shared stream for wide-word filters.
pub fn predictor_planes(filter: u8, ch: Channels) -> usize {
    if (7..=12).contains(&filter) {
        ch.count()
    } else {
        1
    }
}

/// Whether the decoder accepts `filter` for this format.
pub fn filter_valid(filter: u8, ch: Channels, st: SampleType) -> bool {
    filter == 0 || filter == natural_filter(ch, st) || filter == planar_filter(ch, st)
}

/// Raw (filtered, uncompressed) group bytes for `filter`: planar filters
/// carry packed 2-bit predictor ids first (per-channel planes for frozen
/// filters, one shared row stream for wide filters).
pub fn raw_group_len(g: &Geom, filter: u8) -> usize {
    let px = g.row_bytes() * g.rows;
    if is_planar_filter(filter) {
        px + (predictor_planes(filter, g.ch) * g.rows).div_ceil(4)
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
    // Bias toward the format's own filters and raw.
    let filter = match data[4] % 8 {
        0 | 1 => planar_filter(ch, st),
        2 => natural_filter(ch, st),
        3 | 4 => 0,
        _ => (data[4] >> 3) % 32, // any id, 25..=31 unassigned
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
    let encoded = flags & 1 == 1;
    if encoded {
        let px_len = g.row_bytes() * rows;
        raw = if is_planar_filter(filter) {
            planar_prefix(predictor_planes(filter, ch), rows, body)
        } else {
            Vec::new()
        };
        if body.is_empty() {
            raw.resize(raw.len() + px_len, 0);
        } else {
            raw.extend(body.iter().copied().cycle().take(px_len));
        }
        debug_assert_eq!(raw.len(), raw_len);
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
    if encoded && nmut == 0 && filter_valid(filter, ch, st) && codec <= 1 {
        let px = got.unwrap_or_else(|e| panic!("valid fast-LZ group refused: {e}"));
        if filter == 0 {
            assert!(px == raw, "raw-filter group did not reproduce its rows");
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
