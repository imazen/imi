// `rans_nctx_group` target: one folded V4 Adaptive `NorthOnly` group body
// (`P_NCTX_U8` / `P_NCTX_U16`, feature 33 `adaptive_models`, tag 0; tag and
// `model_select` omitted) through `imij::__fuzz::RansNctxGroup`, structure-aware.
//
// Input: `w0 w1 · rows · format · flags · nmut · nmut × (pos u24le · op u8) · body`
// - geometry: width 1..=600 (one to sixteen active lanes, padded steps),
//   rows 1..=64, one of Gray/RGB/RGBA × U8/U16/F16;
// - `flags` bit 0 clear: `body` is the group body itself;
// - `flags` bit 0 set: `body` is cycled into the group's pixels (bit 3:
//   integrated, for smooth content and every predictor; F16 keeps any bit
//   pattern) and imij's own writer encodes them (bit 1: try adaptive color
//   lifting on RGB8/RGBA8), then the mutations are applied;
// - bit 2: the decoder is told the file declares `adaptive_color`;
// - bits 4..=7: row padding of the output buffer.
//
// Contracts (zero tolerance): no panic; no byte written outside the logical
// rows (row padding and a tail sentinel stay intact); one row poll per row
// on success; every archmage token permutation and a reused (dirty) scratch
// give identical results; an unmutated writer body decodes exactly to its
// source pixels whenever its transform is allowed (and on success always).

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use imij::__fuzz::RansNctxGroup;
use imij::{Channels, SampleType};

pub const FORMATS: [(Channels, SampleType); 9] = [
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

/// One decoded group: tight logical rows, or the error's debug text.
pub type Outcome = Result<Vec<u8>, String>;

const PAD: u8 = 0x5d;
const TAIL: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub width: usize,
    pub rows: usize,
    pub ch: Channels,
    pub st: SampleType,
    pub adaptive_allowed: bool,
    pub pad: usize,
}

impl Geom {
    pub fn row_bytes(&self) -> usize {
        self.width * self.ch.count() * self.st.bytes()
    }
}

/// Decodes `body` into a padded buffer and checks the write-bounds and
/// row-poll contracts.
pub fn decode_checked(dec: &mut RansNctxGroup, g: Geom, body: &[u8]) -> Outcome {
    let rb = g.row_bytes();
    let stride = rb + g.pad;
    let extent = (g.rows - 1) * stride + rb;
    let mut out = vec![PAD; extent + TAIL];
    let got = dec.decode(
        g.width,
        g.rows,
        g.ch,
        g.st,
        g.adaptive_allowed,
        body,
        &mut out[..extent],
        stride,
    );
    assert!(
        out[extent..].iter().all(|&b| b == PAD),
        "North-context group wrote past its extent"
    );
    let mut tight = Vec::with_capacity(rb * g.rows);
    for y in 0..g.rows {
        let row = &out[y * stride..];
        if y + 1 < g.rows {
            assert!(
                row[rb..stride].iter().all(|&b| b == PAD),
                "North-context group wrote into row padding"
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

/// Decodes on every token permutation (when `tiers`) and with a dirty
/// scratch; all must agree. Returns the outcome.
pub fn decode_tiers(g: Geom, body: &[u8], tiers: bool) -> Outcome {
    let first = decode_checked(&mut RansNctxGroup::new(), g, body);
    if tiers {
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let got = decode_checked(&mut RansNctxGroup::new(), g, body);
            assert!(
                got == first,
                "North-context group differs on {perm}: {got:?} vs {first:?}"
            );
        });
        assert!(report.permutations_run >= 1);
    }
    // Dirty scratch: a different geometry and sample width first.
    let mut dec = RansNctxGroup::new();
    let other = Geom {
        width: g.width + 17,
        rows: g.rows.max(2),
        ch: Channels::Rgba,
        st: if g.st == SampleType::U8 {
            SampleType::U16
        } else {
            SampleType::U8
        },
        adaptive_allowed: true,
        pad: 0,
    };
    let _ = decode_checked(&mut dec, other, &[0, 0, 1, 7]);
    let _ = decode_checked(&mut dec, g, body);
    let again = decode_checked(&mut dec, g, body);
    assert!(again == first, "reused North-context scratch differs");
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

pub fn run(data: &[u8]) {
    run_with(data, true);
}

pub fn run_with(data: &[u8], tiers: bool) {
    if data.len() < 6 {
        return;
    }
    let width = 1 + (u16::from_le_bytes([data[0], data[1]]) as usize % 600);
    let rows = 1 + data[2] as usize % 64;
    let (ch, st) = FORMATS[data[3] as usize % FORMATS.len()];
    let flags = data[4];
    let nmut = (data[5] % 5) as usize;
    let rest = &data[6..];
    if rest.len() < nmut * 4 {
        return;
    }
    let (muts, body) = rest.split_at(nmut * 4);
    let g = Geom {
        width,
        rows,
        ch,
        st,
        adaptive_allowed: flags & 4 != 0,
        pad: (flags >> 4) as usize,
    };
    if RansNctxGroup::execution_cost(width as u64, rows as u64, ch.count(), st.bytes()).is_err() {
        // Admission refuses before any body byte is read.
        assert!(
            decode_checked(&mut RansNctxGroup::new(), g, body).is_err(),
            "unadmitted geometry decoded"
        );
        return;
    }

    let encoded = flags & 1 != 0;
    let adaptive = flags & 2 != 0;
    let mut px = Vec::new();
    let mut group = if encoded {
        let len = g.row_bytes() * rows;
        px = if body.is_empty() {
            vec![0; len]
        } else {
            body.iter().copied().cycle().take(len).collect()
        };
        if flags & 8 != 0 {
            let mut acc = 0u8;
            for b in &mut px {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        RansNctxGroup::encode(&px, g.row_bytes(), width, rows, ch, st, adaptive).unwrap_or_else(
            |e| panic!("North-context writer refused {ch:?}/{st:?} {width}x{rows}: {e:?}"),
        )
    } else {
        body.to_vec()
    };
    for m in muts.as_chunks::<4>().0 {
        mutate(&mut group, u32::from_le_bytes([m[0], m[1], m[2], 0]), m[3]);
    }

    let got = decode_tiers(g, &group, tiers);
    if encoded && nmut == 0 {
        match got {
            Ok(out) => assert!(
                out == px,
                "North-context group did not reproduce its pixels"
            ),
            Err(e) => assert!(
                adaptive && !g.adaptive_allowed,
                "valid North-context group refused: {e}"
            ),
        }
        if adaptive && !g.adaptive_allowed {
            // The same body with the feature declared must decode exactly.
            let ok = Geom {
                adaptive_allowed: true,
                ..g
            };
            let out = decode_tiers(ok, &group, false)
                .unwrap_or_else(|e| panic!("valid adaptive North-context group refused: {e}"));
            assert!(
                out == px,
                "adaptive North-context group did not reproduce its pixels"
            );
        }
    }
}
