// `fast_lz_roundtrip` target: fuzzed pixels through imij's fast-LZ and
// North-context rANS writers and back through every decode route, compared
// by XXH3-128 digest.
//
// Input: `w0 w1 · h · format · preset · stripe · cols · flags · pixel bytes`
// - geometry: width 1..=320, height 1..=96, one of the 27 fast-LZ formats
//   (Gray/RGB/RGBA × U8/U16/F16/U32/I32/F32/U64/I64/F64, with arbitrary
//   float bit patterns including NaN/Inf/subnormals: lossless must keep the bits);
// - `preset` % 8 selects the fast-LZ preset and `preset / 8 % 4` the coder:
//   0 fast-LZ only, 1 North-context rANS only (feature 33 adaptive_models,
//   NorthOnly), 2 both (the writer keeps the smaller body per group, tag 0 /
//   tag 2), 3 both with adaptive color lifting on RGB8/RGBA8; `stripe` 0 =
//   encoder default else 1..=64 rows, `cols` 0 = automatic column groups,
//   1 = none, else a column-group width;
// - `flags` bit 0: file checksum (variant 0 only); bits 1..=2 the variant:
//   0 = as encoded (per-object digests, misa77, natural filter),
//   1 = (fast-LZ only) every group's filtered bytes re-coded by the caller's `compress`
//       with codec bit 3 (1 = MinLZ in fuzz builds) at level bits 4..=6,
//       integrity None,
//   2 = (fast-LZ only) every group replaced by its raw source rows (filter 0), coded the
//       same way (column groups off),
//   3 = as 0 without file checksum; for coder 1 bit 3 adds adaptive color;
//   bit 7: integrate the pixel bytes (running sum) so filters see smooth
//   content.
// - the pixel bytes are cycled to the image size.
//
// Contracts (zero tolerance): a valid image encodes; the serial, 1- and
// 4-thread caller-buffer (padded stride, padding untouched), session and
// row-stream decodes each reproduce the source exactly — every route is
// reduced to an XXH3-128 digest of its tight rows (streaming routes hash
// row by row, so no route keeps a second full image) and must equal the
// source digest; the serial decode agrees on every archmage token
// permutation. On a mismatch the first differing row is reported.

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::{
    Channels, FastLzBackend, FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Limits, Metadata,
    SampleType, StreamDecoder, decode_into_threads_with_limits, decode_with_limits,
};
use xxhash_rust::xxh3::{Xxh3, xxh3_128};

/// Compression callback: `(codec, mode, raw) -> stream`; `None` when the
/// caller has no compressor for that codec.
pub type Compress<'a> = &'a dyn Fn(u8, u8, &[u8]) -> Option<Vec<u8>>;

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

const PRESETS: [(FastLzPreset, FastLzBackend); 8] = [
    (FastLzPreset::UltraFast, FastLzBackend::Misa77),
    (FastLzPreset::Light, FastLzBackend::Misa77),
    (FastLzPreset::Heavy, FastLzBackend::Misa77),
    (FastLzPreset::CompactFast, FastLzBackend::Misa77),
    (FastLzPreset::Compact, FastLzBackend::Misa77),
    (FastLzPreset::UltraFast, FastLzBackend::Minlz),
    (FastLzPreset::Heavy, FastLzBackend::Minlz),
    (FastLzPreset::Compact, FastLzBackend::Minlz),
];

const PAD: u8 = 0x77;

fn limits() -> Limits {
    let mut l = Limits::DEFAULT;
    l.max_pixels = 1 << 20;
    l.max_bytes = 64 << 20;
    l
}

fn policy() -> DecodePolicy {
    DecodePolicy::default()
        .with_output_limits(limits())
        .with_max_input_bytes(16 << 20)
        .with_max_working_bytes(256 << 20)
}

/// Reports the first row of `got` that differs from `src`.
fn first_bad_row(route: &str, src: &[u8], got: &[u8], rb: usize) -> ! {
    let y = src
        .chunks(rb)
        .zip(got.chunks(rb))
        .position(|(a, b)| a != b)
        .unwrap_or(src.len().min(got.len()) / rb.max(1));
    panic!(
        "{route}: decoded pixels differ from the source (first differing row {y}; {} vs {} bytes)",
        got.len(),
        src.len()
    );
}

/// Decodes `file` on every route and requires each to reproduce `src`
/// (digest `want`).
pub fn check_routes(file: &[u8], info: &ImageInfo, src: &[u8], want: u128, tiers: bool) {
    let rb = info.row_bytes();
    let h = info.height() as usize;

    let (got_info, px) = decode_with_limits(file, &limits())
        .unwrap_or_else(|e| panic!("serial decode refused our own file: {e:?}"));
    assert_eq!(&got_info, info, "serial decode changed the image info");
    if xxh3_128(&px) != want {
        first_bad_row("serial", src, &px, rb);
    }
    drop(px);

    if tiers {
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let d = decode_with_limits(file, &limits())
                .map(|(_, p)| xxh3_128(&p))
                .unwrap_or_else(|e| panic!("serial decode refused on {perm}: {e:?}"));
            assert!(d == want, "serial decode differs from the source on {perm}");
        });
        assert!(report.permutations_run >= 1);
    }

    for t in [1usize, 2, 4, 8] {
        let stride = rb + 5;
        let mut out = vec![PAD; stride * h];
        decode_into_threads_with_limits(file, &mut out, stride, t, &limits())
            .unwrap_or_else(|e| panic!("{t}-thread decode refused our own file: {e:?}"));
        let mut hs = Xxh3::new();
        for y in 0..h {
            let row = &out[y * stride..(y + 1) * stride];
            assert!(
                row[rb..].iter().all(|&b| b == PAD),
                "{t}t wrote into row padding"
            );
            hs.update(&row[..rb]);
        }
        if hs.digest128() != want {
            let tight: Vec<u8> = (0..h)
                .flat_map(|y| out[y * stride..y * stride + rb].iter().copied())
                .collect();
            first_bad_row(&format!("{t}-thread"), src, &tight, rb);
        }
    }

    let mut s = DecodeSession::new(policy());
    let (_, spx) = s
        .decode(file)
        .unwrap_or_else(|e| panic!("session refused our own file: {e:?}"));
    if xxh3_128(&spx) != want {
        first_bad_row("session", src, &spx, rb);
    }
    drop(spx);

    let mut stream = StreamDecoder::with_limits(file, &limits()).expect("stream open");
    let mut row = vec![0u8; rb];
    let mut hs = Xxh3::new();
    let mut y = 0usize;
    while stream
        .next_row(&mut row)
        .unwrap_or_else(|e| panic!("row stream refused row {y}: {e:?}"))
    {
        assert!(y < h, "row stream produced more rows than the image");
        if row[..] != src[y * rb..(y + 1) * rb] {
            panic!("row stream: row {y} differs from the source");
        }
        hs.update(&row);
        y += 1;
    }
    assert_eq!(y, h, "row stream ended early");
    assert!(hs.digest128() == want, "row stream digest differs");
}

pub fn run(data: &[u8], compress: Compress<'_>) {
    run_with(data, compress, true);
}

pub fn run_with(data: &[u8], compress: Compress<'_>, tiers: bool) {
    if data.len() < 8 {
        return;
    }
    let width = 1 + u32::from(u16::from_le_bytes([data[0], data[1]])) % 320;
    let height = 1 + u32::from(data[2]) % 96;
    let (ch, st) = FORMATS[data[3] as usize % FORMATS.len()];
    let (preset, backend) = PRESETS[data[4] as usize % PRESETS.len()];
    let coder = (data[4] / 8) % 4;
    let stripe = data[5];
    let cols = data[6];
    let flags = data[7];
    let body = &data[8..];
    // Group surgery parses tagless fast-LZ bodies only.
    let variant = match (flags >> 1) & 3 {
        1 | 2 if coder != 0 => 0,
        v => v,
    };
    let adaptive = coder == 3 || (coder == 1 && flags & 8 != 0);
    let checksum = flags & 1 != 0 && matches!(variant, 0);

    let info = ImageInfo::new(width, height, ch, st);
    let len = info.row_bytes() * height as usize;
    let mut px: Vec<u8> = if body.is_empty() {
        vec![0; len]
    } else {
        body.iter().copied().cycle().take(len).collect()
    };
    if flags & 0x80 != 0 {
        let mut acc = 0u8;
        for b in &mut px {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    }

    let col_groups = match (variant, cols) {
        (2, _) | (_, 1) => Some(0),
        (_, 0) => None,
        (_, c) => Some(u32::from(c)),
    };
    let file = ImiEncoderConfig::lossless()
        .with_checksum(checksum)
        .with_column_groups(col_groups)
        .tune_lossless(|t| {
            t.set_fast_lz((coder != 1).then_some(preset));
            t.set_fast_lz_backend(backend);
            t.set_rans_nctx(coder != 0);
            t.set_rans_nctx_adaptive_color(adaptive);
            t.set_stripe_rows((stripe != 0).then(|| 1 + u32::from(stripe) % 64));
        })
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap_or_else(|e| {
            panic!("coder {coder} encode refused a valid {ch:?}/{st:?} image: {e:?}")
        });

    let want = xxh3_128(&px);
    let codec = (flags >> 3) & 1;
    let level = (flags >> 4) & 7;
    let file = match variant {
        1 => {
            let mut ok = true;
            let f = super::surgery::recode(&file, |_, raw| match compress(codec, level, raw) {
                Some(s) => (codec, s),
                None => {
                    ok = false;
                    (0, Vec::new())
                }
            });
            if !ok {
                return;
            }
            f
        }
        2 => {
            let rb = info.row_bytes();
            let step = super::surgery::stripe_rows(&file);
            let mut y = 0usize;
            let mut ok = true;
            let f = super::surgery::recode(&file, |_filter, _raw| {
                let rows = step.min(height as usize - y);
                let src = &px[y * rb..(y + rows) * rb];
                y += rows;
                match compress(codec, level, src) {
                    Some(s) => (codec, s),
                    None => {
                        ok = false;
                        (0, Vec::new())
                    }
                }
            });
            if !ok {
                return;
            }
            assert_eq!(y, height as usize, "raw groups do not cover the image");
            super::surgery::force_filter_zero(&f)
        }
        _ => file,
    };
    check_routes(&file, &info, &px, want, tiers);
}
