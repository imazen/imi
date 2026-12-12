//! Shared fast-LZ byte-filter registry.
//!
//! The registry is the decode-admission authority for fast-LZ filter bytes and
//! names the forward and inverse byte transform for every admitted id. Ids
//! 0..=12 and their decompressed byte layouts are frozen wire formats.

use alloc::vec::Vec;

use super::{
    BAD_FAST_LZ, FILTER_PGD_RGB8, FILTER_PGD_RGB16, FILTER_PGD_RGBA8, FILTER_PGD_RGBA16,
    FILTER_PLANAR_GRAY8, FILTER_PLANAR_GRAY16, FILTER_PLANAR_RGB8, FILTER_PLANAR_RGB16,
    FILTER_PLANAR_RGBA8, FILTER_PLANAR_RGBA16, FILTER_RAW, FILTER_SPLIT16_GRAY,
    FILTER_VDELTA_GRAY8,
};
use crate::{Channels, Error, SampleType};

/// Reusable scratch owned by the inverse byte filters.
#[derive(Default)]
pub(crate) struct FilterScratch {
    pub(crate) prev8: Vec<u8>,
    pub(crate) prev16: Vec<u16>,
}

pub(crate) type RawLenFn = fn(usize, usize, Channels, SampleType) -> Option<usize>;
pub(crate) type ForwardFn = fn(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error>;
pub(crate) type InverseFn = fn(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error>;

/// One registered reversible byte transform.
pub(crate) struct FilterSpec {
    /// Fast-LZ filter byte.
    pub(crate) id: u8,
    /// Natural machine word width in bytes (0 means byte-oriented/raw).
    pub(crate) word_width: usize,
    /// Exact `Channels` discriminants admitted by this filter, as a bitset.
    pub(crate) channels: u16,
    /// Exact `SampleType` discriminants admitted by this filter, as a bitset.
    pub(crate) samples: u16,
    /// Whether this is a planar per-row predictor filter.
    pub(crate) planar: bool,
    /// Exact decompressed byte length for a geometrically admitted group.
    pub(crate) raw_len: RawLenFn,
    /// Forward byte transform. The output is exactly `raw_len` bytes.
    pub(crate) forward: ForwardFn,
    /// Inverse byte transform. Input is the exact decompressed group bytes.
    pub(crate) inverse: InverseFn,
}

impl FilterSpec {
    pub(crate) const fn admits(&self, channels: Channels, sample: SampleType) -> bool {
        (self.channels & (1u16 << channels as u16)) != 0
            && (self.samples & (1u16 << sample as u16)) != 0
    }
}

const fn chbit(channels: Channels) -> u16 {
    1u16 << channels as u16
}

const fn sbit(sample: SampleType) -> u16 {
    1u16 << sample as u16
}

const CH_GRAY_RGB_RGBA: u16 = chbit(Channels::Gray) | chbit(Channels::Rgb) | chbit(Channels::Rgba);
const S_U8: u16 = sbit(SampleType::U8);
const S_16: u16 = sbit(SampleType::U16) | sbit(SampleType::F16);
const S_U8_U16_F16: u16 = S_U8 | S_16;

fn pixel_len(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Option<usize> {
    width
        .checked_mul(rows)?
        .checked_mul(channels.count())?
        .checked_mul(sample.bytes())
}

fn planar_len(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Option<usize> {
    pixel_len(width, rows, channels, sample)?.checked_add(super::super::planar_pred::pred_bytes(
        channels.count(),
        rows,
    ))
}

fn forward_raw(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let row_bytes = width
        .checked_mul(channels.count())
        .and_then(|n| n.checked_mul(sample.bytes()))
        .ok_or(Error::TooLarge)?;
    let len = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    out.resize(len, 0);
    for y in 0..rows {
        out[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(&pixels[y * stride..][..row_bytes]);
    }
    Ok(())
}

fn forward_fixed<const ID: u8, const PLANAR: bool>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    #[cfg(feature = "encode")]
    {
        let got = if PLANAR {
            super::encode_group_planar(pixels, stride, width, rows, channels, sample, out)
        } else {
            super::encode_group_filtered(pixels, stride, width, rows, channels, sample, out)
        };
        if got == ID {
            Ok(())
        } else {
            Err(Error::InvalidInput("V4 fast-LZ filter selection"))
        }
    }
    #[cfg(not(feature = "encode"))]
    {
        let _ = (pixels, stride, width, rows, channels, sample, out);
        Err(Error::InvalidInput("V4 fast-LZ encode disabled"))
    }
}

fn inverse_raw(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let row_bytes = width * channels.count() * sample.bytes();
    for y in 0..rows {
        check_row()?;
        output[y * stride..][..row_bytes].copy_from_slice(&raw[y * row_bytes..(y + 1) * row_bytes]);
    }
    Ok(())
}

macro_rules! inverse_pgd8 {
    ($name:ident, $inner:ident) => {
        fn $name(
            raw: &[u8],
            width: usize,
            rows: usize,
            _channels: Channels,
            _sample: SampleType,
            output: &mut [u8],
            stride: usize,
            scratch: &mut FilterScratch,
            check_row: &mut dyn FnMut() -> Result<(), Error>,
        ) -> Result<(), Error> {
            super::$inner(
                raw,
                width,
                rows,
                output,
                stride,
                &mut scratch.prev8,
                check_row,
            )
        }
    };
}

macro_rules! inverse_pgd16 {
    ($name:ident, $inner:ident) => {
        fn $name(
            raw: &[u8],
            width: usize,
            rows: usize,
            _channels: Channels,
            _sample: SampleType,
            output: &mut [u8],
            stride: usize,
            scratch: &mut FilterScratch,
            check_row: &mut dyn FnMut() -> Result<(), Error>,
        ) -> Result<(), Error> {
            super::$inner(
                raw,
                width,
                rows,
                output,
                stride,
                &mut scratch.prev16,
                check_row,
            )
        }
    };
}

inverse_pgd8!(inverse_pgd_rgb8, decode_pgd_rgb8);
inverse_pgd8!(inverse_pgd_rgba8, decode_pgd_rgba8);
inverse_pgd8!(inverse_vdelta_gray8, decode_vdelta_gray8);
inverse_pgd16!(inverse_pgd_rgb16, decode_pgd_rgb16);
inverse_pgd16!(inverse_pgd_rgba16, decode_pgd_rgba16);
inverse_pgd16!(inverse_split16_gray, decode_split16_gray);

fn inverse_planar(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::planar_pred::decode_group(
        raw,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        output,
        stride,
        &mut scratch.prev8,
        &mut scratch.prev16,
        check_row,
        BAD_FAST_LZ,
    )
}

macro_rules! spec {
    ($id:expr, $word:expr, $ch:expr, $sample:expr, $planar:expr, $len:ident, $inverse:ident, $forward:expr) => {
        FilterSpec {
            id: $id,
            word_width: $word,
            channels: $ch,
            samples: $sample,
            planar: $planar,
            raw_len: $len,
            inverse: $inverse,
            forward: $forward,
        }
    };
}

macro_rules! spec_fixed {
    ($id:expr, $word:expr, $ch:expr, $sample:expr, $len:ident, $inverse:ident, $planar:expr) => {
        spec!(
            $id,
            $word,
            $ch,
            $sample,
            $planar,
            $len,
            $inverse,
            forward_fixed::<$id, $planar>
        )
    };
}

/// Frozen filter ids 0..=12. Extension ids are added only with their wire-format
/// deliverable; lookup of every unassigned id fails here.
pub(crate) static FILTERS: [FilterSpec; 13] = [
    spec!(
        FILTER_RAW,
        0,
        CH_GRAY_RGB_RGBA,
        S_U8_U16_F16,
        false,
        pixel_len,
        inverse_raw,
        forward_raw
    ),
    spec_fixed!(
        FILTER_PGD_RGB8,
        1,
        chbit(Channels::Rgb),
        S_U8,
        pixel_len,
        inverse_pgd_rgb8,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGBA8,
        1,
        chbit(Channels::Rgba),
        S_U8,
        pixel_len,
        inverse_pgd_rgba8,
        false
    ),
    spec_fixed!(
        FILTER_VDELTA_GRAY8,
        1,
        chbit(Channels::Gray),
        S_U8,
        pixel_len,
        inverse_vdelta_gray8,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGB16,
        2,
        chbit(Channels::Rgb),
        S_16,
        pixel_len,
        inverse_pgd_rgb16,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGBA16,
        2,
        chbit(Channels::Rgba),
        S_16,
        pixel_len,
        inverse_pgd_rgba16,
        false
    ),
    spec_fixed!(
        FILTER_SPLIT16_GRAY,
        2,
        chbit(Channels::Gray),
        S_16,
        pixel_len,
        inverse_split16_gray,
        false
    ),
    spec_fixed!(
        FILTER_PLANAR_RGB8,
        1,
        chbit(Channels::Rgb),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGBA8,
        1,
        chbit(Channels::Rgba),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_GRAY8,
        1,
        chbit(Channels::Gray),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGB16,
        2,
        chbit(Channels::Rgb),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGBA16,
        2,
        chbit(Channels::Rgba),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_GRAY16,
        2,
        chbit(Channels::Gray),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
];

#[cfg(feature = "encode")]
pub(crate) fn encode_spec(
    channels: Channels,
    sample: SampleType,
    planar: bool,
) -> Option<&'static FilterSpec> {
    FILTERS.iter().find(|spec| {
        spec.id != FILTER_RAW
            && spec.planar == planar
            && spec.word_width == sample.bytes()
            && spec.admits(channels, sample)
    })
}

pub(crate) fn lookup(id: u8) -> Option<&'static FilterSpec> {
    FILTERS.iter().find(|spec| spec.id == id)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    const FORMATS: [(Channels, SampleType); 9] = [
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

    fn natural_filter(channels: Channels, sample: SampleType) -> u8 {
        match (channels, sample) {
            (Channels::Rgb, SampleType::U8) => FILTER_PGD_RGB8,
            (Channels::Rgba, SampleType::U8) => FILTER_PGD_RGBA8,
            (Channels::Gray, SampleType::U8) => FILTER_VDELTA_GRAY8,
            (Channels::Rgb, SampleType::U16 | SampleType::F16) => FILTER_PGD_RGB16,
            (Channels::Rgba, SampleType::U16 | SampleType::F16) => FILTER_PGD_RGBA16,
            (Channels::Gray, SampleType::U16 | SampleType::F16) => FILTER_SPLIT16_GRAY,
            _ => FILTER_RAW,
        }
    }

    #[test]
    fn registry_admission_matches_frozen_ids() {
        for (i, spec) in FILTERS.iter().enumerate() {
            assert_eq!(spec.id as usize, i, "frozen filter ids are contiguous");
        }
        for (channels, sample) in FORMATS {
            let natural = natural_filter(channels, sample);
            let planar = natural + 6;
            for id in 0..=15u8 {
                let want = id == FILTER_RAW || id == natural || id == planar;
                let got = lookup(id).is_some_and(|spec| spec.admits(channels, sample));
                assert_eq!(got, want, "id {id} for {channels:?}/{sample:?}");
            }
        }
        assert!(lookup(13).is_none());
        assert!(lookup(255).is_none());
    }

    #[test]
    fn registry_forward_inverse_roundtrips_every_frozen_format() {
        let (width, rows) = (19usize, 13usize);
        for (channels, sample) in FORMATS {
            let bpp = channels.count() * sample.bytes();
            let row_bytes = width * bpp;
            let pixels: Vec<u8> = (0..row_bytes * rows)
                .map(|i| {
                    let x = (i / bpp) % width;
                    let y = i / (width * bpp);
                    (x as u32 * 31 + y as u32 * 17 + (i % bpp) as u32 * 13) as u8
                })
                .collect();
            for spec in FILTERS.iter().filter(|spec| spec.admits(channels, sample)) {
                let mut filtered = Vec::new();
                (spec.forward)(
                    &pixels,
                    row_bytes,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut filtered,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "filter {} forward for {channels:?}/{sample:?}: {e:?}",
                        spec.id
                    )
                });
                assert_eq!(
                    filtered.len(),
                    (spec.raw_len)(width, rows, channels, sample).unwrap(),
                    "filter {} raw length",
                    spec.id
                );

                let stride = row_bytes + 7;
                let extent = (rows - 1) * stride + row_bytes;
                let mut out = alloc::vec![0x5au8; extent];
                let mut scratch = FilterScratch::default();
                let mut polled = 0usize;
                (spec.inverse)(
                    &filtered,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut out,
                    stride,
                    &mut scratch,
                    &mut || {
                        polled += 1;
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "filter {} inverse for {channels:?}/{sample:?}: {e:?}",
                        spec.id
                    )
                });
                assert_eq!(polled, rows, "filter {} row polls", spec.id);
                for y in 0..rows {
                    assert_eq!(
                        &out[y * stride..y * stride + row_bytes],
                        &pixels[y * row_bytes..(y + 1) * row_bytes],
                        "filter {} row {y}",
                        spec.id
                    );
                    if y + 1 < rows {
                        assert!(
                            out[y * stride + row_bytes..(y + 1) * stride]
                                .iter()
                                .all(|&b| b == 0x5a),
                            "filter {} wrote row padding",
                            spec.id
                        );
                    }
                }
            }
        }
    }
}
