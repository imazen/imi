//! Shared fast-LZ byte-filter registry.
//!
//! The registry is the decode-admission authority for fast-LZ filter bytes and
//! names the forward and inverse byte transform for every admitted id.
//!
//! - Ids `0..=12` and their decompressed byte layouts are 8/16-bit narrow wire formats.
//! - Ids `13..=22` are dense format-polymorphic transforms (one id per transform;
//!   word width and channel count come from the image header and the registry
//!   admission mask). Every unassigned id (`>= 23`) fails closed as `Error::Corrupt`.
//! - 32/64-bit wide filters (`13..=14`) are compiled only under the `extended`
//!   feature; 64-bit admission remains provisional and out of the spec until
//!   real F64/U64/I64 study data arrives.
//! - Id `18` (`FILTER_PLANAR_PLAIN`), id `21` (`FILTER_ZSTD_PALETTE_ROWMIX`),
//!   and id `22` (`FILTER_SPAN8_SKIP`, sequential 8-pixel span / whole-row
//!   exact-repeat filter used by `SampledFast` instant presets on RGB8/RGBA8)
//!   are production candidates.
//! - Ids `19..=20` (`FILTER_ZSTD_RAW_PLANES`, `FILTER_ZSTD_OPAQUE_RGBA_RGB`)
//!   are study-only provisional candidates, excluded from encoder filter search
//!   and exercised via explicit study/`__fuzz` hooks. Before wire freeze, any
//!   id the Phase 2 removal study does not keep is removed (or left unassigned)
//!   and rejected (`Error::Corrupt`) in the decoder.

use alloc::vec::Vec;

use super::{
    BAD_FAST_LZ, FILTER_PGD_RGB8, FILTER_PGD_RGB16, FILTER_PGD_RGBA8, FILTER_PGD_RGBA16,
    FILTER_PLANAR_GRAY8, FILTER_PLANAR_GRAY16, FILTER_PLANAR_PLAIN, FILTER_PLANAR_RGB8,
    FILTER_PLANAR_RGB16, FILTER_PLANAR_RGBA8, FILTER_PLANAR_RGBA16, FILTER_RAW, FILTER_SPAN8_SKIP,
    FILTER_SPLIT16_GRAY, FILTER_TEMP_SPAN8_DELTA, FILTER_TEMP_SPAN8_UP, FILTER_TEMP_SUB,
    FILTER_TEMP_SUB_SG_PLANAR, FILTER_VDELTA_GRAY8, FILTER_ZSTD_OPAQUE_RGBA_RGB,
    FILTER_ZSTD_PALETTE, FILTER_ZSTD_PALETTE_ROWMIX, FILTER_ZSTD_RAW_PLANES, FILTER_ZSTD_ROWMIX,
    FILTER_ZSTD_ROWMIX_SG,
};
#[cfg(feature = "extended")]
use super::{FILTER_ORDERED_WIDE, FILTER_PLANAR_WIDE};
use crate::{Channels, Error, SampleType};

/// Fallible exact-capacity resize + zero-fill for reusable scratch vectors.
/// Frees undersized capacity before growing so peak allocation never exceeds
/// the admitted buffer bound on small-to-large group transitions.
pub(crate) fn ensure_zeroed<T: Copy>(buf: &mut Vec<T>, len: usize, zero: T) -> Result<(), Error> {
    if buf.capacity() < len {
        *buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    }
    buf.clear();
    buf.resize(len, zero);
    Ok(())
}

/// Reusable scratch owned by the inverse byte filters.
#[derive(Default)]
pub(crate) struct FilterScratch {
    pub(crate) prev8: Vec<u8>,
    pub(crate) prev16: Vec<u16>,
    #[cfg(feature = "extended")]
    pub(crate) prev32: Vec<u32>,
    #[cfg(feature = "extended")]
    pub(crate) prev64: Vec<u64>,
}

impl FilterScratch {
    /// Drops scratch owned by other word widths before this filter allocates.
    /// Keeping one live family prevents a reused decoder from exceeding the
    /// row-scratch admission when a stream changes filter width.
    pub(crate) fn select_word_width(&mut self, width: usize) {
        if width != 1 {
            self.prev8 = Vec::new();
        }
        if width != 2 {
            self.prev16 = Vec::new();
        }
        #[cfg(feature = "extended")]
        if width != 4 {
            self.prev32 = Vec::new();
        }
        #[cfg(feature = "extended")]
        if width != 8 {
            self.prev64 = Vec::new();
        }
    }
}

pub(crate) type RawLenFn = fn(usize, usize, Channels, SampleType) -> Option<usize>;
pub(crate) type ExpandedLenFn =
    fn(&[u8], usize, usize, Channels, SampleType) -> Result<usize, Error>;
#[cfg(feature = "encode")]
use how_far::Pulse;

#[cfg(feature = "encode")]
pub(crate) type ForwardFn = fn(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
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
    /// Whether this filter requires an inter-frame reference (`inter == true`).
    pub(crate) inter_only: bool,
    /// Whether the inverse filter uses word-width row scratch in `FilterScratch`.
    pub(crate) uses_row_scratch: bool,
    /// Exact `Channels` discriminants admitted by this filter, as a bitset.
    pub(crate) channels: u16,
    /// Exact `SampleType` discriminants admitted by this filter, as a bitset.
    pub(crate) samples: u16,
    /// Whether this is a planar per-row predictor filter.
    #[cfg(feature = "encode")]
    pub(crate) planar: bool,
    /// Decompressed byte length for fixed-size filters. For variable-size
    /// filters this is the worst-case admission/allocation bound instead.
    pub(crate) raw_len: RawLenFn,
    /// Parses the exact expanded length from a variable-size filter prefix.
    /// `None` means `raw_len` is exact.
    pub(crate) expanded_len: Option<ExpandedLenFn>,
    /// Forward byte transform.
    #[cfg(feature = "encode")]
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

const CH_RGB_RGBA: u16 = chbit(Channels::Rgb) | chbit(Channels::Rgba);
const CH_GRAY_SCALAR_RGB_RGBA: u16 = chbit(Channels::Gray) | chbit(Channels::Scalar) | CH_RGB_RGBA;
const CH_MULTI: u16 = chbit(Channels::GrayAlpha)
    | CH_RGB_RGBA
    | chbit(Channels::Cmyk)
    | chbit(Channels::Oklab)
    | chbit(Channels::OklabAlpha)
    | chbit(Channels::Perceptual)
    | chbit(Channels::PerceptualAlpha);
const CH_ALL: u16 = chbit(Channels::Gray) | CH_MULTI | chbit(Channels::Scalar);
const S_U8: u16 = sbit(SampleType::U8);
#[cfg(feature = "extended")]
const S_U8_I8: u16 = S_U8 | sbit(SampleType::I8);
#[cfg(not(feature = "extended"))]
const S_U8_I8: u16 = S_U8;
const S_16: u16 = sbit(SampleType::U16) | sbit(SampleType::F16);
const S_U8_U16_F16: u16 = S_U8 | S_16;
#[cfg(feature = "extended")]
const S_SIGNED_NARROW: u16 = sbit(SampleType::I8) | sbit(SampleType::I16);
#[cfg(feature = "extended")]
const S_NARROW: u16 = S_U8_U16_F16 | S_SIGNED_NARROW;
#[cfg(not(feature = "extended"))]
const S_NARROW: u16 = S_U8_U16_F16;
#[cfg(feature = "extended")]
const S_32: u16 = sbit(SampleType::U32) | sbit(SampleType::I32) | sbit(SampleType::F32);
#[cfg(feature = "extended")]
const S_64: u16 = sbit(SampleType::U64) | sbit(SampleType::I64) | sbit(SampleType::F64);
#[cfg(feature = "extended")]
const S_WIDE: u16 = S_32 | S_64;
#[cfg(feature = "extended")]
const S_FAST_LZ: u16 = S_NARROW | S_WIDE;
#[cfg(not(feature = "extended"))]
const S_FAST_LZ: u16 = S_NARROW;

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

#[cfg(feature = "extended")]
fn wide_planar_len(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    pixel_len(width, rows, channels, sample)?
        .checked_add(super::super::planar_pred::pred_bytes(1, rows))
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_raw(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let row_bytes = width
        .checked_mul(channels.count())
        .and_then(|n| n.checked_mul(sample.bytes()))
        .ok_or(Error::TooLarge)?;
    let len = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < len {
        *out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    }
    out.resize(len, 0);
    for y in 0..rows {
        out[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(&pixels[y * stride..][..row_bytes]);
    }
    Ok(())
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_fixed<const ID: u8, const PLANAR: bool>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let got = if PLANAR {
        super::encode_group_planar(pixels, stride, width, rows, channels, sample, out)?
    } else {
        super::encode_group_filtered(pixels, stride, width, rows, channels, sample, out)?
    };
    if got == ID {
        Ok(())
    } else {
        Err(Error::InvalidInput("V4 fast-LZ filter selection"))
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

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_planar_plain(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let sign_flip = matches!(sample, SampleType::I8 | SampleType::I16);
    super::super::planar_pred::encode_group_mode(
        pixels,
        stride,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        false,
        sign_flip,
        out,
    )
}

fn inverse_planar_plain(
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
    let sign_flip = matches!(sample, SampleType::I8 | SampleType::I16);
    super::super::planar_pred::decode_group_mode(
        raw,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        false,
        sign_flip,
        output,
        stride,
        &mut scratch.prev8,
        &mut scratch.prev16,
        check_row,
        BAD_FAST_LZ,
    )
}

macro_rules! spec {
    ($id:expr, $scratch:expr, $ch:expr, $sample:expr, $planar:expr, $len:ident, $inverse:expr, $forward:expr) => {
        FilterSpec {
            id: $id,
            inter_only: false,
            uses_row_scratch: $scratch,
            channels: $ch,
            samples: $sample,
            #[cfg(feature = "encode")]
            planar: $planar,
            raw_len: $len,
            expanded_len: None,
            inverse: $inverse,
            #[cfg(feature = "encode")]
            forward: $forward,
        }
    };
}

macro_rules! spec_fixed {
    ($id:expr, $ch:expr, $sample:expr, $len:ident, $inverse:ident, $planar:expr) => {
        spec!(
            $id,
            true,
            $ch,
            $sample,
            $planar,
            $len,
            $inverse,
            forward_fixed::<$id, $planar>
        )
    };
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_inter_unsupported(
    _pixels: &[u8],
    _stride: usize,
    _width: usize,
    _rows: usize,
    _channels: Channels,
    _sample: SampleType,
    _out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    Err(Error::InvalidInput(
        "V4 fast-LZ inter filter requires reference frame",
    ))
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_sub_reg(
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
    let bpp = channels.count() * sample.bytes();
    super::super::inter_delta::inverse_temp_sub(raw, width, rows, bpp, output, stride, check_row)
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_sub_sg_planar_reg(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    _sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::inter_delta::inverse_temp_sub_sg_planar(
        raw, width, rows, channels, output, stride, check_row,
    )
}

fn temp_span8_up_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    super::super::inter_delta::temp_span8_expanded_len(data, width, rows, channels, sample, false)
}

fn temp_span8_delta_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    super::super::inter_delta::temp_span8_expanded_len(data, width, rows, channels, sample, true)
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_span8_up_reg(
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
    super::super::inter_delta::inverse_temp_span8(
        raw, width, rows, channels, sample, false, output, stride, check_row,
    )
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_span8_delta_reg(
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
    super::super::inter_delta::inverse_temp_span8(
        raw, width, rows, channels, sample, true, output, stride, check_row,
    )
}

/// Filter ids `0..=26` are dense and ascending; lookup of every unassigned id
/// (`>= 27`, and `13..=14` without `extended`) fails closed here.
pub(crate) static FILTERS: &[FilterSpec] = &[
    spec!(
        FILTER_RAW,
        false,
        CH_ALL,
        S_FAST_LZ,
        false,
        pixel_len,
        inverse_raw,
        forward_raw
    ),
    spec_fixed!(
        FILTER_PGD_RGB8,
        chbit(Channels::Rgb),
        S_U8,
        pixel_len,
        inverse_pgd_rgb8,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGBA8,
        chbit(Channels::Rgba),
        S_U8,
        pixel_len,
        inverse_pgd_rgba8,
        false
    ),
    spec_fixed!(
        FILTER_VDELTA_GRAY8,
        chbit(Channels::Gray),
        S_U8,
        pixel_len,
        inverse_vdelta_gray8,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGB16,
        chbit(Channels::Rgb),
        S_16,
        pixel_len,
        inverse_pgd_rgb16,
        false
    ),
    spec_fixed!(
        FILTER_PGD_RGBA16,
        chbit(Channels::Rgba),
        S_16,
        pixel_len,
        inverse_pgd_rgba16,
        false
    ),
    spec_fixed!(
        FILTER_SPLIT16_GRAY,
        chbit(Channels::Gray),
        S_16,
        pixel_len,
        inverse_split16_gray,
        false
    ),
    spec_fixed!(
        FILTER_PLANAR_RGB8,
        chbit(Channels::Rgb),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGBA8,
        chbit(Channels::Rgba),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_GRAY8,
        chbit(Channels::Gray),
        S_U8,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGB16,
        chbit(Channels::Rgb),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_RGBA16,
        chbit(Channels::Rgba),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR_GRAY16,
        chbit(Channels::Gray),
        S_16,
        planar_len,
        inverse_planar,
        true
    ),
    #[cfg(feature = "extended")]
    spec!(
        FILTER_ORDERED_WIDE,
        false,
        CH_ALL,
        S_WIDE,
        false,
        pixel_len,
        super::wide::inverse_ordered_wide,
        super::wide::forward_ordered_wide
    ),
    #[cfg(feature = "extended")]
    spec!(
        FILTER_PLANAR_WIDE,
        true,
        CH_ALL,
        S_WIDE,
        true,
        wide_planar_len,
        super::wide::inverse_planar_wide,
        super::wide::forward_planar_wide
    ),
    FilterSpec {
        id: FILTER_ZSTD_ROWMIX,
        inter_only: false,
        uses_row_scratch: true,
        channels: CH_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::zstd_candidates::packed_rowmix_len,
        expanded_len: None,
        inverse: super::zstd_candidates::inverse_packed_rowmix_u8,
        #[cfg(feature = "encode")]
        forward: super::zstd_candidates::forward_packed_rowmix_u8,
    },
    FilterSpec {
        id: FILTER_ZSTD_ROWMIX_SG,
        inter_only: false,
        uses_row_scratch: true,
        channels: CH_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::zstd_candidates::packed_rowmix_len,
        expanded_len: None,
        inverse: super::zstd_candidates::inverse_packed_rowmix_sg_u8,
        #[cfg(feature = "encode")]
        forward: super::zstd_candidates::forward_packed_rowmix_sg_u8,
    },
    FilterSpec {
        id: FILTER_ZSTD_PALETTE,
        inter_only: false,
        uses_row_scratch: false,
        channels: chbit(Channels::Rgb),
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::zstd_candidates::packed_palette_len_cap,
        expanded_len: Some(super::zstd_candidates::packed_palette_expanded_len),
        inverse: super::zstd_candidates::inverse_packed_palette_rgb8,
        #[cfg(feature = "encode")]
        forward: super::zstd_candidates::forward_packed_palette_rgb8,
    },
    spec!(
        FILTER_PLANAR_PLAIN,
        true,
        CH_ALL,
        S_NARROW,
        true,
        planar_len,
        inverse_planar_plain,
        forward_planar_plain
    ),
    spec!(
        FILTER_ZSTD_RAW_PLANES,
        false,
        CH_MULTI,
        S_U8_I8,
        false,
        pixel_len,
        super::zstd_candidates::inverse_raw_planes_u8,
        super::zstd_candidates::forward_raw_planes_u8
    ),
    FilterSpec {
        id: FILTER_ZSTD_OPAQUE_RGBA_RGB,
        inter_only: false,
        uses_row_scratch: true,
        channels: chbit(Channels::Rgba),
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::zstd_candidates::opaque_rgba_rgb_len_cap,
        expanded_len: Some(super::zstd_candidates::opaque_rgba_rgb_expanded_len),
        inverse: super::zstd_candidates::inverse_opaque_rgba_rgb,
        #[cfg(feature = "encode")]
        forward: super::zstd_candidates::forward_opaque_rgba_rgb,
    },
    FilterSpec {
        id: FILTER_ZSTD_PALETTE_ROWMIX,
        inter_only: false,
        uses_row_scratch: true,
        channels: CH_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::zstd_candidates::palette_rowmix_len_cap,
        expanded_len: Some(super::zstd_candidates::palette_rowmix_expanded_len),
        inverse: super::zstd_candidates::inverse_palette_rowmix_u8,
        #[cfg(feature = "encode")]
        forward: super::zstd_candidates::forward_palette_rowmix_u8,
    },
    FilterSpec {
        id: FILTER_SPAN8_SKIP,
        inter_only: false,
        uses_row_scratch: false,
        channels: CH_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::span8::span8_skip_len_cap,
        expanded_len: Some(super::span8::span8_skip_expanded_len),
        inverse: super::span8::inverse_span8_skip_u8,
        #[cfg(feature = "encode")]
        forward: super::span8::forward_span8_skip_u8,
    },
    FilterSpec {
        id: FILTER_TEMP_SUB,
        inter_only: true,
        uses_row_scratch: false,
        channels: CH_ALL,
        samples: S_FAST_LZ,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: pixel_len,
        expanded_len: None,
        inverse: inverse_temp_sub_reg,
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    FilterSpec {
        id: FILTER_TEMP_SUB_SG_PLANAR,
        inter_only: true,
        uses_row_scratch: false,
        channels: CH_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: pixel_len,
        expanded_len: None,
        inverse: inverse_temp_sub_sg_planar_reg,
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    FilterSpec {
        id: FILTER_TEMP_SPAN8_UP,
        inter_only: true,
        uses_row_scratch: false,
        channels: CH_GRAY_SCALAR_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::super::inter_delta::temp_span8_len_cap,
        expanded_len: Some(temp_span8_up_expanded_len),
        inverse: inverse_temp_span8_up_reg,
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    FilterSpec {
        id: FILTER_TEMP_SPAN8_DELTA,
        inter_only: true,
        uses_row_scratch: false,
        channels: CH_GRAY_SCALAR_RGB_RGBA,
        samples: S_U8,
        #[cfg(feature = "encode")]
        planar: false,
        raw_len: super::super::inter_delta::temp_span8_len_cap,
        expanded_len: Some(temp_span8_delta_expanded_len),
        inverse: inverse_temp_span8_delta_reg,
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
];

#[cfg(feature = "encode")]
const fn is_zstd_candidate(id: u8) -> bool {
    matches!(
        id,
        FILTER_ZSTD_ROWMIX | FILTER_ZSTD_ROWMIX_SG | FILTER_ZSTD_PALETTE
    )
}

/// Study-only provisional filter ids (`19..=20`). Excluded from encoder search;
/// before wire freeze, any id not kept by the Phase 2 removal study is dropped
/// and rejected (`Error::Corrupt`) in the decoder. Id `18`
/// (`FILTER_PLANAR_PLAIN`) and id `21` (`FILTER_ZSTD_PALETTE_ROWMIX`) are
/// production candidates (id `21` is evaluated by `SampledFast` via
/// [`sampled_fast_candidates`]).
#[cfg(feature = "encode")]
const fn is_study_only_candidate(id: u8) -> bool {
    matches!(id, FILTER_ZSTD_RAW_PLANES | FILTER_ZSTD_OPAQUE_RGBA_RGB)
}

/// Ordered filter ids evaluated on the 8-row LZ77 strip by `SampledFast`
/// (`UltraFast` / `Light`). Every candidate here decodes faster than or equal
/// to the natural `PGD` filter so Instant-tier decode speed is preserved or
/// improved. Non-RGB8/RGBA8 formats return an empty slice and run their
/// natural filter directly.
#[cfg(feature = "encode")]
pub(crate) const fn sampled_fast_candidates(
    channels: Channels,
    sample: SampleType,
) -> &'static [u8] {
    match (channels, sample) {
        (Channels::Rgb, SampleType::U8) => &[
            FILTER_PGD_RGB8,
            FILTER_RAW,
            FILTER_SPAN8_SKIP,
            FILTER_ZSTD_PALETTE,
            FILTER_ZSTD_PALETTE_ROWMIX,
        ],
        (Channels::Rgba, SampleType::U8) => &[
            FILTER_PGD_RGBA8,
            FILTER_RAW,
            FILTER_SPAN8_SKIP,
            FILTER_ZSTD_PALETTE_ROWMIX,
        ],
        _ => &[],
    }
}

#[cfg(feature = "encode")]
const fn has_frozen_filters(channels: Channels, sample: SampleType) -> bool {
    matches!(channels, Channels::Gray | Channels::Rgb | Channels::Rgba)
        && matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F16)
}

/// Encode-side filter candidates for one format. The natural packed/planar
/// filter remains first (and wins ties); when `allow_zstd_candidates` is true,
/// the ported Zstd candidates for the same format follow so the writer can
/// compare their per-group cost. Non-RGB narrow layouts and signed `I8`/`I16`
/// select the per-plane planar predictor (`FILTER_PLANAR_PLAIN`).
#[cfg(feature = "encode")]
pub(crate) fn encode_candidates(
    channels: Channels,
    sample: SampleType,
    planar: bool,
    allow_zstd_candidates: bool,
) -> impl Iterator<Item = &'static FilterSpec> {
    let frozen = has_frozen_filters(channels, sample);
    FILTERS.iter().filter(move |spec| {
        if spec.inter_only
            || spec.id == FILTER_RAW
            || spec.id == FILTER_ZSTD_PALETTE_ROWMIX
            || spec.id == FILTER_SPAN8_SKIP
            || is_study_only_candidate(spec.id)
            || !spec.admits(channels, sample)
        {
            return false;
        }
        if is_zstd_candidate(spec.id) {
            return allow_zstd_candidates;
        }
        if spec.id == FILTER_PLANAR_PLAIN {
            return !frozen;
        }
        spec.planar == planar
    })
}

pub(crate) fn lookup(id: u8) -> Option<&'static FilterSpec> {
    #[cfg(feature = "extended")]
    {
        FILTERS.get(id as usize)
    }
    #[cfg(not(feature = "extended"))]
    {
        FILTERS.iter().find(|spec| spec.id == id)
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    const ALL_LAYOUTS: [Channels; 8] = [
        Channels::Gray,
        Channels::GrayAlpha,
        Channels::Rgb,
        Channels::Rgba,
        Channels::Cmyk,
        Channels::Oklab,
        Channels::OklabAlpha,
        Channels::Scalar,
    ];

    fn admitted_formats() -> Vec<(Channels, SampleType)> {
        let mut samples = alloc::vec![SampleType::U8, SampleType::U16, SampleType::F16];
        #[cfg(feature = "extended")]
        samples.extend_from_slice(&[
            SampleType::I8,
            SampleType::I16,
            SampleType::U32,
            SampleType::I32,
            SampleType::F32,
            SampleType::U64,
            SampleType::I64,
            SampleType::F64,
        ]);
        let mut out = Vec::with_capacity(ALL_LAYOUTS.len() * samples.len());
        for &ch in &ALL_LAYOUTS {
            for &st in &samples {
                out.push((ch, st));
            }
        }
        out
    }

    fn filter_pair(channels: Channels, sample: SampleType) -> (u8, u8) {
        match (channels, sample) {
            (Channels::Rgb, SampleType::U8) => (FILTER_PGD_RGB8, FILTER_PLANAR_RGB8),
            (Channels::Rgba, SampleType::U8) => (FILTER_PGD_RGBA8, FILTER_PLANAR_RGBA8),
            (Channels::Gray, SampleType::U8) => (FILTER_VDELTA_GRAY8, FILTER_PLANAR_GRAY8),
            (Channels::Rgb, SampleType::U16 | SampleType::F16) => {
                (FILTER_PGD_RGB16, FILTER_PLANAR_RGB16)
            }
            (Channels::Rgba, SampleType::U16 | SampleType::F16) => {
                (FILTER_PGD_RGBA16, FILTER_PLANAR_RGBA16)
            }
            (Channels::Gray, SampleType::U16 | SampleType::F16) => {
                (FILTER_SPLIT16_GRAY, FILTER_PLANAR_GRAY16)
            }
            (_, SampleType::U8 | SampleType::U16 | SampleType::F16) => {
                (FILTER_PLANAR_PLAIN, FILTER_PLANAR_PLAIN)
            }
            #[cfg(feature = "extended")]
            (_, SampleType::I8 | SampleType::I16) => (FILTER_PLANAR_PLAIN, FILTER_PLANAR_PLAIN),
            #[cfg(feature = "extended")]
            (
                _,
                SampleType::U32
                | SampleType::I32
                | SampleType::F32
                | SampleType::U64
                | SampleType::I64
                | SampleType::F64,
            ) => (FILTER_ORDERED_WIDE, FILTER_PLANAR_WIDE),
            #[cfg(not(feature = "extended"))]
            _ => (FILTER_RAW, FILTER_RAW),
        }
    }

    #[test]
    fn registry_admission_matches_assigned_ids() {
        for pair in FILTERS.windows(2) {
            assert!(pair[0].id < pair[1].id, "filter ids are strictly ascending");
        }
        #[cfg(feature = "extended")]
        for (i, spec) in FILTERS.iter().enumerate() {
            assert_eq!(
                spec.id as usize, i,
                "extended filter ids are contiguous 0..=26"
            );
        }
        #[cfg(not(feature = "extended"))]
        {
            assert!(lookup(13).is_none());
            assert!(lookup(14).is_none());
        }
        for (channels, sample) in admitted_formats() {
            let (packed, planar) = filter_pair(channels, sample);
            let narrow = matches!(
                sample,
                SampleType::U8
                    | SampleType::U16
                    | SampleType::F16
                    | SampleType::I8
                    | SampleType::I16
            );
            for id in 0..=26u8 {
                let zstd = match id {
                    FILTER_ZSTD_ROWMIX
                    | FILTER_ZSTD_ROWMIX_SG
                    | FILTER_ZSTD_PALETTE_ROWMIX
                    | FILTER_SPAN8_SKIP => {
                        matches!(channels, Channels::Rgb | Channels::Rgba)
                            && sample == SampleType::U8
                    }
                    FILTER_ZSTD_PALETTE => channels == Channels::Rgb && sample == SampleType::U8,
                    FILTER_ZSTD_RAW_PLANES => {
                        channels.count() >= 2 && matches!(sample, SampleType::U8 | SampleType::I8)
                    }
                    FILTER_ZSTD_OPAQUE_RGBA_RGB => {
                        channels == Channels::Rgba && sample == SampleType::U8
                    }
                    FILTER_TEMP_SUB => true,
                    FILTER_TEMP_SUB_SG_PLANAR => {
                        matches!(channels, Channels::Rgb | Channels::Rgba)
                            && sample == SampleType::U8
                    }
                    FILTER_TEMP_SPAN8_UP | FILTER_TEMP_SPAN8_DELTA => {
                        matches!(
                            channels,
                            Channels::Gray | Channels::Scalar | Channels::Rgb | Channels::Rgba
                        ) && sample == SampleType::U8
                    }
                    _ => false,
                };
                let plain = id == FILTER_PLANAR_PLAIN && narrow;
                let want = id == FILTER_RAW || id == packed || id == planar || zstd || plain;
                let got = lookup(id).is_some_and(|spec| spec.admits(channels, sample));
                assert_eq!(got, want, "id {id} for {channels:?}/{sample:?}");
            }
            assert_eq!(
                encode_candidates(channels, sample, false, false)
                    .next()
                    .map(|s| s.id),
                Some(packed)
            );
            assert_eq!(
                encode_candidates(channels, sample, true, false)
                    .next()
                    .map(|s| s.id),
                Some(planar)
            );
            assert_eq!(encode_candidates(channels, sample, false, false).count(), 1);
        }
        assert!(lookup(27).is_none(), "filter id 27 must be unassigned");
        assert!(lookup(255).is_none());
    }

    #[test]
    fn registry_forward_inverse_roundtrips_every_admitted_format() {
        let (width, rows) = (19usize, 17usize);
        for (channels, sample) in admitted_formats() {
            let bpp = channels.count() * sample.bytes();
            let row_bytes = width * bpp;
            let pixels: Vec<u8> = (0..row_bytes * rows)
                .map(|i| {
                    let x = (i / bpp) % width;
                    let y = i / (width * bpp);
                    if matches!(channels, Channels::Rgb | Channels::Rgba)
                        && sample == SampleType::U8
                    {
                        // Keep RGB8/RGBA8 within 73 colors and RGBA8 opaque so
                        // palette, palette-rowmix, and opaque-RGBA forward paths
                        // are all exercised rather than rejected.
                        let px = i / bpp;
                        let c = i % bpp;
                        if c == 3 {
                            255
                        } else {
                            let idx = (x * 7 + y * 11 + px) % 73;
                            (idx * 19 + c * 43) as u8
                        }
                    } else {
                        (x as u32 * 31 + y as u32 * 17 + (i % bpp) as u32 * 13) as u8
                    }
                })
                .collect();
            for spec in FILTERS
                .iter()
                .filter(|spec| !spec.inter_only && spec.admits(channels, sample))
            {
                let mut filtered = Vec::new();
                (spec.forward)(
                    &pixels,
                    row_bytes,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut filtered,
                    &how_far::NoPulse,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "filter {} forward for {channels:?}/{sample:?}: {e:?}",
                        spec.id
                    )
                });
                let len_bound = (spec.raw_len)(width, rows, channels, sample).unwrap();
                if let Some(parse_len) = spec.expanded_len {
                    assert!(
                        filtered.len() <= len_bound,
                        "filter {} length bound",
                        spec.id
                    );
                    assert_eq!(
                        parse_len(&filtered, width, rows, channels, sample).unwrap(),
                        filtered.len(),
                        "filter {} self-describing length",
                        spec.id
                    );
                } else {
                    assert_eq!(filtered.len(), len_bound, "filter {} raw length", spec.id);
                }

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
